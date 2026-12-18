"""混合检索：FTS5(bm25) + 中文短查询兜底 + 来源权重 + 论文级聚合 + 轻量多样性。

为什么不是纯 bm25：本库 71k 个 PDF 块 vs 2.5k 个笔记块，bm25 天然偏向长文档；
而"原文为主、笔记为辅"是产品设定，所以权重必须显式可调（zjnote.json: retrieval.weights）。

为什么不引向量：DeepSeek 官方无 embeddings 接口（实测 404）；
一期用"改写 + bm25 + LLM 重排"达到同等召回，接口 `EmbedAdapter` 预留。
"""
from __future__ import annotations

import os
import re
import sqlite3
import threading
import time

from labs_core.config import Settings
from labs_core import store

_CJK = re.compile(r"[\u4e00-\u9fff]")
_TOKEN = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9][A-Za-z0-9._\-]*")
_STOP = {
    "the", "a", "an", "of", "for", "and", "or", "to", "in", "on", "at", "with", "by", "as",
    "is", "are", "was", "were", "be", "been", "this", "that", "these", "those", "it", "its",
    "we", "you", "they", "how", "what", "why", "which", "when", "does", "do", "did", "not",
}


CJK_GRAM = 2          # 中文检索粒度：2 字（trigram 用 3 字窗口，但查询侧用 OR 组合仍可命中）
MAX_CJK_GRAMS = 16


# F-19：本模块的**模块级缓存**就地登记（谁写缓存谁声明），
# `core.meminfo` 按固定顺序把它们拼成报告用的 REGISTRY（输出与旧版逐字一致）。
CACHES: list[tuple[str, str, str]] = [
    ("zjnote.rag.retrieve", "_TITLES_CACHE", "doc_id→标题映射（键曾是 id(conn)）"),
    ("zjnote.rag.retrieve", "_TITLE_CACHE", "单条标题缓存（有界 256）"),
]


def terms_of(text: str) -> list[str]:
    """切检索词。**中文长句必须切 gram**，否则整句作为一个短语去 MATCH 一定命中 0。"""
    out: list[str] = []
    for tok in _TOKEN.findall((text or "").lower()):
        if _CJK.search(tok):
            if len(tok) <= 4:
                out.append(tok)
            else:
                grams = [tok[i:i + CJK_GRAM] for i in range(len(tok) - CJK_GRAM + 1)]
                out.extend(grams[:MAX_CJK_GRAMS])
        elif len(tok) >= 3 and tok not in _STOP:
            out.append(tok)
    # 去重保序
    seen, res = set(), []
    for t in out:
        if t not in seen:
            seen.add(t)
            res.append(t)
    return res


def _fts_expr(terms: list[str]) -> str:
    parts = [f'"{t}"' for t in terms if len(t) >= 3 and '"' not in t]
    return " OR ".join(parts)


# ---------------------------------------------------------------------------
# 检索预算 + 两阶段取块（v1.48.0 / 第四十九轮 R50-B1-09，MC03-H1）
# ---------------------------------------------------------------------------
# 旧实现一条 SQL：`chunks_fts MATCH ? JOIN chunks … ORDER BY bm25 LIMIT max(30*limit,200)`。
# 真库（75,523 块 / 1.5 GB / 9p）实测：'mixture of experts routing' 有 13,273 个候选，
# SQLite 必须 JOIN 全部候选（= 读 13k 行长文本）才能排序取前 200 ⇒ 热 1.6–2.2 s、
# OS 缓存冷 85–92 s（mc-a-05）。而 bm25 只需要 FTS 自己的索引，不需要正文。
# 所以拆成两阶段：
#   ① `SELECT rowid, bm25(chunks_fts) … ORDER BY bm`：只拿候选 rowid + 分数（不 JOIN、不取 text）；
#   ② 按分数顺序**分批**取真正要的前 `max(30*limit,200)` 条正文。
# 语义与旧实现逐条一致：旧的 `LIMIT` 在 JOIN+domains 过滤之后生效，所以②按同顺序
# 取块、丢弃幽灵行（索引有/chunks 已删）、应用 domains 过滤，凑够 K 条即停。
DEFAULT_SEARCH_BUDGET_S = 5.0        # 热态上界（热 ≤0.8 s 是性能目标；5 s 是中断线）0 = 不限
DEFAULT_SEARCH_BUDGET_FIRST_S = 30.0  # **进程内首查/冷态**上界（9p 冷索引 ~800 MB 扫描 >5 s）
_FETCH_BATCH = 200                   # 第二阶段每批 rowid 数（< SQLite 默认 999 变量上限）

# v1.48.1（R50-B1-14 发布阻断回归修）：B1-09 的硬预算在冷缓存时到点中断后直接
# `rows=[]` + degraded —— 用户看到"没有结果"，比修复前的"慢但正确"更差
# （S4 快照 3 条 query 全空；真库 `search("paged attention kv cache")` 0 结果）。
# 现在的口径：
#   · 首查（本进程还没成功检索过）用 `search_budget_first_s`（默认 30 s）；
#     成功一次后切热态 `search_budget_s`（默认 5 s）；
#   · **超预算不得丢结果**：中断后回退 `_legacy_fts_rows()`（慢但结果完整），
#     只标 degraded（"已回退完整查询"）。回退也失败才允许空结果（并说明原因）。
#   · 可选预热：启动后台线程跑一次轻量 FTS 扫描（`warmup()`），`ZJNOTE_SEARCH_WARM=0` 关。
_WARM: dict = {"ok": False, "warm_done": False, "warm_ms": None}


def reset_warm_state() -> None:
    """把"本进程已热"状态清零（测试/换库用；真实服务不调）。"""
    _WARM.update({"ok": False, "warm_done": False, "warm_ms": None})


def mark_warm() -> None:
    _WARM["ok"] = True

# ---------------------------------------------------------------------------
# 只读共享连接 + page cache（v1.48.0 / R50-B1-09 的热路径加速）
# ---------------------------------------------------------------------------
# 实测（真库 1.5 GB / 9p，同一进程，'mixture of experts routing'）：
#   · SQLite 默认 page cache（`cache_size` 默认 2000 页 = 2 MB）每查一次都要把倒排页
#     重新读一遍：新鲜连接 831 ms；
#   · 连接级 `cache_size=-65536`（64 MB）→ 510 ms；
#   · **连接复用（page cache 保住倒排页）→ 78 ms**（同一连接第二次及以后）。
# FTS5 trigram 索引在本库占 843 MB，page cache 太小 ⇒ 页被反复淘汰/重读是热态慢的根因。
# 所以检索改为**进程级共享只读连接**（内存态，不写用户数据；只读打开避免任何写入）。
_CACHE_KB = max(0, int(os.environ.get("ZJNOTE_SEARCH_CACHE_MB", "64") or 0)) * 1024
_READER: dict = {"key": "", "ident": None, "conn": None, "lock": threading.RLock()}


def _tune_cache(conn: sqlite3.Connection) -> None:
    """把连接的 page cache 提到 64 MB（内存态设置；失败忽略）。"""
    if _CACHE_KB <= 0:
        return
    try:
        cur = conn.execute("PRAGMA cache_size").fetchone()
        val = int(cur[0]) if cur else 0
        if val > -_CACHE_KB:                # 负值 = KB（页数口径的正值都更小）
            conn.execute(f"PRAGMA cache_size=-{_CACHE_KB}")
    except sqlite3.Error:
        pass


def _db_ident(settings: Settings):
    """索引库文件身份（dev, inode）：库被删掉重建时换 inode，共享连接必须重开。"""
    try:
        st = os.stat(str(settings.db_path))
        return (int(st.st_dev), int(st.st_ino))
    except OSError:
        return None


def _shared_reader(settings: Settings):
    """取进程级共享只读连接（+它自己的可重入锁）。调用方必须 `with lock:` 使用。"""
    lock = _READER["lock"]
    ident = _db_ident(settings)
    with lock:
        conn = _READER["conn"]
        if (conn is not None and _READER["key"] == str(settings.db_path)
                and _READER["ident"] == ident):
            return conn, lock
        if conn is not None:
            try:
                conn.close()
            except Exception:                                      # noqa: BLE001
                pass
        try:
            conn = store.connect(settings, readonly=True)
        except sqlite3.Error:
            # 库还没建（或 -shm 不可读）：退回普通连接，语义不变
            conn = store.connect(settings)
        _tune_cache(conn)
        _READER.update({"key": str(settings.db_path), "ident": ident, "conn": conn})
        return conn, lock


def warmup(settings: Settings, *, log=None) -> dict:
    """**可选**启动预热（v1.48.1 / R50-B1-14）：后台只读跑一次轻量 FTS 扫描。

    目的：把 `chunks_fts_data`（trigram 倒排，真库 ~800 MB）的常用页拉进 OS/连接缓存，
    让用户第一次检索就落在热态（而不是冷态 25–90 s）。
    · 开关：`ZJNOTE_SEARCH_WARM=0` 关闭；只跑一次（`_WARM["warm_done"]`）；
    · 只读连接（`mode=ro`），不写用户数据；失败只返回原因，不抛；
    · 用共享只读连接跑 ⇒ 预热过的页同时留在它的 64 MB page cache 里。
    """
    out: dict = {"ok": False, "skipped": "", "elapsed_ms": 0, "queries": 0}
    if str(os.environ.get("ZJNOTE_SEARCH_WARM", "1")).lower() in ("0", "false", "no", "off"):
        out["skipped"] = "disabled: ZJNOTE_SEARCH_WARM=0"
        return out
    if _WARM.get("warm_done"):
        out["skipped"] = "already warmed"
        return out
    t0 = time.time()
    try:
        conn, lock = _shared_reader(settings)
        with lock:
            try:
                conn.execute("SELECT COUNT(*) FROM chunks_fts_docsize").fetchone()
            except sqlite3.Error:
                pass
            for term in ('"optics"', '"learning"', '"routing"'):
                try:
                    conn.execute(
                        "SELECT chunks_fts.rowid FROM chunks_fts"
                        " WHERE chunks_fts MATCH ? LIMIT 400", (term,)).fetchall()
                    out["queries"] += 1
                except sqlite3.Error:
                    continue
        _WARM["ok"] = True
        _WARM["warm_done"] = True
        out["elapsed_ms"] = round((time.time() - t0) * 1000, 1)
        _WARM["warm_ms"] = out["elapsed_ms"]
        out["ok"] = True
    except Exception as e:                                         # noqa: BLE001
        out["skipped"] = f"{type(e).__name__}: {str(e)[:160]}"
    finally:
        out["elapsed_ms"] = round((time.time() - t0) * 1000, 1)
    if log is not None:
        try:
            if out["ok"]:
                log(f"[warmup] FTS 预热完成（{out['queries']} 条轻量查询，"
                    f"{out['elapsed_ms']} ms）")
            elif out.get("skipped"):
                log(f"[warmup] 跳过：{out['skipped']}")
        except Exception:                                          # noqa: BLE001
            pass
    return out


def close_shared_reader() -> None:
    """关掉共享只读连接（测试/换库用；正常进程生命周期内不需要）。"""
    with _READER["lock"]:
        conn = _READER["conn"]
        _READER.update({"key": "", "ident": None, "conn": None})
    if conn is not None:
        try:
            conn.close()
        except Exception:                                          # noqa: BLE001
            pass


def _budget_of(settings: Settings | None, env_key: str, cfg_key: str,
               default: float) -> float:
    env = os.environ.get(env_key)
    if env not in (None, ""):
        try:
            return max(0.0, float(env))
        except (TypeError, ValueError):
            pass
    if settings is not None:
        try:
            v = (settings.retrieval or {}).get(cfg_key)
            if v is not None:
                return max(0.0, float(v))
        except Exception:                                          # noqa: BLE001
            pass
    return default


def search_budget_s(settings: Settings | None = None) -> float:
    """**热态** FTS 检索硬预算（秒）。env `ZJNOTE_SEARCH_BUDGET_S` → zjnote.json
    `retrieval.search_budget_s` → 5 s。0 = 不限（仅调试）。"""
    return _budget_of(settings, "ZJNOTE_SEARCH_BUDGET_S", "search_budget_s",
                      DEFAULT_SEARCH_BUDGET_S)


def search_budget_first_s(settings: Settings | None = None) -> float:
    """**首查/冷态** FTS 检索硬预算（秒）。env `ZJNOTE_SEARCH_BUDGET_FIRST_S` →
    zjnote.json `retrieval.search_budget_first_s` → 30 s。首查超预算时回退完整旧查询。"""
    return _budget_of(settings, "ZJNOTE_SEARCH_BUDGET_FIRST_S",
                      "search_budget_first_s", DEFAULT_SEARCH_BUDGET_FIRST_S)


def effective_budget_s(settings: Settings | None = None) -> float:
    """本次检索实际用的预算：本进程还没成功检索过 ⇒ 冷态上界，否则热态上界。"""
    hot = search_budget_s(settings)
    if _WARM["ok"]:
        return hot
    return max(search_budget_first_s(settings), hot)


def _start_watchdog(conn: sqlite3.Connection, budget_s: float):
    """预算到点 `conn.interrupt()` 打断长查询（FTS5 的 xFilter/xNext 在 C 里跑，
    `set_progress_handler` 不会在其中回调；interrupt 是唯一可靠的硬中断）。

    空闲时 interrupt 是 no-op（SQLite 文档），所以对调用方共享的连接也安全。
    """
    if not budget_s or budget_s <= 0:
        return None

    def _fire() -> None:
        try:
            conn.interrupt()
        except Exception:                                          # noqa: BLE001
            pass

    t = threading.Timer(float(budget_s), _fire)
    t.daemon = True
    t.start()
    return t


_CHUNK_COLS = ("chunk_id, doc_id, source_path, page, char_start, char_end, kind,"
               " source_type, heading, text")


def _fts_candidates(conn: sqlite3.Connection, expr: str) -> list[tuple[int, float]]:
    """阶段①：FTS 只取 `(rowid, bm25)`，**不 JOIN chunks、不读正文**（顺序 = bm 升序）。

    ⚠ 为什么要 `EXISTS(chunks_fts_docsize)`：真库 FTS 索引实测存在**内部不一致**——
    有 20 个 rowid 在 postings 里但没有 docsize 行（历史失同步，见
    `.work/r50/evidence/b1-search-profile.txt`），对这些行求 `bm25()` 会抛
    `database disk image is malformed`（SQLITE_CORRUPT）。旧实现的 `JOIN chunks`
    先把它们丢掉所以从未暴露；这里用 docsize 主键存在性先过滤（一次干净的主键查找），
    既能避开坏行，又**不改变 bm25 数值**（实测与旧 JOIN 路径逐条相同）。
    """
    rows = conn.execute(
        "SELECT chunks_fts.rowid AS rid, bm25(chunks_fts) AS bm FROM chunks_fts"
        " WHERE chunks_fts MATCH ? AND EXISTS (SELECT 1 FROM chunks_fts_docsize d"
        " WHERE d.id = chunks_fts.rowid) ORDER BY bm ASC", (expr,)).fetchall()
    return [(int(r[0]), float(r[1])) for r in rows]


def _legacy_fts_rows(conn: sqlite3.Connection, expr: str, *, keep: int,
                     domains: list[str] | None = None) -> list:
    """v1.48.0 之前的**单条 SQL**（FTS JOIN chunks + domains + ORDER BY bm + LIMIT）。

    只在两阶段路径异常时作语义兜底（结果与优化前逐条一致），保证任何 FTS 状态下
    检索都不倒退；调用方会把降级原因写进 diag。
    """
    sql = ("SELECT c.chunk_id, c.doc_id, c.source_path, c.page, c.char_start, c.char_end,"
           " c.kind, c.source_type, c.heading, c.text, bm25(chunks_fts) AS bm"
           " FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid"
           " WHERE chunks_fts MATCH ?")
    args: list = [expr]
    if domains:
        sql += " AND c.doc_id LIKE ?" + "".join([" OR c.doc_id LIKE ?"] * (len(domains) - 1))
        args += [f"{d}/%" for d in domains]
    sql += " ORDER BY bm ASC LIMIT ?"
    args.append(keep)
    return conn.execute(sql, args).fetchall()


def _like_domain(doc_id, doms) -> bool:
    """与旧 SQL `c.doc_id LIKE '<domain>/%'` 等价的判定（SQLite LIKE 对 ASCII 不分大小写）。"""
    d = str(doc_id or "").lower()
    return any(d.startswith(str(x).lower() + "/") for x in doms)


def _fetch_chunks_ordered(conn: sqlite3.Connection, cands: list[tuple[int, float]], *,
                          keep: int, domains: list[str] | None = None,
                          stats: dict | None = None) -> list[dict]:
    """阶段②：按 bm 顺序分批取块正文，凑够 `keep` 条（= 旧 JOIN+LIMIT 语义）。

    * 幽灵行（索引里有 rowid、chunks 里没有）→ 跳过（旧 JOIN 同样丢掉），计入 stats["dropped"]；
    * `domains` 过滤放在取块之后、`keep` 判定之前 —— 与旧 SQL 的 `WHERE … LIMIT` 顺序一致。
    """
    out: list[dict] = []
    dropped = 0
    for i in range(0, len(cands), _FETCH_BATCH):
        batch = cands[i:i + _FETCH_BATCH]
        ids = [rid for rid, _ in batch]
        q = (f"SELECT rowid AS rid, {_CHUNK_COLS} FROM chunks WHERE rowid IN ("
             + ",".join("?" * len(ids)) + ")")
        try:
            got = {int(r["rid"]): r for r in conn.execute(q, ids).fetchall()}
        except sqlite3.OperationalError:
            if stats is not None:
                stats["dropped"] = dropped
            raise
        for rid, bm in batch:
            row = got.get(rid)
            if row is None:
                dropped += 1
                continue
            d = dict(row)
            d.pop("rid", None)
            d["bm"] = bm
            if domains and not _like_domain(d.get("doc_id"), domains):
                continue
            out.append(d)
            if len(out) >= keep:
                if stats is not None:
                    stats["dropped"] = dropped
                return out
    if stats is not None:
        stats["dropped"] = dropped
    return out


def _diag_set(diag: dict | None, key: str, value) -> None:
    if isinstance(diag, dict):
        diag[key] = value


def _diag_degrade(diag: dict | None, reason: str) -> None:
    """标记"结果不可全信"并**写明原因**（绝不允许静默空）。"""
    if not isinstance(diag, dict):
        return
    diag["degraded"] = True
    prev = str(diag.get("degraded_reason") or "")
    diag["degraded_reason"] = (prev + "；" + reason) if prev else reason


# ---------------------------------------------------------------------------
# 主检索
# ---------------------------------------------------------------------------

def search(settings: Settings, query: str, *, limit: int = 12,
           conn: sqlite3.Connection | None = None,
           domains: list[str] | None = None,
           source_types: list[str] | None = None,
           per_doc: int = 1, diag: dict | None = None) -> list[dict]:
    """返回按相关度排序的命中列表（含锚点与来源类型）。

    `diag`（可选，输出参数）：调用方传一个 dict 进来即可拿到诊断，**不改变返回值**：
      · `degraded` / `degraded_reason`：结果是否降级（FTS 失同步 / 超预算 / 检索报错）；
      · `fts_ms` / `candidates` / `budget_s` / `budget_hit` / `ghost_dropped`：计时与计数。
    """
    own = conn is None
    lock = None
    if own:
        # 共享只读连接（64 MB page cache，见上文实测：831 → 78 ms）
        conn, lock = _shared_reader(settings)
        lock.acquire()
    else:
        _tune_cache(conn)
    if isinstance(diag, dict):
        diag.setdefault("degraded", False)
        diag.setdefault("degraded_reason", "")
    try:
        terms = terms_of(query)
        if not terms:
            return []
        weights = (settings.retrieval.get("weights") or {})
        expr = _fts_expr(terms)
        rows: list = []
        fts_error = ""
        timed_out = False
        budget = effective_budget_s(settings)
        ghost_dropped = 0
        _diag_set(diag, "budget_s", budget)
        _diag_set(diag, "budget_mode", "hot" if _WARM["ok"] else "first")
        if expr:
            fetch_stats: dict = {}
            wd = _start_watchdog(conn, budget)
            t_fts = time.time()
            try:
                cands = _fts_candidates(conn, expr)
                _diag_set(diag, "candidates", len(cands))
                if cands:
                    rows = _fetch_chunks_ordered(
                        conn, cands, keep=max(limit * 30, 200), domains=domains,
                        stats=fetch_stats)
            except sqlite3.OperationalError as e:
                msg = str(e)
                if "interrupt" in msg.lower():
                    timed_out = True
                    rows = []
                else:
                    fts_error = f"{type(e).__name__}: {msg[:160]}"
            except sqlite3.DatabaseError as e:
                # SQLITE_CORRUPT（真库 FTS 索引内部不一致时 bm25 会抛这个）等
                fts_error = f"{type(e).__name__}: {str(e)[:160]}"
            finally:
                if wd is not None:
                    wd.cancel()
            if timed_out:
                # v1.48.1（R50-B1-14，发布阻断回归修）：**超预算不得丢结果**。
                # 旧写法在这里 `rows=[]` + degraded ⇒ 冷缓存用户看到"没有结果"，
                # 比修复前的"慢但正确"更差。现在回退旧单条 SQL（慢但结果完整/逐条一致），
                # 只把"本次慢"标成 degraded；回退也失败才允许空结果。
                try:
                    rows = _legacy_fts_rows(conn, expr, keep=max(limit * 30, 200),
                                            domains=domains)
                except sqlite3.Error as e2:
                    rows = []
                    _diag_degrade(diag, (
                        f"冷态检索超预算 {budget:g}s 且回退完整查询失败"
                        f"（{type(e2).__name__}: {str(e2)[:120]}）"))
                if rows:
                    # 回退成功 ⇒ 本次已经把这次 query 需要的页读进来了，算"已热"：
                    # 否则后续每条 query 都按冷态 30 s 走一遍，S4 这种批量检索会成倍变慢。
                    _WARM["ok"] = True
                    _diag_degrade(diag, (
                        f"索引冷缓存：本次检索超过预算 {budget:g}s，已回退**完整**查询路径"
                        f"（结果与正常路径逐条一致，只是较慢）；二次查询会走热缓存"))
            elif fts_error:
                # 语义兜底：回退优化前的单条 SQL（结果与优化前逐条一致），只上报降级
                try:
                    rows = _legacy_fts_rows(conn, expr, keep=max(limit * 30, 200),
                                            domains=domains)
                except sqlite3.Error:
                    rows = []
                _diag_degrade(diag, (
                    f"两阶段检索失败（{fts_error}），已回退旧查询路径；"
                    f"索引可能损坏，建议 `python3 -m zjnote index verify --fix`"))
            if not timed_out and not fts_error:
                _WARM["ok"] = True          # 正常完成 ⇒ 本进程进入热态
            _diag_set(diag, "fts_ms", round((time.time() - t_fts) * 1000, 1))
            _diag_set(diag, "budget_hit", bool(timed_out))
            _diag_set(diag, "fallback", "legacy" if (timed_out or fts_error) else "")
            ghost_dropped = int(fetch_stats.get("dropped") or 0)
            _diag_set(diag, "ghost_dropped", ghost_dropped)
        used_fallback = False
        if not rows and not timed_out:
            # 旧行为：FTS 无命中时，中文短词走有预算的 LIKE 兜底（MC03-H2 之前就存在）。
            if _needs_cjk_fallback(terms):
                rows = _like_scan(conn, terms, min(limit * 30, 600))
                used_fallback = bool(rows)
        if used_fallback and expr:
            # 兜底扫的是 chunks（不经 FTS），所以索引失同步时它还能出结果 —— 但结果**不完整**
            # （无 bm25 排序、只看 LIKE 重叠），必须标降级而不是"看起来正常"。
            try:
                miss = store.fts_missing_count(conn)
            except sqlite3.Error:
                miss = None
            if miss:
                _diag_degrade(diag, (
                    f"全文索引与内容库失同步：{miss} 块在库里但没进索引；本次结果来自兜底扫描"
                    f"（可能不完整），运行 `python3 -m zjnote index verify --fix` 重建"))
        if not rows:
            # ---- 「不静默空」：区分"真没有"与"索引坏了/超预算/报错" ----
            if timed_out:
                pass                       # 已在回退分支写过原因（回退失败时才落空结果）
            elif fts_error:
                pass                       # 上面回退分支已经写过降级原因
            elif ghost_dropped:
                _diag_degrade(diag, (
                    f"检索候选里有 {ghost_dropped} 条只在全文索引、内容已不存在（幽灵行），"
                    f"已丢弃；运行 `python3 -m zjnote index verify --fix` 可清理"))
            elif expr:
                # FTS 正常但 0 命中：做一次**便宜**的失同步比对（真库 ~0.05 s），
                # 失同步时检索会静默漏块 —— 必须显式降级，不许只说"未检索到"。
                try:
                    miss = store.fts_missing_count(conn)
                except sqlite3.Error:
                    miss = None
                if miss:
                    _diag_degrade(diag, (
                        f"全文索引与内容库失同步：{miss} 块在库里但没进索引，检索会漏掉它们；"
                        f"运行 `python3 -m zjnote index verify --fix` 重建"))

        titles = _titles_map(conn)
        scored = []
        for r in rows:
            d = dict(r)
            rel = -float(d.get("bm") or 0.0) if d.get("bm") is not None else _overlap(d["text"], terms)
            w = float(weights.get(d.get("source_type") or "", 0.5))
            if d.get("source_type") == "pdf" and (d.get("page") or 0) > 0:
                w *= 1.1          # 可定位的原文块优先（引用要能框选出来）
            title = titles.get(d.get("doc_id") or "", "")
            boost = 0.0
            low_t = (title or "").lower()
            hits = sum(1 for t in terms if t in low_t)
            if hits:
                boost += 0.6 * hits / max(1, len(terms))
            d["score"] = round(rel * w + boost, 6)
            d["title"] = title
            d["terms_hit"] = hits
            if source_types and d.get("source_type") not in source_types:
                continue
            scored.append(d)

        scored.sort(key=lambda x: -x["score"])
        # 论文级聚合 + 每篇最多 per_doc 块
        picked: dict[str, int] = {}
        out: list[dict] = []
        for d in scored:
            key = d.get("doc_id") or d.get("source_path")
            if picked.get(key, 0) >= per_doc:
                continue
            picked[key] = picked.get(key, 0) + 1
            # 元数据块（kind=meta，页码 0）也要能"回到来源"：标题/摘要在**第 1 页**，
            # 归一成 page=1，否则引用条目只能显示"无页码"、点不进阅读器（v1.11.0 R8 实测 7/20 条）。
            if (d.get("kind") or "") == "meta" and not (d.get("page") or 0):
                d["page"] = 1
            out.append(_slim(d))
            if len(out) >= limit:
                break
        return out
    finally:
        if lock is not None:
            lock.release()



def _needs_cjk_fallback(terms: list[str]) -> bool:
    """只有"短中文词"才值得全表 LIKE 兜底；英文查询交给 FTS。

    背景：旧逻辑在 FTS 无结果时一律 `LIKE '%t%'` 扫 6.7 万块，实测单次 5.7 s，
    无意义查询（如乱敲的英文字符串）会把接口拖到几十秒。
    """
    cjk = [t for t in terms if any("\u4e00" <= ch <= "\u9fff" for ch in t)]
    return bool(cjk) and max((len(t) for t in cjk), default=0) <= 3


_TITLES_CACHE: dict = {"at": 0.0, "map": {}}


def _titles_map(conn: sqlite3.Connection) -> dict[str, str]:
    """doc_id → title 的整表映射（缓存 300 s）。

    v1.39.0（第三十九轮 P3）：**改成单条缓存**。老实现用 `key = str(id(conn))` 建字典：
    每个请求都新开一条连接 ⇒ 新 id ⇒ 新条目，而**条目永不清理**；更糟的是每条的值都是
    **整张 documents 表的 dict**（1,452 行、实测约 320 KB）。实测 id 会被 CPython 复用
    （120 次连接只留下 5 个键），所以它不是"变卡"的主犯；但"一个库只需要一份映射"这件事
    被写成了"每条连接一份"，语义本身就是错的。现在只留一条，TTL 到期就重查。
    """
    hit = _TITLES_CACHE
    if hit.get("map") and (time.time() - float(hit.get("at") or 0.0)) < 300:
        return hit["map"]
    try:
        rows = conn.execute("SELECT doc_id, title FROM documents").fetchall()
        m = {r["doc_id"]: r["title"] for r in rows}
    except Exception:
        m = {}
    _TITLES_CACHE.clear()
    _TITLES_CACHE.update({"at": time.time(), "map": m})
    return m


_LIKE_BUDGET_S = 2.0          # 兜底扫描的**硬时间预算**（第四十四轮）
_LIKE_PAGE = 400              # 保留给旧调用方（当前未使用）
_LIKE_WINDOW = 5000           # 每轮扫描的 rowid 窗口（代价可预测，便于预算检查）
_CHUNKS_MAX_ROWID_CACHE: dict = {}


def _like_scan(conn: sqlite3.Connection, terms: list[str], scan_limit: int,
               budget_s: float = _LIKE_BUDGET_S) -> list[sqlite3.Row]:
    """中文 1–2 字查询 trigram 打不中时的兜底：**有预算的** LIKE 扫描 + 重叠度排序。

    第四十四轮用户侧根治：旧实现是一条 `SELECT … FROM chunks WHERE text LIKE '%词%' …
    LIMIT 600` —— 在 1.5 GB 库 / 9p 上是**全表扫描**（7.5 万行、每行含长文本），
    实测把一次问答拖到**分钟级**（时间采样栈 18/18 采样落在这一句）。
    用户感受就是"问答转圈很久"，且触发条件是"中文 1–2 字查询"这种很常见的输入。

    现在改成：**按 rowid 分页 + 硬时间预算**。超过预算就带着已有结果返回（当作部分召回），
    不再让一次短查询把整个请求拖死。语义变化只有一条：极长尾的匹配可能被截断，
    这比"卡住几分钟"对用户更合理；`ask` 的 usage 里会带 `like_scan_partial` 标记。
    """
    long_terms = [t for t in terms if len(t) >= 2][:3]
    if not long_terms:
        return []
    where = " OR ".join(["text LIKE ?"] * len(long_terms))
    params = [f"%{t}%" for t in long_terms]
    out: list[sqlite3.Row] = []
    t0 = time.time()
    lo = 0
    # ⚠ 关键：预算是按**扫描的 rowid 窗口**计的，不是按"命中行数"。
    # 第一版按命中行分页（LIMIT 400），但匹配稀疏 ⇒ 单次查询要扫几万行才凑够 400 条命中，
    # 一次就 18 s（实测），预算检查根本来不及。改成"每轮只扫固定 rowid 窗口（5000 行）"，
    # 每轮的代价可预测，才能在预算到点前停下。
    while len(out) < scan_limit and (time.time() - t0) <= budget_s:
        hi = lo + _LIKE_WINDOW
        win_sql = ("SELECT chunk_id, doc_id, source_path, page, char_start, char_end, kind,"
                   " source_type, heading, text, NULL AS bm FROM chunks"
                   f" WHERE rowid > ? AND rowid <= ? AND ({where}) LIMIT ?")
        try:
            rows = conn.execute(win_sql, [lo, hi] + params + [scan_limit - len(out)]).fetchall()
        except sqlite3.OperationalError:
            break
        out.extend(rows)
        lo = hi
        if len(rows) == 0 and lo >= _CHUNKS_MAX_ROWID_CACHE.get("n", 10 ** 9):
            break
    if len(out) < scan_limit and (time.time() - t0) > budget_s:
        _LIKE_PARTIAL_FLAG["partial"] = True
    _LIKE_PARTIAL_FLAG["last_ms"] = round((time.time() - t0) * 1000, 1)
    return out[:scan_limit]


# 让 `ask` 的 usage 能报告"兜底是否是部分结果"（纯观测，不影响检索结果）
_LIKE_PARTIAL_FLAG: dict = {"partial": False, "last_ms": 0.0}


def _overlap(text: str, terms: list[str]) -> float:
    low = (text or "").lower()
    if not terms:
        return 0.0
    return sum(1 for t in terms if t in low) / len(terms)


_TITLE_CACHE: dict[str, str] = {}
# r48 P1-2a（C2/C9）：无界 doc_id 键缓存加上限（v1.39.0 立的"缓存必须有上限"纪律，E87）。
# 标题字符串极小（~50 B），256 条 ≈ 13 KB；满额整表清空。
_TITLE_CACHE_MAX = 256


def _title_of(conn: sqlite3.Connection, doc_id: str) -> str:
    if doc_id in _TITLE_CACHE:
        return _TITLE_CACHE[doc_id]
    try:
        row = conn.execute("SELECT title FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        t = (row["title"] if row else "") or ""
    except sqlite3.OperationalError:
        t = ""
    if len(_TITLE_CACHE) >= _TITLE_CACHE_MAX and doc_id not in _TITLE_CACHE:
        _TITLE_CACHE.clear()
    _TITLE_CACHE[doc_id] = t
    return t


def _slim(d: dict) -> dict:
    return {
        "chunk_id": d.get("chunk_id"),
        "doc_id": d.get("doc_id"),
        "title": d.get("title") or "",
        "source_path": d.get("source_path") or "",
        "page": d.get("page") or 0,
        "char_start": d.get("char_start") or 0,
        "char_end": d.get("char_end") or 0,
        "source_type": d.get("source_type") or d.get("kind") or "",
        "kind": d.get("kind") or "",
        "heading": d.get("heading"),
        "score": d.get("score"),
        "text": (d.get("text") or "")[:900],
    }


# ---------------------------------------------------------------------------
# 多查询融合 + 多样性
# ---------------------------------------------------------------------------

def multi_search(settings: Settings, queries: list[str], *, limit: int = 16,
                 conn: sqlite3.Connection | None = None,
                 per_doc: int = 2, diag: dict | None = None) -> list[dict]:
    """多查询融合 + 多样性（`diag` 汇总各子查询的降级原因，供 ask 透出）。

    `conn=None` 时**不自己开连接**：每条子查询走进程级共享只读连接（保 page cache）；
    `conn` 由调用方传入（如 ask 的审计连接）时共享它，并在其上放大 page cache。
    """
    if conn is not None:
        _tune_cache(conn)
    if isinstance(diag, dict):
        diag.setdefault("degraded", False)
        diag.setdefault("degraded_reason", "")
    try:
        merged: dict[str, dict] = {}
        agg: dict = {"candidates": 0, "fts_ms": 0.0, "budget_hit": False,
                     "ghost_dropped": 0, "budget_s": None}
        for q in queries:
            qd: dict = {}
            for i, hit in enumerate(search(settings, q, limit=limit, conn=conn,
                                           per_doc=per_doc, diag=qd)):
                key = hit["chunk_id"]
                bonus = 1.0 / (1 + i) * 0.25
                if key in merged:
                    merged[key]["score"] = round(merged[key]["score"] + hit["score"] + bonus, 6)
                    merged[key]["queries"].append(q)
                else:
                    hit["score"] = round(hit["score"] + bonus, 6)
                    hit["queries"] = [q]
                    merged[key] = hit
            if qd.get("degraded"):
                _diag_degrade(diag, str(qd.get("degraded_reason") or "检索降级"))
            for k in ("candidates", "ghost_dropped"):
                agg[k] += int(qd.get(k) or 0)
            agg["fts_ms"] += float(qd.get("fts_ms") or 0.0)
            agg["budget_hit"] = bool(agg["budget_hit"] or qd.get("budget_hit"))
            if qd.get("budget_s") is not None:
                agg["budget_s"] = qd.get("budget_s")
        if isinstance(diag, dict):
            diag.update({"candidates": agg["candidates"],
                         "fts_ms": round(agg["fts_ms"], 1),
                         "budget_hit": agg["budget_hit"],
                         "ghost_dropped": agg["ghost_dropped"]})
            if agg["budget_s"] is not None:
                diag["budget_s"] = agg["budget_s"]
        ranked = sorted(merged.values(), key=lambda x: -x["score"])
        picked = _diversify(ranked, limit=limit,
                            lam=float(settings.retrieval.get("mmr_lambda", 0.7)))
        return _prefer_source_text(picked, limit=limit)
    finally:
        pass


def _prefer_source_text(items: list[dict], *, limit: int, pdf_share: float = 0.6) -> list[dict]:
    """"原文为主、笔记为辅"的落地：若有可定位的 PDF 块，至少 pdf_share 的证据来自原文。

    理由：笔记块（page=0）无法做"点引用→框选原文"，纯靠笔记作答也让引用核验失去锚点。
    """
    pdf = [x for x in items if (x.get("page") or 0) > 0]
    other = [x for x in items if (x.get("page") or 0) <= 0]
    if not pdf:
        return items[:limit]
    quota = max(1, int(round(limit * pdf_share)))
    head = pdf[:quota]
    tail = [x for x in items if x not in head][: limit - len(head)]
    return head + tail


def _diversify(items: list[dict], *, limit: int, lam: float = 0.7) -> list[dict]:
    """轻量 MMR（无向量版）：用词重叠近似相似度，避免同一篇的重复块占满上下文。"""
    if len(items) <= 1:
        return items[:limit]
    picked: list[dict] = []
    pool = list(items)
    toks = {id(it): set(terms_of(it.get("text", ""))[:40]) for it in pool}
    while pool and len(picked) < limit:
        best, best_val = None, -1e9
        for it in pool:
            if not picked:
                val = it["score"]
            else:
                sim = max(_jaccard(toks[id(it)], toks[id(p)]) for p in picked)
                val = lam * it["score"] - (1 - lam) * sim * max(1.0, abs(it["score"]))
            if val > best_val:
                best, best_val = it, val
        picked.append(best)
        pool.remove(best)
    return picked


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
