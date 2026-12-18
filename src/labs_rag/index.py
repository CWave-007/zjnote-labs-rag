"""索引构建：pdfplumber 版面抽取 → 页级行框（page_layout）+ 文章块（chunks）→ FTS5。

为什么用 pdfplumber 而不是 pypdf：**引用要高亮就必须知道坐标**。
同一份文本既进检索索引、又带每行 bbox，才能做到"点引用 → 打开 PDF → 框住那一段"。
（PyMuPDF 许可为 AGPL-3.0，会被客户端分发传染，故不采用。）

坐标一律归一化到 0~1（除以页宽/页高），前端按 canvas 实际像素换算，
因此缩放/DPI/设备都不影响高亮位置。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from labs_core.config import Settings
from labs_core import files as F
from labs_core import store

CHUNK_CHARS = 1100          # 目标块长（≈500 token）
OVERLAP_CHARS = 170         # ≈15%
MIN_CHUNK_CHARS = 80


# ---------------------------------------------------------------------------
# 版面抽取（可放进子进程）
# ---------------------------------------------------------------------------

_PDF_TIMEOUT = 120  # 秒；单篇超时即跳过（记录到 warnings），绝不拖住整批


def _mp_context():
    """子进程启动方式：spawn（不共享父进程 fd，也不依赖 forkserver）。

    背景：Python 3.14 在 Linux 默认 forkserver；本机实测 killed 过的批处理会残留
    forkserver 状态，导致新批次 `ConnectionResetError` 让抽取全失败。spawn 每次干净
    启动（每进程约 1s 导入开销），换来的是"绝不会因为上一次崩溃而整批失败"。
    """
    try:
        return multiprocessing.get_context("spawn")
    except ValueError:                       # 极简环境兜底
        return multiprocessing.get_context("fork")


def _alarm(signum, frame):  # noqa: ANN001
    raise TimeoutError(f"单篇抽取超过 {_PDF_TIMEOUT}s")


def extract_pdf(pdf_path: str, timeout: int = _PDF_TIMEOUT) -> dict:
    """抽取整篇 PDF 的页面行与文本。返回 {pages: [...], warnings: [...]}

    带单文件超时：真实语料里存在少量病理 PDF（字体表损坏/超大图），
    如果不设上限，一个文件就能把整批 build 卡死几十小时。
    """
    import pdfplumber

    use_alarm = timeout and hasattr(__import__("signal"), "SIGALRM")
    if use_alarm:
        import signal
        # ⚠️ v1.20.0（R19-③）修：`signal.signal` 只能在主线程调用。导入走 `jobs.submit`
        # （后台线程）时旧代码直接裸抛 `ValueError: signal only works in main thread...`
        # ——"一键入库"因此在网页端从来没成功过（单篇 CLI 导入是主线程，所以一直没暴露）。
        # 线程里就退化为"不设闹钟"：病理 PDF 会慢，但不会整批崩。
        try:
            old = signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(int(timeout))
        except ValueError:
            use_alarm = False

    pages: list[dict] = []
    warnings: list[str] = []
    try:
        with pdfplumber.open(pdf_path) as doc:
            for pno, page in enumerate(doc.pages, start=1):
                try:
                    lines, cols = _page_layout(page)
                except Exception as e:
                    warnings.append(f"p{pno} 解析失败: {type(e).__name__}")
                    lines, cols = [], {"kind": "one", "bands": [{"i": 0, "x0": 0.0, "x1": 1.0}]}
                pages.append({
                    "page": pno,
                    "width": round(float(page.width or 1), 2),
                    "height": round(float(page.height or 1), 2),
                    "lines": lines,
                    "cols": cols,
                })
    except TimeoutError as e:
        return {"pages": [], "warnings": [str(e)]}
    except Exception as e:
        return {"pages": [], "warnings": [f"PDF 打不开: {type(e).__name__}: {e}"]}
    finally:
        if use_alarm:
            import signal
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
    return {"pages": pages, "warnings": warnings}



# ---------------------------------------------------------------------------
# v2 行聚类（按基线 + 行距自适应）与栏判定
#   背景：`top` 单一阈值必然二选一——要么并行（阈值大），要么碎片化（阈值小）。
#   实测《Cross-Backend QIEO》：词 top 抖动 ≈3.3pt、行距 ≈12pt，10pt 字号。
#   做法：先估行距，再按"基线"聚行，最后用行起点直方图定栏缝。
# ---------------------------------------------------------------------------

def _line_pitch(words: list[dict]) -> float:
    """估行距：取 top 差值里"明显大于抖动"的那一档的中位数。"""
    tops = sorted({round(float(w["top"]), 1) for w in words})
    diffs = [b - a for a, b in zip(tops, tops[1:]) if 1.0 <= b - a <= 60.0]
    if not diffs:
        return 12.0
    diffs.sort()
    # 抖动在 1–4pt，行距通常 ≥8pt：取后 40% 的中位数作为行距估计
    tail = diffs[int(len(diffs) * 0.6):] or diffs
    return max(6.0, tail[len(tail) // 2])


def _line_size(ws_part: list[dict]) -> float:
    """一行文字的字号：取词字号的**中位数**（抗首字下沉/小型大写这类单字异类）。"""
    sizes = sorted(float(w.get("size") or 0) for w in ws_part if float(w.get("size") or 0) > 0)
    if not sizes:
        return 0.0
    # 取**下中位数**：两词行（"S" 28.7 + "ATELLITES" 10）时上中位数仍会取到异类的 28.7。
    return sizes[(len(sizes) - 1) // 2]


def _fullwidth_rows() -> bool:
    """v22 通栏行整行归属开关（回滚用：环境变量 `ZJNOTE_LAYOUT_V22=0`）。

    抽取跑在 spawn 子进程里，环境变量天然继承；关掉后退回 v21 的"按词分区"行为。
    """
    return os.environ.get("ZJNOTE_LAYOUT_V22", "1").strip() not in {"0", "false", "False", "no"}


def _row_flows_across(row: list[dict], gx: float) -> bool:
    """这一"视觉行"是不是**一条文字流跨过栏缝**（而不是左右两栏各有一段同基线的文字）。

    判据：行内确实有词两侧越界（x0 < gx-1 且 x1 > gx+1 的词，即跨缝词），
    且**缝处那一处间隙**（左半最后词的 x1 → 右半最前词的 x0）与行内正常词距同量级：
    ≤ max(2.5×词距中位数, 0.5×字号, 6pt)。两栏并排时缝处间隙≈整条栏缝宽（40–60pt），
    远大于该上限；通栏标题被两端对齐拉开的词距（24pt 字、8.4pt 缝）则在上限内。

    实测依据：2609.36763 p1 标题 3 行词距全为 8.4pt（字号 23.9），旧判据 7.3pt 把它当成
    表格单元切开；同页作者块缝处 69.7pt，仍是两栏并排。
    """
    ws = sorted(row, key=lambda w: float(w["x0"]))
    if len(ws) < 2:
        return False
    if not any(float(w["x0"]) < gx - 1 and float(w["x1"]) > gx + 1 for w in ws):
        return False
    gaps = [float(b["x0"]) - float(a["x1"]) for a, b in zip(ws, ws[1:])]
    # 缝处那一刀 = 第一个起点越过栏缝的词
    k = next((i for i, w in enumerate(ws) if float(w["x0"]) >= gx - 1), None)
    if k is None or k == 0:
        return False
    seam = gaps[k - 1]
    sizes = sorted(float(w.get("size") or 0) for w in ws if float(w.get("size") or 0) > 0)
    if not sizes:
        return False
    # 上限取 0.6×**最大**字号：一条文字流的缝不会比"正常词距的两倍"更宽
    # （正常词距 ≈0.3×字号）。用"行内词距中位数"放大倍数不行——实测 MegaBlocks p4
    # 图内标签行自身词距就很大（8–12pt），2.5×中位数把 18pt 的真栏缝也放过，
    # 于是左栏图内标签 "Expert-0 Expert-1 Expert-2" 粘上右栏正文
    # "model can run into the hundreds of thousands of dollars…"。
    return seam <= max(0.6 * sizes[-1], 6.0)


def _row_tol(ws: list[dict]) -> float:
    """行聚类容差（与 `_cluster_lines_v2` 同一公式，供两栏页"整行归属"复用）。"""
    pitch = _line_pitch(ws)
    # v1.13.0（T9）：容差必须**同时受字号约束**。只用 0.45×行距时，某页行距被估成 20.5pt
    # （图区文字把中位数抬高了），容差就到 9.2pt，把图题的两行（8pt 字、行距 9pt）并成一行，
    # 词序按 x 排序后变成 "Fig. across 1. all Layered …"（用户报的"题注乱码"根因）。
    sizes = sorted(float(w.get("size") or 0) for w in ws if float(w.get("size") or 0) > 0)
    size_med = sizes[len(sizes) // 2] if sizes else 0.0
    # 取三者最小：行距外推 / 字号约束（0.6×中位字号）/ 6pt 硬顶。
    # 6pt 硬顶是关键：图题 8pt、行距 9pt 时 0.45×pitch 仍可能到 9pt 而并错行。
    return max(2.0, min(0.45 * pitch, 0.6 * size_med if size_med else 6.0, 6.0))


def _rows_by_baseline(ws: list[dict]) -> list[list[dict]]:
    """按基线把词聚成"视觉行"（与 `_cluster_lines_v2` 同一容差，独立于栏切分）。"""
    ws = sorted(ws, key=lambda w: (float(w["top"]), float(w["x0"])))
    if not ws:
        return []
    tol = _row_tol(ws)
    rows: list[list[dict]] = [[ws[0]]]
    base = float(ws[0]["top"])
    for w in ws[1:]:
        t = float(w["top"])
        if abs(t - base) <= tol:
            rows[-1].append(w)
            base = (base * (len(rows[-1]) - 1) + t) / len(rows[-1])
        else:
            rows.append([w])
            base = t
    return rows


def _cluster_lines_v2(words: list[dict], w_page: float, h_page: float,
                      *, start_n: int = 0, cursor: int = 0, col: int = -1,
                      split_x: float | None = None,
                      gutter_x: float | None = None,
                      gutter_band: tuple[float, float] | None = None) -> tuple[list[dict], int]:
    """把词聚成行。`gutter_x`（v1.37.0·R2'）：只在**已验明栏缝**处切一刀，
    用于"全局判单栏、但正文区确实是双栏"的混合版式（见 `_columns_v2` 的 `body_gutter`）。

    `gutter_band=(y_lo, y_hi)`（v1.37.0 续修）：栏缝只在**验明它的那个纵向窗口**里成立。
    不传时退回"整页都切"（旧行为），传了就只在窗口内的行上下刀 —— 否则通栏摘要/标题
    也会被劈开（AgentSSL p1 实测）。"""
    ws = sorted(words, key=lambda w: (float(w["top"]), float(w["x0"])))
    if not ws:
        return [], cursor
    tol = _row_tol(ws)
    rows: list[list[dict]] = []
    cur = [ws[0]]
    base = float(ws[0]["top"])
    for w in ws[1:]:
        t = float(w["top"])
        if abs(t - base) <= tol:
            cur.append(w)
            base = (base * (len(cur) - 1) + t) / len(cur)     # 基线取滑动均值
        else:
            rows.append(cur)
            cur = [w]
            base = t
    rows.append(cur)
    out: list[dict] = []
    cur_chars = cursor
    for row in rows:
        ws_row = sorted(row, key=lambda x: float(x["x0"]))
        # 页面被判成"单栏"时仍要在中线处切一刀：否则双栏页的两栏文字被并成一行
        # （实测 2609.30914 p8 "Fig. 4. …BQPhy overtakes c) Layout quality.: …" 是两段粘一起）
        groups = [ws_row]
        # v1.14.0（P0）：**表格行按列切**，与页面栏判定解耦。
        # 背景：栏判定走"词级整页栏缝"（高精度），跨栏宽表所在页往往判成 one；于是整行不切，
        # 表格两半被并成一行，TABLE I 从 5 列 5 行退化成 3 列 13 行（用户直接看到"表坏了"）。
        # 判据：一行里有 ≥2 个 ≥1.2% 页宽（≈7pt）的大间隙 ⇒ 这是表格行，必须按列切开。
        if split_x is None:
            # v1.27.0（v22）：**阈值必须随字号缩放**。旧版固定 1.2% 页宽（≈7.3pt）——
            # 这在 10pt 正文上没问题，但 IEEE 通栏标题是 24pt、词间被两端对齐拉到 8.4pt，
            # 于是"SCORAS-MoE: Joint Compression and"被判成 3 个表格单元切开；两栏词级分区
            # 再把三段分到 col=0/1/-1，最终拼出"标题当表格 + 两段 junk"（用户报的首页标题乱码）。
            # 正常词间距 ≈0.35×字号，故取 0.5×字号为下限：≤14.6pt 的行阈值不变（零回归），
            # 只有大字号行（标题/大号图注/节标题）才抬高阈值。
            row_size = sorted(float(w.get("size") or 0) for w in ws_row if float(w.get("size") or 0) > 0)
            row_size = row_size[len(row_size) // 2] if row_size else 0.0
            min_gap = max(0.012, 0.5 * row_size / max(1.0, w_page))
            big = 0
            for a, b in zip(ws_row, ws_row[1:]):
                if (float(b["x0"]) - float(a["x1"])) / w_page >= min_gap:
                    big += 1
            if big >= 2:
                parts0 = _split_row_by_gap(ws_row, w_page, min_gap=min_gap)
                if len(parts0) > 1:
                    groups = parts0
        if gutter_x is not None:
            # v1.37.0（R2'）：**只在栏缝处切一刀**。这是"全局判单栏但正文双栏"页面的
            # 唯一正确切口（AgentSSL p1：y=0.638 那行同时含左栏 '— Werner Heisenberg'
            # 与右栏正文，不切就被当成一句翻译 → 用户看到的"乱码"）。
            _in_band = True
            if gutter_band:
                try:
                    _yc = (min(float(x["top"]) for x in ws_row)
                           + max(float(x["bottom"]) for x in ws_row)) / 2.0 / h_page
                    # 带外余量 0.06：窗口步长 0.125，证据边界上下的相邻行往往还在同一段双栏里
                    # （《AgentSSL》p1 的题注首行/引文行就落在窗口边界外 0.02~0.04）。
                    # 余量内仍然要求"这一行真的跨过已验明的缝"，所以不会误切通栏行。
                    _in_band = float(gutter_band[0]) - 0.06 <= _yc <= float(gutter_band[1]) + 0.06
                except Exception:
                    _in_band = True
            _cut = _split_row_at_gutter(ws_row, gutter_x, w_page) if _in_band else None
            if _cut:
                groups = _cut
        if split_x is not None:
            # 按**任一大间隙**切（≥3.5% 页宽 ≈ 21pt）；只切中线那一刀不够——
            # 实测粘在一起的两段并不总在正中（p8 是"图题 | 正文 | 子标题"三段）。
            parts = _split_row_by_gap(ws_row, w_page, min_gap=0.035)
            parts = [x for x in parts if x]
            if len(parts) > 1:
                groups = parts
        _band_col = None
        if gutter_x is not None:
            try:
                _yc2 = (min(float(x["top"]) for x in ws_row)
                        + max(float(x["bottom"]) for x in ws_row)) / 2.0 / h_page
                if (not gutter_band) or (float(gutter_band[0]) - 0.06 <= _yc2
                                         <= float(gutter_band[1]) + 0.06):
                    _band_col = gutter_x / max(1.0, w_page)
            except Exception:
                _band_col = None
        for ws_part in groups:
            text = join_letter_spaced_caps(_merge_tight(ws_part))
            if not text:
                continue
            cs = cur_chars
            ce = cs + len(text)
            cur_chars = ce + 1
            mono = sum(1 for w in ws_part if is_mono_font(str(w.get("fontname") or "")))
            # 表格列缝：相邻词间距 > 1.15 倍字号（正文词间 ~0.3 倍）→ 这是列，不是词间隔。
            cells = 0
            for k in range(1, len(ws_part)):
                gap = float(ws_part[k]["x0"]) - float(ws_part[k - 1]["x1"])
                size_k = float(ws_part[k].get("size") or 10)
                if gap > 1.15 * max(1.0, size_k):
                    cells += 1
            _c = col
            if _band_col is not None:
                _px0 = min(float(w["x0"]) for w in ws_part) / w_page
                _px1 = max(float(w["x1"]) for w in ws_part) / w_page
                if _px1 <= _band_col + 0.004:
                    _c = 0
                elif _px0 >= _band_col - 0.004:
                    _c = 1
            line = {
                "n": start_n + len(out), "cs": cs, "ce": ce,
                "x0": round(min(float(w["x0"]) for w in ws_part) / w_page, 4),
                "y0": round(min(float(w["top"]) for w in ws_part) / h_page, 4),
                "x1": round(max(float(w["x1"]) for w in ws_part) / w_page, 4),
                "y1": round(max(float(w["bottom"]) for w in ws_part) / h_page, 4),
                # v1.27.0（v22）：字号取行内**中位数**，不再取首词。首词取法在首字下沉/
                # 小型大写（IEEE 段落首词 "SATELLITES" 的 S 是另一套字体、28.7pt）上会取到
                # 那个异类字号 → 整行被 `_role_of` 判成 heading（实测 SCORAS p1 引言第一句
                # 被劈成"大字的半句标题 + 剩下的正文"两块）。
                "t": text, "size": round(_line_size(ws_part), 1), "c": _c,
            }
            if mono >= 0.6 * len(ws_part):     # 等宽字体行：代码清单（不译、按等宽排版）
                line["mono"] = 1
            if cells >= 2:                     # ≥2 个列缝 → 表格行
                line["g"] = cells
            out.append(line)
    return out, cur_chars


def _split_row_at_gutter(ws: list[dict], gx_px: float, w_page: float,
                         *, min_gap: float = 0.008, min_side: int = 2,
                         near: float = 0.06, gap_scale: float = 0.45):
    """在**已验明的栏缝**处把一行切成左右两段（v1.37.0 / 第三十六轮 · R2'）。

    与 `_split_row_by_gap(min_gap=0.035)` 的区别（后者是"任一大间隙都切"，会打碎正文）：
      · 只在**栏缝位置**下刀，且必须存在一条"左词右缘 < gx < 右词左缘"的间隙；
      · 该间隙 ≥ `max(min_gap, gap_scale × 行字号 / 页宽)`（v1.37.0 续修）；
      · 左右各 ≥`min_side` 个词（避免把"行尾一个孤立数字"切出去）；
      · 切点必须**贴着栏缝**（左右段端点距 gx ≤ `near` 页宽）。

    ⚠ 为什么把间隙下限从固定 2% 页宽改成"随字号缩放"（2026-11-17 实测）：
    《AgentSSL》p1 的正文/图注栏缝只有 **1.47% 页宽**（左栏右缘 0.486、右栏左缘 0.500，
    ≈9pt），旧阈值 2% 一律拒绝 → 该页每一行都保持"左栏正文 + 右栏图注"粘在一起，
    阅读器里 Introduction 与 Figure 1 题注交替出现（用户报的"引言乱码"）。
    1 个字号 ≈ 0.5×字号 的间隙（10pt 正文 ≈ 0.0082 页宽）仍**远大于**正常词距
    （≈0.35×字号），所以放低阈值不会把普通行切开；再加"切点必须贴着栏缝"就不怕
    正文里偶发的大空格（那种空格不在 gx 附近）。
    """
    ws = sorted(ws, key=lambda x: float(x["x0"]))
    if len(ws) < 2 * min_side:
        return None
    sizes = sorted(float(w.get("size") or 0) for w in ws if float(w.get("size") or 0) > 0)
    row_size = sizes[len(sizes) // 2] if sizes else 0.0
    # "本行主字号"取**最大值**：图内小字会把中位数拉低（实测 p1 那行 9.96pt×3 + 3.66pt×4
    # 的中位数是 3.66，用中位数判断"小字"就等于没有判断）。
    body_size = sizes[-1] if sizes else 0.0
    need = max(min_gap, gap_scale * row_size / max(1.0, w_page))
    best = None
    for i in range(1, len(ws)):
        left, right = ws[:i], ws[i:]
        gap_px = float(right[0]["x0"]) - float(left[-1]["x1"])
        if gap_px <= 0:
            continue
        a, b = float(left[-1]["x1"]), float(right[0]["x0"])
        # 间隙必须**压住**栏缝（允许右栏起点比 gx 略偏左：实测题注首行 0.499 就在 0.5 左边，
        # 严格 `a <= gx <= b` 会漏切，正文与图注最后一行又粘回去）。
        _tol = 0.02 * w_page
        if not (a <= gx_px + _tol and b >= gx_px - _tol):
            continue
        if min(abs(gx_px - a), abs(gx_px - b)) / max(1.0, w_page) > near:
            # 例外：**图内小字**。图注/图内标签常落在栏缝右侧很远处（《AgentSSL》p1 的
            # `Agents human are engineering` 在 x≈0.67，字号只有 3.7pt），它们与正文行
            # 共用基线时会被并成一行。判据：窄的那一侧**所有**词的字号 ≤0.65× 本行主字号
            # ⇒ 那是图内小字，不是正文的另一栏，允许按间隙切开。
            def _all_small(side: list[dict]) -> bool:
                return bool(side) and all(
                    float(w.get("size") or 0) <= 0.65 * body_size for w in side)
            if not (_all_small(right) or _all_small(left)):
                continue
        if min(abs(gx_px - a), abs(gx_px - b)) / max(1.0, w_page) > 0.20:
            continue                        # 再远就不是"同一栏缝"了
        if gap_px / max(1.0, w_page) < need:
            continue
        # v1.37.0 续修：**允许某一侧只有 1 个词**，但必须同时满足
        #   ① 间隙 ≥2% 页宽（真正的栏间空白，不是词距）；
        #   ② 那个孤词很短（≤12 字符）且自身很窄（≤10% 页宽）。
        # 为什么必须放开：图内标签常常只有一个词落在正文行基线右侧（《AgentSSL》p1 的
        # `Cost` / `Low` / `Data` / `High` 就夹在 "…two costly Cost"、"…the in- Low" 里），
        # `min_side=2` 会让这些行永远切不开 —— 用户看到的正文里就多了这些词。
        short_side = min(len(left), len(right)) < min_side
        if short_side:
            one = right if len(right) < min_side else left
            wide_gap = gap_px / max(1.0, w_page) >= 0.02
            narrow_word = (len(one) == 1
                           and len(str(one[0].get("text") or "")) <= 12
                           and (float(one[0]["x1"]) - float(one[0]["x0"])) / max(1.0, w_page) <= 0.10)
            # ⚠ 孤词只允许是**右栏那一个**：左栏孤词多半是节号/引用号
            # （`1 Introduction` 被切成 "1" + "Introduction"，随后 `is_chrome_line`
            # 把裸数字当页眉过滤 → 标题丢掉序号）。
            _on_right = (one is right and float(one[0]["x1"]) >= gx_px - 0.02 * w_page)
            if not (wide_gap and narrow_word and _on_right):
                continue
        if len(left) < 1 or len(right) < 1:
            continue
        if best is None or gap_px > best[0]:
            best = (gap_px, left, right)
    if not best:
        return None
    return [best[1], best[2]]


def _split_row_by_gap(ws: list[dict], w_page: float, min_gap: float = 0.035):
    """把一行按大间隙切成多段（两栏论文的左右半行、列表项之间）。"""
    ws = sorted(ws, key=lambda x: float(x["x0"]))
    parts, cur = [], [ws[0]]
    for w in ws[1:]:
        gap = (float(w["x0"]) - float(cur[-1]["x1"])) / w_page
        if gap >= min_gap:
            parts.append(cur)
            cur = [w]
        else:
            cur.append(w)
    parts.append(cur)
    return parts


def _gutter_scan(segs: list[dict], lo: float = 0.30, hi: float = 0.70,
                 step: float = 0.01) -> tuple[float, float] | None:
    """在页面中部扫描"栏缝"：找一条竖线，使**完全在左/完全在右**的段数最多、
    跨线（真实跨栏表格/图题）的段数最少。返回 (score, x) 或 None。

    为什么换掉"段起点直方图"：双栏页里跨栏的宽段会自成一簇（start≈0.16–0.42），
    把 `strong[1]` 抢走，于是真右栏（0.5）被否掉、整页判成单栏 → 左右栏文字串成一行
    （实测 2609.30914 p3/p4/p8）。扫描法对"跨栏元素多"的页面天然稳健。
    """
    n = len(segs)
    if n < 20:
        return None
    best: tuple[float, float, int, int, int] | None = None
    x = lo
    while x <= hi + 1e-9:
        left = sum(1 for s in segs if s["x1"] <= x)
        right = sum(1 for s in segs if s["x0"] >= x)
        if left >= 0.2 * n and right >= 0.2 * n:
            cross = n - left - right
            score = (left + right) / (1.0 + 3.0 * cross)
            if best is None or score > best[0]:
                best = (score, round(x, 2), left, right, cross)
        x += step
    return (best[0], best[1]) if best else None


def _rows_with_text(ws: list[dict], *, tol: float | None = None) -> list[tuple[float, float, str]]:
    """把词按基线聚成"视觉行"，返回 [(x0, x1, text)]（不按 x 切分）。

    ⚠ **不要**叫 `_rows_by_baseline`：那个名字已被"返回词列表"的旧实现占用（栏判定在用），
    2026-11-17 我一度重名覆盖，导致 `_row_flows_across` 收到 tuple 而 `TypeError`，
    全库 13/17 页抽取直接失败（这类"同名覆盖"必须在命名上避免）。

    为什么必须**不切**：栏缝检测要看"这一行整体从左到右占了哪里"。一旦按大间隙切段，
    通栏摘要的每一行都会被切成左右两段，于是任何单栏页都会"看起来有左右两栏" ——
    这正是旧 `_body_window_gutter` 的致命伤（实测《AgentSSL》p1 六个窗口**全部**通过，
    包括 y[0.18,0.43] 的通栏摘要段）。
    """
    if not ws:
        return []
    ordered = sorted(ws, key=lambda w: (float(w["top"]), float(w["x0"])))
    t = tol if tol is not None else max(2.0, 0.35 * min(float(w.get("size") or 10) for w in ordered[:20]))
    rows: list[list[dict]] = []
    cur = [ordered[0]]
    base = float(ordered[0]["top"])
    for w in ordered[1:]:
        top = float(w["top"])
        if abs(top - base) <= t:
            cur.append(w)
            base = (base * (len(cur) - 1) + top) / len(cur)
        else:
            rows.append(cur)
            cur = [w]
            base = top
    rows.append(cur)
    out = []
    for r in rows:
        txt = " ".join(str(w.get("text") or "") for w in sorted(r, key=lambda w: float(w["x0"])))
        out.append((min(float(w["x0"]) for w in r), max(float(w["x1"]) for w in r), txt))
    return out


def _corridor_in(words: list[dict], w_page: float, *, center: float = 0.5,
                 half: float = 0.16, min_w: float = 0.008, bins: int = 200):
    """在窗口内找一条**空的竖直走廊**（栏缝），返回 `(gx_px, 走廊左缘, 走廊右缘)` 或 None。

    判据（v1.37.0 续修，最终版）：把页宽切成 `bins` 个格子，统计被**任何词**覆盖的格子；
    在页中 [center±half] 找**连续空**且宽 ≥`min_w` 的走廊，并要求
      · 走廊左右各有足够多的词（各 ≥12%，防止"单栏 + 右侧留白"被当成双栏）；
      · 左词**右缘**、右词**左缘**都贴着走廊（≥50% 的词落在走廊边缘 2% 页宽内）——
        这是"文字排到栏边"的物理事实，通栏两端对齐的正文不满足（它的行尾在页面右缘）。
    """
    if len(words) < 24 or w_page <= 0:
        return None
    lo = int(max(0.0, center - half) * bins)
    hi = int(min(1.0, center + half) * bins)
    cover = [0] * bins
    for w in words:
        a = int(max(0.0, float(w["x0"]) / w_page) * bins)
        b = int(min(1.0, float(w["x1"]) / w_page) * bins)
        for i in range(max(0, a), min(bins - 1, b) + 1):
            cover[i] += 1
    thresh = max(1, int(len(words) * 0.02))      # 允许 ≤2% 的词跨过走廊
    runs: list[tuple[int, int]] = []
    i = lo
    while i < hi:
        if cover[i] <= thresh:
            j = i
            while j < hi and cover[j] <= thresh:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    best = None
    for a, b in runs:
        if (b - a) / bins < min_w:
            continue
        x0, x1 = a / bins * w_page, b / bins * w_page
        left = [w for w in words if float(w["x1"]) <= x0 + 1]
        right = [w for w in words if float(w["x0"]) >= x1 - 1]
        if len(left) < 0.12 * len(words) or len(right) < 0.12 * len(words):
            continue
        # **两侧都排到走廊边**（按分位数，不按"每一行"）：
        # 两端对齐的栏会把绝大多数词排到栏边 → 左栏 x1 的 p85 贴着走廊左缘、
        # 右栏 x0 的 p15 贴着走廊右缘。用分位数而不是"每行都贴边"，是因为图内标签/
        # 段末短行本来就不会顶到栏边（《AgentSSL》p1 右栏上段就是图内标签）。
        lx = sorted(float(w["x1"]) for w in left)
        rx = sorted(float(w["x0"]) for w in right)
        # 用 p95/p05 而不是 p85/p15：段末短行、图内标签本来就不会顶到栏边，
        # 《AgentSSL》p1 左栏 x1 的 p85 只有 280（栏边在 297），p95 才贴到 296。
        if lx[int(0.95 * (len(lx) - 1))] < x0 - 0.012 * w_page:
            continue
        if rx[int(0.05 * (len(rx) - 1))] > x1 + 0.012 * w_page:
            continue
        # 两侧都得多行（少于 4 个基线的"栏"是题注/图例，不是正文栏）
        if len({round(float(w["top"]), 1) for w in left}) < 4:
            continue
        if len({round(float(w["top"]), 1) for w in right}) < 4:
            continue
        score = (b - a)
        if best is None or score > best[0]:
            best = (score, (x0 + x1) / 2.0, x0, x1)
    return None if not best else (best[1], best[2], best[3])


def _body_window_gutter(words: list[dict], w_page: float, h_page: float,
                        *, win: float = 0.25, stride: float = 0.125,
                        lo: float = 0.16, hi: float = 0.94,
                        want_band: bool = False):
    """在**正文滑动窗**里验一条栏缝；返回像素 x（`want_band` 时返回 `(x, y_lo, y_hi)`）。

    ## 为什么必须按"走廊"验，而不是"缝左缝右各有几行"

    v1.37.0 这一轮我先写过两版行级判据，**两版都被实证推翻**：

      ① "窄行里缝左/缝右各 ≥4" —— 对两端对齐的单栏正文**没有任何鉴别力**：
         《AgentSSL》p1 的六个滑动窗**全部通过**（含 y[0.18,0.43] 的通栏摘要段），
         检测器于是把栏缝定位到摘要带上，正文段一行没切到。
      ② "两栏都排到缝边（按基线聚行后看行右缘/行左缘）" —— 两栏**基线对齐**时，
         左右两栏的同一行会被聚成**一条跨栏行**，于是"缝左的行"、"缝右的行"都是 0
         （真实双栏排版里基线对齐是常态）。

    最终判据只依赖**词覆盖**：一段真正的栏缝，是在整窗高度上**没有任何词**的一条竖走廊，
    并且两侧文字都排到走廊边缘。这个事实与"行怎么聚"完全无关。
    """
    if not words or w_page <= 0:
        return None
    tops = [(float(w["top"]) + float(w["bottom"])) / 2.0 / h_page for w in words]
    hits: list[tuple[float, float, float]] = []
    y = lo
    while y + win <= hi + 1e-9:
        ws = [words[i] for i, t in enumerate(tops) if y <= t <= y + win]
        got = _corridor_in(ws, w_page)
        if got:
            hits.append((float(got[0]), y, y + win))
        y = round(y + stride, 4)
    if not hits:
        return None
    # 取"被最多窗口支持"的那条缝（同一 x±2% 视为同一条），再看它覆盖的 y 区间
    groups: list[list[tuple[float, float, float]]] = []
    for h in hits:
        for g in groups:
            if abs(g[0][0] - h[0]) <= 0.02 * w_page:
                g.append(h)
                break
        else:
            groups.append([h])
    groups.sort(key=lambda g: (-len(g), abs(g[0][0] / w_page - 0.5)))
    best = groups[0]
    gx = sorted(h[0] for h in best)[len(best) // 2]
    if not want_band:
        return gx
    return gx, round(min(h[1] for h in best), 4), round(max(h[2] for h in best), 4)


def _columns_v2(words: list[dict], w_page: float, h_page: float | None = None) -> dict:
    """栏判定（v1.14.0 重写：**四道证据**，任一不过就判单栏）。

    为什么重写：旧版只有"段级栏缝扫描"，在 200 页抽样里把**附录表格页 / 公式页 / 幻灯片页**
    成片判成双栏（视觉复核 12 页争议中 5 页错）。三条硬证据缺失：
      ① 栏缝只按"段"判断，表格与公式会人为切出缝隙；
      ② 没检查两栏里**是不是真的正文**（表格碎片、图内标签也算"行"）；
      ③ 没检查行宽是否**填满栏宽**（碎片行很窄，真正文接近满栏）。
    现在的判据（全部基于词与临时行，与本项目其它模块无共享逻辑）：
      1) 栏缝 x 来自**词级覆盖**（`_gutter_x`，整条带无词），取不到再用段级扫描兜底；
      2) 栏缝必须落在页面中部 [0.42, 0.55]（双栏论文的物理范围）；
      3) 两栏各有 ≥8 行"散文行"（≥12 字、字母/空格占比 >0.6）；
      4) 两栏散文行的宽度中位数都 ≥0.26 页宽（排除表格碎片/图内标签）。
    四道全过才判 two，并把 `signals` 写进返回值供审计（不参与渲染）。
    """
    one = {"kind": "one", "gutter": 0.0, "bands": [{"i": 0, "x0": 0.0, "x1": 1.0}]}
    if len(words) < 60:
        return one
    by_row: dict[tuple, list[dict]] = {}
    for w in words:
        by_row.setdefault((round(float(w["top"]), 1),), []).append(w)
    segs: list[dict] = []
    for ws in by_row.values():
        for part in _split_row_by_gap(ws, w_page):
            if len(part) < 2:
                continue
            segs.append({"x0": round(min(float(x["x0"]) for x in part) / w_page, 4),
                         "x1": round(max(float(x["x1"]) for x in part) / w_page, 4)})
    # 关键：**开启按大间隙切行**（split_x），否则双栏页左右两栏的同一基线词会并成一行，
    # "跨栏行占比"就没法算了（真双栏会被误判成单栏，实测 2609.30914 p4 的跨栏 TABLE I 就是这样丢的）。
    prov, _ = _cluster_lines_v2(words, w_page, 1000.0, col=-1)
    ratio = round(len(segs) / max(1, len(prov)), 3)
    scan = _gutter_scan(segs) if len(segs) >= 20 else None
    # 整页找不到栏缝时，再只看**正文区**（页首 25% 以上的通栏图/标题会把整页栏缝"堵住"）：
    # 实测 2609.10698 p4、2609.19207 p3 是"上方通栏大图 + 下方双栏正文"，只按整页判会漏。
    import os as _os
    _cand_on = str(_os.environ.get("ZJNOTE_GUTTER_CANDIDATES", "0")).strip().lower() \
        in ("1", "true", "yes", "on")
    _pc: list[float] = []
    _pc_out = None
    if _cand_on:
        # 第四十五轮 B-1/B-2：**候选化 + 越界不短路**。
        # ① 页级候选里优先取落在 [0.42,0.55] 的那条（而不是"最宽的那条"）；
        # ② 页级取不到（或都越界）时，继续查**正文区**（通栏标题/摘要常把整页栏缝堵住）；
        # ③ 再不行才用滑动窗走廊（`_body_window_gutter`）。
        def _in_range(x):
            return x is not None and 0.42 <= (x / w_page) <= 0.55

        _pc = _gutter_candidates(words, w_page)
        # **性能纪律（第四十五轮）**：旧口径的答案先试。
        # 四道硬证据里 `_cluster_lines_v2` 是重活；候选化之后若每次都把 2–3 条候选全验一遍，
        # 单页耗时会明显上升（A/B 的"耗时不许退化"会被判红）。
        # 旧答案（最宽的那条缝）在绝大多数页上本来就是对的 ⇒ 先试它，一次通过就与 v1.44.13 同价；
        # 只有它过不了时才去试其它候选（那才是本次要修的场景）。
        _old_gx = _gutter_x(words, w_page)
        gx_word = _old_gx if _in_range(_old_gx) else next((c for c in _pc if _in_range(c)), None)
        _pc_out = _pc[0] if _pc else None
        gx_body = None
        if gx_word is None:
            _bc = _gutter_candidates(words, w_page, y_lo=0.25, y_hi=0.97, h_page=h_page)
            gx_body = next((c for c in _bc if _in_range(c)), None)
        if gx_word is None and gx_body is None and _pc_out is not None:
            # 页级只找到越界的那条：**留作诊断**，但不拿它当栏缝（它会把页面切错）
            gx_word = None
    else:
        gx_word = _gutter_x(words, w_page)
        gx_body = None if gx_word else _gutter_x(words, w_page, y_lo=0.25, y_hi=0.97, h_page=h_page)
    # 判定只用**词级栏缝**（整页 → 正文区），段级扫描仅作诊断：
    # 实测段级扫描在"单栏 + 宽公式/右侧大图"的页面上会切出假栏缝（5/12 争议页误判）。
    src = "page" if gx_word else ("body" if gx_body else None)
    # v1.37.0（R1'）：**正文区滑动窗栏缝**。四道硬证据会把"通栏标题/摘要/大图 + 中段双栏"
    # 的混合页判成单栏（AgentSSL p1：gutter_score 0.642），此后行不切、左右栏并成一句。
    # 这里补一条**弱证据**通道：只在"正文区某个窗口内"验栏缝，且验明后**只用于切行**，
    # 不改变整页 kind（不触发 `_page_layout` 的双栏重排路径，风险最小）。
    # 判据（只数窄行，宽行/通栏行既不算支持也不算反对）：
    #   · 窗口内窄行（宽 ≤0.55 页）里，完全在缝左/缝右的各 ≥4 行；
    #   · 缝左+缝右 ≥0.6 × 窄行数；
    #   · 没有"窄行跨缝"（跨缝的窄行说明那里其实是正文流，不是栏缝）。
    body_gutter = None
    body_gutter_band = None
    if not src:
        try:
            _bg = _body_window_gutter(words, w_page, h_page, want_band=True)
            if not _bg and _cand_on:
                # 第四十五轮 B-2 续：标准窗口（win=0.25/stride=0.125）对"正文带很窄"的页
                # 会整体失败 —— 实测 IC p1 的正文只在 y 0.68–0.97，标准窗口把页脚那条
                # **通栏行**（DOI/页码）也算进来，走廊被它盖住 ⇒ 每窗都不过。
                # 用**更小的窗口**再扫一遍（先 0.18/0.09，再只扫下半页 0.16/0.08）。
                for _kw in ({"win": 0.18, "stride": 0.09},
                            {"win": 0.16, "stride": 0.08, "lo": 0.50, "hi": 0.995}):
                    _bg = _body_window_gutter(words, w_page, h_page, want_band=True, **_kw)
                    if _bg:
                        signals_extra = _kw
                        break
            if _bg:
                body_gutter, body_gutter_band = float(_bg[0]), (float(_bg[1]), float(_bg[2]))
        except Exception:
            body_gutter = None
    # ===== 第四十五轮 B-1 修正：**候选必须过四道硬证据，而不是只过区间闸** =====
    # 实测 `ml.efficiency/2609.26763 p9`：候选列表是 [0.500, 0.455]，我"取第一条在区间的"
    # 拿了 0.500 —— 那条过不了散文证据（左右各 ≥8 行 / 中位宽 ≥0.26 页），于是整页判成 one，
    # 块数从 23 炸到 85。而旧实现取的 0.455 是**真的**栏缝。
    # 所以：区间闸只是便宜的预筛，**真正的验证是四道硬证据**；依次试，取第一个通过的。
    signals = {"seg_ratio": ratio, "scan": round(scan[0], 3) if scan else 0.0,
               "gutter_word": round(gx_word / w_page, 3) if gx_word else None,
               "gutter_body": round(gx_body / w_page, 3) if gx_body else None,
               "gutter_scan": scan[1] if scan else None, "source": src}

    def _prose(ls: list[dict]) -> list[dict]:
        out = []
        for l in ls:
            t = (l.get("t") or "").strip()
            if len(t) < 12:
                continue
            a = sum(1 for ch in t if ch.isalpha() or ch == " ")
            if a / max(1, len(t)) > 0.6:
                out.append(l)
        return out

    def _eval_gutter(gx_px: float):
        """用四道硬证据验证一条栏缝；通过返回 two 结果，否则 None（并写 signals）。"""
        gutter_v = round(float(gx_px) / w_page, 3)
        if not (0.42 <= gutter_v <= 0.55):
            return None
        gx = gutter_v * w_page
        lw = [w for w in words if float(w["x1"]) <= gx + 1]
        rw = [w for w in words if float(w["x0"]) >= gx - 1]
        left, _ = _cluster_lines_v2(lw, w_page, 1000.0, col=0)
        right, _ = _cluster_lines_v2(rw, w_page, 1000.0, col=1)
        pl, pr = _prose(left), _prose(right)
        med = lambda ls: (sorted((float(l["x1"]) - float(l["x0"])) for l in ls)[len(ls) // 2]
                          if ls else 0.0)                                # noqa: E731
        ml, mr = med(pl), med(pr)
        signals.update({"gutter_try": gutter_v, "prose_left": len(pl),
                        "prose_right": len(pr), "medw_left": round(ml, 3),
                        "medw_right": round(mr, 3)})
        if len(pl) < 8 or len(pr) < 8 or ml < 0.26 or mr < 0.26:
            return None
        return {"kind": "two", "gutter": gutter_v, "ratio": ratio,
                "gutter_score": signals["scan"], "signals": signals,
                "bands": [{"i": 0, "x0": 0.0, "x1": gutter_v},
                          {"i": 1, "x0": gutter_v, "x1": 1.0}]}

    if _cand_on:
        _tries = []
        if _old_gx is not None and 0.42 <= _old_gx / w_page <= 0.55:
            _tries.append(_old_gx)                       # 先试旧答案（性能优先）
        for _c in _pc:
            if 0.42 <= _c / w_page <= 0.55 and _c not in _tries:
                _tries.append(_c)
        if not _tries:
            try:
                _bc2 = _gutter_candidates(words, w_page, y_lo=0.25, y_hi=0.97, h_page=h_page)
                _tries = [c for c in _bc2 if 0.42 <= c / w_page <= 0.55]
            except Exception:
                _tries = []
        for _c in _tries:
            _r = _eval_gutter(_c)
            if _r:
                return _r
        return dict(one, ratio=ratio, gutter_score=signals["scan"], signals=signals,
                    body_gutter=body_gutter, body_gutter_band=body_gutter_band)

    gutter = round((gx_word or gx_body) / w_page, 3) if src else None
    if gutter is None or not (0.42 <= gutter <= 0.55):
        return dict(one, ratio=ratio, gutter_score=signals["scan"], signals=signals,
                    body_gutter=body_gutter, body_gutter_band=body_gutter_band)
    _r = _eval_gutter(gutter * w_page)
    return _r if _r else dict(one, ratio=ratio, gutter_score=signals["scan"], signals=signals)


def _gutter_x(words: list[dict], w_page: float, *, y_lo: float = 0.0,
              y_hi: float = 1.0, h_page: float | None = None) -> float | None:
    """找双栏论文的"栏缝"x 坐标。找不到（单栏/图表页）返回 None。

    判据（确定、无需 ML）：把页宽分成 1% 的格子，统计被文字覆盖的格子；
    在页面中部 30%~70% 区间里找**连续空白且足够宽（≥2.5% 页宽）**的带；
    要求它两侧都有足量文字（各 ≥15% 的词），避免把"单栏 + 右侧留白"误判成双栏。
    """
    if h_page:
        words = [w for w in words
                 if y_lo <= float(w["top"]) / h_page <= y_hi]
    if len(words) < 40:
        return None
    # 覆盖率用**计数**而不是布尔：通栏标题/表格会横跨栏缝，布尔法会让栏缝"被覆盖"而检测失败
    bins = 200
    cover = [0] * bins
    for w in words:
        a = int(max(0.0, float(w["x0"]) / w_page) * bins)
        b = int(min(1.0, float(w["x1"]) / w_page) * bins)
        for i in range(max(0, a), min(bins - 1, b) + 1):
            cover[i] += 1
    thresh = max(1, int(len(words) * 0.02))      # 允许 ≤2% 的词跨过栏缝
    runs: list[tuple[int, int]] = []
    i = int(0.28 * bins)
    end = int(0.72 * bins)
    while i < end:
        if cover[i] <= thresh:
            j = i
            while j < end and cover[j] <= thresh:
                j += 1
            # 阈值从 2.5% 降到 0.6%：双栏论文的栏缝常见只有 4–8pt（612pt 页宽上 0.7–1.3%），
            # 2.5% 会把 Piper（2605.05049）这类窄栏缝直接漏掉（实测漏检）。
            if (j - i) / bins >= 0.006:
                runs.append((i, j))
            i = j
        else:
            i += 1
    if not runs:
        return None
    best = max(runs, key=lambda r: r[1] - r[0])
    gx = (best[0] + best[1]) / 2.0 / bins * w_page
    left = sum(1 for w in words if float(w["x1"]) <= gx)
    right = sum(1 for w in words if float(w["x0"]) >= gx)
    total = len(words)
    if left < total * 0.15 or right < total * 0.15:
        return None
    return gx


def _gutter_candidates(words: list[dict], w_page: float, *, y_lo: float = 0.0,
                       y_hi: float = 1.0, h_page: float | None = None) -> list[float]:
    """返回**全部**通过侧向证据的栏缝候选（按空白带宽度降序，单位 px）。

    为什么要列表：`_gutter_x` 只返回"最宽的那条"，而 `_columns_v2` 又要求栏缝落在
    [0.42, 0.55] 页宽内。实测《Intelligent Computing》p1（通栏标题/作者/摘要 + 双栏正文）
    的最宽空白带在 **0.71 页宽**（右侧 Citation 侧栏与正文之间的缝）——它越界后整页被判
    单栏，而真正在 0.50 的那条缝连看都没看一眼 ⇒ 左右栏正文被按行揉成一段
    （用户报的"双栏揉成单栏"）。

    判据与 `_gutter_x` 完全一致（覆盖率计数、两侧各 ≥15% 的词），只是**返回多条**。
    """
    if h_page:
        words = [w for w in words if y_lo <= float(w["top"]) / h_page <= y_hi]
    if len(words) < 40:
        return []
    bins = 200
    cover = [0] * bins
    for w in words:
        a = int(max(0.0, float(w["x0"]) / w_page) * bins)
        b = int(min(1.0, float(w["x1"]) / w_page) * bins)
        for i in range(max(0, a), min(bins - 1, b) + 1):
            cover[i] += 1
    thresh = max(1, int(len(words) * 0.02))
    runs: list[tuple[int, int]] = []
    i = int(0.28 * bins)
    end = int(0.72 * bins)
    while i < end:
        if cover[i] <= thresh:
            j = i
            while j < end and cover[j] <= thresh:
                j += 1
            if (j - i) / bins >= 0.006:
                runs.append((i, j))
            i = j
        else:
            i += 1
    out: list[tuple[int, float]] = []
    total = len(words)
    for (i0, j0) in runs:
        gx = (i0 + j0) / 2.0 / bins * w_page
        left = sum(1 for w in words if float(w["x1"]) <= gx)
        right = sum(1 for w in words if float(w["x0"]) >= gx)
        if left < total * 0.15 or right < total * 0.15:
            continue
        out.append((j0 - i0, gx))
    out.sort(reverse=True)
    return [gx for _, gx in out]


def _drop_rotated(words: list[dict]) -> list[dict]:
    """丢掉**旋转文字**（竖排水印 / 侧边栏 arXiv 戳 / DOI 条）。

    pdfplumber 给每个词 `upright` 标记。实测 `model-perf/1908.06649` p1：
    左侧竖排戳 21 个词全部 `upright=False`，正文 454 个词全部 `upright=True` —— 完美可分。
    不丢的后果是戳字符被当正文读入：`'l To respond to the need…'`、`'] In order to broaden…'`、
    `'i X Multi-language accessibility is provided…'`（左侧 `arXiv:1908.06649v1 [cs.LG]` 逐字拆开）。

    安全阀：若整页 >40% 的词是旋转的，说明这是整页旋转（横排扫描/landscape），
    此时**不丢**——宁可留着，也不能把整页清空（历史上按"词形"过滤曾把整页抽空）。
    """
    if not words:
        return words
    rot = [w for w in words if not w.get("upright", True)]
    if not rot:
        return words
    if len(rot) > 0.4 * len(words):
        return words
    return [w for w in words if w.get("upright", True)]


_CID_RE = re.compile(r"\(cid:\d+\)")


def _clean_word(text: str) -> str:
    """清掉 PDF 字体缺 Unicode 映射时的 `(cid:NN)` 噪声。

    真实案例（FlashAttention p4）：上标 T 被抽成 `(cid:62)`，视觉验收判定
    "把编码噪声当正文展示比不显示更误导" → 直接剔除，公式仍保留其余符号。
    """
    return _CID_RE.sub("", text)


_CAPS_WORD = re.compile(r"^[A-Z][A-Z'’&./+]*$")
_GAP_PUNCT = re.compile(r"\s+([,.;:\]\)])")


_MONO_RE = re.compile(r"mon|courier|consol|typewriter|menlo|inconsolata|cmtt|code", re.I)


def is_mono_font(fontname: str) -> bool:
    """等宽字体 = 代码清单。实测 2609.30914 p12/p15/p16 的 C++/MATLAB/Julia 清单
    全部落在 `NimbusMonL-*`，而正文是 `NimbusRomNo9L-*`——字体名是语言无关的强信号。"""
    return bool(_MONO_RE.search(fontname or ""))


def caps_ratio(text: str) -> float:
    letters = [c for c in (text or "") if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if c.isupper()) / len(letters)


def join_letter_spaced_caps(text: str) -> str:
    """把"小型大写字母"被拆散的大写词接回去（**文本层兜底**，几何判定见 _merge_tight）。

    IEEE 模板的表格题注/小节标题用加宽字距的小型大写，首字母（大写字号）与其余字母
    （小一字号）之间常被显式空格字符切开，实测原文变成
    `I SO -B UDGET R ESULTS ON MNIST`、`VII E VALUATIONS , A LL M ETHODS )`
    （2609.30914 共 20 行，且这些行会整块送进翻译）。
    判定（两条同时成立才动手，避免误伤普通大写句）：
      ① 整行字母 ≥75% 是大写；② 至少 2 个"单大写字母 token"紧邻全大写 token。
    接合后顺手收敛 " ," " )" 之类的字距伪空格。
    """
    text = (text or "").strip()
    toks = text.split()
    if len(toks) < 4 or caps_ratio(text) < 0.75:
        return text
    alpha = [t for t in toks if any(c.isalpha() for c in t)]
    if len(alpha) < 4:
        return text
    if sum(1 for t in alpha if len(t) == 1 and t.isupper()) < 2:
        return text
    out: list[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        head = len(t) == 1 and t.isupper()
        dash = len(t) > 1 and t.endswith("-")
        if nxt and (head or dash) and _CAPS_WORD.match(nxt.lstrip("-")):
            out.append(t + nxt)
            i += 2
            continue
        out.append(t)
        i += 1
    return _GAP_PUNCT.sub(r"\1", " ".join(out))


def _merge_tight(ws_row: list[dict]) -> str:
    """行内拼接：**小型大写字母**被显式空格字符切开时接回去。

    实测（2609.30914 p7）`A`→`ZIMUTH` 间距 0.4pt、字号 7.97→6.38（小一号的小型大写），
    而真实词间隔为 2.2–3.9pt → 用几何间距判定，不靠字形猜。
    x_tolerance=1.5 只能按"间距"切词，遇到 PDF 里显式写入的空格字符就没辙，
    于是 "ISO-BUDGET" 变成 "I SO -B UDGET"、"METHODS" 变成 "M ETHODS"。

    只在两种情形拼接（2609.30914 p5 教训：不加约束会把并排的两个代码框粘成一个词）：
      ① 后一个词**字号明显更小**（小型大写）；② 后一个词是纯标点（"," ")" 之类）。
    """
    parts: list[str] = []
    prev = None
    for w in ws_row:
        txt = _clean_word(str(w["text"]))
        if not txt:
            continue
        size = float(w.get("size") or 0)
        if prev is not None and parts:
            gap = float(w["x0"]) - float(prev["x1"])
            lim = max(0.7, 0.14 * max(size, float(prev.get("size") or size)))
            smaller = size and float(prev.get("size") or size) - size >= 0.8
            punct = bool(re.fullmatch(r"[,.;:%)\]}]+", txt))
            if 0 <= gap < lim and (smaller or punct):
                parts[-1] += txt
                prev = w
                continue
        parts.append(txt)
        prev = w
    return " ".join(parts).strip()


def _split_cross(words: list[dict], split_x: float, w_page: float) -> list[list[dict]]:
    """把跨越页面中线的词按 x 间隙切成两组（栏缝检测失败时的兜底）。

    真实病症：栏缝没检测出来 → 整页按 y 聚行 → "左栏尾 + 右栏头"粘成一句，
    译文只能翻一半（实测真截断 49%）。这里在词级把跨中线且间隙够大的行切开。
    """
    ws = sorted(words, key=lambda x: float(x["x0"]))
    if not ws:
        return [ws]
    gap_min = max(6.0, 0.02 * w_page)
    groups, cur = [], [ws[0]]
    for w in ws[1:]:
        prev = cur[-1]
        crosses = float(prev["x1"]) < split_x + 0.06 * w_page and float(w["x0"]) > split_x - 0.06 * w_page
        if crosses and float(w["x0"]) - float(prev["x1"]) > gap_min:
            groups.append(cur)
            cur = [w]
        else:
            cur.append(w)
    groups.append(cur)
    return groups


def _cursor_after(out: list[dict]) -> int:
    return (out[-1]["ce"] + 1) if out else 0


def _emit(ws: list[dict], rows, out: list[dict], cursor: int, start_n: int,
          w_page: float, h_page: float, col: int) -> None:
    text = " ".join(_clean_word(str(w["text"])) for w in ws).strip()
    if not text:
        return
    cs = cursor
    ce = cs + len(text)
    out.append({
        "n": start_n + len(out), "cs": cs, "ce": ce,
        "x0": round(min(float(w["x0"]) for w in ws) / w_page, 4),
        "y0": round(min(float(w["top"]) for w in ws) / h_page, 4),
        "x1": round(max(float(w["x1"]) for w in ws) / w_page, 4),
        "y1": round(max(float(w["bottom"]) for w in ws) / h_page, 4),
        "t": text, "size": round(float(ws[0].get("size") or 0), 1), "c": col,
    })


def _cluster_lines(words: list[dict], w_page: float, h_page: float,
                   *, start_n: int = 0, cursor: int = 0,
                   col: int = -1, split_x: float | None = None) -> tuple[list[dict], int]:
    """把一组词按 y 聚类成行（行内按 x 排序），返回 (lines, 新的字符游标)。"""
    # 行聚类必须**自适应**：原来按 round(top/3) 分桶，会把 top 相差 <3pt 的两行并成一行，
    # 再按 x 排序 → 两行文字**逐词交错**（"request serv" + "serving of LLMs" → "servserving"），
    # 句子被毁、译文只剩一半（实测 37.6% 的"截断"由此产生）。
    ws_all = sorted(words, key=lambda w: (float(w["top"]), float(w["x0"])))
    if not ws_all:
        return [], cursor
    sizes = [float(w.get("size") or 10) for w in ws_all]
    med_size = sorted(sizes)[len(sizes) // 2] if sizes else 10.0
    tol = max(1.2, 0.5 * med_size)          # 同一行的 top 容差：半个字高
    rows_list: list[list[dict]] = []
    cur_row = [ws_all[0]]
    cur_top = float(ws_all[0]["top"])
    for w in ws_all[1:]:
        t = float(w["top"])
        if t - cur_top <= tol:
            cur_row.append(w)
        else:
            rows_list.append(cur_row)
            cur_row = [w]
            cur_top = t
    rows_list.append(cur_row)

    out: list[dict] = []
    cur = cursor
    for row in rows_list:
        ws = sorted(row, key=lambda x: float(x["x0"]))
        if split_x is not None:
            parts = _split_cross(ws, split_x, w_page)
            if len(parts) > 1:
                # 依次输出：先左半，再右半（各自再走同一套阈值判断）
                for part in parts:
                    _emit(part, None, out, cursor, start_n, w_page, h_page, col)
                    cursor = _cursor_after(out)
                continue
        text = " ".join(_clean_word(str(w["text"])) for w in ws).strip()
        if not text:
            continue
        cs = cur
        ce = cs + len(text)
        cur = ce + 1
        out.append({
            "n": start_n + len(out),
            "cs": cs, "ce": ce,
            "x0": round(min(float(w["x0"]) for w in ws) / w_page, 4),
            "y0": round(min(float(w["top"]) for w in ws) / h_page, 4),
            "x1": round(max(float(w["x1"]) for w in ws) / w_page, 4),
            "y1": round(max(float(w["bottom"]) for w in ws) / h_page, 4),
            "t": text,
            "size": round(float(ws[0].get("size") or 0), 1),
            "c": col,          # 栏号：0=左栏 1=右栏 -1=通栏/单栏
        })
    return out, cur


def _deglue_line_text(line: dict, chars: list[dict], *, w_page: float = 0.0,
                      h_page: float = 0.0, gap: float = 0.30) -> str | None:
    """把一行"粘连"的文本按**字符间隙**补回空格（第四十五轮 ④b）。

    为什么在**行**上做，而不是在词上：词级拆分会让行的词列表变化 ⇒ 行分组/顺序可能跟着变
    （实测 `2610.14280 p5`：行序变了，图注与图内标签换位）。行级只改 `t` 一个字段：
    行边界、行序、词列表全部不动，因此"除了空格，什么都没变"可以被逐字节验证。

    现场（`low-power-edge-detection…` p2）：`Fig.1|Thecomparisonofthetypicaledgedetectors…`
    —— 该页字形宽度有偏差，词内间隙 ≤0（重叠）、词间间隙只有 **1.3–1.5pt**，
    卡在 `extract_words(x_tolerance=1.5)` 的阈值上，整行成了一个词。

    判据只用几何：相邻字符间隙 ≥`gap`（0.30pt）视为词边界。三条纪律：
    ① 只处理含 ≥25 字母连写的行；② 只处理拉丁字母占多数的行（CJK 不拆）；
    ③ 拆完"去掉空白后必须与原文本完全一致"，否则返回 None（宁可漏修，不许改字）。
    """
    import re as _re
    t = str(line.get("t") or "")
    longest = max((len(m) for m in _re.findall(r"[A-Za-z]+", t)), default=0)
    if longest < 25:
        return None
    letters = sum(1 for ch in t if ch.isalpha())
    latin = sum(1 for ch in t if "a" <= ch.lower() <= "z")
    if not letters or latin / letters < 0.7:
        return None
    # 用**几何范围**取该行的字符：`line["cs"]/["ce"]` 是词流游标（不是 `page.chars` 下标），
    # 拿它切片会取到别的行的字符（第一版就这么被"文本一致"守卫全拒了）。
    sel: list[dict] = []
    if w_page > 0 and h_page > 0:
        x0 = float(line.get("x0", 0)) * w_page; x1 = float(line.get("x1", 1)) * w_page
        y0 = float(line.get("y0", 0)) * h_page; y1 = float(line.get("y1", 1)) * h_page
        sel = [c for c in chars
               if float(c.get("x0", 0)) >= x0 - 1.0 and float(c.get("x1", 0)) <= x1 + 1.0
               and float(c.get("top", 0)) >= y0 - 1.0 and float(c.get("bottom", 0)) <= y1 + 1.0]
    if len(sel) < max(4, longest // 2):
        return None
    sel.sort(key=lambda c: float(c.get("x0", 0)))
    parts: list[list[dict]] = [[sel[0]]]
    for a, b in zip(sel, sel[1:]):
        if float(b.get("x0", 0)) - float(a.get("x1", 0)) >= gap:
            parts.append([b])
        else:
            parts[-1].append(b)
    if len(parts) < 2:
        return None
    words_txt = ["".join(str(c.get("text") or "") for c in p) for p in parts]
    # 每个片段先 strip：有些 PDF 的字符流**自带空格**，直接 join 会出现双空格（实测合成用例
    # `The  comparison  of …`）。单词内空格只可能在片段两端，strip 不会吃掉真实词间空格。
    rebuilt = " ".join(w.strip() for w in words_txt if w.strip())
    if _re.sub(r"\s+", "", rebuilt) != _re.sub(r"\s+", "", t):
        return None
    return rebuilt if rebuilt != t else None


def _deglue_lines(page, lines: list[dict]) -> list[dict]:
    """对整页做行级去粘连（开关 `ZJNOTE_DEGLUE`；默认关，A/B 后再定默认值）。"""
    try:
        import os as _os_g
        # v1.44.21：**默认开**（29 号实测：30 页粘连页 65→3、行数与去空白文本 0 差异）。
        # 关掉即回到旧口径：`ZJNOTE_DEGLUE=0`。
        if str(_os_g.environ.get("ZJNOTE_DEGLUE", "1")).strip().lower() not in ("1", "true", "yes", "on"):
            return lines
        chars = page.chars or []
        w_page = float(getattr(page, "width", 0) or 0)
        h_page = float(getattr(page, "height", 0) or 0)
        n = 0
        for line in lines:
            new = _deglue_line_text(line, chars, w_page=w_page, h_page=h_page)
            if new:
                line["t"] = new
                line["deglued"] = True
                n += 1
        return lines
    except Exception:
        return lines


def _page_layout(page) -> tuple[list[dict], dict]:
    """返回 (lines, cols)。cols 描述本页栏结构，供阅读器裁切/L-R 切换用。

    cols = {"kind": "two"|"one", "gutter": 0.5, "bands": [{"i":0,"x0":0.0,"x1":0.5}, ...]}
    """
    # x_tolerance 默认 3pt 会把 LaTeX 的相邻单词粘成一个词（"adapttovaryingworkload"），
    # 视觉核验实测这是原文侧不可读的首要原因 → 收紧到 1.5pt（词间空隙典型 2–3pt）。
    words = page.extract_words(keep_blank_chars=False, use_text_flow=False,
                               x_tolerance=1.5, y_tolerance=2,
                               extra_attrs=["size", "fontname", "upright"])
    one = {"kind": "one", "gutter": 0.0, "bands": [{"i": 0, "x0": 0.0, "x1": 1.0}]}
    if not words:
        return [], one
    words = _drop_rotated(words)
    if not words:
        return [], one

    w_page = float(page.width or 1) or 1.0
    h_page = float(page.height or 1) or 1.0

    # v2 路径：先用"段起点直方图"判栏，再按栏缝切词、按基线聚行
    cols2 = _columns_v2(words, w_page, h_page)
    if cols2["kind"] == "two":
        gx = cols2["gutter"] * w_page
        span = [w for w in words if float(w["x0"]) < gx - 1 and float(w["x1"]) > gx + 1]
        left = [w for w in words if float(w["x1"]) <= gx + 1 and w not in span]
        right = [w for w in words if float(w["x0"]) >= gx - 1 and w not in span]
        top_cols = min([float(w["top"]) for w in left + right], default=h_page)
        bot_cols = max([float(w["bottom"]) for w in left + right], default=0.0)
        if _fullwidth_rows():
            # v1.27.0（v22）：**通栏行必须整行归属**。旧版按"词"分区：同一个视觉行里落在
            # 栏缝左侧的词进 col0、右侧的进 col1、跨缝的词进 span(col-1)——于是通栏标题的
            # 每一行被切成三片再按 col 分组重排，读出来是乱码（SCORAS 首页实测拼成
            # "SCORAS-MoE: Resource-Adaptive LEO" + "Compression and of MoE-VLMs in Networks"）。
            # 判据见 `_row_flows_across`：该行是真的一条文字流**跨过**栏缝（缝处间隙≈词距），
            # 而不是"左右两栏各有一段话恰好同基线"（缝处间隙≈整条栏缝宽）。
            span_ids: set[int] = set()
            # 栏体上下界只按"填满栏宽"的行算：页眉/页码/图内标签会把界拉到页顶或页底，
            # 通栏标题就会被误判成"栏中元素"排到整页文字最后（实测 SCORAS p1 标题从第 2 行
            # 掉到第 110 行）。**一趟分组**同时算出通栏行与栏体上下界，避免多排序一次。
            body_tops: list[float] = []
            body_bots: list[float] = []
            for row in _rows_by_baseline(words):
                if _row_flows_across(row, gx):
                    span_ids.update(id(w) for w in row)
                    continue
                xs0 = min(float(w["x0"]) for w in row)
                xs1 = max(float(w["x1"]) for w in row)
                if xs1 <= gx + 1:
                    band_w = gx
                elif xs0 >= gx - 1:
                    band_w = w_page - gx
                else:
                    continue          # 跨过栏缝但不是一个文字流（左右两栏并排）
                if xs1 - xs0 >= 0.6 * band_w:
                    body_tops.append(min(float(w["top"]) for w in row))
                    body_bots.append(max(float(w["bottom"]) for w in row))
            if body_tops:
                top_cols, bot_cols = min(body_tops), max(body_bots)
            span = [w for w in words if id(w) in span_ids]
            left, right = [], []
            for w in words:
                if id(w) in span_ids:
                    continue
                (left if float(w["x1"]) <= gx + 1 else right).append(w)
        head = [w for w in span if float(w["bottom"]) <= top_cols + 2]
        tail = [w for w in span if float(w["top"]) >= bot_cols - 2]
        mid = [w for w in span if w not in head and w not in tail]
        out: list[dict] = []
        cur = 0
        for group, col in ((head, -1), (left, 0), (right, 1), (mid, -1), (tail, -1)):
            if not group:
                continue
            ls, cur = _cluster_lines_v2(group, w_page, h_page,
                                        start_n=len(out), cursor=cur, col=col)
            out.extend(ls)
        return _deglue_lines(page, out), cols2
    # 判成单栏时**不再**在中线切一刀：实测切分把整段正文打碎（2610.02240 71→85 块、
    # 真截断 16.5%），换来的只是 3 页（2609.30914 p4/p8/p9）的少量粘行——不值得。
    # 那 3 页的粘行记为已知缺陷（题注/正文/子标题被叠在同一基线上），走"窄柱宽检测"再修。
    # v1.37.0（R2'）：**混合版式**——全局判单栏，但正文区验明有栏缝 → 行在栏缝处切一刀。
    # 不切的话左右栏同一基线的词会被并成一句（用户看到的"翻译乱码"）；切了之后左右各自成行，
    # 后续 `group_lines` 才能把它们分到不同的块里。
    _bgx = cols2.get("body_gutter") if isinstance(cols2, dict) else None
    if str(__import__("os").environ.get("ZJ_LINE_GUTTER", "1")) == "0":
        _bgx = None
    _bband = cols2.get("body_gutter_band") if isinstance(cols2, dict) else None
    lines, _ = _cluster_lines_v2(words, w_page, h_page, col=-1, split_x=None,
                                 gutter_x=float(_bgx) if _bgx else None,
                                 gutter_band=(float(_bband[0]), float(_bband[1])) if _bband else None)
    # v1.37.0 续修：**栏内按栏排序**。行是按 y 交错产出的（左右栏基线不一定对齐），
    # 直接交给 `group_lines` 会"左一行、右一行"地互相打断，结果每一行都自成一个块，
    # 题注被拆成 5 个 body 片段、正文首行还会被 `_looks_figure_interior` 判成图内文字。
    # 版式事实：一段两栏文本的正确阅读顺序是"先左栏读到底，再右栏读到底"。
    if _bgx and _bband:
        try:
            _y0, _y1 = float(_bband[0]), float(_bband[1])
            _above = [l for l in lines if float(l["y1"]) <= _y0 + 0.005]
            _mid = [l for l in lines if _y0 + 0.005 < float(l["y0"]) < _y1 - 0.005]
            _below = [l for l in lines if float(l["y0"]) >= _y1 - 0.005]
            _key = lambda l: (float(l["y0"]), float(l["x0"]))          # noqa: E731
            _leftc = sorted([l for l in _mid if l.get("c") == 0], key=_key)
            _rightc = sorted([l for l in _mid if l.get("c") == 1], key=_key)
            _spanc = sorted([l for l in _mid if l.get("c") not in (0, 1)], key=_key)
            if _leftc and _rightc:
                # 栏间通栏元素（表格/宽图题）按 y 夹在两栏之间会破坏"读到底"的顺序，
                # 统一提到两栏之前（它们在版面上通常位于双栏段之上或之下）。
                lines = _above + _spanc + _leftc + _rightc + _below
        except Exception:
            pass
    return lines, dict(cols2, kind="one", gutter=0.0,
                       bands=[{"i": 0, "x0": 0.0, "x1": 1.0}],
                       split_gutter=(round(float(_bgx) / w_page, 4) if _bgx else None))

    gx = _gutter_x(words, w_page)
    if gx is None:
        # 栏缝没找到时，仍尝试在中线处按间隙切开（否则左右栏会被拼成一句）
        lines, _ = _cluster_lines(words, w_page, h_page, col=-1, split_x=w_page / 2.0)
        return lines, one

    gxn = round(gx / w_page, 4)
    cols_json = {"kind": "two", "gutter": gxn,
                 "bands": [{"i": 0, "x0": 0.0, "x1": gxn},
                           {"i": 1, "x0": gxn, "x1": 1.0}]}

    span = [w for w in words if float(w["x0"]) < gx - 1 and float(w["x1"]) > gx + 1]
    left = [w for w in words if float(w["x1"]) <= gx + 1 and w not in span]
    right = [w for w in words if float(w["x0"]) >= gx - 1 and w not in span]

    all_lines: list[dict] = []
    cursor = 0
    top_of_cols = min([float(w["top"]) for w in left + right], default=h_page)
    bot_of_cols = max([float(w["bottom"]) for w in left + right], default=0.0)
    head = [w for w in span if float(w["bottom"]) <= top_of_cols + 2]
    tail = [w for w in span if float(w["top"]) >= bot_of_cols - 2]
    mid = [w for w in span if w not in head and w not in tail]

    for group, col in ((head, -1), (left, 0), (right, 1), (mid, -1), (tail, -1)):
        if not group:
            continue
        ls, cursor = _cluster_lines(group, w_page, h_page,
                                    start_n=len(all_lines), cursor=cursor, col=col)
        all_lines.extend(ls)
    return _deglue_lines(page, all_lines), cols_json


def _page_lines(page) -> list[dict]:
    """兼容壳：只要行（旧调用/测试用）。按栏阅读顺序输出归一化 bbox + 页内字符偏移。

    真正实现见 `_page_layout`（同时给出行级栏号 c 与页级栏结构 cols）。
    """
    return _page_layout(page)[0]


def page_text(lines: list[dict]) -> str:
    return "\n".join(l["t"] for l in lines)


# ---------------------------------------------------------------------------
# 切块
# ---------------------------------------------------------------------------

def chunk_lines(lines: list[dict]) -> list[dict]:
    """按行累积切块，保证块边界落在行上（偏移与版面天然对齐）。"""
    if not lines:
        return []
    chunks: list[dict] = []
    i = 0
    n = len(lines)
    while i < n:
        start_i = i
        size = 0
        while i < n and size < CHUNK_CHARS:
            size += len(lines[i]["t"]) + 1
            i += 1
        if i == start_i:
            break
        seg = lines[start_i:i]
        text = "\n".join(l["t"] for l in seg).strip()
        if len(text) >= MIN_CHUNK_CHARS or len(chunks) == 0:
            chunks.append({
                "char_start": seg[0]["cs"],
                "char_end": seg[-1]["ce"],
                "text": text,
                "line_from": seg[0]["n"],
                "line_to": seg[-1]["n"],
            })
        # 重叠：回退若干行
        if i < n:
            back = 0
            while back < (i - start_i - 1) and back * 90 < OVERLAP_CHARS:
                back += 1
            i = max(start_i + 1, i - back)
    return chunks


def chunk_plain(text: str, kind: str, source_type: str, *, page: int = 0,
                heading: str | None = None) -> list[dict]:
    """纯文本切块（note/meta/survey/notes），按段落边界。"""
    text = (text or "").strip()
    if not text:
        return []
    paras = [p for p in re.split(r"\n{2,}", text) if p.strip()]
    out: list[dict] = []
    buf, buf_start, cursor = "", 0, 0
    for p in paras:
        if buf and len(buf) + len(p) > CHUNK_CHARS:
            out.append({"char_start": buf_start, "char_end": buf_start + len(buf), "text": buf.strip()})
            buf, buf_start = "", cursor
        if not buf:
            buf_start = cursor
        buf = (buf + "\n\n" + p) if buf else p
        cursor += len(p) + 2
    if buf.strip():
        out.append({"char_start": buf_start, "char_end": buf_start + len(buf), "text": buf.strip()})
    for c in out:
        c["heading"] = heading
        c["kind"] = kind
        c["source_type"] = source_type
        c["page"] = page
    return out


def _chunk_id(*parts) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()


# ---------------------------------------------------------------------------
# documents 行写入（v1.47.0 / B2-01：带 doc_type/meta_status，老库自动退回旧列）
# ---------------------------------------------------------------------------

_DOC_UPSERT_COLS = (
    "doc_id, domain, paper_id, fingerprint, source_mode, native_ref, title, authors_json,"
    " year, venue, doi, arxiv, bibkey, status, tags_json, added, has_pdf, has_note,"
    " meta_json, pdf_path, note_path, updated_at")
_DOC_UPSERT_SQL = (f"INSERT OR REPLACE INTO documents({_DOC_UPSERT_COLS}, doc_type, meta_status)"
                   " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)")
_DOC_UPSERT_SQL_OLD = (f"INSERT OR REPLACE INTO documents({_DOC_UPSERT_COLS})"
                       " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)")


def _upsert_document_row(conn: sqlite3.Connection, base: tuple, meta: dict) -> None:
    """写 `documents` 一行（含 `doc_type`/`meta_status`）。

    为什么要 try/fallback：这两个列是 0018 迁移加的；半迁移/极老副本库里没有列时，
    旧 SQL 必须照样能写（否则整库 build / 导入会因 `no such column` 硬失败）。
    `store.migrate()` 的 `REQUIRED_COLUMNS` 会在启动期补齐这两列，这里只兜"没跑迁移"的边界。
    """
    try:
        conn.execute(_DOC_UPSERT_SQL,
                     tuple(base) + (meta.get("doc_type"), meta.get("meta_status")))
    except sqlite3.OperationalError as e:
        # 两种老库报错文案都要兜：`table documents has no column named doc_type`（缺列）
        # 与 `no such column: doc_type`（缺列但走了不同解析路径）。
        msg = str(e)
        if "no column named" not in msg and "no such column" not in msg:
            raise
        conn.execute(_DOC_UPSERT_SQL_OLD, tuple(base))


# ---------------------------------------------------------------------------
# 构建
# ---------------------------------------------------------------------------

def build(settings: Settings, *, rebuild: bool = False, workers: int = 4,
          limit: int | None = None, with_pdf: bool = True, resume: bool = False,
          pdf_timeout: int = _PDF_TIMEOUT, progress=None,
          with_ocr: bool = True) -> dict:
    conn = store.connect(settings)
    store.migrate(settings, conn)
    if rebuild:
        store.drop_rebuildable(conn)
        store.migrate(settings, conn)

    # v1.53.9：离线 demo 库的种子分类（`col--demo`）——`collections` 为空且库根有
    # `seed-collections.json` 时导入一次（幂等）。真实库没有该文件：早退、零开销、零影响。
    try:
        from labs_core import seed_collections as _seed_col
        _seed_rep = _seed_col.import_seed_collections(settings, conn=conn)
        if _seed_rep.get("imported"):
            print(f"[index] 种子分类已导入：{_seed_rep.get('collections')}", flush=True)
    except Exception as _e:                                    # noqa: BLE001
        print(f"[index] 种子分类导入失败（不影响建索引）：{type(_e).__name__}: {_e}", flush=True)

    stats = {"documents": 0, "chunks": 0, "pages": 0, "pdf_fail": 0, "pdf_missing": 0,
             # v1.47.0（B2-06）：页覆盖可观测（兜底触发篇数 / 仍缺页数 / 兜底补页数）
             "fallback_docs": 0, "partial_pages": 0, "fallback_pages": 0,
             "warnings": [], "started": time.strftime("%Y-%m-%dT%H:%M:%S")}

    docs = list(F.iter_documents(settings))
    if limit:
        docs = docs[:limit]

    # --- 1) 文档行 + 纯文本块（note/meta/survey）---
    for domain, pdir, meta in docs:
        pid = str(meta.get("id") or pdir.name)
        did = F.doc_id(domain, pid)
        note_path = pdir / "note.md"
        note_text = note_path.read_text(encoding="utf-8", errors="replace") if note_path.exists() else ""
        pdf = F.pdf_path(settings, domain, pid, meta)
        # v1.47.0（B2-01）：doc_type/meta_status 跟着 meta 一起进 documents 行
        # （`index build --rebuild` 重建后必须把类型值**恢复**回来，不能让列空着）
        _upsert_document_row(conn, (
            did, domain, pid, _md5(pdir / "meta.json"), "native", str(pdir),
            meta.get("title", ""), json.dumps(meta.get("authors") or [], ensure_ascii=False),
            _year(meta), meta.get("venue", ""), meta.get("doi", ""), meta.get("arxiv", ""),
            meta.get("bibkey", ""), meta.get("status", ""),
            json.dumps(meta.get("tags") or [], ensure_ascii=False), meta.get("added", ""),
            1 if pdf else 0, 1 if note_text else 0,
            json.dumps(meta, ensure_ascii=False),
            str(pdf) if pdf else "", str(note_path) if note_path.exists() else "", store.now(),
        ), meta)
        stats["documents"] += 1

        # 笔记（去 frontmatter）
        body = _strip_frontmatter(note_text)
        for c in chunk_plain(body, "note", "note_llm"):
            _insert_chunk(conn, did, str(note_path), c)
            stats["chunks"] += 1

        # 元数据块（保证标题/作者/DOI 可被检索命中）
        meta_line = " | ".join(filter(None, [
            meta.get("title", ""),
            ", ".join(meta.get("authors") or []) if isinstance(meta.get("authors"), list) else str(meta.get("authors") or ""),
            meta.get("venue", ""), str(meta.get("year") or ""), meta.get("doi", ""), meta.get("arxiv", "")]))
        if meta_line.strip():
            for c in chunk_plain(meta_line, "meta", "meta"):
                _insert_chunk(conn, did, str(pdir / "meta.json"), c)
                stats["chunks"] += 1

    conn.commit()

    # --- 2) 综述正文入索引（可被问答引用）---
    for md in sorted(settings.surveys_dir.glob("*.md")) if settings.surveys_dir.is_dir() else []:
        text = _strip_frontmatter(md.read_text(encoding="utf-8", errors="replace"))
        for c in chunk_plain(text, "survey", "survey", heading=md.stem):
            _insert_chunk(conn, f"survey/{md.stem}", str(md), c)
            stats["chunks"] += 1
    conn.commit()

    # --- 3) PDF：多进程抽取 → 主进程写库 ---
    if with_pdf:
        done_ids: set[str] = set()
        if resume:
            done_ids = {r[0] for r in conn.execute(
                "SELECT DISTINCT doc_id FROM page_layout").fetchall()}
            stats["resumed"] = len(done_ids)
        todo = [(F.doc_id(d, str(m.get("id") or p.name)), m, F.pdf_path(settings, d, str(m.get("id") or p.name), m))
                for d, p, m in docs]
        todo = [t for t in todo if t[0] not in done_ids]
        todo = [(did, m, p) for did, m, p in todo if p is not None]
        stats["pdf_missing"] = sum(1 for d, m, p in todo if p is None)
        jobs = [(did, str(p)) for did, _m, p in todo if p is not None]
        if progress:
            progress(0, len(jobs))
        done = 0
        with ProcessPoolExecutor(max_workers=max(1, workers),
                                 mp_context=_mp_context()) as ex:
            # v1.47.0（B2-06）：抽取后**校验页覆盖**；覆盖不足才走 pypdfium2/OCR 兜底
            # （正常 PDF 的 `pages` 与旧 `extract_pdf()` 逐字节一致，只是多了 `coverage`）。
            futs = {ex.submit(extract_pdf_with_fallback, path, pdf_timeout): (did, path)
                    for did, path in jobs}
            for fut in as_completed(futs):
                did, path = futs[fut]
                done += 1
                try:
                    res = fut.result()
                except Exception as e:
                    stats["pdf_fail"] += 1
                    stats["warnings"].append(f"{did}: 抽取异常 {type(e).__name__}: {str(e)[:160]}")
                    if progress:
                        progress(done, len(jobs))
                    continue
                # B2-06：OCR 兜底在主进程做（子进程不碰 LLM）；受单篇 120 s 预算约束。
                _cov = res.get("coverage") or {}
                if with_ocr and _cov.get("partial_pages"):
                    try:
                        res = fill_ocr_pages(settings, did, path, res)
                    except Exception as e:                     # noqa: BLE001
                        res.setdefault("warnings", []).append(
                            f"OCR 补页异常: {type(e).__name__}: {e}")
                    _cov = res.get("coverage") or _cov
                if not res["pages"]:
                    stats["pdf_fail"] += 1
                    stats["warnings"].append(f"{did}: " + "; ".join(res["warnings"])[:200])
                else:
                    for pdata in res["pages"]:
                        _write_page(conn, did, pdata)
                        stats["pages"] += 1
                        for c in chunk_lines(pdata["lines"]):
                            c.update({"kind": "pdf", "source_type": "pdf", "page": pdata["page"]})
                            _insert_chunk(conn, did, path, c)
                            stats["chunks"] += 1
                # B2-06：覆盖统计落 `documents` 新列（失败也写 —— 不许静默）
                if _cov:
                    write_page_coverage(conn, did, _cov)
                    if _cov.get("triggered"):
                        stats["fallback_docs"] += 1
                        stats["fallback_pages"] += int(
                            (_cov.get("sources") or {}).get("pdfium") or 0) + int(
                            (_cov.get("sources") or {}).get("ocr") or 0)
                    if _cov.get("partial_pages"):
                        stats["partial_pages"] += len(_cov["partial_pages"])
                        stats["warnings"].append(
                            f"{did}: 页覆盖仍不足 {_cov.get('pages_indexed')}/"
                            f"{_cov.get('pages_total')}（partial="
                            f"{sorted(_cov['partial_pages'])[:10]}）")
                # v1.47.0（B1-01）：**每篇提交一次**。旧实现每 20 篇才 commit，而写锁从
                # 本篇第一条 INSERT 就一直持有到那次 commit —— 中间主进程在 `as_completed`
                # 里等下一篇抽取，等于"抽取期间持锁"（与 `index_document` 同一个病灶，
                # 只是批量版）。按篇提交后写锁只覆盖单篇的纯 DB 写入（毫秒级）；
                # WAL + synchronous=NORMAL 下多几次 commit 的代价可忽略。
                conn.commit()
                if done % 20 == 0:
                    if progress:
                        progress(done, len(jobs))
                    else:
                        print(f"  [{time.strftime('%H:%M:%S')}] {done}/{len(jobs)} 篇  "
                              f"pages={stats['pages']} chunks={stats['chunks']}", flush=True)
        conn.commit()

    if rebuild:
        store.fts_rebuild(conn)          # 全量重建：整表回填最快
    else:
        store.fts_repair(conn)           # 增量：只补缺失行（触发器已同步新增）
    store.set_setting(conn, "index_built_at", store.now())
    store.set_setting(conn, "index_stats", {k: v for k, v in stats.items() if k != "warnings"})
    conn.commit()
    conn.close()
    stats["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return stats


LAYOUT_VERSION = 27     # v1.53.0：题注切分/图卡绑定/表格/公式/TOC 机制升级；旧版面缓存全部重抽
# v1.53.0 旧值：26     # ⚠ 第四十五轮实测：把这里 25→26 会让**全库按当前代码重抽**，
                        # 而那批代码里含着第 44 轮没被应用过的行抽取改动 —— 黄金 200 页 A/B
                        # 因此出现 2 页 `fragment_start` 退化（`2605.00555 p1`、`2609.22743 p1`，
                        # 与 B 族开关无关：两臂都复现）。所以**本版不升 lv**，
                        # B 族的候选化留到"专门一轮重抽 + 定点修那两页"时再启用。
                        # 26（暂缓）=25 + 栏缝候选化/越界不短路/窄带走廊（开关内）
                        #    ⚠ 页面的 cols 结果缓存在 `page_layout.cols_json` 里，
                        #    所以**改栏判定必须升这里**，否则读到的还是旧 cols（第四十五轮踩过）。
                        # 25=24 + 栏缝改「词覆盖走廊」判据（与行怎么聚无关）+ 窄缝切分 + 图内小字离栏
                        # 24=23 + 正文区滑动窗栏缝；每次改**行抽取**都必须 +1，否则全库停在旧行
                        # 23=22 + 行字号取下中位数；每次改**行抽取**都必须 +1，否则全库停在旧行
                        # 22=通栏行整行归属+大字号行缝阈值随字号缩放；21=词级栏缝；20=四证据；18=丢弃旋转词


def _lv_now() -> int:
    """当前应写入的版面版本号（第四十五轮）。

    `LAYOUT_VERSION` 是"算法版本"，而 A/B 需要"同一批页分别用不同开关重抽"。
    只让读者侧看到 `+offset` 是不够的：`_write_page` 必须写**同一个**号，
    否则重抽后仍是旧号 ⇒ 每次读都判定"落后"⇒ 每次重新抽取（既慢又可能抖动）。
    """
    try:
        import os as _os
        off = int(str(_os.environ.get("ZJNOTE_LAYOUT_AB") or "0").strip() or 0)
    except Exception:
        off = 0
    return LAYOUT_VERSION + max(0, off)


# v1.47.0（B1-01）：抽取失败**不许静默**（B2-06 会把"页覆盖不足"升级成门禁，这里先给
# 一个进程内可读的计数器 + 一行日志，导入侧/门禁/测试都能观测到）。键 = doc_id。
EXTRACT_FAILURES: dict[str, int] = {}


def _record_extract_failure(doc_id: str) -> None:
    EXTRACT_FAILURES[doc_id] = EXTRACT_FAILURES.get(doc_id, 0) + 1
    print(f"[index] 抽取失败（旧块保留、不删不改）：{doc_id}", flush=True)


def _write_page(conn: sqlite3.Connection, did: str, pdata: dict) -> None:
    lines = pdata["lines"]
    cols = pdata.get("cols") or {"kind": "one", "bands": [{"i": 0, "x0": 0.0, "x1": 1.0}]}
    conn.execute(
        "INSERT OR REPLACE INTO page_layout(doc_id, page, width, height, lines_json,"
        " cols_json, built_at, lv) VALUES(?,?,?,?,?,?,?,?)",
        (did, pdata["page"], pdata["width"], pdata["height"],
         json.dumps(lines, ensure_ascii=False, separators=(",", ":")),
         json.dumps(cols, ensure_ascii=False, separators=(",", ":")), store.now(),
         _lv_now()))


def _insert_chunk(conn: sqlite3.Connection, did: str, source_path: str, c: dict) -> None:
    cid = _chunk_id(did, c.get("kind"), c.get("page", 0), c["char_start"], c["char_end"],
                    (c["text"] or "")[:64])
    conn.execute(
        "INSERT OR REPLACE INTO chunks(chunk_id, doc_id, source_path, page, char_start, char_end,"
        " kind, source_type, heading, text) VALUES(?,?,?,?,?,?,?,?,?,?)",
        (cid, did, source_path, int(c.get("page") or 0), int(c["char_start"]), int(c["char_end"]),
         c.get("kind", ""), c.get("source_type", ""), c.get("heading"), c["text"]))


def _md5(p: Path) -> str:
    try:
        return hashlib.md5(p.read_bytes()).hexdigest()
    except OSError:
        return ""


def _year(meta: dict) -> int | None:
    y = meta.get("year")
    try:
        y = int(str(y)[:4])
        return y if 1900 < y < 2100 else None
    except Exception:
        return None


FM_RE = re.compile(r"^---\s*\n.*?\n---\s*\n?", re.S)


def _strip_frontmatter(text: str) -> str:
    return FM_RE.sub("", text or "", count=1)


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------

def ensure_document_row(settings: Settings, doc_id: str, *, conn=None) -> bool:
    """确保 `documents` 里有这一行（按 `meta.json` + 文件现实重写）。幂等。

    v1.20.0（R19-③）：单篇导入/新论文落盘后必须能立刻被文献池、分类、切片看到，
    不能等下一次全库 build()。

    v1.47.1（第四十九轮 B1-12）：事务边界归**建连接的人**。`own=True`（本函数自开连接）
    仍在返回前 `commit()`（否则单篇刷行会随 close 回滚）；`conn` 由调用方传入时**不提交**
    —— 旧实现在共享连接上也 `commit()`，等于替调用方提前提交半截事务（调用方后续若失败
    `rollback()` 也撤不回这一行），与"谁开连接谁定事务边界"口径冲突。共享调用方
    （`index_document`）自己会在需要时提交。
    """
    own = conn is None
    conn = conn or store.connect(settings)
    try:
        domain, pid = F.split_doc_id(doc_id)
        pdir = F.paper_dir(settings, domain, pid)
        mp = pdir / "meta.json"
        if not mp.exists():
            return False
        meta = F.load_json(mp, {}) or {}
        if not meta:
            return False
        note_path = pdir / "note.md"
        note_text = note_path.read_text(encoding="utf-8", errors="replace") if note_path.exists() else ""
        pdf = F.pdf_path(settings, domain, pid, meta)
        # v1.47.0（B2-01）：doc_type/meta_status 从 meta.json 恢复（rebuild 后也成立）
        _upsert_document_row(conn, (
            doc_id, domain, pid, _md5(mp), "native", str(pdir),
            meta.get("title", ""), json.dumps(meta.get("authors") or [], ensure_ascii=False),
            _year(meta), meta.get("venue", ""), meta.get("doi", ""), meta.get("arxiv", ""),
            meta.get("bibkey", ""), meta.get("status", ""),
            json.dumps(meta.get("tags") or [], ensure_ascii=False), meta.get("added", ""),
            1 if pdf else 0, 1 if note_text else 0,
            json.dumps(meta, ensure_ascii=False),
            str(pdf) if pdf else "", str(note_path) if note_path.exists() else "", store.now(),
        ), meta)
        # v1.47.1（B1-12）：只在本函数自开连接时提交；共享连接把事务边界留给调用方
        # （见 docstring；`index_document` 的 own=True 分支会在返回前提交自己的写入）。
        if own:
            conn.commit()
        return True
    finally:
        if own:
            conn.close()


def index_document(settings: Settings, doc_id: str, *, conn=None, with_pdf: bool = False) -> int:
    """只重建单篇的 note/meta 块（生成/修改笔记后调用）。

    为什么需要：整库 build() 要扫 1405 篇，单篇笔记更新却只需几毫秒；
    批量生成笔记时若每次都整库重建，会把"1 分钟 30 篇"变成"1 小时 30 篇"。

    v1.47.0（第四十九轮 B1-01）：**PDF 抽取移出写事务**。
    旧顺序是 `DELETE FROM chunks`（隐式 BEGIN → 拿 SQLite 写锁）→ `extract_pdf()`（上限
    120 s）→ 最后才 `commit()`，于是写锁被持有整段抽取时间（实测 72 页 8.0–9.7 s；
    真库/9p 更长）。同期任何写（`jobs.submit/progress`、启动期 migrate/mark_interrupted、
    翻译侧落库）都只能排队，实测「导入中 POST /api/v1/import = 9.9 s」、真库 2 次
    `database is locked`（见 `.work/r49/analysis/import-ux-startup.md` §1）。
    现在拆成两段：① 抽取（零写事务，不占锁）；② 连接 + DELETE/INSERT + commit（毫秒级）。
    四条分支（v1.47.1 按 lead 审查补全，避免"功能不损失"被破坏）：
      ① `with_pdf=False`：只刷新 note/meta 块（+ `documents` 行）——**自开连接（`own=True`）
         在返回前提交**；调用方传入 `conn` 时不提交（事务边界归调用方）；
      ② `with_pdf=True` 且**没有 PDF 文件**：同样刷新 note/meta 块**并提交**（旧实现在
         own 连接下漏了 commit，等于白写；这里按"功能不损失"补齐）；
      ③ `with_pdf=True`、有 PDF、抽取成功：note/meta + 页/块一起短事务提交；
      ④ `with_pdf=True`、有 PDF、抽取失败（空 pages）：**只补 `documents` 行 + 覆盖字段**，
         chunks / page_layout 一律不动（旧块原样保留），并记 `EXTRACT_FAILURES` + 打印一行
         日志（不静默）。v1.47.0（B2-06）起同时写 `documents` 的页覆盖字段
         （`pages_total/pages_indexed/partial_pages`），`qa tasks` W87 可见。
    **提交口径（v1.47.1 / 第四十九轮 B1-12 修）**：`own=True`（本函数自开连接）时，**每条
    返回路径**（含分支④的 `return 0`）都会在关闭前 `commit()`——B1-01 拆分事务时沿用了
    旧口径"分支①不提交、靠调用方提交"，但 `notes_gen`/`note_fix` 这两个现网调用方传的是
    `conn=None`，于是 note/meta 块在函数返回后就随 `close()` 回滚，**从未落库**
    （`.work/r50/analysis/b1-backend.md` §5 实测）。反过来，`conn` 由调用方传入时**占用共享
    事务的连接不归本函数收尾**：分支①（`with_pdf=False`）**不提交**，`metadata.backfill`
    等调用方自己 `conn.commit()`，一次回填仍是一个事务；分支②③在 `with_pdf=True` 时的
    提交点维持 B1-01 语义不变（现网无共享连接 + `with_pdf=True` 的调用者）。
    """
    # ---------------------------------------------------------------- ① 抽取
    # 这一段**不持有任何 SQLite 写事务**（连连接都还没开）：最长 120 s，期间不挡任何写。
    domain, pid = F.split_doc_id(doc_id)
    pdir = F.paper_dir(settings, domain, pid)
    meta = F.load_json(pdir / "meta.json", {}) or {}
    if not meta:
        return 0
    pdf = F.pdf_path(settings, domain, pid, meta) if with_pdf else None
    pages: list[dict] = []
    extract_failed = False
    coverage: dict = {}
    if with_pdf and pdf is not None:
        # 分支②（`pdf is None`）不进这里：没有 PDF 文件 ≠ 抽取失败，note/meta 照常刷新。
        # v1.47.0（B2-06）：走"抽取 + 页覆盖校验 + 兜底（pdfium 文本层/OCR）"统一入口；
        # 覆盖 100% 的文档 `pages` 与旧 `extract_pdf()` 逐字节一致。
        _ext = extract_for_index(settings, doc_id, str(pdf))
        pages = _ext["pages"]
        coverage = _ext.get("coverage") or {}
        extract_failed = not pages

    # ---------------------------------------------------------------- ② 短事务写入
    own = conn is None
    conn = conn or store.connect(settings)
    try:
        # v1.20.0（R19-③）：**补写 `documents` 行**。
        # 旧实现只有全库 build() 会写 documents；单篇导入走 index_document →
        # 文件与块都进库了，但 `documents` 里没有这一行 → 文献池看不到、分类写不进、
        # 切片与综述提案也拿不到新论文（实测导入 2505.19409 后查不到该 doc_id）。
        ensure_document_row(settings, doc_id, conn=conn)
        if extract_failed:
            # 分支④：抽取失败 → 不删旧块（documents 行已在上面补写）。
            # B2-06：失败也把覆盖字段写下去，`qa tasks` W87 与界面都看得见（不静默）。
            _record_extract_failure(doc_id)
            write_page_coverage(conn, doc_id, coverage)
            # v1.47.1（B1-12）：旧代码在这里**直接 return**，自开连接下覆盖字段随 `close()`
            # 回滚 ⇒ "失败也可见"实际看不到。自开连接返回前必须提交；共享连接交给调用方。
            if own:
                conn.commit()
            return 0
        conn.execute("DELETE FROM chunks WHERE doc_id=? AND source_type IN ('note_llm','meta')",
                     (doc_id,))
        n = 0
        note_path = pdir / "note.md"
        if note_path.exists():
            body = _strip_frontmatter(note_path.read_text(encoding="utf-8", errors="replace"))
            for c in chunk_plain(body, "note", "note_llm"):
                _insert_chunk(conn, doc_id, str(note_path), c)
                n += 1
        meta_line = " | ".join(filter(None, [
            meta.get("title", ""),
            ", ".join(meta.get("authors") or []) if isinstance(meta.get("authors"), list)
            else str(meta.get("authors") or ""),
            meta.get("venue", ""), str(meta.get("year") or ""), meta.get("doi", ""),
            meta.get("arxiv", "")]))
        if meta_line.strip():
            for c in chunk_plain(meta_line, "meta", "meta"):
                _insert_chunk(conn, doc_id, str(pdir / "meta.json"), c)
                n += 1
        if pdf is not None:
            pdf_s = str(pdf)
            for pdata in pages:
                _write_page(conn, doc_id, pdata)
                for c in chunk_lines(pdata["lines"]):
                    c.update({"kind": "pdf", "source_type": "pdf", "page": pdata["page"]})
                    _insert_chunk(conn, doc_id, pdf_s, c)
                    n += 1
            # B2-06：页覆盖统计（documents 只增列；partial_pages = 仍没救回来的页号）
            write_page_coverage(conn, doc_id, coverage)
        if with_pdf or own:
            # 分支②③维持 B1-01 语义：`with_pdf=True` 一律提交（分支②"没有 PDF 也要把
            # note/meta 刷新落库"）。分支①（with_pdf=False）的提交只看连接归属：
            #   · `own=True`（本函数自开连接）→ 提交。旧口径"函数不提交"是给共享连接设计的，
            #     但 `notes_gen`/`note_fix` 传的是 `conn=None` 且自己不提交 ⇒ note/meta 块
            #     从未落库（B1-12 修的就是这个）；本函数开的连接只能本函数负责收尾。
            #   · 共享连接（调用方传入 `conn`）→ **不提交**，事务边界归调用方（一次回填、
            #     一批编辑共享同一事务，调用方决定何时 commit/rollback）。
            conn.commit()
        return n
    finally:
        if own:
            conn.close()


def reflow_pages(settings: Settings, doc_id: str, pages: list[int] | None = None,
                 *, conn: sqlite3.Connection | None = None) -> dict:
    """**按需重抽**某篇（或指定页）的行/栏结构，覆盖 `page_layout`（不动 chunks / 向量）。

    为什么需要：行聚类口径变了（v1.13.0 T9 的容差修复）以后，重建全库要几小时，
    但真正被阅读的是少数页。这个入口只对给定页跑 `_page_layout` 并写回，秒级完成，
    使"老库 + 新口径"可以在少量页面上先对齐。
    """
    from labs_core import files as F
    from labs_core import store as _store
    own = conn is None
    conn = conn or _store.connect(settings)
    try:
        domain, pid = F.split_doc_id(doc_id)
        pdf = F.pdf_path(settings, domain, pid)
        if not pdf:
            return {"doc": doc_id, "error": "没有 PDF"}
        res = extract_pdf(str(pdf))
        want = set(pages or [])
        done = []
        for pdata in res["pages"]:
            if want and int(pdata["page"]) not in want:
                continue
            _write_page(conn, doc_id, pdata)
            done.append(int(pdata["page"]))
        conn.commit()
        return {"doc": doc_id, "pdf": str(pdf), "pages": done, "lv": LAYOUT_VERSION}
    finally:
        if own:
            conn.close()


class _FitzPage:
    """把 fitz 的页面冒充成 pdfplumber 的 page（**只**实现 `_page_layout` 用到的那点接口）。

    `_page_layout()` 需要：`page.extract_words(**kw)`（每项含 text/x0/x1/top/bottom/size/
    fontname/upright）与 `page.width/height`。用它就能让**同一套栏判定/聚行逻辑**吃 fitz 的词框，
    不必为兜底路径复制一份版面算法（复制就会两套口径打架）。
    """

    def __init__(self, width: float, height: float, words: list[tuple]):
        self.width, self.height = float(width or 1.0), float(height or 1.0)
        self._words = words or []

    def extract_words(self, **_kw) -> list[dict]:
        return [{"text": t, "x0": x0, "x1": x1, "top": y0, "bottom": y1,
                 "size": 0.0, "fontname": "", "upright": True}
                for x0, y0, x1, y1, t in self._words]


def _extract_pages_fitz(pdf_path: str) -> dict:
    """fitz 兜底抽取：仅当 pdfplumber 超时/零页时调用（AGPL 走 `pdfsrc` 单点）。"""
    from labs_reading import pdfsrc
    try:
        if not pdfsrc.fitz_available():
            return {"pages": [], "warnings": ["fitz 不可用，无法兜底"]}
        raw = pdfsrc.fitz_word_pages(pdf_path)
    except Exception as e:                                     # noqa: BLE001
        return {"pages": [], "warnings": [f"fitz 兜底失败: {type(e).__name__}: {e}"]}
    pages, warnings = [], []
    for item in raw:
        try:
            lines, cols = _page_layout(_FitzPage(item["width"], item["height"], item["words"]))
        except Exception as e:                                 # noqa: BLE001
            warnings.append(f"p{item['page']} 兜底布局失败: {type(e).__name__}")
            lines, cols = [], {"kind": "one", "gutter": 0.0,
                               "bands": [{"i": 0, "x0": 0.0, "x1": 1.0}]}
        pages.append({"page": item["page"], "width": round(item["width"], 2),
                      "height": round(item["height"], 2), "lines": lines, "cols": cols})
    return {"pages": pages, "warnings": warnings}


def _fitz_fallback(pdf_path: str, why: str) -> dict:
    """pdfplumber 失败/超时/零页时的兜底（第四十三轮：把"病理 PDF"从版本落后里救出来）。

    只在失败路径调用，正常文档一行都不走；实测这批 3 页 slides：pdfplumber >120 s（被 kill），
    fitz 兜底 **< 2 s**、每页 3 000–4 500 字符 —— 既升了版面版本，也是纯正向的性能变化。
    """
    got = _extract_pages_fitz(pdf_path)
    pages = got.get("pages") or []
    warns = [f"fitz-fallback：{why}"] + list(got.get("warnings") or [])
    if not pages:
        return {"pages": [], "warnings": warns}
    return {"pages": pages, "warnings": warns}


# ---------------------------------------------------------------------------
# 页覆盖校验 + 兜底链（v1.47.0 / 第四十九轮 B2-06，机制卡 MC-02）
# ---------------------------------------------------------------------------
# 病灶（真库实测，`.work/r50/analysis/b2-pagecover.md`）：
#   `unclassified/e7-94…66a234`（CNKI 学位论文）**实际 88 页**，pdfplumber 只枚举出
#   **28 页**，而且这 28 页的文本层**全是空的**（字体描述符损坏）。旧实现
#   `extract_pdf()` 的兜底只判"零页"（`len(pages)==0`），于是 60 页内容**静默**不进
#   chunks/page_layout —— 检索永远检索不到，界面上也看不出少了东西。
# 修法（三步，正常路径**一行不走**）：
#   ① 抽完先校验：对比 pypdfium2/PyPDF 读到的**真实页数**，算"有文本的页数/总页数"；
#      覆盖 < 98% 或页码不连续（缺页/重号/越界）→ 判定"抽取不可信" → 进入兜底；
#   ② 兜底链（许可干净，不含 AGPL/fitz）：
#      pdfplumber 失败页 → **pypdfium2 文本层**（同一套 `_page_layout` 聚行，不复制算法）
#      → **渲染页 + OCR**（复用 reading 的 `figure_ocr` 视觉路由/预算；测试用 FakeOCR）
#      → 仍失败则写 `partial_pages` 并**显式告警**（日志 + `documents` 覆盖字段）；
#   ③ 可观测：`documents.pages_total/pages_indexed/partial_pages`（只增字段、不改旧列）
#      + `qa tasks` 的"全库页覆盖"门（W87）。
# 红线：覆盖 100% 时 `pages` 与 `extract_pdf()` **逐字节一致**（测试钉住），且不触发兜底。

COVERAGE_MIN = 0.98            # 低于这个"有文本页/总页"比例 ⇒ 抽取不可信，进兜底
FALLBACK_DEADLINE_S = 120.0    # 单篇兜底墙钟上限（秒）；超限的页记 partial_pages，不静默
_OCR_PAGE_MAX_TOKENS = 4096    # 整页 OCR 输出预算（复用 figure_ocr 视觉路由，不改其上限）
_BLANK_STD = 2.0               # 渲染灰度标准差 < 2 ⇒ 白页（实测本案 p3/p88: std 0.49/0.55）
_ONE_COLS = {"kind": "one", "gutter": 0.0, "bands": [{"i": 0, "x0": 0.0, "x1": 1.0}]}

# 测试/调用方可以覆盖整页 OCR 实现（签名 `(settings, doc_id, page, png) -> str`）；
# 传 None 时用默认的"复用 reading figure_ocr 路由"实现。**测试绝不调真模型**。
OCR_PAGE = None


class _PdfiumPage:
    """把 pypdfium2 的页（词块）冒充成 pdfplumber 的 page，喂同一套 `_page_layout`。

    只实现 `_page_layout` 用到的 `extract_words(**kw)` 与 `width/height`；这样
    兜底页的栏判定/聚行/去粘连与正常路径**完全同源**（不复制算法 = 不会两套口径打架）。
    """

    def __init__(self, width: float, height: float, words: list[dict]):
        self.width = float(width or 1.0) or 1.0
        self.height = float(height or 1.0) or 1.0
        self._words = words or []

    def extract_words(self, **_kw) -> list[dict]:
        return self._words


def _page_has_text(pdata: dict) -> bool:
    """该页有没有**可检索文本**（空行/纯空白不算）。"""
    for line in (pdata or {}).get("lines") or []:
        if str(line.get("t") or "").strip():
            return True
    return False


def _page_from_pdfium(item: dict) -> dict | None:
    """把 `pdfsrc.pdfium_text_pages()` 的一页变成 page_layout 同形的页数据。"""
    words = item.get("words") or []
    if not words:
        return None
    try:
        lines, cols = _page_layout(_PdfiumPage(item["width"], item["height"], words))
    except Exception as e:                                     # noqa: BLE001
        lines, cols = [], _ONE_COLS
        (item.setdefault("warnings", [])).append(f"p{item.get('page')} 兜底聚行失败: {type(e).__name__}")
    if not any(str(l.get("t") or "").strip() for l in lines):
        return None
    return {"page": int(item["page"]), "width": round(float(item["width"]), 2),
            "height": round(float(item["height"]), 2), "lines": lines,
            "cols": cols, "source": "pdfium"}


def _blank_page(pno: int, width: float = 0.0, height: float = 0.0) -> dict:
    return {"page": int(pno), "width": round(float(width or 0), 2),
            "height": round(float(height or 0), 2), "lines": [], "cols": dict(_ONE_COLS),
            "source": "blank"}


def _ocr_page_to_pdata(pno: int, text: str, width: float = 0.0, height: float = 0.0) -> dict:
    """把 OCR 出来的整页文字变成"行"（按 OCR 行切，bbox 用整行近似）。

    为什么可以近似：这些页**没有文本层**（图像型），本来就没有字形坐标可用；
    `chunk_lines` 只吃 `t/cs/ce/n`，高亮框退化为整行宽是诚实的（不会假装精确）。
    """
    rows = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    lines: list[dict] = []
    cur = 0
    n = len(rows)
    for i, t in enumerate(rows):
        cs = cur
        ce = cs + len(t)
        cur = ce + 1
        lines.append({"n": i, "cs": cs, "ce": ce, "x0": 0.0, "x1": 1.0,
                      "y0": round(i / max(1, n), 4), "y1": round((i + 1) / max(1, n), 4),
                      "t": t, "size": 0.0, "c": -1})
    return {"page": int(pno), "width": round(float(width or 0), 2),
            "height": round(float(height or 0), 2), "lines": lines, "cols": dict(_ONE_COLS),
            "source": "ocr"}


def _page_count_of(pdf_path: str) -> int | None:
    """读 PDF 真实页数（pypdfium2 优先），读不到 → None。"""
    try:
        from labs_reading import pdfsrc
        return pdfsrc.pdf_page_count(pdf_path)
    except Exception:                                          # noqa: BLE001
        return None


def extract_pdf_with_fallback(pdf_path: str, timeout: int = _PDF_TIMEOUT, *,
                              ocr=None, deadline_s: float = FALLBACK_DEADLINE_S) -> dict:
    """抽取 PDF 并**校验页覆盖**；覆盖不足才走兜底链。返回旧结构 + `coverage`。

    - 覆盖 100%（正常 PDF）：`pages`/`warnings` 与 `extract_pdf()` **完全一致**，
      `coverage.triggered=False` —— 这是"不改变正常路径抽取结果"的硬保证；
    - `ocr`：`(page, png_bytes) -> str`；给了就在本函数内跑"渲染 + OCR"，
      不给则把 OCR 留给调用方（`build` 的子进程不碰 LLM，主进程再补）。
    """
    t0 = time.time()
    raw = extract_pdf(pdf_path, timeout=timeout)
    pages = list(raw.get("pages") or [])
    warnings = list(raw.get("warnings") or [])
    total = _page_count_of(pdf_path)
    cov: dict = {
        "pages_total": int(total or 0), "pages_indexed": 0, "partial_pages": [],
        "blank_pages": [], "sources": {}, "triggered": False, "fallback_reason": "",
        "extract_failed": False, "elapsed_s": 0.0, "budget_hit": False,
        "deadline_s": float(deadline_s or 0),
    }

    # 页数读不到：无法校验 → 保留旧行为，但把"无法校验"显式写进 coverage/日志。
    if not total:
        cov["pages_indexed"] = len(pages)
        cov["sources"] = {"pdfplumber": len(pages)}
        cov["fallback_reason"] = "无法读取总页数（跳过覆盖校验）"
        if not pages:
            cov["extract_failed"] = True
            warnings.append("抽取失败：PDF 打不开/零页，且读不到总页数")
            _record_extract_failure(str(pdf_path))
        cov["elapsed_s"] = round(time.time() - t0, 3)
        return dict(raw, pages=pages, warnings=warnings, coverage=cov)

    by_pno: dict[int, dict] = {}
    for p in pages:
        try:
            pno = int(p.get("page") or 0)
        except (TypeError, ValueError):
            continue
        if 1 <= pno <= total:
            by_pno[pno] = p
    contiguous = set(by_pno) == set(range(1, total + 1))
    text_n = sum(1 for p in by_pno.values() if _page_has_text(p))
    ratio = text_n / total if total else 0.0
    cov["pages_indexed"] = text_n
    cov["sources"] = {"pdfplumber": text_n}
    cov["text_ratio"] = round(ratio, 4)

    if contiguous and ratio >= COVERAGE_MIN:
        cov["elapsed_s"] = round(time.time() - t0, 3)
        return dict(raw, coverage=cov)          # 正常路径：pages 原样返回，绝不改动

    # ---------------- 兜底链 ----------------
    cov["triggered"] = True
    cov["fallback_reason"] = ("页码不连续（缺页/重号/越界）" if not contiguous
                              else f"文本覆盖 {ratio:.1%} < {COVERAGE_MIN:.0%}")
    deadline = (t0 + float(deadline_s)) if deadline_s else None
    final: dict[int, dict] = {pno: p for pno, p in by_pno.items() if _page_has_text(p)}
    sizes: dict[int, tuple[float, float]] = {}
    for pno, p in by_pno.items():
        sizes[pno] = (float(p.get("width") or 0), float(p.get("height") or 0))

    # ① pypdfium2 文本层（一次 open，只取还缺的页）
    need = [pno for pno in range(1, total + 1) if pno not in final]
    if need:
        try:
            from labs_reading import pdfsrc
            if pdfsrc.pdfium_available():
                for item in pdfsrc.pdfium_text_pages(pdf_path, pages=need):
                    sizes[int(item["page"])] = (float(item["width"]), float(item["height"]))
                    pdata = _page_from_pdfium(item)
                    if pdata is not None:
                        final[int(pdata["page"])] = pdata
                    warnings.extend(item.get("warnings") or [])
        except Exception as e:                                 # noqa: BLE001
            warnings.append(f"pypdfium2 文本层兜底失败: {type(e).__name__}: {e}")

    # ② 渲染判白 + 渲染 + OCR（只处理仍未覆盖的页）
    remaining = [pno for pno in range(1, total + 1) if pno not in final]
    partial: list[int] = []
    blanks: list[int] = []
    for pno in remaining:
        if deadline is not None and time.time() > deadline:
            cov["budget_hit"] = True
            partial.append(pno)
            warnings.append(f"p{pno}: 兜底预算耗尽（>{deadline_s:.0f}s）")
            continue
        img = None
        try:
            from labs_reading import pdfsrc
            img = pdfsrc.pdfium_render_page(pdf_path, pno, scale=1.0)
        except Exception as e:                                 # noqa: BLE001
            warnings.append(f"p{pno}: 渲染失败 {type(e).__name__}: {e}")
        if not img:
            partial.append(pno)
            continue
        sizes.setdefault(pno, (0.0, 0.0))
        if float(img.get("gray_std") or 0) < _BLANK_STD:
            final[pno] = _blank_page(pno, *sizes[pno])
            blanks.append(pno)
            continue
        if ocr is None:
            partial.append(pno)                     # OCR 交给调用方（主进程）补
            continue
        try:
            if deadline is not None and time.time() > deadline:
                cov["budget_hit"] = True
                partial.append(pno)
                continue
            png = img.get("png") or b""
            hi = pdfsrc.pdfium_render_page(pdf_path, pno, scale=2.0) if png else None
            if hi and hi.get("png"):
                png = hi["png"]
            txt = ocr(pno, png)
        except Exception as e:                                 # noqa: BLE001
            warnings.append(f"p{pno}: OCR 失败 {type(e).__name__}: {str(e)[:120]}")
            partial.append(pno)
            continue
        if str(txt or "").strip():
            final[pno] = _ocr_page_to_pdata(pno, txt, *sizes[pno])
        else:
            partial.append(pno)

    pages_out = [final[pno] for pno in sorted(final)]
    indexed = len(pages_out)
    cov["pages_indexed"] = indexed
    cov["blank_pages"] = sorted(blanks)
    cov["partial_pages"] = sorted(partial)
    cov["sources"] = {
        "pdfplumber": sum(1 for p in pages_out if p.get("source") is None),
        "pdfium": sum(1 for p in pages_out if p.get("source") == "pdfium"),
        "ocr": sum(1 for p in pages_out if p.get("source") == "ocr"),
        "blank": len(blanks),
    }
    cov["final_ratio"] = round(indexed / total, 4) if total else 0.0
    cov["elapsed_s"] = round(time.time() - t0, 3)
    print(f"[index] 页覆盖兜底（{cov['fallback_reason']}）：{pdf_path} "
          f"{text_n}/{total} → {indexed}/{total}"
          f"（pdfium {cov['sources']['pdfium']}/OCR {cov['sources']['ocr']}/白页 {len(blanks)}），"
          f"部分失败 {len(partial)} 页，耗时 {cov['elapsed_s']:.1f}s", flush=True)
    if partial:
        print(f"[index] 页覆盖仍不足：{pdf_path} 缺页 {sorted(partial)[:20]}"
              f"{' …' if len(partial) > 20 else ''}", flush=True)
    if indexed < total * COVERAGE_MIN:
        warnings.append(f"页覆盖仍不足：{indexed}/{total}（缺 {total - indexed} 页）")
    return dict(raw, pages=pages_out, warnings=warnings, coverage=cov)


_PAGE_OCR_PROMPT = (
    "你是 PDF 页面的 OCR 引擎。请逐行提取这一页里的**全部可读文字**，保持原有阅读顺序；"
    "表格按行输出（单元格用 | 分隔），公式用线性文本表示，图片内容不要描述、不要翻译。"
    "只输出 JSON：{\"lines\": [\"第一行\", \"第二行\"]}。"
)


def _ocr_page_default(settings: Settings, doc_id: str, page: int, png: bytes) -> str:
    """默认整页 OCR：**复用 reading 的视觉路由**（`figure_ocr`）与预算，不另开模型。"""
    from labs_llm.client import LLM, parse_json
    llm = LLM(settings)
    try:
        res = llm.vision("figure_ocr", _PAGE_OCR_PROMPT, [png],
                         prompt_version="page-ocr|v1",
                         cache_meta={"doc": doc_id, "page": page, "stage": "page-ocr"},
                         max_tokens=_OCR_PAGE_MAX_TOKENS, timeout=90)
        try:
            data = parse_json(res.text)
        except Exception:                                      # noqa: BLE001
            # 截断/半截 JSON：把完整的字符串条目抢救出来（与图内 OCR 的 salvage 同思路）
            import re as _re
            items = _re.findall(r'"((?:[^"\\]|\\.){2,})"', res.text or "")
            data = {"lines": items}
    finally:
        llm.close()
    items = data.get("lines") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return ""
    return "\n".join(str(x).strip() for x in items if str(x or "").strip())


def fill_ocr_pages(settings: Settings, doc_id: str, pdf_path: str, res: dict, *,
                   deadline_s: float = FALLBACK_DEADLINE_S, ocr=None) -> dict:
    """在**主进程**给 `partial_pages` 补"渲染 + OCR"（子进程里不碰 LLM）。

    why 分两段：`build()` 的抽取在进程池里跑（`spawn`），把 LLM 客户端塞进子进程
    既贵又容易被 key/预算状态坑；而真正需要 OCR 的病理文档极少（真库当前 1 篇），
    放主进程串行、受单篇 120 s 预算约束最稳。
    """
    cov = (res or {}).get("coverage") or {}
    todo = [int(p) for p in (cov.get("partial_pages") or [])]
    if not todo:
        return res
    fn = ocr or OCR_PAGE or _ocr_page_default
    t0 = time.time()
    deadline = t0 + float(deadline_s or 0) if deadline_s else None
    pages = list(res.get("pages") or [])
    by_pno = {int(p.get("page") or 0): p for p in pages}
    warnings = list(res.get("warnings") or [])
    sizes = {int(p.get("page") or 0): (p.get("width") or 0, p.get("height") or 0) for p in pages}
    still: list[int] = []
    blanks: list[int] = list(cov.get("blank_pages") or [])
    ocr_n = 0
    for i, pno in enumerate(todo):
        if deadline is not None and time.time() > deadline:
            cov["budget_hit"] = True
            still.extend(todo[i:])
            warnings.append(f"p{pno}+: OCR 预算耗尽（单篇 >{deadline_s:.0f}s）")
            break
        try:
            from labs_reading import pdfsrc
            hi = pdfsrc.pdfium_render_page(pdf_path, pno, scale=2.0)
        except Exception as e:                                 # noqa: BLE001
            warnings.append(f"p{pno}: 渲染失败 {type(e).__name__}: {e}")
            still.append(pno)
            continue
        if not hi:
            still.append(pno)
            continue
        if float(hi.get("gray_std") or 0) < _BLANK_STD:
            by_pno[pno] = _blank_page(pno, *sizes.get(pno, (0, 0)))
            if pno not in blanks:
                blanks.append(pno)
            continue
        try:
            txt = fn(settings, doc_id, pno, hi.get("png") or b"")
        except Exception as e:                                 # noqa: BLE001
            warnings.append(f"p{pno}: OCR 失败 {type(e).__name__}: {str(e)[:120]}")
            still.append(pno)
            continue
        if str(txt or "").strip():
            by_pno[pno] = _ocr_page_to_pdata(pno, txt, *sizes.get(pno, (0, 0)))
            ocr_n += 1
        else:
            still.append(pno)
    pages = [by_pno[k] for k in sorted(by_pno)]
    cov["partial_pages"] = sorted(still)
    cov["blank_pages"] = sorted(blanks)
    cov["pages_indexed"] = len([p for p in pages
                                if _page_has_text(p) or p.get("source") == "blank"])
    total = int(cov.get("pages_total") or 0)
    cov["final_ratio"] = round(cov["pages_indexed"] / total, 4) if total else 0.0
    src = dict(cov.get("sources") or {})
    src["ocr"] = int(src.get("ocr") or 0) + ocr_n
    src["blank"] = len(blanks)
    cov["sources"] = src
    cov["elapsed_s"] = round(float(cov.get("elapsed_s") or 0) + (time.time() - t0), 3)
    print(f"[index] 页覆盖 OCR 补充：{pdf_path} 补 {ocr_n} 页，仍失败 {len(still)} 页，"
          f"耗时 {time.time() - t0:.1f}s", flush=True)
    if still:
        print(f"[index] 页覆盖仍不足（OCR 后）：{pdf_path} 缺页 {sorted(still)[:20]}", flush=True)
        warnings.append(f"OCR 后页覆盖仍不足：缺 {len(still)} 页")
    return dict(res, pages=pages, warnings=warnings, coverage=cov)


def extract_for_index(settings: Settings | None, doc_id: str, pdf_path: str,
                      timeout: int = _PDF_TIMEOUT) -> dict:
    """索引路径的统一入口 = 抽取 + 覆盖校验 + 兜底 + （有 settings 时）OCR 补页。"""
    res = extract_pdf_with_fallback(str(pdf_path), timeout=timeout)
    cov = res.get("coverage") or {}
    if settings is not None and cov.get("partial_pages"):
        try:
            res = fill_ocr_pages(settings, doc_id, str(pdf_path), res)
        except Exception as e:                                 # noqa: BLE001
            res.setdefault("warnings", []).append(f"OCR 补页异常: {type(e).__name__}: {e}")
            print(f"[index] OCR 补页异常（{doc_id}）：{type(e).__name__}: {e}", flush=True)
    return res


# --- 覆盖字段（documents 只增列；不改旧列）----------------------------------

_COVERAGE_COLUMNS = {"pages_total": "INTEGER", "pages_indexed": "INTEGER",
                     "partial_pages": "TEXT"}
_COVERAGE_READY_DBS: set[str] = set()
_COVERAGE_WARNED = False


def _documents_ddl_path(conn: sqlite3.Connection) -> str:
    try:
        for row in conn.execute("PRAGMA database_list").fetchall():
            if str(row[1]) == "main":
                return str(row[2] or "")
    except sqlite3.Error:
        pass
    return ""


def ensure_coverage_columns(conn: sqlite3.Connection) -> bool:
    """幂等补齐 `documents.pages_total/pages_indexed/partial_pages`（只增列）。"""
    key = _documents_ddl_path(conn)
    if key and key in _COVERAGE_READY_DBS:
        return True
    try:
        have = {r[1] for r in conn.execute("PRAGMA table_info(documents)").fetchall()}
    except sqlite3.OperationalError:
        return False
    if not have:
        return False
    for name, typ in _COVERAGE_COLUMNS.items():
        if name not in have:
            try:
                conn.execute(f"ALTER TABLE documents ADD COLUMN {name} {typ}")
            except sqlite3.OperationalError:
                return False
    if key:
        _COVERAGE_READY_DBS.add(key)
    return True


def write_page_coverage(conn: sqlite3.Connection, doc_id: str, coverage: dict | None) -> None:
    """把覆盖统计写到 `documents`（`partial_pages` 存 JSON 页号数组；失败不阻断索引）。"""
    global _COVERAGE_WARNED
    if not coverage:
        return
    try:
        if not ensure_coverage_columns(conn):
            if not _COVERAGE_WARNED:
                _COVERAGE_WARNED = True
                print("[index] 警告：documents 缺覆盖列（极老库），页覆盖不可观测", flush=True)
            return
        conn.execute(
            "UPDATE documents SET pages_total=?, pages_indexed=?, partial_pages=? WHERE doc_id=?",
            (int(coverage.get("pages_total") or 0), int(coverage.get("pages_indexed") or 0),
             json.dumps(sorted(int(p) for p in (coverage.get("partial_pages") or [])),
                        ensure_ascii=False), doc_id))
    except sqlite3.Error as e:
        if not _COVERAGE_WARNED:
            _COVERAGE_WARNED = True
            print(f"[index] 警告：写页覆盖字段失败（{type(e).__name__}: {e}）", flush=True)


def _extract_safe(pdf_path: str, timeout: int = 30) -> dict:
    """带**硬墙钟**的 PDF 抽取：超时就 kill 子进程（SIGALRM 打不断 pdfminer 的 C 代码）。

    背景：`extract_pdf` 里的 SIGALRM 只在 Python 字节码边界生效；真实语料里有个别 PDF
    会让 pdfminer 卡在 C 层（实测 `optical-interconnect/w1e.3`，3 页也卡死），
    整批重抽因此永远跑不完。这里用独立进程 + 硬超时，保证**批量任务一定能推进**。
    """
    import multiprocessing as _mp
    ctx = _mp.get_context("fork")
    q = ctx.Queue()

    def _run():
        try:
            q.put(("ok", extract_pdf(pdf_path, timeout=0)))
        except Exception as e:                       # noqa: BLE001
            q.put(("err", f"{type(e).__name__}: {e}"))

    pr = ctx.Process(target=_run, daemon=True)
    pr.start()
    # ⚠ **必须先取再 join**（2026-11-17 实测的致命 bug）：一页的行数据（含词框）动辄几 MB，
    # 而 `multiprocessing.Queue` 底下是 ~64KB 的管道缓冲。旧写法 `join(timeout)` 在前、
    # `get_nowait()` 在后 ⇒ 子进程 `q.put()` 写满管道就阻塞、父进程等 join 超时 ⇒
    # **每一篇都被判"extract 超时"并返回空页**。后果不是"偶尔慢"，而是
    # `index reflow --all` **全库一篇也写不进去**（而这正是"版面版本永远升不上去"的原因）。
    # 现在先 `get(timeout=)` 边收边排空，再 join。
    kind = val = None
    try:
        kind, val = q.get(timeout=timeout)
    except Exception:
        kind, val = None, None
    pr.join(5)
    if pr.is_alive():
        pr.kill()
        pr.join(5)
        return _fitz_fallback(pdf_path, f"extract 超时（>{timeout}s，已 kill 子进程）")
    if kind is None or kind == "err":
        why = "子进程无输出" if kind is None else val
        return _fitz_fallback(pdf_path, why)
    if not (val or {}).get("pages"):
        return _fitz_fallback(pdf_path, "pdfplumber 零页")
    return val


def _load_unparseable() -> set[str]:
    """读"抽取会卡死"的 PDF 名单（由 `data/qa/reflow-unparseable.json` 维护）。

    这些页的 PDF 文本层连 pdfminer 都啃不动（实测 25s 硬超时仍不返回），属于**源文件问题**；
    记录在案、跳过重抽，避免每次打开页面都卡 30s。
    """
    import json as _json
    from pathlib import Path as _P
    f = _P(__file__).resolve().parents[2] / "data" / "qa" / "reflow-unparseable.json"
    try:
        return {str(x.get("doc")) for x in _json.loads(f.read_text(encoding="utf-8"))}
    except Exception:
        return set()


_UNPARSEABLE = _load_unparseable()


def reflow_one_page(settings: Settings, doc_id: str, page: int,
                    conn: sqlite3.Connection | None = None) -> bool:
    """**单页**重抽（读路径自愈）：只解析这一页，约 0.13s，不碰 chunks/向量。

    与 `reflow_pages` 的区别：后者 `extract_pdf` 会把整篇 PDF 解析一遍（几十页的文档要几秒），
    而阅读器只关心"我现在打开的这一页"。所以这里用 pdfplumber 直接取单页 + `_page_layout`。
    """
    from labs_core import files as F
    from labs_core import store as _store
    own = conn is None
    conn = conn or _store.connect(settings)
    try:
        if doc_id in _UNPARSEABLE:
            return False                      # 已知会卡死 pdfminer 的 PDF：不重试，免得挂住阅读器
        domain, pid = F.split_doc_id(doc_id)
        pdf = F.pdf_path(settings, domain, pid)
        if not pdf:
            return False
        import pdfplumber
        with pdfplumber.open(str(pdf)) as doc:
            if page < 1 or page > len(doc.pages):
                return False
            pg = doc.pages[page - 1]
            lines, cols = _page_layout(pg)
            pdata = {"page": page, "width": float(pg.width or 0), "height": float(pg.height or 0),
                     "lines": lines, "cols": cols}
        _write_page(conn, doc_id, pdata)
        conn.commit()
        return True
    except Exception:
        return False
    finally:
        if own:
            conn.close()


def reflow_docs(settings: Settings, doc_ids: list[str], *, workers: int = 2,
                progress=None, dry_run: bool = False, pdf_timeout: int = 120) -> dict:
    """**只重抽版面行**（`page_layout`）的批量入口：不动 chunks / FTS / 向量。

    为什么单独一条路：v1.13.0 起行聚类/栏判定口径多次变更，但全库 14 625 页里
    `lv>=18` 的只有 267 页 —— 用户读到的绝大多数页面仍是旧算法的结果（Piper 被当单栏就是这么来的）。
    整库 `build --rebuild` 会顺带重建 chunks/FTS（几小时且没必要），这里只覆盖 `page_layout`。

    - 进程池并行抽取（默认 2 worker，`extract_pdf` 纯 CPU、无 LLM 成本）；
    - 写库只在主进程，按批提交（防 WAL 膨胀）；
    - `dry_run` 只统计会变的页数（栏判定 kind 变化）。
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from pathlib import Path as _Path
    _lock = _Path("/tmp/zjnote-reflow.lock")
    try:
        _lock.write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass
    conn = store.connect(settings)
    stats = {"docs": 0, "pages": 0, "kind_changed": 0, "skipped": 0,
             "fail": 0, "warnings": [], "started": store.now()}
    jobs: list[tuple[str, str]] = []
    try:
        for did in doc_ids:
            row = conn.execute(
                "SELECT COUNT(*) c FROM page_layout WHERE doc_id=? AND lv<?",
                (did, LAYOUT_VERSION)).fetchone()
            if not row or not int(row["c"]):
                stats["skipped"] += 1
                continue
            domain, pid = F.split_doc_id(did)
            pdf = F.pdf_path(settings, domain, pid)
            if not pdf:
                stats["fail"] += 1
                stats["warnings"].append(f"{did}: 没有 PDF")
                continue
            jobs.append((did, str(pdf)))
        stats["docs"] = len(jobs)
        if dry_run or not jobs:
            conn.close()
            return stats
        old = {}
        for did, _ in jobs:
            old[did] = {r["page"]: (r["cols_json"] or "") for r in conn.execute(
                "SELECT page, cols_json FROM page_layout WHERE doc_id=?", (did,))}

        def _kind(cols_json: str) -> str:
            try:
                return (json.loads(cols_json) or {}).get("kind", "")
            except Exception:
                return ""

        pending = 0
        done = 0
        # 分块提交 + 逐块做资源检查：一次性提交 1397 个任务会把 CPU 打满（用户要求"别死机"）。
        from labs_rag._compat import resource as _res
        # max_tasks_per_child：worker 跑完 N 篇就回收，避免长跑把内存吃满（实测 7.8GB 机器上
        # 3 worker 不回收会把 available 压到 1.3GB，资源守护直接卡住）。
        with ProcessPoolExecutor(max_workers=max(1, workers), max_tasks_per_child=8) as ex:
            batch = max(1, workers) * 2
            for k in range(0, len(jobs), batch):
                chunk = jobs[k:k + batch]
                futs = {ex.submit(_extract_safe, path, pdf_timeout): (did, path) for did, path in chunk}
                if k + batch < len(jobs):
                    ok, _why = _res.room()
                    waited = 0.0
                    while not ok and waited < 120:      # 最多等 2 分钟，避免"自己占内存把自己卡死"
                        time.sleep(5)
                        waited += 5.0
                        ok, _why = _res.room()
                for fut in as_completed(futs):
                    did, path = futs[fut]
                    done += 1
                    try:
                        res = fut.result()
                    except Exception as e:              # 单篇失败不影响整批
                        stats["fail"] += 1
                        stats["warnings"].append(f"{did}: {type(e).__name__}: {e}")
                        continue
                    for pdata in res.get("pages") or []:
                        page = int(pdata["page"])
                        new_kind = (pdata.get("cols") or {}).get("kind", "")
                        if _kind(old.get(did, {}).get(page, "")) != new_kind:
                            stats["kind_changed"] += 1
                        _write_page(conn, did, pdata)
                        stats["pages"] += 1
                        pending += 1
                        if pending >= 500:          # 分批提交，防 WAL 膨胀
                            conn.commit()
                            pending = 0
                    if done % 50 == 0:
                        conn.commit()
                        if progress:
                            progress({"done": done, "total": len(jobs), "pages": stats["pages"]})
        conn.commit()
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except Exception:
            pass
        stats["finished"] = store.now()
        return stats
    finally:
        try:
            conn.close()
        except Exception:
            pass
        try:
            _lock.unlink()
        except OSError:
            pass


def index_documents(settings: Settings, doc_ids: list[str], *, workers: int = 3,
                    pdf_timeout: int = _PDF_TIMEOUT, progress=None) -> dict:
    """批量补版面：抽取在进程池并行，写库只在主进程（避免 SQLite 并发写）。"""
    conn = store.connect(settings)
    store.migrate(settings, conn)
    jobs: list[tuple[str, str]] = []
    for did in doc_ids:
        domain, pid = F.split_doc_id(did)
        pdf = F.pdf_path(settings, domain, pid)
        if pdf:
            jobs.append((did, str(pdf)))
    stats = {"docs": len(jobs), "ok": 0, "fail": 0, "pages": 0, "chunks": 0, "warnings": []}
    if not jobs:
        conn.close()
        return stats
    done = 0
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=_mp_context()) as ex:
        futs = {ex.submit(extract_pdf, path, pdf_timeout): (did, path) for did, path in jobs}
        for fut in as_completed(futs):
            did, path = futs[fut]
            done += 1
            try:
                res = fut.result()
            except Exception as e:
                stats["fail"] += 1
                stats["warnings"].append(f"{did}: {type(e).__name__}: {str(e)[:120]}")
                continue
            if not res["pages"]:
                stats["fail"] += 1
                stats["warnings"].append(f"{did}: " + "; ".join(res["warnings"])[:120])
                continue
            # 先清掉该篇旧的 pdf 块，再写入（幂等）
            conn.execute("DELETE FROM chunks WHERE doc_id=? AND source_type='pdf'", (did,))
            for pdata in res["pages"]:
                _write_page(conn, did, pdata)
                stats["pages"] += 1
                for c in chunk_lines(pdata["lines"]):
                    c.update({"kind": "pdf", "source_type": "pdf", "page": pdata["page"]})
                    _insert_chunk(conn, did, path, c)
                    stats["chunks"] += 1
            stats["ok"] += 1
            conn.commit()
            if progress:
                progress(done, len(jobs))
            elif done % 25 == 0:
                print(f"  [{time.strftime('%H:%M:%S')}] {done}/{len(jobs)} 成功 {stats['ok']} "
                      f"pages {stats['pages']}", flush=True)
    conn.commit()
    conn.close()
    return stats


def verify(settings: Settings, sample: int = 20, *, fix: bool = False,
           deep: bool = False) -> dict:
    """索引完整性检查：计数、锚点可回溯、版面可解、FTS 与 chunks **逐 rowid 一致**。

    v1.48.0（第四十九轮 R50-B1-08，MC02-H3）：FTS 一致性改用**正确口径**。
    旧实现判据 `COUNT(chunks_fts)` 对 external-content 表恒等于 `COUNT(chunks)`
    （索引清空也返回相同数字）⇒ 失同步永远判绿；而且它在真库上要 **211 s**
    （实测：它把整张 FTS 索引读一遍）。现在用 `store.fts_consistency()` 的
    `chunks_fts_docsize` 逐 rowid 比对（毫秒级，只读口径）。

    `fix=True`：失同步/幽灵行/索引损坏时自动 `rebuild`（一次事务，有日志）；
    `deep=True`：额外跑 fts5 `integrity-check`（O(索引)，真库 1.5 GB 上约十几秒，
    注意它**只校验索引内部一致性**，不能代替逐 rowid 比对）。
    """
    conn = store.connect(settings)
    out: dict = {"ok": True, "checks": {}}
    try:
        docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        layout = conn.execute("SELECT COUNT(DISTINCT doc_id) FROM page_layout").fetchone()[0]
        out["checks"]["documents"] = docs
        out["checks"]["chunks"] = chunks
        out["checks"]["docs_with_layout"] = layout

        # ---- FTS 一致性（正确口径；见 store.py 本节开头的实测说明）----
        cons = store.fts_consistency(conn, deep=deep, include_orphan=True)
        if fix and not cons["ok"]:
            out["checks"]["fts_repair"] = store.fts_repair(
                conn, deep=deep, clean_orphans=True)
            cons = store.fts_consistency(conn, deep=deep, include_orphan=True)
        elif fix and cons.get("orphan"):
            out["checks"]["fts_repair"] = store.fts_repair(
                conn, deep=deep, clean_orphans=True)
            cons = store.fts_consistency(conn, deep=deep, include_orphan=True)
        out["checks"]["fts"] = cons
        out["checks"]["fts_rows"] = cons.get("indexed")      # 兼容旧字段（语义已修正）
        if not cons["ok"]:
            out["ok"] = False
            out["checks"]["fts_mismatch"] = (
                f"missing={cons.get('missing')} orphan={cons.get('orphan')} "
                f"integrity={cons.get('integrity')}")

        # 抽样：PDF 块的锚点必须落在该页文本范围内
        rows = conn.execute(
            "SELECT doc_id, page, char_start, char_end, text FROM chunks "
            "WHERE source_type='pdf' ORDER BY RANDOM() LIMIT ?", (sample,)).fetchall()
        bad = 0
        for r in rows:
            lay = conn.execute(
                "SELECT lines_json, width FROM page_layout WHERE doc_id=? AND page=?",
                (r["doc_id"], r["page"])).fetchone()
            if not lay:
                bad += 1
                continue
            lines = json.loads(lay["lines_json"])
            if not lines:
                continue
            max_ce = max(l["ce"] for l in lines)
            if r["char_end"] > max_ce + 2 or r["char_start"] < 0:
                bad += 1
        out["checks"]["anchor_sample"] = sample
        out["checks"]["anchor_bad"] = bad
        if bad:
            out["ok"] = False

        # 抽样：版面坐标必须归一化在 [0,1]
        r = conn.execute("SELECT doc_id, page, lines_json FROM page_layout ORDER BY RANDOM() LIMIT 5").fetchall()
        oor = 0
        for row in r:
            for l in json.loads(row["lines_json"]):
                if not (0 <= l["x0"] <= 1.001 and 0 <= l["x1"] <= 1.001
                        and 0 <= l["y0"] <= 1.001 and 0 <= l["y1"] <= 1.001):
                    oor += 1
        out["checks"]["bbox_out_of_range"] = oor
        if oor:
            out["ok"] = False
        out["stats"] = store.stats(conn)
    finally:
        conn.close()
    return out


def repair_fts_if_needed(settings: Settings, *, budget_rows: int = 100_000,
                         log=None) -> dict:
    """启动期/`index verify --fix` 的 FTS 自愈入口（**有预算、有日志**，不静默）。

    流程：① 用正确口径（`chunks_fts_docsize` 逐 rowid）**只读**检查失同步；
    ② 一致 ⇒ 直接返回（真库实测 ~0.05 s，可安全放启动后台线程）；
    ③ 失同步且 `chunks <= budget_rows` ⇒ 一次 `rebuild`（事务，日志含前后行数）；
    ④ 失同步但超过预算 ⇒ **不自动重建**，返回 `skipped_reason` 让调用方打印
    "运行 `zjnote index verify --fix`"，避免启动期在 9p 上卡分钟级写。

    返回：`{"ok", "rebuilt", "missing_before", "missing_after", "chunks",
    "budget_rows", "skipped_reason", "elapsed_ms"}`。
    """
    t0 = time.time()
    out: dict = {"ok": True, "rebuilt": False, "missing_before": None,
                 "missing_after": None, "chunks": None, "budget_rows": int(budget_rows),
                 "skipped_reason": "", "elapsed_ms": 0}
    _log = log or (lambda m: print(m, flush=True))
    conn = None
    try:
        conn = store.connect(settings)
        cons = store.fts_consistency(conn, deep=False, include_orphan=False)
        out["chunks"] = cons.get("chunks")
        out["missing_before"] = cons.get("missing")
        if cons["ok"]:
            out["missing_after"] = cons.get("missing")
            out["elapsed_ms"] = round((time.time() - t0) * 1000, 1)
            return out
        miss = int(cons.get("missing") or 0)
        if not miss:
            # 失同步计数不可用（FTS 表缺失/损坏）——交给人工，不猜着写库
            out["ok"] = False
            out["skipped_reason"] = "; ".join(cons.get("notes") or ["FTS 一致性未知"])
            _log(f"[fts] ⚠ 无法判定 FTS 一致性：{out['skipped_reason']}")
            out["elapsed_ms"] = round((time.time() - t0) * 1000, 1)
            return out
        if int(cons.get("chunks") or 0) > int(budget_rows):
            out["ok"] = False
            out["skipped_reason"] = (
                f"chunks={cons.get('chunks')} 超过自动重建预算 {budget_rows} 行")
            _log(f"[fts] ⚠ FTS 失同步 {miss} 行，但 {out['skipped_reason']}；"
                 f"请运行 `python3 -m zjnote index verify --fix`（或 index build --rebuild）")
            out["elapsed_ms"] = round((time.time() - t0) * 1000, 1)
            return out
        rep = store.fts_repair(conn, deep=False, clean_orphans=False, log=_log)
        out.update({"rebuilt": bool(rep.get("rebuilt")),
                    "missing_after": rep.get("missing_after"),
                    "ok": bool(rep.get("rebuilt")) and not rep.get("missing_after")})
        if not out["ok"]:
            out["skipped_reason"] = "; ".join(rep.get("notes") or ["rebuild 未完成"])
    except Exception as e:                                         # noqa: BLE001
        out.update({"ok": False, "skipped_reason": f"{type(e).__name__}: {str(e)[:160]}"})
        try:
            _log(f"[fts] ⚠ 一致性检查失败（不影响主流程）：{out['skipped_reason']}")
        except Exception:                                          # noqa: BLE001
            pass
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:                                      # noqa: BLE001
                pass
    out["elapsed_ms"] = round((time.time() - t0) * 1000, 1)
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="索引构建/校验")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--fix", action="store_true", help="verify 时自动修复 FTS 失同步")
    ap.add_argument("--deep", action="store_true", help="verify 时额外跑 fts5 integrity-check")
    args = ap.parse_args(argv)
    s = load = None
    from labs_core.config import load_settings
    s = load_settings()
    if args.verify:
        r = verify(s, fix=args.fix, deep=args.deep)
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 0 if r["ok"] else 1
    t0 = time.time()
    stats = build(s, rebuild=args.rebuild, workers=args.workers, limit=args.limit,
                  with_pdf=not args.no_pdf,
                  progress=lambda d, t: (sys.stderr.write(f"\r  抽取 {d}/{t}"), sys.stderr.flush()))
    sys.stderr.write("\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "warnings"},
                     ensure_ascii=False, indent=2))
    print(f"耗时 {time.time()-t0:.1f}s；warnings {len(stats['warnings'])} 条")
    for w in stats["warnings"][:10]:
        print("  ! " + w)
    return 0
