"""问答历史（本地长期缓存）：一次提问 = 一条 user 消息 + 一条 assistant 记录。

为什么单独一层：阅读器里的"提问"要能回溯源（来自哪篇、哪页、哪一段），
而且用户要求"像常规 chat 一样可以持续追问"——所以按 thread 组织，带上下文。
落 `ask_messages` 表（迁移 0005），答案 JSON 原样存（含 claims/citations），
前端可离线回看，不依赖 LLM 缓存是否还在。
"""
from __future__ import annotations

import json
import time
import uuid

from labs_core.config import Settings
from labs_core import store


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _title_of(question: str) -> str:
    q = (question or "").strip().replace("\n", " ")
    return q[:40] + ("…" if len(q) > 40 else "")


def ensure_thread(conn, thread_id: str | None, question: str) -> str:
    if thread_id:
        row = conn.execute("SELECT thread_id FROM ask_threads WHERE thread_id=?",
                           (thread_id,)).fetchone()
        if row:
            conn.execute("UPDATE ask_threads SET updated_at=? WHERE thread_id=?",
                         (_now(), thread_id))
            return thread_id
    tid = thread_id or uuid.uuid4().hex[:12]
    conn.execute("INSERT OR REPLACE INTO ask_threads(thread_id,title,created_at,updated_at)"
                 " VALUES(?,?,?,?)", (tid, _title_of(question), _now(), _now()))
    return tid


def append(settings: Settings, *, thread_id: str | None, question: str, answer: dict,
           source: dict | None = None, model: str = "",
           latency_ms: int = 0) -> dict:
    """写入一条问答（user + assistant 两条消息）。返回 {thread_id, msg_id}。"""
    src = source or {}
    conn = store.connect(settings)
    try:
        tid = ensure_thread(conn, thread_id, question)
        uid = uuid.uuid4().hex[:12]
        conn.execute(
            "INSERT INTO ask_messages(msg_id,thread_id,role,question,answer_json,source_doc,"
            "source_page,source_block,source_para,model,cost_usd,latency_ms,created_at)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (uid, tid, "user", question, None, src.get("docId"), src.get("page"),
             src.get("blockId"), src.get("paraIndex"), None, None, None, _now()))
        aid = uuid.uuid4().hex[:12]
        conn.execute(
            "INSERT INTO ask_messages(msg_id,thread_id,role,question,answer_json,source_doc,"
            "source_page,source_block,source_para,model,cost_usd,latency_ms,created_at)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (aid, tid, "assistant", question, json.dumps(answer, ensure_ascii=False),
             None, None, None, None, model or "", 0, latency_ms or 0, _now()))
        conn.commit()
        return {"thread_id": tid, "msg_id": aid}
    finally:
        conn.close()


def threads(settings: Settings, limit: int = 30) -> list[dict]:
    conn = store.connect(settings)
    try:
        rows = conn.execute(
            # v1.24.0（R23-B）：`n` 是**消息行数**（一问一答 = 2 行），界面显示"2 条"就是这么来的。
            # 这里额外给出 `turns`（= 用户提问数 = 轮数），界面只显示轮数。
            "SELECT t.thread_id, t.title, t.created_at, t.updated_at,"
            " (SELECT COUNT(*) FROM ask_messages m WHERE m.thread_id=t.thread_id) n,"
            " (SELECT COUNT(*) FROM ask_messages m WHERE m.thread_id=t.thread_id"
            "   AND m.role='user') turns,"
            " (SELECT question FROM ask_messages m WHERE m.thread_id=t.thread_id"
            "   AND m.role='user' ORDER BY m.created_at LIMIT 1) q"
            " FROM ask_threads t ORDER BY COALESCE(t.updated_at,t.created_at) DESC LIMIT ?",
            (limit,)).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []
    finally:
        conn.close()


def thread(settings: Settings, thread_id: str) -> dict | None:
    conn = store.connect(settings)
    try:
        t = conn.execute("SELECT * FROM ask_threads WHERE thread_id=?", (thread_id,)).fetchone()
        if not t:
            return None
        rows = conn.execute(
            # 同一 thread 内按**插入顺序**：created_at 精度只到秒，同秒必须用 rowid 定序。
            # （曾用 role ASC → 'assistant' < 'user'，渲染出来每条回答都排在提问之前）
            "SELECT * FROM ask_messages WHERE thread_id=? ORDER BY created_at, rowid",
            (thread_id,)).fetchall()
        msgs = []
        for r in rows:
            d = dict(r)
            if d.get("answer_json"):
                try:
                    d["answer"] = json.loads(d["answer_json"])
                except Exception:
                    d["answer"] = None
            msgs.append(d)
        return {"thread_id": thread_id, "title": dict(t).get("title"), "messages": msgs}
    finally:
        conn.close()


def delete_thread(settings: Settings, thread_id: str) -> dict:
    """删除整个会话（级联删消息）。幂等：不存在返回 deleted=False。

    为什么必须级联：ask_messages 是会话的从属数据，只删 ask_threads 会留下孤儿行，
    历史列表按 thread 聚合后看不见、却永久占库（E45 类脏数据）。
    """
    conn = store.connect(settings)
    try:
        n = conn.execute("SELECT COUNT(*) c FROM ask_messages WHERE thread_id=?",
                         (thread_id,)).fetchone()
        nmsg = int(dict(n)["c"]) if n else 0
        conn.execute("DELETE FROM ask_messages WHERE thread_id=?", (thread_id,))
        cur = conn.execute("DELETE FROM ask_threads WHERE thread_id=?", (thread_id,))
        conn.commit()
        return {"deleted": bool(cur.rowcount), "thread_id": thread_id, "messages": nmsg}
    finally:
        conn.close()
