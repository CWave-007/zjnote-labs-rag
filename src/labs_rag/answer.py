"""问答主链：改写 → 检索 → 重排 → 生成（结构化 claims）→ 引用核验 → 交付。

产品承诺（对应"引用即闸门"的差异化）：
1. 每条 claim 必须带证据编号；
2. 证据不支持的句子不进入正文（降级为"弱锚定"或直接剔除并计入 unanswered）；
3. 库内无据时必须拒答，而不是凭常识作答。
"""
from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field

from labs_core.config import Settings
from labs_core import store
from labs_llm import budget, prompts
from labs_rag import query as query_mod
from labs_rag import retrieve, verify

MAX_L2 = 3


@dataclass
class Answer:
    answer_id: str
    question: str
    claims: list[dict] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    refused: bool = False
    unanswered: str = ""
    confidence: str = "low"
    queries: list[str] = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    # v1.48.0（R50-B1-08）：检索是否降级 + 原因（FTS 失同步/超预算/索引损坏回退）。
    # **只增字段**：老前端忽略它们仍能读；0 命中时 unanswered 用 degraded_reason 取代
    # 笼统的"未检索到"。
    degraded: bool = False
    degraded_reason: str = ""
    retrieval_diag: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "answer_id": self.answer_id, "question": self.question,
            "claims": self.claims, "evidence": self.evidence,
            "refused": self.refused, "unanswered": self.unanswered,
            "confidence": self.confidence, "queries": self.queries,
            "timings_ms": self.timings_ms, "usage": self.usage,
            "warnings": self.warnings,
            "degraded": self.degraded, "degraded_reason": self.degraded_reason,
            "retrieval_diag": self.retrieval_diag,
            "stats": {
                "claims": len(self.claims),
                "strong": sum(1 for c in self.claims if c.get("anchor_strength") == "strong"),
                "weak": sum(1 for c in self.claims if c.get("anchor_strength") == "weak"),
                "dropped": sum(1 for c in self.claims if c.get("anchor_strength") == "unsupported"),
            },
        }




MAX_HISTORY_ROUNDS = 6
MAX_HISTORY_CHARS = 600


def compress_history(history: list[dict] | None) -> tuple[str, int]:
    """把会话历史压成"问题 + 结论要点 + 引用键"，控 token（v1.11.0，R4）。

    为什么只带要点：追问需要的是"上文在说什么"，不是把上文的证据再塞一遍
    （证据每次都重新检索，重复注入既贵又会把模型锚到旧证据上）。
    """
    if not history:
        return "", 0
    msgs = [m for m in history if (m.get("role") in ("user", "assistant"))]
    rounds: list[str] = []
    for m in msgs[-MAX_HISTORY_ROUNDS * 2:]:
        text = str(m.get("text") or "").strip()
        if not text:
            continue
        if m["role"] == "user":
            rounds.append(f"Q: {text[:160]}")
        else:
            keys = m.get("cites") or []
            ks = ("（引用 " + "、".join(str(k) for k in keys[:6]) + "）") if keys else ""
            rounds.append(f"A: {text[:240]}{ks}")
    if not rounds:
        return "", 0
    block = "\n".join(rounds)
    if len(block) > MAX_HISTORY_CHARS:
        block = block[-MAX_HISTORY_CHARS:]
    return "【上文（同一次对话，供指代消解；不要重复它已给出的结论）】\n" + block + "\n\n", len(rounds) // 2

def _evidence_block(ev: list[dict]) -> str:
    lines = []
    for i, e in enumerate(ev, start=1):
        pos = f"p.{e['page']}" if e.get("page") else "无页码"
        st = {"pdf": "原文", "note_llm": "LLM摘要", "note_user": "我的笔记",
              "excerpt": "我的摘录", "survey": "综述", "meta": "元数据", "notes": "笔记"}.get(
            e.get("source_type", ""), e.get("source_type", ""))
        lines.append(f"[{i}] 《{e.get('title') or e.get('source_path')}》· {pos} · {st}\n{e.get('text','')}")
    return "\n\n".join(lines)



def _usage_skeleton(settings: Settings, *, error: Exception | None = None) -> dict:
    """失败时的 usage：把**尝试过的路由**记下来（v1.16.0，R14-P3）。"""
    route = (getattr(settings, "routes", None) or {}).get("ask") or {}
    out = {"tokens_in": 0, "tokens_out": 0, "cached": False,
           "model": route.get("model") or "", "profile": route.get("profile") or "",
           "thinking": route.get("thinking") or "off", "failed": True}
    if error is not None:
        out["error"] = f"{type(error).__name__}: {str(error)[:200]}"
        status = getattr(error, "status", 0) or 0
        body = str(getattr(error, "body", "") or "")
        if status == 429 or "model_concurrency" in body:
            out["error_kind"] = "供应商并发上限（429）"
        elif status in (401, 403):
            out["error_kind"] = "鉴权失败（401/403）"
        elif status == 404:
            out["error_kind"] = "模型或接口不存在（404）"
        elif status >= 500:
            out["error_kind"] = "供应商服务端错误（5xx）"
        else:
            out["error_kind"] = "调用失败"
    return out


def _usage_refused(settings: Settings, reason: str) -> dict:
    """拒答但**没有调用模型**时的 usage（v1.47.1 / R51 B4-05b）。

    现场（2026-12-09）：`qa tasks` W33 报 "usage={}" —— 答案头显示 "— · —"，连"本来该
    由哪个路由答"都看不出来。根因**不是** B1-10 的 ask 幂等、也**不是** B1-09 的缓存命中
    （缓存命中返回 `Result(model=<缓存键里的模型>, cached=True)`，模型名不缺）；而是
    `ask()` 的几条早退路径（0 命中 / 预算不足 / 模型没给论断）**既不调模型也不写 usage**。

    语义：`no_llm=<原因>` 明确"这次没花模型钱"，`model/profile/thinking` 是**尝试路由**
    （与失败路径 `_usage_skeleton` 同口径，用户才能判断"切的路由到底有没有生效"）；
    `failed` 去掉 —— 拒答不是失败。
    """
    out = _usage_skeleton(settings)
    out.pop("failed", None)
    out["no_llm"] = str(reason)
    return out


def _friendly_llm_error(e: Exception) -> str:
    """把供应商原始错误翻成一句人话（保留原文便于排查）。"""
    raw = f"{type(e).__name__}: {str(e)[:200]}"
    status = getattr(e, "status", 0) or 0
    body = str(getattr(e, "body", "") or "")
    if status == 429 or "model_concurrency" in body:
        return f"供应商并发上限（HTTP 429），稍后重试或换来源。原始信息：{raw}"
    if status in (401, 403):
        return f"鉴权失败（HTTP {status}）：检查该来源的 API Key。原始信息：{raw}"
    if status == 404:
        return f"模型/接口不存在（HTTP 404）：确认模型名属于该来源。原始信息：{raw}"
    return f"LLM 调用失败：{raw}"


def _out_of_time(deadline: float | None) -> bool:
    """v1.17.0（R16-④）：任务级截止（monotonic 时间戳）。阶段之间检查一次，超时就停。"""
    return bool(deadline) and time.monotonic() > float(deadline)


def ask(settings: Settings, question: str, *, limit: int | None = None, llm=None,
        use_rewrite: bool = True, use_rerank: bool = True, domains: list[str] | None = None,
        deadline: float | None = None,
        answer_lang: str = "中文", history: list[dict] | None = None) -> Answer:
    t0 = time.time()
    timings: dict[str, int] = {}
    limit = limit or int(settings.retrieval.get("final_k", 8))
    aid = uuid.uuid4().hex[:12]

    owned_llm = None
    conn = store.connect(settings)          # 审计与预算都需要一条连接（与 LLM 客户端解耦）
    if llm is None:
        from labs_llm.client import LLM
        llm = owned_llm = LLM(settings, conn)
    try:
        # 1) 查询改写
        t = time.time()
        # v1.11.0（R4）：追问常常只有"那它的局限呢？"这种**指代句**，单靠改写拿不到上一轮主题。
        # 做法：把最近一次用户提问拼进**检索用 query**（历史块本身已进生成 prompt，这里只管召回）。
        prev_q = ""
        for m in reversed(history or []):
            if m.get("role") == "user" and m.get("text"):
                prev_q = str(m["text"])[:120]
                break
        search_q = f"{question} {prev_q}".strip() if prev_q else question
        if use_rewrite:
            queries, qmeta = query_mod.rewrite(settings, llm, search_q)
        else:
            queries, qmeta = [search_q], {"hints": query_mod.hints(search_q)}
        timings["rewrite"] = int((time.time() - t) * 1000)

        if _out_of_time(deadline):
            early = Answer(answer_id=aid, question=question, queries=queries,
                           timings_ms={**timings, "total": int((time.time() - t0) * 1000)})
            early.refused = True
            early.usage = _usage_skeleton(settings)
            early.unanswered = ("任务超时（检索前已到截止时间）。可重试，或把 zjnote.json 的 "
                                "server.ask_deadline_s 调大。")
            return early

        # 2) 检索
        t = time.time()
        # v1.48.0（R50-B1-08）：检索把"结果不可全信"的原因写进 diag（FTS 失同步 / 超预算 /
        # 索引损坏回退），这里透出到答案的 degraded/degraded_reason —— 用户必须能区分
        # "库里真没有" 与 "检索引擎坏了"（旧实现只会说"知识库中未检索到相关片段"）。
        _rdiag: dict = {}
        hits = retrieve.multi_search(settings, queries, limit=max(limit * 3, 12),
                                     conn=conn, per_doc=2, diag=_rdiag)
        if domains:
            hits = [h for h in hits if (h.get("doc_id") or "").split("/")[0] in domains]
        timings["retrieve"] = int((time.time() - t) * 1000)

        ans = Answer(answer_id=aid, question=question, queries=queries, timings_ms=timings)
        ans.degraded = bool(_rdiag.get("degraded"))
        ans.degraded_reason = str(_rdiag.get("degraded_reason") or "")
        ans.retrieval_diag = {k: _rdiag.get(k) for k in
                              ("candidates", "fts_ms", "budget_s", "budget_hit",
                               "ghost_dropped") if k in _rdiag}
        if ans.degraded:
            ans.warnings.append(f"检索降级：{ans.degraded_reason}")
        hints_meta = qmeta.get("hints") or {}
        if hints_meta.get("venues") or hints_meta.get("years"):
            ans.warnings.append(f"识别到过滤线索：{hints_meta}")

        if not hits:
            ans.refused = True
            # v1.48.0（R50-B1-08）：0 命中时**不许**把索引故障说成"库里没有"。
            ans.unanswered = (ans.degraded_reason if ans.degraded
                              else "知识库中未检索到相关片段。")
            # v1.47.1（R51 B4-05b）：拒答也要能看见"本来该谁答"（否则 UI 是 "— · —"）
            ans.usage = _usage_refused(settings, "no_hits" if not ans.degraded else "retrieval_degraded")
            ans.timings_ms["total"] = int((time.time() - t0) * 1000)
            return ans

        # 3) 重排
        t = time.time()
        if use_rerank:
            hits = query_mod.rerank(settings, llm, question, hits, keep=limit)
        else:
            hits = hits[:limit]
        timings["rerank"] = int((time.time() - t) * 1000)

        ev = [dict(h) for h in hits]
        for i, e in enumerate(ev, start=1):
            e["n"] = i
        ans.evidence = [_public_evidence(e) for e in ev]

        if _out_of_time(deadline):
            ans.refused = True
            ans.usage = _usage_skeleton(settings)
            ans.unanswered = ("任务超时（生成前已到截止时间）：已检索到证据但未生成回答。"
                              "可重试，或把 zjnote.json 的 server.ask_deadline_s 调大。")
            ans.timings_ms["total"] = int((time.time() - t0) * 1000)
            return ans

        # 4) 生成（先过预算，避免"检索完才发现不能花钱"）
        try:
            budget.require(settings, conn)
        except budget.BudgetExceeded as e:
            ans.refused = True
            # v1.47.1（R51 B4-05b）：没花钱也要写**尝试路由**（W33/UI 都按 usage 显示来源）
            ans.usage = _usage_refused(settings, "budget_exceeded")
            ans.unanswered = f"预算限制：{e.reason}。可调整 zjnote.json 的 budget 或明日再试。"
            ans.timings_ms["total"] = int((time.time() - t0) * 1000)
            return ans
        t = time.time()
        system = prompts.get("ASK_SYSTEM").format(answer_lang=answer_lang)
        hist_block, hist_rounds = compress_history(history)
        user = prompts.get("ASK_USER").format(question=question, evidence=_evidence_block(ev))
        if hist_block:
            user = hist_block + user
        ans.warnings = list(ans.warnings or [])
        if hist_rounds:
            ans.warnings.append(f"context_used:{hist_rounds}")
        try:
            data, res = llm.chat_json(
                "ask", [{"role": "system", "content": system}, {"role": "user", "content": user}],
                prompt_version=prompts.version_of("ASK_SYSTEM") + "/" + prompts.version_of("ASK_USER"),
                cache_meta={"purpose": "ask", "n_ev": len(ev)},
            )
            # v1.15.0（R13-3）：把**来源 profile 与思考等级**一起记进 usage。
            # 用户在问答页会来回切模型，事后必须能从答案里回溯"这条回答是谁答的"。
            _route = (getattr(settings, "routes", None) or {}).get("ask") or {}
            ans.usage = {"tokens_in": res.tokens_in, "tokens_out": res.tokens_out,
                         "cached": res.cached, "model": res.model,
                         "profile": getattr(res, "profile", None) or _route.get("profile") or "",
                         "thinking": _route.get("thinking") or "off"}
        except budget.BudgetExceeded as e:
            ans.refused = True
            ans.usage = _usage_skeleton(settings)
            ans.unanswered = f"预算限制：{e.reason}。可调整 zjnote.json 的 budget 或明日再试。"
            ans.timings_ms["total"] = int((time.time() - t0) * 1000)
            return ans
        except Exception as e:
            # v1.16.0（R14-P3）：**失败也要能看见是谁答的（没答成）**。
            # 用户实测：切到南湖 021SFM-Thinking 后被 429 并发上限拒掉，答案头显示 "— · — · 思考 off"，
            # 于是完全看不出"路由到底有没有生效"。
            ans.refused = True
            ans.usage = _usage_skeleton(settings, error=e)
            ans.unanswered = _friendly_llm_error(e)
            ans.timings_ms["total"] = int((time.time() - t0) * 1000)
            return ans
        timings["generate"] = int((time.time() - t) * 1000)

        claims = data.get("claims") if isinstance(data, dict) else None
        if not isinstance(claims, list) or not claims:
            ans.refused = True
            # v1.47.1（R51 B4-05b）：调用过模型但没给论断 —— usage 至少要有**模型名**
            # （`res` 就在手边；漏了就会让答案头显示 "— · —"，与"没调模型"分不清）
            _route2 = (getattr(settings, "routes", None) or {}).get("ask") or {}
            ans.usage = {"tokens_in": getattr(res, "tokens_in", 0),
                         "tokens_out": getattr(res, "tokens_out", 0),
                         "cached": bool(getattr(res, "cached", False)),
                         "model": getattr(res, "model", "") or "",
                         "profile": (getattr(res, "profile", None)
                                     or _route2.get("profile") or ""),
                         "thinking": _route2.get("thinking") or "off",
                         "no_llm": "no_claims"}
            ans.unanswered = (data.get("unanswered") if isinstance(data, dict) else "") or \
                             "模型未给出可核查的论断。"
            ans.timings_ms["total"] = int((time.time() - t0) * 1000)
            return ans

        # 5) 引用核验
        t = time.time()
        ev_text = {e["n"]: e.get("text", "") for e in ev}
        verified = verify.verify_claims(claims, ev_text)
        l2_used = 0
        final_claims = []
        dropped: list[str] = []
        for c in verified:
            c = _resolve_citations(c, ev)
            if verify.needs_l2(c) and l2_used < MAX_L2:
                texts = [ev_text[n] for n in c["citations"] if n in ev_text]
                if texts:
                    r = verify.llm_verify(settings, llm, c["text"], "\n".join(texts))
                    c["verification"]["l2"] = r
                    if r.get("verdict") == "unsupported":
                        c["anchor_strength"] = "unsupported"
                    elif r.get("verdict") == "support" and c["anchor_strength"] == "weak":
                        c["anchor_strength"] = "strong"
                    l2_used += 1
            verify.record_audit(conn, ref=aid, claim=c["text"],
                                verdict=c["anchor_strength"], method="rule+l2" if c["verification"].get("l2") else "rule",
                                evidence={"citations": c["citations"]})
            if c["anchor_strength"] == "unsupported":
                dropped.append(c["text"])
                continue
            final_claims.append(c)
        timings["verify"] = int((time.time() - t) * 1000)

        ans.claims = final_claims
        if dropped:
            ans.unanswered = (str(data.get("unanswered") or "") + " ").strip() + \
                f"（已剔除 {len(dropped)} 条无证据支撑的论断）"
        else:
            ans.unanswered = str(data.get("unanswered") or "")
        ans.confidence = str(data.get("confidence") or "").lower()
        if ans.confidence not in ("high", "medium", "low"):
            strong = sum(1 for c in final_claims if c["anchor_strength"] == "strong")
            ans.confidence = "high" if strong and strong >= len(final_claims) * 0.8 else (
                "medium" if final_claims else "low")
        ans.refused = not final_claims
        timings["total"] = int((time.time() - t0) * 1000)
        return ans
    finally:
        if owned_llm is not None:
            owned_llm.close()
        conn.close()


def _public_evidence(e: dict) -> dict:
    return {
        "n": e["n"], "doc_id": e.get("doc_id"), "title": e.get("title"),
        "source_type": e.get("source_type"), "page": e.get("page"),
        "char_start": e.get("char_start"), "char_end": e.get("char_end"),
        "source_path": e.get("source_path"), "score": e.get("score"),
        "text": (e.get("text") or "")[:600],
    }


def _resolve_citations(c: dict, ev: list[dict]) -> dict:
    by_n = {e["n"]: e for e in ev}
    c["sources"] = [{
        "n": n, "doc_id": by_n[n].get("doc_id"), "title": by_n[n].get("title"),
        "page": by_n[n].get("page"), "char_start": by_n[n].get("char_start"),
        "char_end": by_n[n].get("char_end"), "source_type": by_n[n].get("source_type"),
        "quote": (by_n[n].get("text") or "")[:300],
    } for n in c.get("citations", []) if n in by_n]
    return c


def answer_text(ans: Answer) -> str:
    """把结构化答案渲染成可读文本（CLI / 复制用）。"""
    if ans.refused:
        return f"[拒答] {ans.unanswered or '知识库中没有足够依据。'}"
    parts = []
    for c in ans.claims:
        refs = "".join(f"[{s['n']}]" for s in c.get("sources", []))
        mark = {"weak": "（弱锚定）", "strong": ""}.get(c.get("anchor_strength"), "")
        parts.append(f"- {c['text']}{refs}{mark}")
    if ans.unanswered:
        parts.append(f"\n补充：{ans.unanswered}")
    return "\n".join(parts)


def render_markdown(ans: Answer) -> str:
    lines = [f"### 问题\n{ans.question}", "", "### 回答"]
    if ans.refused:
        lines.append(f"> 知识库中没有足够依据。{ans.unanswered}")
    else:
        for c in ans.claims:
            refs = "".join(f"[{s['n']}]" for s in c.get("sources", []))
            lines.append(f"- {c['text']}{refs}")
        if ans.unanswered:
            lines.append("")
            lines.append(f"> {ans.unanswered}")
    lines += ["", "### 证据"]
    for e in ans.evidence:
        pos = f"p.{e['page']}" if e.get("page") else "—"
        lines.append(f"{e['n']}. 《{e.get('title')}》 {pos} · {e.get('source_type')}")
        lines.append("   " + re.sub(r"\s+", " ", (e.get("text") or ""))[:220] + "…")
    lines += ["", f"<!-- confidence={ans.confidence} timings={json.dumps(ans.timings_ms)} -->"]
    return "\n".join(lines)
