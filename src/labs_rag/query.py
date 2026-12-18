"""查询理解：改写/扩展 + 结构化线索（年份、作者、venue、领域）。

全部走缓存（task=query_rewrite）；LLM 不可用或超预算时**优雅降级**为原问题，
保证问答在断网/空预算下仍能工作（只是召回略差）。
"""
from __future__ import annotations

import re

from labs_core.config import Settings
from labs_llm import budget, prompts

_YEAR = re.compile(r"\b(19[89]\d|20[0-4]\d)\b")
_VENUE = re.compile(r"\b(OFC|ECOC|CVPR|ICCV|NeurIPS|NIPS|ICML|ICLR|ISSCC|SIGCOMM|NSDI|ASPLOS|ISCA|MICRO|OSDI|SOSP|ATC|HotNets|arXiv)\b", re.I)
_QUOTED = re.compile(r"[「『\"“]([^」』\"”]{2,40})[」』\"”]")


def hints(question: str) -> dict:
    """零成本线索抽取：给检索加权与过滤用。"""
    years = sorted({int(y) for y in _YEAR.findall(question)})
    venues = sorted({v.upper() for v in _VENUE.findall(question)})
    quoted = _QUOTED.findall(question)
    return {"years": years, "venues": venues, "quoted": quoted}


def rewrite(settings: Settings, llm, question: str) -> tuple[list[str], dict]:
    """返回 (查询式列表, 元信息)。第一条永远是原问题，保证可解释。"""
    meta = {"used_llm": False, "why": "", "hints": hints(question)}
    queries = [question.strip()]
    if not settings.retrieval.get("query_rewrite", True) or llm is None:
        return queries, meta
    try:
        budget.require(settings, llm.conn)
        data, res = llm.chat_json(
            "query_rewrite",
            [{"role": "user", "content": prompts.get("QUERY_REWRITE").format(question=question)}],
            prompt_version=prompts.version_of("QUERY_REWRITE"),
            cache_meta={"purpose": "query_rewrite"},
        )
    except Exception as e:
        meta["why"] = f"{type(e).__name__}: {str(e)[:120]}"
        return queries, meta

    meta["used_llm"] = True
    meta["cached"] = res.cached
    if isinstance(data, dict):
        for q in (data.get("queries") or [])[:3]:
            q = str(q).strip()
            if q and q not in queries:
                queries.append(q)
        meta["keywords"] = [str(k) for k in (data.get("keywords") or [])][:8]
    return queries, meta


def rerank(settings: Settings, llm, question: str, hits: list[dict], *, keep: int) -> list[dict]:
    """LLM 重排：仅在候选数 > keep 时启用；失败即保持原序（不阻塞回答）。"""
    if llm is None or len(hits) <= keep or not settings.retrieval.get("rerank", True):
        return hits[:keep]
    items = []
    for i, h in enumerate(hits, start=1):
        txt = re.sub(r"\s+", " ", h.get("text") or "")[:240]
        items.append(f"[{i}] ({h.get('source_type')}) {txt}")
    try:
        data, _res = llm.chat_json(
            "rerank",
            [{"role": "user", "content": prompts.get("RERANK").format(
                question=question, items="\n".join(items))}],
            prompt_version=prompts.version_of("RERANK"),
            cache_meta={"purpose": "rerank", "n": len(items)},
        )
        scores = {int(x["id"]): float(x.get("score", 0)) for x in (data.get("scores") or [])
                  if str(x.get("id", "")).isdigit()}
    except Exception:
        return hits[:keep]
    if not scores:
        return hits[:keep]
    ranked = sorted(enumerate(hits, start=1),
                    key=lambda t: (-scores.get(t[0], 0), -t[1].get("score", 0)))
    out = []
    for idx, h in ranked[:keep]:
        h = dict(h)
        h["rerank_score"] = scores.get(idx, 0)
        out.append(h)
    # 重排后仍保底：至少保留原始 top2，避免重排把真正答案踢掉
    orig_top = hits[:2]
    seen = {h["chunk_id"] for h in out}
    for h in orig_top:
        if h["chunk_id"] not in seen:
            out[-1] = h
            break
    return out
