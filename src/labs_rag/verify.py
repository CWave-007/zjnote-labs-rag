"""引用核验：把"模型说引用了 [2]"变成"证据确实支持这句话"。

两级：
  L1 规则（默认，零成本）——引用存在性、段落重叠度、数字一致性、实体一致性；
  L2 LLM（抽样，仅对边界样本）——"这段原文确实支持该论断吗"，走缓存。

判定：
  strong       有对应证据且重叠充分、数字全在证据里
  weak         有对应证据但重叠偏低 / 数字缺失 → 前端标"弱锚定"
  unsupported  引用越界或与证据无关 → 从答案里剔除，计入 unanswered
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from labs_core.config import Settings

_NUM = re.compile(r"\d+(?:\.\d+)?%?")
_ENTITY = re.compile(r"\b[A-Z][A-Za-z0-9\-]{2,}\b")
_CJK = re.compile(r"[\u4e00-\u9fff]")


@dataclass
class Verdict:
    verdict: str = "unsupported"
    overlap: float = 0.0
    reasons: list[str] = field(default_factory=list)
    numbers_missing: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"verdict": self.verdict, "overlap": round(self.overlap, 4),
                "reasons": self.reasons, "numbers_missing": self.numbers_missing}


# ---------------------------------------------------------------------------
# L1 规则
# ---------------------------------------------------------------------------

def _grams(text: str, n: int = 3) -> set[str]:
    t = re.sub(r"\s+", " ", (text or "").lower())
    if _CJK.search(t):
        return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}
    toks = re.findall(r"[a-z0-9]{2,}", t)
    return set(toks)


def overlap_ratio(claim: str, evidence: str) -> float:
    """claim 的 3-gram 有多少能在证据里找到（防止"引用了一段不相关原文"）。"""
    cg = _grams(claim)
    if not cg:
        return 0.0
    eg = _grams(evidence)
    return len(cg & eg) / len(cg)


def check_claim(claim: str, evidences: list[str], *, strong: float = 0.22,
                weak: float = 0.08) -> Verdict:
    if not evidences:
        return Verdict("unsupported", 0.0, ["无引用证据"])
    joined = "\n".join(evidences)

    # 跨语言（中文论断 vs 英文原文）：字符 n-gram 重叠天然≈0，不能据此判"无依据"。
    # 此时 L1 只做"数字与专名是否出现在证据里"的硬校验，语义支持交给 L2 评审。
    cross_lang = bool(_CJK.search(claim)) != bool(_CJK.search(joined))
    if cross_lang:
        numbers = [n for n in _NUM.findall(claim)]
        missing = [n for n in numbers if n not in joined][:5]
        ents = list(set(_ENTITY.findall(claim)))
        ent_missing = [e for e in ents if e.lower() not in joined.lower()][:5]
        if missing:
            return Verdict("unsupported", 0.0,
                           [f"跨语言核对失败：数字未在证据中出现: {', '.join(missing)}"], missing)
        if len(ent_missing) >= 3 and len(ents) >= 4:
            return Verdict("unsupported", 0.0,
                           [f"跨语言核对失败：多个专名未在证据中出现: {', '.join(ent_missing)}"])
        return Verdict("weak", 0.0, ["跨语言：需 L2 语义核验"], [])

    ratio = overlap_ratio(claim, joined)
    eq_grams = _grams(joined)

    # 数字必须出现在证据里（"模型编了个数字"是最常见的幻觉）
    numbers = [n for n in _NUM.findall(claim)]
    missing = [n for n in numbers if n not in joined][:5]

    reasons = []
    if missing:
        reasons.append(f"数字未在证据中出现: {', '.join(missing)}")
    ents = [e for e in set(_ENTITY.findall(claim))]
    ent_missing = [e for e in ents if e.lower() not in joined.lower()][:3]
    if len(ent_missing) >= 3:
        reasons.append(f"多个专名未在证据中出现: {', '.join(ent_missing)}")

    if ratio >= strong and not missing:
        return Verdict("strong", ratio, reasons or ["重叠充分"])
    if ratio >= weak or (ratio >= 0.04 and not missing and len(claim) < 40):
        return Verdict("weak", ratio, reasons or ["重叠偏低，需人工复核"], missing)
    return Verdict("unsupported", ratio, reasons or [f"与证据几乎无重叠({ratio:.3f})"], missing)


def verify_claims(claims: list[dict], evidence_text: dict[int, str]) -> list[dict]:
    """给每条 claim 打锚定强度。claims[*]['citations'] 是 1-based 证据编号。"""
    out = []
    for i, c in enumerate(claims, start=1):
        cids = [int(x) for x in (c.get("citations") or []) if isinstance(x, (int, str)) and str(x).isdigit()]
        texts = [evidence_text[j] for j in cids if j in evidence_text]
        v = check_claim(c.get("text", ""), texts)
        out.append({
            "idx": i,
            "text": c.get("text", ""),
            "citations": cids,
            "anchor_strength": v.verdict,
            "verification": v.as_dict(),
        })
    return out


# ---------------------------------------------------------------------------
# L2 LLM（抽样）
# ---------------------------------------------------------------------------

def llm_verify(settings: Settings, llm, claim: str, evidence: str, *, task: str = "verify_claim") -> dict:
    """调用 flash 判断 support/partial/unsupported；走缓存（同输入不重复花钱）。"""
    from labs_llm import prompts

    prompt = prompts.get("VERIFY_CLAIM").format(
        claim=claim[:1200], evidence=evidence[:3000])
    try:
        data, res = llm.chat_json(task, [{"role": "user", "content": prompt}],
                                  prompt_version=prompts.version_of("VERIFY_CLAIM"),
                                  cache_meta={"purpose": "verify_claim"})
    except Exception as e:
        return {"verdict": "unknown", "why": f"L2 调用失败: {type(e).__name__}", "cached": False}
    if not isinstance(data, dict):
        return {"verdict": "unknown", "why": "L2 返回非 JSON", "cached": res.cached}
    verdict = str(data.get("verdict", "unknown")).lower()
    if verdict not in ("support", "partial", "unsupported"):
        verdict = "unknown"
    return {"verdict": verdict, "why": str(data.get("why", ""))[:200],
            "quotes": data.get("evidence_quotes") or [], "cached": res.cached}


def needs_l2(verdict: dict) -> bool:
    """只有边界样本才值得花 LLM：弱锚定 或 数字缺失但重叠够。"""
    if verdict.get("anchor_strength") == "weak":
        return True
    v = verdict.get("verification") or {}
    return bool(v.get("numbers_missing")) and v.get("overlap", 0) > 0.1


def claim_hash(text: str) -> str:
    return hashlib.sha1((text or "").strip().encode()).hexdigest()[:16]


def record_audit(conn, *, ref: str, claim: str, verdict: str, method: str,
                 evidence: dict | None = None) -> None:
    import json
    import time
    conn.execute(
        "INSERT INTO citation_audit(audit_id, ref, claim_hash, verdict, method, evidence_json, at)"
        " VALUES(?,?,?,?,?,?,?)",
        (hashlib.sha1(f"{ref}|{claim}|{time.time_ns()}".encode()).hexdigest()[:16], ref,
         claim_hash(claim), verdict, method,
         json.dumps(evidence or {}, ensure_ascii=False), time.strftime("%Y-%m-%dT%H:%M:%S")))
    conn.commit()
