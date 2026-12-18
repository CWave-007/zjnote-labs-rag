"""labs-rag 契约测试：栏判定 / 阅读序 / 索引与检索 / 引用落地自检 / 问答历史。

本仓承担"PDF 取词 → 聚行判栏"（`_page_layout`）与"块索引 → 召回"两件事，
所以双栏检测的黄金值放在这里（labs-reading 只吃已抽好的页行数据）。

黄金值来源：主仓 zjnote v1.44.28 在同样 fixture 上的实测输出。
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

from fixtures import make_settings, make_pdf

DOC = "ml.serving/demo"
LEFT = [f"Left column body text number {i:02d} runs here." for i in range(14)]
RIGHT = [f"Right column body text number {i:02d} runs here." for i in range(14)]


def test_main_repo_not_importable():
    assert importlib.util.find_spec("zjnote") is None, "测试环境里存在主仓 zjnote，独立性验证无效"


def test_layout_version_is_int():
    """版面口径版本号存在且为正整数：下游 sidecar 靠它判"要不要重抽"。"""
    from labs_rag import index as IDX
    assert isinstance(IDX.LAYOUT_VERSION, int) and IDX.LAYOUT_VERSION > 0


def test_two_column_detection_golden(tmp_path):
    """双栏判定黄金值（主仓实测 gutter=0.47，28 行，栏号 {0,1}）。

    为什么这条最关键：双栏被当单栏读，是"读出来是乱码"的头号原因
    （左右两栏同一基线的词会被并成一行）。
    """
    from labs_rag import index as IDX
    pdf = make_pdf(tmp_path / "two.pdf", [LEFT + RIGHT], two_column_from=len(LEFT))
    import pdfplumber
    with pdfplumber.open(str(pdf)) as doc:
        lines, cols = IDX._page_layout(doc.pages[0])
    assert cols["kind"] == "two", cols
    assert 0.42 <= cols["gutter"] <= 0.55, cols["gutter"]
    assert len(lines) == 28
    assert sorted({ln["c"] for ln in lines}) == [0, 1], "栏号必须分成 0/1 两栏"


def test_two_column_reading_order(tmp_path):
    """阅读序：左栏 14 行全部排在右栏之前（否则双栏页读出来是跳行乱码）。"""
    from labs_rag import index as IDX
    pdf = make_pdf(tmp_path / "two.pdf", [LEFT + RIGHT], two_column_from=len(LEFT))
    import pdfplumber
    with pdfplumber.open(str(pdf)) as doc:
        lines, _cols = IDX._page_layout(doc.pages[0])
    texts = [ln["t"] for ln in lines]
    assert all(t.startswith("Left") for t in texts[:14]), texts[:3]
    assert all(t.startswith("Right") for t in texts[14:]), texts[14:17]
    assert texts[0].startswith("Left column body text number 00")


def test_single_column_detection(tmp_path):
    """单栏页不能被误判成双栏（误判会把每行拦腰切开）。"""
    from labs_rag import index as IDX
    rows = [f"Single column body line {i:02d} with enough words to look like prose." for i in range(16)]
    pdf = make_pdf(tmp_path / "one.pdf", [rows])
    import pdfplumber
    with pdfplumber.open(str(pdf)) as doc:
        lines, cols = IDX._page_layout(doc.pages[0])
    assert cols["kind"] == "one", cols
    assert len(lines) == 16


def _seed_library(settings):
    d = pathlib.Path(settings.papers_dir) / "ml.serving" / "demo"
    d.mkdir(parents=True, exist_ok=True)
    make_pdf(d / "paper.pdf", [[
        "PagedAttention manages the KV cache in non contiguous blocks.",
        "We present a serving system that reduces memory fragmentation substantially.",
        "Throughput improves because blocks are shared across sequences."]])
    (d / "meta.json").write_text(json.dumps({
        "title": "PagedAttention for LLM Serving", "authors": ["Wei Zhang"], "year": "2024",
        "venue": "ACM SoCC", "doi": "10.1145/1.2", "pdf": "paper.pdf"}, ensure_ascii=False),
        encoding="utf-8")
    (d / "note.md").write_text("# 笔记\n\n## 一句话\n用分页块管理 KV cache。\n", encoding="utf-8")


def test_index_and_retrieve(tmp_path):
    """端到端：合成 PDF + 笔记 → 建索引 3 个块 → 检索命中该文档第 1 页。"""
    from labs_rag import index as IDX, retrieve as RT
    s, _conn = make_settings(tmp_path)
    _seed_library(s)
    n = IDX.index_document(s, DOC, with_pdf=True)
    assert n == 3, f"索引块数应为 3，实际 {n}"
    hits = RT.search(s, "paged attention kv cache", limit=5)
    assert hits, "检索没有命中"
    top = hits[0]
    assert top["doc_id"] == DOC and top["page"] == 1
    assert top["title"] == "PagedAttention for LLM Serving"
    assert "PagedAttention" in top["text"]
    assert 0.0 < float(top["score"]) <= 5.0
    assert RT.search(s, "zzz-unlikely-token", limit=3) == []


def test_vendored_resource_guard():
    """内置副本（原 qa/resource.py）可用：资源闸门返回 (ok, 说明)。"""
    from labs_rag._compat import resource as RES
    ok, why = RES.room()
    assert isinstance(ok, bool) and isinstance(why, str) and why


def test_verify_claim_golden():
    """引用落地自检黄金值：重叠充分 → strong；无关 → weak；重叠率 0.667。"""
    from labs_rag import verify as VF
    good = VF.check_claim("PagedAttention manages the KV cache in blocks",
                          ["PagedAttention manages the KV cache in non contiguous blocks."])
    bad = VF.check_claim("The moon is made of cheese",
                         ["PagedAttention manages the KV cache in blocks."])
    assert good.verdict == "strong" and good.overlap == pytest.approx(1.0)
    assert good.reasons == ["重叠充分"]
    assert bad.verdict == "weak" and bad.overlap < 0.22
    assert VF.overlap_ratio("abc def ghi", "abc def xyz") == pytest.approx(0.667, abs=1e-3)


def test_history_roundtrip(tmp_path):
    """问答历史落库可读回（线程 + 消息 id 都要有）。"""
    from labs_rag import history as HIS
    s, _conn = make_settings(tmp_path)
    r = HIS.append(s, thread_id=None, question="什么是 paged attention",
                   answer={"text": "分页注意力。", "cites": []})
    assert r["thread_id"] and r["msg_id"]
    ths = HIS.threads(s)
    assert len(ths) == 1 and ths[0]["thread_id"] == r["thread_id"]
    one = HIS.thread(s, r["thread_id"])
    assert one is not None
