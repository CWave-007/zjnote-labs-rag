"""契约测试共用 fixture：合成 PDF / 临时库根 / 造一条文档记录。

**不导入主仓 zjnote，不联网，不读写用户知识库。** 所有路径都在 pytest 的 tmp_path 下。

为什么要自己写 PDF：契约测试要能证明"这个仓拿到一个 PDF 就能干活"，所以样本必须
(a) 可复现（字节稳定）、(b) 许可干净（自造，无第三方版权）、(c) 覆盖关键版面特征
（单栏/双栏、正文/表/图区墨迹）。这里用最小手写 PDF（不依赖 reportlab）。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# 合成 PDF
# ---------------------------------------------------------------------------


def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def make_pdf(path: str | Path, pages: list[list[str]], *,
             two_column_from: int | None = None, ink_boxes: bool = False,
             sizes: list[float] | None = None, gaps: list[float] | None = None) -> Path:
    """写一个最小可解析 PDF。

    pages           每页若干行文本（自上而下，默认 Helvetica 10pt / 14pt 行距）
    two_column_from 从该行号起改为双栏排版（左栏 x=72，右栏 x=310）
    ink_boxes       在每页底部画两个实心黑框（模拟图区墨迹，供图卡识别用）
    sizes           每行字号（模拟标题/正文/小字题注的字号差）
    gaps            每行之前的额外行距倍数（模拟段落间距；1.0 = 正常行距）
    """
    path = Path(path)
    contents: list[bytes] = []
    for lines in pages:
        ops = ["BT", "/F1 10 Tf"]
        y = 760.0
        for i, ln in enumerate(lines):
            size = float(sizes[i]) if sizes and i < len(sizes) else 10.0
            gap = float(gaps[i]) if gaps and i < len(gaps) else 1.0
            if i:
                y -= 14.0 * gap
            x = 72
            if two_column_from is not None and i >= two_column_from:
                x = 310
            ops.append(f"/F1 {size:g} Tf")
            ops.append(f"1 0 0 1 {x} {y:.1f} Tm")
            ops.append(f"({_escape(ln)}) Tj")
        if ink_boxes:
            ops += ["0 0 0 rg", "72 120 120 70 re f", "310 120 120 70 re f"]
        ops.append("ET")
        contents.append("\n".join(ops).encode("latin-1"))

    objs: list[bytes] = []

    def add(body: bytes) -> int:
        objs.append(body)
        return len(objs)

    cards_obj = 1
    pages_obj = 2
    font_obj = 3
    add(b"<< /Type /Catalog /Pages %d 0 R >>" % pages_obj)          # 1
    add(b"PLACEHOLDER_PAGES")                                       # 2
    add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")  # 3
    kids = []
    for body in contents:
        c_no = add(b"<< /Length %d >>\nstream\n" % len(body) + body + b"\nendstream")
        p_no = add(
            ("<< /Type /Page /Parent %d 0 R /MediaBox [0 0 612 792] "
             "/Resources << /Font << /F1 %d 0 R >> >> /Contents %d 0 R >>"
             % (pages_obj, font_obj, c_no)).encode()
        )
        kids.append(p_no)
    objs[pages_obj - 1] = (
        "<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join(f"{k} 0 R" for k in kids), len(kids))
    ).encode()

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref_at = len(out)
    out += b"xref\n0 %d\n" % (len(objs) + 1)
    out += b"0000000000 65535 f \n"
    for off in offsets[1:]:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref_at)
    path.write_bytes(bytes(out))
    return path


# ---------------------------------------------------------------------------
# 临时库根
# ---------------------------------------------------------------------------

def _labs_core():
    import labs_core  # noqa: F401  (仅用于确认可用性；不同仓的测试按需 import)
    return labs_core


def make_library(tmp_path: Path, *, name: str = "lib") -> Path:
    """建一个空库根（papers/ notes/ data/），并把 ZJNOTE_HOME 指过去。"""
    root = Path(tmp_path) / name
    for d in ("papers", "notes", "data"):
        (root / d).mkdir(parents=True, exist_ok=True)
    os.environ["ZJNOTE_HOME"] = str(root)
    return root


def make_settings(tmp_path: Path):
    """返回 (settings, conn)：已迁移的空库。"""
    from labs_core.config import load_settings
    from labs_core import store
    root = make_library(tmp_path)
    s = load_settings(root=root)
    s.ensure_dirs()
    conn = store.connect(s)
    store.migrate(s, conn)
    return s, conn


DEMO_META = {
    "title": "Efficient Serving of Large Language Models with Paged Attention",
    "authors": ["Wei Zhang", "Ana Silva", "Kenji Mori"],
    "year": "2024",
    "venue": "Proceedings of the 2024 ACM Symposium on Systems",
    "doi": "10.1145/1234567.7654321",
    "arxiv": "2401.00001",
    "bibkey": "zhang2024efficient",
    "type": "paper",
    "pub_type": "conference",
    "status": "read",
}


def insert_doc(conn, settings=None, *, doc_id: str = "ml.serving/demo-paper", meta: dict | None = None,
               **fields):
    """插一条最小 documents 记录（+ 真源 meta.json），供引用格式化等下游测试用。"""
    domain, paper_id = doc_id.split("/", 1)
    m = dict(DEMO_META if meta is None else meta)
    if settings is not None:                      # 真源文件：papers/<domain>/<paper_id>/meta.json
        d = Path(settings.library_root) / "papers" / domain / paper_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    row = {
        "doc_id": doc_id, "domain": domain, "paper_id": paper_id,
        "title": m.get("title"), "authors_json": json.dumps(m.get("authors") or []),
        "year": int(m.get("year") or 0) or None, "venue": m.get("venue"),
        "doi": m.get("doi"), "arxiv": m.get("arxiv"), "bibkey": m.get("bibkey"),
        "status": m.get("status"), "has_pdf": 0, "has_note": 0,
    }
    row.update(fields)
    cols = ", ".join(row)
    conn.execute(f"insert or replace into documents ({cols}) values ({', '.join('?' * len(row))})",
                 tuple(row.values()))
    conn.commit()
    return doc_id

# ---------------------------------------------------------------------------
# 已抽好的页面行数据（page_layout 行）
# ---------------------------------------------------------------------------
# 这块数据是**实测产物**：主仓 v1.44.28 的 `rag.index._page_layout()` 对
# `make_pdf(..., sizes=..., gaps=...)` 合成页的输出（标题 17pt / 正文 10pt / 题注 9pt，段落有间距）。
# 为什么固化而不是"测试里现算"：`_page_layout` 属于 labs-rag（读 PDF 取词→聚行判栏），
# labs-reading 的契约是"拿到页行数据后产出块语义"，所以输入必须是稳定的既有事实。
DEMO_PAGE = json.loads(r'''{"width":612,"height":792,"cols":{"kind":"one","gutter":0.0,"bands":[{"i":0,"x0":0.0,"x1":1.0}],"ratio":0.917,"gutter_score":0.0,"signals":{"seg_ratio":0.917,"scan":0.0,"gutter_word":null,"gutter_body":null,"gutter_scan":null,"source":null},"body_gutter":null,"body_gutter_band":null,"split_gutter":null},"lines":[{"n":0,"cs":0,"ce":59,"x0":0.1176,"y0":0.0234,"x1":0.9035,"y1":0.0448,"t":"PagedAttention: Efficient Memory Management for LLM Serving","size":17.0,"c":-1},{"n":1,"cs":60,"ce":92,"x0":0.1176,"y0":0.0587,"x1":0.3565,"y1":0.0713,"t":"Wei Zhang, Ana Silva, Kenji Mori","size":10.0,"c":-1},{"n":2,"cs":93,"ce":101,"x0":0.1176,"y0":0.092,"x1":0.1896,"y1":0.1072,"t":"Abstract","size":12.0,"c":-1},{"n":3,"cs":102,"ce":172,"x0":0.1176,"y0":0.1117,"x1":0.6607,"y1":0.1243,"t":"We present vLLM, a serving system that improves throughput by managing","size":10.0,"c":-1},{"n":4,"cs":173,"ce":241,"x0":0.1176,"y0":0.1294,"x1":0.629,"y1":0.142,"t":"the KV cache in non-contiguous blocks, cutting memory fragmentation.","size":10.0,"c":-1},{"n":5,"cs":242,"ce":256,"x0":0.1176,"y0":0.1663,"x1":0.2365,"y1":0.1814,"t":"1 Introduction","size":12.0,"c":-1},{"n":6,"cs":257,"ce":325,"x0":0.1176,"y0":0.1859,"x1":0.6316,"y1":0.1986,"t":"Large language model serving is limited by KV cache memory. Existing","size":10.0,"c":-1},{"n":7,"cs":326,"ce":393,"x0":0.1176,"y0":0.2036,"x1":0.6217,"y1":0.2163,"t":"systems store the cache contiguously and waste much of that budget.","size":10.0,"c":-1},{"n":8,"cs":394,"ce":445,"x0":0.1176,"y0":0.2435,"x1":0.4683,"y1":0.2549,"t":"Table 1: Throughput comparison (tokens per second).","size":9.0,"c":-1},{"n":9,"cs":446,"ce":469,"x0":0.1176,"y0":0.2612,"x1":0.286,"y1":0.2726,"t":"vLLM 2200 baseline 1200","size":9.0,"c":-1},{"n":10,"cs":470,"ce":522,"x0":0.1176,"y0":0.3001,"x1":0.47,"y1":0.3114,"t":"Figure 1: Paged KV cache layout used by the runtime.","size":9.0,"c":-1},{"n":11,"cs":523,"ce":593,"x0":0.1176,"y0":0.3168,"x1":0.6162,"y1":0.3294,"t":"Blocks are indexed by a block table mapping logical to physical slots.","size":10.0,"c":-1}]}''')


def seed_pdf(settings, doc_id: str = "ml.serving/demo", *, pages: list[list[str]] | None = None,
             ink_boxes: bool = False) -> Path:
    """在库根里放一份合成 PDF（papers/<domain>/<paper_id>/paper.pdf）+ meta.json。"""
    domain, pid = doc_id.split("/", 1)
    d = Path(settings.library_root) / "papers" / domain / pid
    d.mkdir(parents=True, exist_ok=True)
    pdf = d / "paper.pdf"
    make_pdf(pdf, pages or [["Page one body text for rendering test.",
                             "A second line of body text appears here."]], ink_boxes=ink_boxes)
    (d / "meta.json").write_text(json.dumps({"title": "demo", "pdf": "paper.pdf", "id": pid,
                                             "domain": domain}, ensure_ascii=False), encoding="utf-8")
    return pdf


def seed_page_layout(conn, doc_id: str = "ml.serving/demo", page: int = 1, *, fixture=None,
                     lv: int = 999) -> dict:
    """把已抽好的页行数据写进 `page_layout`（lv 给大值：跳过"读路径自愈"重抽）。"""
    fx = fixture or DEMO_PAGE
    conn.execute(
        "insert or replace into page_layout (doc_id,page,width,height,lines_json,cols_json,lv)"
        " values (?,?,?,?,?,?,?)",
        (doc_id, page, fx["width"], fx["height"], json.dumps(fx["lines"], ensure_ascii=False),
         json.dumps(fx["cols"], ensure_ascii=False), lv))
    conn.commit()
    return fx
