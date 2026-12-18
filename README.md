# labs-rag

> 检索与带引用问答：把库内 PDF/笔记切成带坐标的块，FTS5 召回 + LLM 重排，
> 生成带证据编号的回答，并在交付前核验每条论断是否真的落在原文里。
> 版本 `1.54.0` · 包名 `labs_rag` · 6 个模块（约 4,456 行）· 依赖 `labs-core`、`labs-llm`、`labs-reading` · 许可 MIT
> 子仓：<https://github.com/CWave-007/zjnote-labs-rag> ｜ 主仓：<https://github.com/CWave-007/zjnote>

## 1. 定位与在 zjnote 中的位置

本仓负责 zjnote 的「PDF 取词 → 聚行判栏 → 块索引 → 召回 → 带引用回答 → 引用核验」链路：
`index` 建索引与版面缓存，`retrieve`/`query` 检索与重排，`answer` 编排问答，
`verify` 做引用落地核验，`history` 存问答线程。定位是**可回源的检索**，而不是通用语义问答。

- **依赖**：`labs-core`（配置/SQLite/文件）、`labs-llm`（改写/重排/生成/核验）、
  `labs-reading`（渲染、图内文字与 PDF 原语）；直接第三方依赖只有 `pdfplumber>=0.11`。
- **被依赖**：`labs-ingest`（建索引/入库后更新）、`labs-recommend`（检索）以及主仓问答/检索 API。
- **主仓同源模块**：`zjnote/rag/`；版面块语义由 `labs-reading` 消费本仓写入的 `page_layout`。
- **独立安装后能做**：对任意 zjnote 库根建/增量更新索引、做带页锚点的检索、运行引用核验；
  配置好模型后执行带引用的问答与追问。不依赖主仓 `zjnote` 也可导入运行。

## 2. 开源参考与依据

### 2.1 检索底座：SQLite FTS5（trigram）+ 自有召回/重排

- 索引表 `chunks` 保存 `doc_id/page/char_start/char_end/kind/source_type/text`；全文表是
  **external-content FTS5**：`chunks_fts USING fts5(text, content='chunks', tokenize='trigram')`，
  另有触发器保持同步（`labs-core` 迁移 `0001_init.sql` / `0002_fts_triggers.sql`）。
- 选 FTS5 trigram 的原因写在迁移注释：中文子串可检索、英文按 trigram 也能命中；
  查询侧另做中文 2-gram 切分，短中文词 FTS 无命中时才有预算地走 `LIKE` 兜底。
- **不是向量检索**：`retrieve.py` 明确记录「不引向量」——DeepSeek 官方无 embeddings 接口（实测 404），
  一期用「改写 + bm25 + LLM 重排」达到同等召回，注释预留 `EmbedAdapter` 接口位；
  **当前 1.54.0 代码中没有向量检索实现**（包 `__init__` 摘要里的「FTS + 向量双路」是历史愿景，以代码为准）。
- 设计依据（`docs/user/architecture.html`）：「坐标先行、引用即闸门」——回答要能点回原文并框出那一段，
  因此检索走「字面 + 锚点」；文档也如实承认局限：纯口语化、无术语的中文提问语义召回弱于向量方案。

### 2.2 为什么用 pdfplumber，而不是让 PyMuPDF 进主路径

- 索引构建用 `pdfplumber` 抽词框与坐标，坐标一律归一化到 0–1；页面行/栏结构与块锚点同源抽取，
  引用偏移才能与版面精确对齐（`index.py` 模块注释）。
- 主路径不使用 PyMuPDF：其 AGPL 许可会向组合分发传播；仅在 pdfplumber 超时/零页的失败路径上，
  才经 `labs-reading.pdfsrc`（唯一 `fitz` 导入点）做兜底抽取，且仍复用同一套 `_page_layout`。
- 依赖与模块边界可在 `pyproject.toml`（仅 `labs-core`/`labs-llm`/`labs-reading`/`pdfplumber`）与
  `NOTICE` 中核对。

### 2.3 不包装外部 RAG 框架

本仓**未引入** LangChain、LlamaIndex、Haystack 或向量数据库；改写、融合、重排、引用核验与历史
均为仓内模块 + `labs-llm` 的 `chat`/`chat_json` 门面。参考并落地的是 RAG 的通用链路思想：
「查询改写 → 召回 → 重排 → 结构化生成 → 引用核验 → 拒答/降级」，但每一步都按「引用可回源」
重新设计了契约（证据编号、锚点坐标、核验等级），而非套框架默认流程。

### 2.4 评测与依据来源

- 没有接入外部 RAG benchmark/评测框架；仓内可核到的质量证据是契约测试黄金值
  （`tests/test_contract.py`，9 例）与主仓回归：`tests/test_index_retrieve.py`（10 例）、
  `tests/test_answer_verify.py`（6 例）、`tests/test_round50_fts_integrity.py`、`tests/test_round50_search_budget.py`。
- 验证阈值与判据来自 `verify.py` 的规则（重叠阈值 strong=0.22 / weak=0.08，数字与专名硬校验）；
  这些是工程契约，不是学术基准，不代表通用问答准确率。

## 3. 机制与正确性保障

### 3.1 索引与抽取

- **块与版面**：`CHUNK_CHARS=1100`、`OVERLAP_CHARS=170`、`MIN_CHUNK_CHARS=80`；
  `_page_layout` 按基线聚行、按栏缝判栏，双栏页按「左栏全部 → 右栏全部」输出阅读序；
  `LAYOUT_VERSION = 27` 作为版面口径版本，随 `page_layout.lv` 失效旧缓存。
- **抽取兜底**：单篇超时 120 s；抽完校验页覆盖（`COVERAGE_MIN=0.98`），不可信时依次尝试
  `pypdfium2` 文本层、渲染页 + OCR，仍失败则写 `partial_pages` 并显式告警，不静默漏页。
  `_extract_safe` 用独立进程隔离病理性 PDF。
- **写入事务短**：`index_document` 把 PDF 抽取移出写事务，先抽取、再短事务删旧插新；
  `with_pdf=False` 只刷新 note/meta 块；抽取失败保留旧块并记录失败原因。
- **FTS 自检**：`python -m labs_rag.index --verify [--fix] [--deep]` 检查
  `chunks` 与 `chunks_fts_docsize` 的失同步；`data/index.sqlite` 可整体重建。

### 3.2 召回与降级（不静默空结果）

- 两阶段检索：先只取 `(rowid, bm25)` 候选，再分批取正文，避免 JOIN 巨量候选导致冷缓存超时；
  预算分「进程内首查 30 s / 热态 5 s」（可由配置与 `ZJNOTE_SEARCH_*` 覆盖）。
- 超预算不丢结果：先回退完整旧查询路径并标 `degraded=true` 与原因；FTS 报错、幽灵行、
  索引失同步都会写入诊断，`answer` 把它透出到 `degraded_reason`。
- 排序不是纯 bm25：来源权重（`retrieval.weights`）、可定位 PDF 块 ×1.1、标题命中加权；
  论文级聚合（每篇 `per_doc` 上限）、轻量 MMR 去重、证据中至少约 60% 来自可定位原文块。
- 契约测试：双栏检测/阅读序/单栏不误判（合成 PDF 黄金值）、端到端建索引 3 块并命中、
  权重与检索预算回归。

### 3.3 回答与引用核验

- 主链（`answer.ask`）：改写 → 多查询融合检索 → LLM 重排 → `chat_json` 生成 `claims` →
  逐条核验 → 剔除无据论断 → 返回 `Answer`。预算与超时都是硬闸门，命中即拒答并给出原因；
  无命中时区分「库里没有」与「检索降级」。
- 核验分级（`verify`）：L1 规则做 3-gram 重叠（中文按字符 3-gram）、数字一致性、专名一致性；
  跨语言时只用数字/专名硬校验并交 L2。判定 `strong`/`weak`/`unsupported`；
  `unsupported` 从正文剔除并计入 `unanswered`，`weak` 标「弱锚定」；
  L2 仅对边界样本抽样（`MAX_L2=3`），走缓存，不滥用模型。
- 可追溯：每条核验写入 `citation_audit` 表；`history` 持久化线程与消息；
  `Answer.as_dict()` 输出 `stats`（claims/strong/weak/dropped）、耗时与 token 用量。
- 契约测试：`check_claim` 黄金值（重叠 1.0 → strong、无关 → weak、`overlap_ratio` 0.667）、
  问答历史往返、端到端检索；主仓 `test_answer_verify.py` 覆盖拒答与预算降级。
- 资源守护：内置副本 `_compat/resource.py`（与主仓 `zjnote/qa/resource.py` 逐字节一致）提供
  load/可用内存判定；不可用时退回默认「可运行」，不阻塞。

## 4. 快速开始

### 安装（本地源码模式，依赖仓先装）

```bash
pip install -e ../labs-core
pip install -e ../labs-llm
pip install -e ../labs-reading
pip install -e .
# 若包已发布到你的索引：pip install labs-rag
```

### 自检

```bash
python -m labs_rag --selftest        # 校验 LAYOUT_VERSION 与公开接口，不联网、不写库
python -m pytest tests -q            # 契约测试（合成 PDF + tmp_path，不读你的 papers/）
```

### 建索引与检索

```python
import os
os.environ["ZJNOTE_HOME"] = "/path/to/your/library"
from labs_core.config import load_settings
from labs_rag import index, retrieve

s = load_settings()
index.build(s, workers=2)                       # 建/增量更新 data/index.sqlite
hits = retrieve.search(s, "paged attention kv cache", limit=5)
for h in hits:
    print(round(h["score"], 3), h["doc_id"], h["page"], h["source_type"])
```

维护索引（FTS 失同步时重建，只读检查默认不写）：

```bash
python -m labs_rag.index --verify
python -m labs_rag.index --verify --fix
```

### 引用核验与问答

```python
from labs_rag import verify

v = verify.check_claim(
    "PagedAttention manages the KV cache in blocks",
    ["PagedAttention manages the KV cache in non contiguous blocks."])
print(v.verdict, v.overlap, v.reasons)          # strong 1.0 ['重叠充分']

from labs_rag import answer                      # 需要已配置可用的 LLM 路由与密钥
ans = answer.ask(s, "PagedAttention 如何减少显存碎片？", limit=8)
print(answer.answer_text(ans))
```

## 5. 依赖与兼容

- Python `>=3.11`；`labs-core==1.54.0`、`labs-llm==1.54.0`、`labs-reading==1.54.0`、`pdfplumber>=0.11`。
- 与主仓同号策略：版本 `1.54.0`，依赖精确钉到 `==1.54.0`；`.generated.json` 记录源 commit 与文件哈希。
- 检索、索引、核验的 L1 规则不需要模型密钥；改写、重排、生成与 L2 核验需要可用的 LLM 路由。
- 注意 `labs-reading` 为 AGPL-3.0-or-later（核心依赖 PyMuPDF），见 §7。

## 6. 边界与非目标

- **无向量/语义召回**：当前版本只有 FTS5(bm25) + LLM 重排；口语化中文查询可能弱于向量方案。
- **无外部 RAG 框架**：未包装 LangChain/LlamaIndex 等；也不提供外部 benchmark 分数。
- 不负责 PDF 渲染、图卡/表格抽取、页面翻译（`labs-reading`）；不负责入库/元数据核验（`labs-ingest`）；
  不提供 HTTP/前端；没有重排专用模型（重排走 LLM）。
- 引用核验是**规则 + 抽样 LLM** 的工程闸门，不是形式化蕴含或 NLI 证明；跨语言语义支持仍依赖 L2。
- `answer`/`rewrite`/`rerank` 依赖 LLM；无密钥/超预算/无命中时显式拒答或降级，不生成无据回答。
- `verify` 的阈值与分数是工程判据，不应被解读为通用问答准确率。

## 7. 许可与引用

- 本仓许可 **MIT**（`LICENSE`、`NOTICE`）；`NOTICE` 说明内置副本 `_compat/resource.py` 来自主仓
  `zjnote/qa/resource.py`（逐字节复制）。
- PyMuPDF（AGPL）不在本仓直接依赖中，但本仓依赖 `labs-reading`（AGPL-3.0-or-later，含 PyMuPDF）；
  按主仓 `NOTICE` / `SOURCE-OFFER.md`，含本仓的模块组合或离线包按 **AGPL-3.0-or-later** 履行义务。
  需要纯 MIT 复用时，请只取本仓代码并自行替换 PDF 原语/阅读依赖。
- 主仓：<https://github.com/CWave-007/zjnote> ｜ 子仓：<https://github.com/CWave-007/zjnote-labs-rag>

## 8. 来源与维护

本仓是主仓 zjnote 的派生快照：`opensource/build_repos.py` 从 `zjnote/` 复制同名模块，
把仓内导入改为绝对 `labs_*`，并内置 `_compat/resource.py`；生成记录见 `.generated.json`。
主仓是唯一真源：bug 修在主仓，重跑生成器后发布。重建索引不会改动 `papers/` 下的真源文件；
`data/index.sqlite` 是可重建的派生数据。
