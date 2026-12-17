 # CANON-THRAG 项目上下文与进度

更新：2026-12-16（Asia/Shanghai）。本文件是唯一进度入口；文档职责见 [导航](README.md#documents)。

## 目标与范围

基于 TH-RAG 做 CANON-THRAG，目标是形成支持 CCF-C 投稿的研究结果。当前方案在原始层级上构建分支增强索引，用双端扩散和证据卡片选择路径，再通过证据接力和分支覆盖组织多跳回答。[方案与模块边界](docs/idea_digest.md)

## 已完成与当前状态

- 论文事实、方案、实现差异和配置说明已各有独立维护位置；研究笔记及源文证据保留原文。
- 模型适配已改为用户部署的 Qwen3.5-9B，本版采用非思考模式；抽取协议调整和分词器切换已完成本地修改并推送。部署参数的唯一文档来源是 [配置模板](thrag/.env.example)，行为说明见 [配置参考](docs/config_reference.md)。
- 抽取已统一为每 chunk 至多 110 条三元组，使用请求级 JSON Schema 与严格落盘校验；首轮失败按 dataset 记录并继续其他 chunk。独立修复入口为 [repair_graph.py](thrag/index/repair_graph.py)，沿用原 KV 身份合并；pipeline 在抽取后及后续阶段前检查失败，自动修复一次，未解决则停止并保留成功结果与剩余记录。断点进度只由 KV 与 graph 判断，与 fail 逻辑完全分离：不带 `--force` 时保留非连续合法块、只补缺块并从落盘数量继续进度；带 `--force` 时所有选定阶段从头重建。续建加载原 fail 状态且不做对账、筛选或补写，之后仍只在成功时移除对应条目、失败时更新对应条目。
- 新版 [CANON](thrag/canon/) 已提交（`ae5d059`），由分支蒸馏和基于事实的跨分支转移取代旧归一化。三种证据句视图、各路由及证据分配均共用分支索引。固定 Hybrid 并单独关闭整个索引增强的对照仍缺入口。
- 入口支持逐题续跑、模型调用与耗时记录，也可复用每题已选路径比较证据分配。操作见[服务器运行指南](thrag/canon/USAGE.md)。
- 配套[回归用例](thrag/tests/test_canon.py)已更新至 `2b66505`。新版服务器回归及端到端实验结果待记录。
- 已新增 HotpotQA、MultiHop-RAG 的离线检索评测，支持同一轮比较原 TH-RAG、CANON 和各消融的保存日志。用法见 [服务器说明](thrag/SETUP_GUIDE.md#retrieval-evaluation)，指标和分母见 [评测口径](docs/resource_audit.md#retrieval-scoring)。
- 已为新增的 2WikiMultiHopQA 与 MuSiQue-Ans 添加精简短答模板 `thrag/prompt/answer_short_2wiki.py`、`thrag/prompt/answer_short_musique.py`，通过 `--short-prompt` 选择；尚未据此运行生成实验。

<a id="validation"></a>
## 已有验证记录

2026-10-22：初版完成源码与差异静态检查。当时已编写来源关联、层级拆分与合并、路由、证据分配及断点用例，尚未执行。

2026-11-18：本地检索评测小样例已验证两种日志、证据对齐、指标和比较分母，并读通已保存的 8 组 CANON 检索日志。公开 MultiHop 数据重新抽样的题目顺序与已保存结果一致，模拟重叠窗口下 881 道有标准证据的题全部对齐。

当时记录的环境版本：Python 3.10.22、PyTorch 2.14.1+cpu、faiss-cpu 1.15.1、sentence-transformers 5.7.0、transformers 5.19.0、openai 3.26.0、numpy 2.2.6、pytest 9.1.1。安装步骤以 [服务器说明](thrag/SETUP_GUIDE.md#environment)为准，不在这里复制命令。

旧归一化版的 MultiHop 短答实验使用 Qwen3.5-9B 和 e5-base-v2，同为 1,000 题，`v2_full_short` 与 `v2_no_h_short` 的 F1 分别为 68.70% 和 69.30%。配置、问题 ID 和产物路径见 `results/canon/runs/multihop_1000/` 下两组的 manifest（提交 `905d9b3`，工作区有未提交改动）。v2 检索评测中，HotpotQA 有标准证据的 1,000 题中有 999 题进入共同比较，MultiHop 的 881 题中有 879 题进入共同比较。报告见 `results/evaluated/{hotpotqa_1000,multihop_1000}_v2_eval_retrieval.json`。

<a id="data"></a>
## 数据准备状态

- 数据集、模型、语料及实验产物根目录：`/home/data/panzheng/canon-thrag`。
- MultiHop：`contexts.txt` 约 4.7 MB，含 440 篇去重 corpus 文档；当前可直接运行的 `qa.json` 与 `metadata.json` 已恢复为完整 1,000 条，119 条 `null_query` 的答案保留为 `Insufficient information.`。此前的 881 条版本保存在 `contexts881.txt`、`qa881.json` 和 `metadata881.json`，`qa_all.json` 仍保留为原始 QA 备份。
- 1,000 条版本的 `metadata.json` 与 `qa.json` 顺序完全对应；119 条 `null_query` 的 evidence 为空并标记为 preparation issue，但其答案可用于判断模型是否正确回答 `Insufficient information.`。
- HotpotQA：1,000 条抽样已检查，无空答案、空 supporting facts 或不完整 supporting fact。
- UltraDomain：原始 JSONL 位于 `/home/data/panzheng/canon-thrag/datasets/UltraDomain/`（Agriculture、CS、Legal、Mix 四份），来自 Hugging Face `TommyChien/UltraDomain`（dataset commit `aa8a51d523f8fc3c5a0ab90dd16b7f6b9dbb5d0d`，apache-2.0）。已生成可直接运行的 `/home/data/panzheng/canon-thrag/data/ultradomain_agriculture`、`ultradomain_cs`、`ultradomain_legal`、`ultradomain_mix`：每个域固定 100 条 QA。Agri/CS 源文件恰好 100 条，保留全部记录和文件顺序；Legal 从 438 条、Mix 从 130 条中用 seed 42 无放回抽样。`contexts.txt` 写入各域全部 released 文档，去重后为 12/10/94/61 篇；Agri/CS 的 `context_id` 完整，四个子集的源 `length` 合计为 1,949,526/2,047,866/4,773,793/611,161，与 Table 1 的 1.9M/2.0M/4.7M/602K 一致。统一采用 100 题/域，不采用论文每域 125 题。Legal 源文件有 11 组重复问题（23 条），seed 42 样本含其中 1 组 2 条，已保留并在 metadata 标记。
- 2WikiMultiHopQA：原始 dev Parquet 位于 `/home/data/panzheng/canon-thrag/datasets/2WikiMultiHopQA/dev.parquet`，来自 Hugging Face `xanhho/2WikiMultihopQA`（apache-2.0，经 `hf-mirror.com` 下载，sha256 `c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d`）。已生成 `/home/data/panzheng/canon-thrag/data/2wiki_1000`：从 12,576 条 dev 中用 seed 42 采样 1,000 条（compositional 449、comparison 225、bridge_comparison 219、inference 107），`contexts.txt` 去重后为 6,298 段（约 2.8 MB）；metadata 中 supporting facts 完整，无异常。
- MuSiQue：原始 answerable dev JSONL 位于 `/home/data/panzheng/canon-thrag/datasets/MuSiQue/musique_ans_v1.0_dev.jsonl`，来自 Hugging Face `dgslibisey/MuSiQue`（MuSiQue 官方数据许可 CC BY 4.0，经 `hf-mirror.com` 下载，sha256 `15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b`）。已生成 `/home/data/panzheng/canon-thrag/data/musique_1000`：从 2,417 条中用 seed 42 采样 1,000 条（2/3/4 跳为 535/318/147），`contexts.txt` 去重后为 11,515 段（约 5.6 MB）；样本含 2 组重复问题（4 条）已在 metadata 标记，支持段落与 decomposition 无异常，answer_aliases 已保留在 metadata。

新数据集尚未运行抽取或问答。转换算法、metadata 字段和脚本命令仅在 [数据脚本说明](scripts/README.md)维护；运行目录及产物布局见 [服务器说明](thrag/SETUP_GUIDE.md#dataset)。

## 待解决与下一步

1. 核对新版的服务器回归、分支索引及固定少量问题的问答结果，记录实际提交、配置、问题 ID、模型、缓存和结果路径。
2. 固定题集和预算，比较证据句视图、路由方式与证据分配策略。原 TH-RAG 对照从原入口运行。
3. 用新版保存的日志评测 HotpotQA 和 MultiHop-RAG，核对证据召回、共同题集分母及在线开销。
4. 为 2WikiMultiHopQA 和 MuSiQue 补充检索评测 gold 构建与答案别名评测（当前 `judge_retrieval.py` 仅支持 HotpotQA、MultiHop-RAG；MuSiQue 的 `answer_aliases` 暂存在 metadata），再对两个新数据集使用对应短答模板运行抽取与问答。
