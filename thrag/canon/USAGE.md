# CANON 服务器运行指南

本文件只维护增强包的运行操作。模型与依赖的安装、凭据及原始数据准备见 [原系统环境说明](../SETUP_GUIDE.md#environment)；模块算法见 [方案文档](../../docs/idea_digest.md)，开关含义见 [配置参考](../../docs/config_reference.md#canon)。

以下命令在服务器仓库的 `thrag/` 目录及现有环境中执行。修改现有 `.env` 时，仅按 [共享模板](../.env.example) 补充 CANON 字段，保留原服务地址、密钥和实际路径。

<a id="prepare"></a>
## 1. 准备输入与派生产物

从 `<storage_root>/results/index/` 读取同一次抽取的 `<dataset>_graph.json` 和 `<dataset>_kv_store.json`。两者的 chunk 与内容须对应，抽取失败须已修复。已有这两份文件即可准备索引，无需重抽事实或重建 GEXF、FAISS。检索与问答阶段另读 `data/<dataset>/qa.json`。

```bash
python -u -m canon.pipeline --dataset multihop_1000 --sentence-view raw --steps prepare
```

首次准备需要可用的 Qwen 服务和本地 E5。程序复用或生成基础证据向量，再为全数据集的分支蒸馏摘要和两条典型问法。缺少缓存时，直接运行问答也会先完成这一步，包括选择 `a` 或 `baseline` 时。离线批次成功即保存，正常重跑会续用已完成的结果。

从旧版迁移时，移除旧命令中的 `--hierarchy` 和 `--soft-links`。现有 `.env` 中的旧归一化字段会被忽略，旧层级产物可留在原处。

<a id="full"></a>
## 2. 运行增强问答

以下短答命令使用原句视图、Hybrid 路由、证据接力和分支覆盖。数据集名称可按需替换。

```bash
python -u -m canon.pipeline --dataset multihop_1000 --sentence-view raw --routing hybrid --bridge on --balance on --steps generate_short
```

首次试跑可在末尾加 `--limit 3`。这只限制问答题数，试跑和全量运行共用分支索引。准备完成后，终端的 `Sentence view:` 显示实际句子视图。

<a id="short-prompt"></a>
### 指定短答提示词

用 `--short-prompt FILE.py` 手动选择短答模板，可与模块开关一起使用：

```bash
python -m canon.pipeline --dataset multihop_1000 --sentence-view raw --routing hybrid --steps generate_short --short-prompt prompt/answer_short.py
```

模板变量、默认文件、路径规则和源码注释的写法见 [短答模板说明](../SETUP_GUIDE.md#short-prompt)。参数用于 `generate_short`；同一命令包含多个生成阶段时，模板选择仅作用于短答。模板在运行开始时加载并校验。

`manifest.json` 的 `identity.short_prompt` 保存模板来源、源文件与实际文本指纹，以及实际使用的用户/系统提示文本。逐题检查点和 `answers.json` 在 `meta.short_prompt` 记录来源与指纹。所选模板计入运行指纹，供运行目录与逐题断点校验使用。

| 运行阶段 | 用途 |
|---|---|
| `--steps generate_short` | 生成短答案 |
| `--steps generate_long` | 生成长答案，使用长答 K1/K2 |
| `--steps retrieve` | 只记录检索结果，不生成最终答案，使用短答 K1/K2 |
| 不传 `--steps` | 准备派生产物并生成短答案 |

复用已准备好的索引和句子视图时，A 的在线检索无需路由模型。B、Hybrid 和原标签选择器会调用路由模型，生成最终答案也需要模型服务。

限定运行范围可加 `--limit 10`，或用 `--question-indices 0 3 7` 指定原 `qa.json` 的零起始行号，两者互斥。重复问题文本保留各自的行号和问题 ID。

<a id="switches"></a>
## 3. 切换句子视图与消融

与上面的 `raw` 组比较时，下面两组只改句子视图。`triple` 加事实前缀，`llm` 对需要消歧的句子调用 Qwen 补前缀。首次使用某个视图会准备对应句向量，分支摘要和问法共用。

```bash
python -u -m canon.pipeline --dataset multihop_1000 --sentence-view triple --routing hybrid --bridge on --balance on --steps generate_short
python -u -m canon.pipeline --dataset multihop_1000 --sentence-view llm --routing hybrid --bridge on --balance on --steps generate_short
```

- **比较路由**时，将 `--routing hybrid` 切为 `--routing a`、`--routing b` 或 `--routing baseline`。最后一种在 CANON 内复用逐层标签选择器。原 TH-RAG 对照仍从原 `pipeline.py` 运行。
- **比较证据分配**时，用 `--bridge off` 关闭候选句的接力加分，用 `--balance off` 关闭 chunk 的保护与覆盖选择。要固定每题的路径，可加 `--routing-from RUN_DIR`，将 `RUN_DIR` 换为完整组的运行目录或阶段目录。来源需有对应题目的成功检查点，索引、句子视图、路由模型及设置须匹配。复用路径后重新分配证据、生成答案。比较选路耗时时使用实际执行路由的记录。

增强索引是上述组合的固定前置步骤。整体验证索引贡献所缺的对照见[方案文档](../../docs/idea_digest.md#validation)。

<a id="outputs"></a>
## 4. 产物、缓存与续跑

所有增强版产物位于 `<storage_root>/results/canon/`。下表的证据目录和索引目录分别由终端的 `Evidence artifacts` 和 `Routing index` 给出。

| 相对位置 | 内容 |
|---|---|
| `artifacts/<dataset>/evidence-<fingerprint>/` | 基础证据目录，含原句、事实来源、句子与词表向量 |
| `<证据目录>/routing-index-<模型ID>/` | 路由索引目录。`hierarchy.json` 保存层级、分支文本和事实转移，`branch_views.npy` 保存摘要及问法向量，`profiles.sqlite3` 保存蒸馏进度。模型 ID 经过 URL 编码 |
| `<证据目录>/sentences-triple/vectors.npy` | 三元组前缀视图的句向量 |
| `<索引目录>/sentences-llm/` | `vectors.npy` 为消歧视图的句向量，`prefixes.sqlite3` 在有待消歧句时保存前缀进度 |
| `runs/<dataset>/<run-id>/manifest.json` | 实际配置、代码与输入身份、模型、问题 ID、阶段状态 |
| `runs/<dataset>/<run-id>/<stage>/questions/` | 原子写入的逐题检查点，含错误和检索详情 |
| `runs/<dataset>/<run-id>/<stage>/answers.json` | 按输入顺序保存的短答或长答，附问题 ID 与运行信息 |
| `runs/<dataset>/<run-id>/<stage>/retrievals.jsonl` | 路径、句子/来源、chunk、回退、usage 和耗时 |

默认运行 ID 根据有效配置与输入生成。显式 `--run-id NAME` 不能复用于另一套输入或配置。重复同一命令会复用成功的逐题检查点，并重试失败题。

`--steps generate_short --force` 重跑所选问题并复用已有索引。只有阶段包含 `prepare`（包括默认阶段组合）且传入 `--force` 时，才会重建基础证据、路由索引及当前句子视图。`.building` 是产物写入锁，异常退出后应先确认写入进程已结束，再清理遗留锁。

服务在相同 URL 和模型 ID 下更换权重无法自动识别，更新部署后需显式重跑相关结果。manifest 中原抽取 SHA256 标识输入快照；当前模型配置不能倒推原始抽取时的模型或 commit。

这些文件是运行记录，不是自动评测报告。现有答案评测按问题文本对齐等限制见 [评测审计](../../docs/resource_audit.md#evaluation)。

<a id="tests"></a>
## 5. 服务器回归检查

同步代码和配置后，可在服务器执行：

```bash
python -m pytest tests/test_canon.py -q
python -m pytest -q
```

此处只提供命令。实际执行及验证状态统一见 [PROJECT_CONTEXT.md](../../PROJECT_CONTEXT.md)。
