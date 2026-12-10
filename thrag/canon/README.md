# CANON 增强模块

本包从原始抽取 JSON/KV 构建分支增强索引，在线选路后，在所选实体的完整证据池内排序。各路由和句子视图共用分支索引，证据接力与分支覆盖可单独切换。

## 文档

- [服务器运行、模块切换与消融](USAGE.md)
- [方法与模块边界](../../docs/idea_digest.md)
- [配置含义](../../docs/config_reference.md#canon)
- [配置默认值](../.env.example)
- [项目进度与验证状态](../../PROJECT_CONTEXT.md)

## 代码结构

| 位置 | 职责 |
|---|---|
| [core/](core/) | 方法配置、证据与来源、句子视图、离线批请求和派生产物 |
| [hierarchy/](hierarchy/) | 原始层级、分支摘要与问法、基于事实的跨子主题转移 |
| [routing/](routing/) | 现有选择器适配、A 扩散、B 证据卡片、融合 |
| [allocation/](allocation/) | 独立开关的桥梁加权与分支覆盖 |
| [retriever.py](retriever.py) | 组合模块并输出句子、路径与 chunk |
| [pipeline.py](pipeline.py) | 增强版运行入口与逐题断点 |
| [回归用例](../tests/test_canon.py) | 使用模拟客户端和小型向量的测试 |

分支材料按 `(topic_id, subtopic_id)` 归集，同一子主题节点可属于多个父主题。原 [GraphRAG](../generate/graph_rag.py) 接收注入的检索器、客户端、配置和 chunk 表，负责生成最终答案。

本包不设置修复版基线预设，不自动比较实验结果或生成修复贡献报告。
