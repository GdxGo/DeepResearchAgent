# M2 第一周 · 知识库和向量检索实测

2026-12-14，Windows，Python 3.13.9，Docker Compose，PostgreSQL 17.12，pgvector 1.0.0。使用本机 CPU 运行 [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3)。[逐题结果](knowledge-baseline.json)保留索引版本、问题、排名、片段坐标、余弦相似度和耗时。

## 验收

| 工作 | 实测结果 |
|---|---|
| Day 1 数据库 | 容器健康，端口仅绑定 127.0.0.1:55432。重启后使用相同索引版本读到 291 条向量 |
| Day 2 数据结构 | Alembic 0001 创建 vector 扩展及 6 张业务表。运行 `alembic check` 无结构差异 |
| Day 3 本地编码 | 真实 E5 模型通过中英文语义测试，291 条向量全部为 384 维，单位长度的最大绝对误差小于 0.000001 |
| Day 4 首次导入 | 17 页保留元数据，13 页有正文。4 页无正文，不把摘要当作正文建向量。291 个片段，23 种不同编码输入 |
| Day 5 增量更新 | 首次导入约 18.08 秒，含懒加载。再次导入约 0.12 秒，新增片段和向量均为 0，编码调用为 0。测试覆盖更新、旧版本读取和失败回滚 |
| Day 6 检索 | pgvector 精确余弦距离，按索引和编码器版本过滤。支持同步和异步查询，同分按片段 ID 排序。未启用近似索引 |
| Day 7 回归 | 开启数据库和 E5 测试后 72 项通过，Ruff、格式检查、依赖锁定、离线取消及恢复演示通过 |

291 个片段中有大量重复的合成填充段，编码前按实际输入去重。23 是首次计算的不同输入数，数据库仍按片段保存 291 条向量以保留原文坐标。首轮的高复用率不能外推到其他语料。

## 检索对照

所有问题都搜索同一版本的 291 个片段，使用完整问题，不预选网页。按每道有答案题在前五名中覆盖的标准原文区间比例取平均。MRR@5 取首个命中的倒数排名，未命中计零。每个结果均校验快照 ID 和原文区间。

| 问题集 | 方法 | Recall@5 | MRR@5 | 中位耗时 | P95 |
|---|---|---:|---:|---:|---:|
| 原始中文 | BM25 | 100% | 0.95 | 21.87 ms | 25.22 ms |
| 原始中文 | E5 | 100% | 0.95 | 15.57 ms | 18.59 ms |
| 英文改写 | BM25 | 60% | 0.60 | 21.38 ms | 23.81 ms |
| 英文改写 | E5 | 80% | 0.80 | 15.50 ms | 17.57 ms |

原始 12 题中的 10 道有答案题用于计算召回率和排名，另 2 题只计入耗时。英文改写共 10 题，复用相同标注，属于诊断样本，未做独立留出。每个查询在预热后运行一次，样本很少。BM25 已将片段读入内存，每次查询重新统计词频。E5 已加载模型，计时包含查询编码和数据库往返。结果不能用于估计冷启动、在线研究请求延迟或报告正确率。

- 英文跨章节问题 `section-01`、`section-02` 和对比题 `compare-01` 只有 E5 覆盖了标准证据。
- 英文 `version-01` 只有 BM25 找到要求的 v2.1 版本。`compare-02` 两种方法均未召回正确片段。中文版本题中两种方法均把旧版本排在第一位。
- 无答案时向量检索仍会返回近邻。相似度仅用于排序，不能单独证明资料充分。接入研究图时需保留拒答、缺口分析和核验。

## 运行和复现

首次安装参考 [README](../README.md)。本地随机密码保存在未跟踪的 `.env`，首次初始化后数据库凭据保存在命名卷。避免覆盖本地配置。重启已初始化的数据库可直接运行以下命令。

```powershell
docker compose up -d --wait knowledge-db
uv run --frozen deep-research-kb stats
uv run --frozen deep-research-kb search "MCS 27" --retrieval bm25 --top-k 3
uv run --frozen --extra embedding deep-research-kb search "When does the nightly backup start?" --retrieval dense --top-k 3
uv run --frozen --extra embedding python scripts/benchmark_knowledge.py
```

评测脚本从 `default` 读取固定资料，输出到 `data/evaluations/knowledge/baseline.json`。如默认集合已经包含其他文档，可给导入和评测命令分别加上 `--collection replay-v1`，在独立集合中复现。

```powershell
$env:DRA_TEST_KB = "1"
$env:DRA_TEST_E5 = "1"
uv run --frozen --extra dev --extra embedding pytest
uv run --frozen alembic check
uv run --frozen ruff check .
uv run --frozen ruff format --check .
```

数据库测试在随机隔离的 schema 中运行，结束后清理测试 schema。E5 测试依赖本地模型缓存。GitHub 工作流配置了 PostgreSQL 服务和数据库测试，真实 E5 权重测试仅在本机显式开启。

## 导入与版本规则

- `ingest` 接受回放目录或已有的单份研究报告 JSON 文件。报告引用的完整快照需位于本地快照目录。导入新研究报告时建议指定独立的 `--collection research`，避免把合成资料混入日常研究。
- 先调用既有结构切分，以 384 为目标长度、64 为最大重叠。用 E5 自身分词器检查包含标题、表头和前缀的输入。超过 512 Token 的片段继续分割并重新计算原文位置。超过窗口的查询会报错，避免静默截断。
- 普通导入按 URL 对应的文档身份合并。正文未变时复用片段。抓取失败导致空正文时保留原有有效版本，结果中的 `kept_previous` 记录数量。`--replace` 发布仅含本次输入的新集合版本，旧版仍可使用 `--index-version` 查看。历史版本未自动清理。
- 编码器 ID 包含模型、权重版本和预处理规则。输入哈希覆盖实际编码字符串。一个事务内串行发布，校验片段与向量数量后切换活跃版本，失败保留上次提交。磁盘快照按内容寻址，失败的导入可能留下未引用文件。大规模批量写入仍需拆分事务和控制内存。
- 恢复时应保留数据库命名卷、`data/snapshots/` 和原有 SQLite 检查点。第一周只提供显式按版本查询的知识库接口。LangGraph 自动绑定版本、混合排序、数据库不可用时的任务降级属于第二周。
