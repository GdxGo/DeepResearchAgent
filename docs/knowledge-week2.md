# M2 第二周 · 混合检索与跨任务复用

2026-12-15 在 Windows、Python 3.13.9、Docker PostgreSQL 17 和本机 CPU 上完成。沿用第一周固定版本的 multilingual-e5-small，384 维，pgvector 精确余弦检索。原来的 `default` 集合仍有 17 份文档、291 条向量，索引版本以 `aa8b89055509` 开头。

**结论**　这批合成数据中，向量与混合检索都能找回 BM25 漏掉的跨语言和同义改写证据。两者在留出集上打平。简单的抽取器仍经常选错或漏答，暂时保留原来的 `prefix` 默认策略。真实模型回答质量需要单独评估。

## 交付与验证

| 阶段 | 实现 | 验证 |
|---|---|---|
| Day 8 | [RRF](../src/deep_research_agent/knowledge/fusion.py) 融合 BM25 与 E5 | 单路缺失、重复片段、同分、跨快照冲突和多查询去重 |
| Day 9 | [LangGraph](../src/deep_research_agent/graph.py) 接入知识库及网页并行检索 | 本地与网页各保留一个来源，只有网页发生抓取，写作片段可回查原文 |
| Day 10 | 在规划前绑定索引并保存至 SQLite | 中途取消，发布新版本，重建服务后恢复仍读到旧值，新任务读到新值 |
| Day 11 | [检索器](../src/deep_research_agent/knowledge/hybrid.py) 支持限流、超时、降级与追踪 | 实际连接关闭端口，模拟编码异常、快照丢失及慢线程。仅知识库模式无可用来源时拒答 |
| Day 12 | [60 题固定数据](../data/hybrid-v2.jsonl)和[生成规则](../src/deep_research_agent/knowledge/dataset.py) | 40 题开发集和 20 题留出集的文档 ID、快照均无交集，逐条验证证据位置 |
| Day 13 | [五组对比与压测](../scripts/benchmark_hybrid.py) | 300 个题目与策略组合，960 次混合检索，零请求失败、零前五名偏差 |
| Day 14 | [离线演示](../examples/hybrid_demo.py)、容器、CI 和本文 | 81 项测试通过，Ruff、格式、依赖锁、Alembic 差异检查及原离线取消恢复演示通过 |

CI 使用 pgvector 服务与测试编码器，不下载大模型。本地全量运行显式打开了数据库与真实 E5 测试。未触发远程 GitHub Actions。带 E5 的 API 镜像已构建。在临时容器内使用 ASGI 客户端调用健康检查、研究和检查页，研究请求返回 HTTP 200 且无降级。只替换了外部生成模型，保留真实 SQLite、E5 和 pgvector，禁用了网页搜索。未测试公网反向代理、在线 LLM 或 Tavily。

## 怎样选检索模式

- 普通 `prefix` 和 `bm25` 保持原来的网页流程。显式指定集合后，前者先用知识库 BM25 选来源，再截取前缀，后者会按片段选证据。
- `dense` 与 `hybrid` 默认使用 `DRA_KB_COLLECTION=research`。使用 `--collection default` 才会查第一周导入的演示库。已确认的研究成果可用 `deep-research-kb ingest data/runs/<run_id>.json --collection research` 导入。系统不会自动把新报告写回集合。
- 混合检索每个查询最多从两路各取 20 个片段。RRF 对每个片段累加各路的 `1 / (60 + 排名)`，排名从 1 开始。相同片段在一路只计算一次。得分相同时依次比较词法排名、向量排名、片段 ID。多条查询轮流取候选，按片段 ID 去重，图内最多保留 10 个新候选。
- 网页与本地检索各自遵守 `max_search_queries` 上限，只有网页计入 Tavily 用量。两路交替分配 `max_total_sources`。新网页仍使用任务内 BM25，未即时写入 pgvector。模型按阶段分别选段，最终引用以写作时可见的区间为准。
- `--knowledge-only` 关闭网页检索和抓取。常规命令仍调用配置的生成模型，敏感资料应使用可信模型服务。无来源时停止生成。分析明确返回证据不足且覆盖度为零、又无法继续补查时也会拒答。该规则依赖分析器的判断，单轮模式跳过分析。
- 向量编码异常时降为该版本的 BM25。无法连接数据库时，允许网页的任务使用任务内 BM25，缺少词法命中时可以退到前缀。快照丢失或原文不符的本地候选会被丢弃。任务不会自行改读其他索引版本。
- 报告的 `retrieval` 是请求策略。通过 `writing_sequence` 对应事件的 `evidence.strategy` 检查实际写作策略。查看 `bind_index`、`knowledge_search`、`retrieval_details` 可定位版本、分路排名、得分、耗时、缓存与错误类型。`knowledge_fallbacks` 统计绑定或检索异常事件，含快照丢失。
- 默认等待上限 30 秒，包含排队。超时不会强制终止正在运行的 Python 线程，线程结束前仍占用工作名额。每个服务默认 2 个名额、128 条查询向量缓存、2 版内存 BM25 索引。大集合需要改为可扩展的词法检索方案。集合没有用户权限隔离，API 仅适用于受信环境。

## 五组对比

开发集 46 份资料、420 个片段，留出集 24 份资料、183 个片段。每类 10 题，版本题另有旧版干扰页，长文题的第二处证据在第 16,000 字符之后。长文使用重复附录模拟跨度，短文通常只有一句，无法代表真实开放网页的噪声和规模。

A、B 按问题与标题词项重合数取前 10 个来源，同分按文档 ID 排序，分别模拟只保留前 16,000 或 120,000 字符。C、D、E 在同一个分区全库搜索前 10 个片段。所有组只用原问题，不提供标准答案、子问题或目标文档。复用生产上下文打包逻辑，每次 14,000 字符、每来源最多 4,000 字符。前缀组与检索组的候选单位不同，比较检索器时优先看 C、D、E。

| 组别 | 开发集 Recall@5 | 留出集 Recall@5 | 留出集 MRR@5 | 留出集写作可见率 | 平均上下文字符数（留出集） |
|---|---:|---:|---:|---:|---:|
| A 短前缀 | 42.65% | 53.13% | 0.4844 | 65.63% | 2468 |
| B 长前缀 | 52.94% | 62.50% | 0.4844 | 65.63% | 2468 |
| C BM25 | 58.82% | 62.50% | 0.6250 | 62.50% | 242 |
| D 向量 | 100% | 100% | 1.0000 | 100% | 1252 |
| E 混合 | 100% | 100% | 1.0000 | 100% | 1275 |

Recall@5 对每题计算前五个候选覆盖的标准区间比例，再对有答案题取平均。MRR@5 取首次完整覆盖任一标准区间的倒数排名，未命中为 0。可见率改用打包后实际进入写作输入的区间。分母为开发集 34 题、留出集 16 题。可见率可以高于 Recall@5，因为打包阶段可以遍历第六到第十个候选。平均上下文字符数包括无答案题。

**留出集误差分析**

- 3 道同义改写与 3 道跨语言题，BM25 均未命中，D、E 均命中。另 3 道精确术语、3 道长文和 4 道版本题，C、D、E 均命中。开发集 MRR@5 为 D 0.9510、E 0.9314，混合排序有时会将正确片段后移。
- 5 组在 16 道可答题上，离线抽取结果完整包含全部标准原句的都只有 7 题。抽取器仅用词项重合挑一句。比如 `cross-09` 检索成功但抽取器拒答，`long-08` 只回答了驳回后的修改人，遗漏了签字人数。
- 无答案题单独统计。抽取器给出带来源的句子就记为误答。开发集 6/6、留出集 4/4 在每组都误答。如 `missing-07` 问整机重量，只找到了外壳材质。该代理不会运行生产图的缺口分析与拒答规则，无法据此估计真实模型的误答率。下一轮应冻结新题并盲评引用支持度、完整性和拒答。

## 并发检索

![查询向量缓存与吞吐、P95](hybrid-load.svg)

在开发集 40 个问题上按固定顺序循环，每个组合 120 次，两个工作名额。模型和词法索引均已加载。未缓存组每次都重新计算查询向量，缓存组预热全部问题。两组均实际查询 PostgreSQL 并融合结果。延迟包括排队、查询编码、SQL 和融合，不含快照装载、网页抓取、LLM 或 HTTP。单独启动 CLI 进行英文问题查中文资料的首次检索用时约 6.16 秒，其中约 6.11 秒用于加载模型及编码。

| 并发 | 未缓存 QPS | 未缓存 P50 / P95（ms） | 已缓存 QPS | 已缓存 P50 / P95（ms） |
|---:|---:|---:|---:|---:|
| 1 | 46.29 | 20.92 / 27.05 | 113.47 | 8.52 / 12.14 |
| 4 | 51.10 | 75.04 / 95.73 | 167.27 | 23.88 / 29.42 |
| 8 | 50.44 | 151.44 / 199.78 | 194.71 | 40.52 / 49.85 |
| 16 | 53.87 | 274.82 / 344.81 | 149.45 | 101.42 / 129.92 |

每次请求都核对实际策略、缓存命中状态和前五名片段 ID。未缓存时并发提升主要增加排队时间。缓存命中时，本轮并发 8 吞吐最高。这个结果基于重复查询和小语料，不能用作线上容量承诺。[本次汇总 JSON](hybrid-results.json) 包含分组、版本和耗时明细。

## 复现

从仓库根目录执行。先按[第一周说明](knowledge-week1.md)配置本机数据库密码。下载命令会校验已有模型文件。已有其他资料的用户可以将演示导入和演示命令一起改为 `--collection replay-v1`。

```powershell
uv sync --frozen --extra dev --extra embedding
docker compose up -d --wait knowledge-db
uv run --frozen alembic upgrade head
uv run --frozen --extra embedding deep-research-kb download
uv run --frozen --extra embedding deep-research-kb ingest data/replay/v1
$env:HF_HUB_OFFLINE = "1"
uv run --frozen --extra embedding python -m examples.hybrid_demo
uv run --frozen --extra embedding python scripts/benchmark_hybrid.py --requests 120
uv run --frozen --extra embedding deep-research-kb search "When does the automatic backup start?" --retrieval hybrid --collection eval-v2-dev --top-k 3
$env:DRA_TEST_KB = "1"
$env:DRA_TEST_E5 = "1"
uv run --frozen --extra dev --extra embedding pytest
uv run --frozen alembic check
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv lock --check
```

脚本为 `eval-v2-dev` 和 `eval-v2-holdout` 发布独立版本。请保留这两个集合名用于测试。传入 `--requests 0` 可跳过负载测试。逐题结果、答案、前五个片段 ID、黄金区间及演示检查页位于 `data/evaluations/hybrid/`。

本地 API 如需启用容器内 E5，可使用以下命令。Compose 复用 `./data` 中已下载的权重与快照。数据库需先完成迁移。API 请求体接受与 CLI 对应的 `retrieval`、`collection`、`knowledge_only` 字段。

```powershell
docker compose -f compose.yaml -f compose.knowledge.yaml --profile knowledge up -d --build api
```
