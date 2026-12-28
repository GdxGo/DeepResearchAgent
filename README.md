# DeepResearchAgent · 可评测的深度研究智能体

DeepResearchAgent 是一个面向开放式问题的研究工具。它用 LangGraph 拆解问题、并行检索网页、分析证据缺口，再生成可逐条查看来源的 Markdown 报告。每次运行都保存执行轨迹、资源用量和引用核验结果，便于排查失败和比较不同研究策略。

技术栈为 Python、LangGraph、FastAPI、SQLite、Tavily 和 OpenAI 兼容模型接口。可选 PostgreSQL、pgvector 与本地多语言 E5。

[协作回放与架构图](docs/studio.md) · [六种策略的对照实验](docs/benchmark-v2.md) · [真实模型试验记录](docs/benchmark-v1.md)

## 第十八阶段 · 并行选页去重与任务重分配

比较原并行组、候选互斥和动态重分配。在 7,296 道 HotpotQA 题上强制两位研究员选择同一页，动态补位使完整证据覆盖率从 58.85% 提高到 78.82%。固定上轮 24 对真实提案回放，找回 1 题、丢失 1 题，覆盖仍为 22/24。本阶段只测证据获取，未重新生成答案。

[覆盖实验与反例](docs/dispatch-v1.md) · [分配逻辑](src/deep_research_agent/dispatch.py) · [离线统计](docs/dispatch-v1-offline.json)

```powershell
uv run --frozen python -m examples.dispatch --baseline
Start-Process .\data\evaluations\dispatch-v1\index.html
```

![并行选页回放](docs/dispatch-v1.png)

## 第十七阶段 · HotpotQA 多跳问答实测

从公开开发集固定抽取 12 道桥接题和 12 道比较题，用 DeepSeek Flash 完成 72 次作答。单次作答、串行 ReAct、并行双研究员的 Joint F1 分别为 0.4917、0.6496 和 0.6329。串行和并行都严格通过 10/24 题。并行耗时中位数比串行低 21.5%，两位研究员却有 22 道题选择了相同的段落。看板第 13 题展示这一行为如何导致关键材料漏检。

[三种策略和失败复盘](docs/hotpot-v1.md) · [固定实验方案](data/benchmarks/hotpot-v1.json) · [逐题指标](docs/hotpot-v1-results.json)

```powershell
uv run --frozen python -m examples.hotpot --baseline
Start-Process .\data\evaluations\hotpot-v1\index.html
```

![多跳问答回放](docs/hotpot-v1.png)

## 第十六阶段 · 公开检索基准与跨数据集评测

用 BEIR 的 SciFact 和 NFCorpus 完整测试集评估研究员的检索组件。623 条查询、8,816 篇文档，比较 BM25、本地 E5 和 RRF 融合。相对 BM25，融合的 nDCG@10 分别提升 0.0352 和 0.0296。SciFact 上 E5 的 Recall@10 仍高于融合。独立核验 1,869 组排名，结果仅代表检索质量。

[实验与漏检复盘](docs/beir-v1.md) · [固定方案](data/benchmarks/beir-v1.json) · [逐题相关性记录](docs/beir-v1-results.json)

```powershell
uv run --frozen python -m examples.beir_bench --baseline
Start-Process .\data\evaluations\beir-v1\index.html
```

![BEIR 检索对照](docs/beir-v1.png)

## 第十五阶段 · 选择性回答与评测校准

新增 12 道双问题，覆盖全部可答、部分可答、不可答和同级冲突，分别统计误拒答、过度作答、漏答与无依据断言。三种 BM25 检索策略完成 72 次离线对照，整题取两页通过 24/24，分问优先取两页通过 22/24。阅读器使用预标注片段，结果仅衡量检索覆盖。

[评测设计与失败复盘](docs/selective-v1.md) · [题集](data/benchmarks/selective-v1.jsonl) · [逐次数据](docs/selective-v1-offline.json)

```powershell
uv run --frozen python -m examples.selective_offline --check
Start-Process .\data\evaluations\selective-v1-offline\index.html
Start-Process .\data\evaluations\selective-v1-offline\review.html
```

![选择性回答对照](docs/selective-v1.png)

## 第十四阶段 · 研究员证据约束与任务恢复

通过 `--worker-recovery` 按每位研究员实际可见的正文限定提交编号。任务失败时提供具体反馈，在剩余预算内最多安排一次重试或转交。默认关闭。

在 12 道新编主档故障题上，两组都启用答案纠错。研究任务完成数从 13/36 提升至 36/36，资料齐全仍拒答从 7 题降到 0 题，严格通过从 4/12 提升到 11/12。真实恢复组全部首次提交成功。另用 168 次离线运行验证重试、转交和证据缺失时的拒答。

[实验设计与失败案例](docs/workers-v1.md) · [新题集](data/benchmarks/workers-v1.jsonl) · [真实对照统计](docs/workers-v1-results.json)

```powershell
uv run --frozen python -m examples.worker_field --baseline
uv run --frozen python -m examples.worker_replay --check
Start-Process .\data\evaluations\workers-v1-public.html
Start-Process .\data\evaluations\workers-v1-offline\index.html
```

![研究员协作复盘](docs/workers-v1.png)

## 第十三阶段 · 答案核验与自动纠错

新增可选的 `--answer-repair`。写作时只允许引用实际可见的正文。核验发现错误时，系统可在原有预算内重写一次，再次核验失败则回退。默认关闭。

在 12 道专门模拟主档不可用的新题上，严格通过从 0/12 到 8/12。纠错组 7 题首稿通过，1 题重写后通过。引用无正文来源的回答从 10 份降至 1 份，事实命中从 20/24 降至 18/24。另有 144 次离线故障注入，覆盖正常首稿、错误引用、预算不足与回退。

[实验设计与失败分析](docs/repair-v1.md) · [题集](data/benchmarks/repair-v1.jsonl) · [逐题统计](docs/repair-v1-results.json)

```powershell
uv run --frozen python -m examples.repair_field --baseline
uv run --frozen python -m examples.repair --check
Start-Process .\data\evaluations\repair-v1-public.html
Start-Process .\data\evaluations\repair-v1-offline\index.html
```

![引用与纠错复盘](docs/repair-v1.png)

## 第十二阶段 · 留出集泛化与工具故障评测

在 12 道新编中文题上，用 DeepSeek Flash 对照独立索引与受控目录追踪。两组分别通过 7/12 和 10/12，目录组研究 Token 减少 20.3%。目录组取齐了 12 题所需正文，但有两份回答引用了无正文的主档，未通过严格引用检查。样本较小，配对差异未达到统计显著。

[实验报告与失败复盘](docs/holdout-v1.md) · [冻结资料](data/benchmarks/holdout-v1.jsonl) · [逐次统计](docs/holdout-v1-results.json)

以下命令离线复核统计，运行 96 次检索测试并生成交互看板。

```powershell
uv run --frozen python -m examples.holdout --baseline
Start-Process .\data\evaluations\holdout-v1-public.html
```

![留出集按题型对照](docs/holdout-v1.png)

## 第十一阶段 · 多跳证据追踪与失败恢复

当资料正文指向另一份记录时，研究团队可沿显式索引追查正文、识别循环，并在首选路径失效时尝试备选来源。默认关闭，使用 `--max-reference-hops 2` 启用两跳追踪。

在 240 道冻结工程题上，低预算共享团队从 160 题通过提升到 240 题，自适应策略从 200 题提升到 240 题。两种策略、两档预算合计 960 次离线运行，检索总数增加 200 次。脚本模型结果只反映这组检索结构。

[原理、开销与边界](docs/multihop.md) · [逐项对照数据](docs/multihop-results.json)

```powershell
uv run --frozen python -m examples.multihop --demo
Start-Process .\data\evaluations\multihop\index.html
```

![多跳追踪与恢复路径](docs/multihop.png)

## 第十阶段 · 扩展基准与裁判校准

在 12 道新题上对照原始调度和节省模式。两组各通过 11/12，研究 Token 减少 9.4%。按题配对重采样，平均每题节省约 562 Token，95% 区间约为 366–733。唯一共同失分题涉及续借期限与变化量的歧义，原分已保留。

新增 240 个工程场景，覆盖 3 种策略和两档预算，共 1,440 次离线运行。提供独立盲评、评分导入和一致性分析工具，尚无人工标注结果。

[实验报告与复现说明](docs/field-v5.md) · [真实模型逐题数据](docs/field-v5-results.json) · [工程回归基线](docs/stress-v1-results.json)

```powershell
uv run --frozen python -m examples.calibrate --baseline
Start-Process .\data\evaluations\field-v5-public.html
uv run --frozen python -m examples.stress --check
```

![逐题 Token 差值与置信区间](docs/field-v5.png)

## 第九阶段 · 真实成本对照与失败诊断

对 3 个冻结资料包各做两轮真实模型配对评测。原始调度和节省模式均通过 6/6，研究 Token 从 34,390 降至 29,900（减少 13.1%），检索从 35 次降至 15 次。研究员决策占 Token 降幅的 89.3%。样本较小，结果仅适用于这组资料。

[实验报告与四组消融](docs/field-v4.md) · [逐次统计与步骤摘要](docs/field-v4-results.json)。以下命令离线复核公开数据、七类模拟故障和消融结果，生成可交互的配对看板。

```powershell
uv run --frozen python -m examples.study --baseline
Start-Process .\data\evaluations\field-v4-public.html
```

![研究 Token 按阶段拆分](docs/field-v4.png)

## 第八阶段 · 检索与上下文复用

为 `adaptive` 增加可选的 `--economy` 模式。离线回放 6 份历史研究计划时，首轮检索从 36 次降至 15 次，研究员用户消息缩短 30.3%，各组保留的来源一致。回放使用冻结资料和固定动作，真实模型费用仍需单独测量。

[调度规则、两组实验与局限](docs/economy.md) · [公开样例逐项数据](docs/economy-fixtures.json)。以下命令生成公开样例看板并运行 400 次离线回归。

```powershell
uv run --frozen python -m examples.economy_replay --regression
Start-Process .\data\evaluations\economy\fixtures.html
```

## 第七阶段 · 真实模型配对评测

在 3 个新建中文资料包上，两种策略各重复运行两次。自适应调度将研究请求从 42 次降至 30 次，研究 Token 减少 14.4%。由于未命中缓存的输入更多，估算研究费用略升 1.8%。两组均通过 6 次，同模型裁判在 9 个对照样例上给出了预期判断。

[实验方法、费用与限制](docs/field-v3.md) · [逐次统计](docs/field-v3-results.json)。执行以下命令可离线重建统计看板，无需密钥。

```powershell
uv run --frozen python -m deep_research_agent.field_report --baseline
Start-Process .\data\evaluations\field-v3-public.html
```

## 第六阶段 · 离线体验 DeepResearch Studio

研究员 W1 刚提交“保留 30 天”，W2 就找到了写着“保留 14 天”的附录。点击橙色的冲突复查节点，查看消息、原始证据和修订后的结论。评测看板还能从预算变化追到具体失败事件。

[![DeepResearch Studio 展示两名研究员如何发现并复查冲突证据](docs/studio-replay.png)](docs/studio.md)

准备 Python 3.11 或以上版本和 [uv](https://docs.astral.net/uv/)，在仓库根目录运行。七段示例轨迹使用真实编排流程、脚本模型和固定语料，无需 API Key。

```powershell
uv sync --extra dev --frozen
uv run --frozen python -m examples.studio
Start-Process .\data\evaluations\studio\index.html
```

| 研究方向 | 核心机制 | 离线演示模块 |
| --- | --- | --- |
| [多智能体协作](docs/multi-agent.md) | 并行分题审查，对照默认的 `full` 策略 | `examples.multi_agent_demo` |
| [自主决策](docs/react-team.md) | 研究员选择工具、交接任务和提交证据 | `examples.react_team_demo` |
| [共享记忆](docs/shared-team.md) | 跨轮通信、冲突检测和任务重开 | `examples.shared_team_demo` |
| [动态调度](docs/adaptive.md) | 根据证据缺口和剩余额度分派研究员 | `examples.adaptive_demo` |
| [评测与诊断](docs/benchmark-v2.md) | 100 个场景、6 种策略、2 档预算的逐题对照 | `deep_research_agent.engineering_bench` |

用 `uv run --frozen python -m` 加上表中模块名可单独运行示例。

## 体验任务取消与恢复

```powershell
uv sync --extra dev --frozen
uv run --frozen python -m examples.offline_demo
```

离线演示使用模拟模型和搜索结果，通过真实 API 提交任务、读取进度、取消并恢复任务。恢复后会从 SQLite 检查点继续，已完成的规划步骤只执行一次。打开终端打印的 `offline-inspector.html`，即可查看声明、引用编号和来源摘录。整个演示无需 API Key。

## 离线检查文末证据

```powershell
uv run --frozen python -m deep_research_agent.replay_eval
Start-Process .\data\evaluations\replay\comparison.html
uv run --frozen python scripts/benchmark_retrieval.py
```

用同一份网页比较短前缀、长文前缀、长文 BM25。展开每题可检查原文位置、写作输入和最终引用。12 道合成题中，10 道有答案题的写作证据可见率从 45% 提升到 100%。另两道题缺少正文，其中一道在三组中都出现了误答。实验使用离线抽取器，不能据此推断真实模型的正确率。[实验报告与限制](docs/retrieval-replay.md)记录了逐题结果、资源成本和性能曲线。

真实研究和批量评测都可加 `--retrieval bm25`，API 请求使用 `"retrieval": "bm25"`。默认仍为 `prefix`，可与任意 `profile` 搭配。新任务的全文快照保存在 `data/snapshots/`。备份、迁移或恢复任务时请与检查点、报告一起保留。

## 检查相似句里的相反结论

“可以退款”和“不可以退款”可能同时被召回。系统会在生成报告后对照声明、适用条件和写作时实际可见的证据，检查否定和冲突。完整策略在预算允许时补查，核验无法通过时保留风险提示。

运行 `uv run --frozen python scripts/benchmark_semantic.py` 即可复现 200 条中文合成回归用例。详见[判断示例、实测结果与可选本地模型](docs/semantic-policy.md)。

## 本地知识库与向量检索

使用 PostgreSQL 17 + pgvector 持久化版本化片段。查询和文档在本机使用 multilingual-e5-small 编码。首次使用请在本地 `.env` 中配置随机的 `DRA_KB_PASSWORD`。重新同步环境时加上 `--extra embedding` 保留模型依赖。

```powershell
uv sync --frozen --extra dev --extra embedding
docker compose up -d --wait knowledge-db
uv run --frozen alembic upgrade head
uv run --frozen --extra embedding deep-research-kb download
uv run --frozen --extra embedding deep-research-kb ingest data/replay/v1
uv run --frozen deep-research-kb stats
uv run --frozen --extra embedding deep-research-kb search "When may the client retry after E470?" --retrieval dense --top-k 3
```

模型下载和导入完成后，可以在本地对同一个问题连续执行两次研究。演示使用真实 E5、pgvector 和 LangGraph，以确定性的离线抽取器替代外部大模型。第二次任务会复用查询向量。两次均不访问网页。

```powershell
uv run --frozen --extra embedding python -m examples.hybrid_demo
Start-Process .\data\evaluations\hybrid\hybrid-inspector.html
uv run --frozen --extra embedding python scripts/benchmark_hybrid.py
```

真实研究和批量评测支持 `--retrieval hybrid` 或 `--retrieval dense`。默认从 `research` 集合取证，与上面导入演示资料的 `default` 集合分离。日常资料通过 `deep-research-kb ingest data/runs/<run_id>.json --collection research` 显式导入。研究请求可改用 `--collection` 指定集合。`--knowledge-only` 禁用 Tavily 与网页抓取，常规研究命令仍会把问题和选中的证据发送给配置的模型服务。

在 20 道合成留出题中，16 道有答案题的 Recall@5 分别为 BM25 62.5%、向量 100%、混合 100%。其余 4 道缺证据题，离线抽取器均误答。当前保持原有默认策略。查看[第二周测试报告](docs/knowledge-week2.md)、[并发曲线](docs/hybrid-load.svg)、[第一周建库记录](docs/knowledge-week1.md)和[早期逐题基线](docs/knowledge-baseline.json)。

## 使用 MCP 访问知识库

[**MCP 功能总结与实测**](docs/MCP功能总结.md)涵盖 6 个只读工具、架构图、三种访问方式、故障恢复和 50 题工具评测。默认研究流程由 LangGraph 编排，可单独体验模型自主选工具。

在已有知识库、模型和快照的环境中，先在本地 `.env` 设置随机 `DRA_MCP_TOKEN`（至少 32 个无空格的可打印 ASCII 字符），再启动独立 HTTP 服务与 API。此模式的 API 使用 `data/mcp-agent` 单独存储任务。

```powershell
docker compose -f compose.yaml -f compose.mcp.yaml --profile knowledge up -d --build --wait
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-RestMethod http://127.0.0.1:8000/health
```

本地 STDIO 模式无需 HTTP 令牌。

先完成上方的模型下载和 `default` 演示集合导入。项目保留 `direct` 默认模式，可以通过 STDIO 调用独立的只读知识库服务。下面两条演示都不调用付费生成模型。第二条需要安装带 app-server 工具调用接口的 Codex CLI。

```powershell
uv run --frozen --extra embedding python -m examples.mcp_demo
uv run --frozen --extra embedding python -m examples.codex_mcp_demo
Start-Process .\data\evaluations\mcp\joint-check.html
```

真实研究命令可加 `--knowledge-backend mcp_stdio --retrieval hybrid --collection default --knowledge-only`。常规命令仍使用配置的 LLM。服务端通过 `DRA_MCP_COLLECTIONS` 限定集合，默认仅开放 `default,research`。详见 [MCP 接入与验收记录](docs/mcp-week1.md)、[Codex 配置示例](examples/codex-mcp.example.toml)和[脱敏实验数据](docs/mcp-results.json)。

![LangGraph 与 Codex 从同一快照取证的本地检查页](docs/mcp-demo.png)

## 研究流程

```mermaid
flowchart LR
  Q[研究问题] -->|启用知识库| K[绑定不可变索引版本]
  Q -->|普通研究| P[规划]
  K --> P
  P --> R[网页搜索与抓取]
  P -->|启用知识库| L[本地 BM25 / E5 / RRF]
  R --> E[合并来源并按阶段选段]
  L --> E
  E --> A[分析证据缺口]
  A -->|证据不足且预算允许| R
  A --> W[生成带引用的报告]
  W --> V[核验引用]
  V -->|发现高严重度问题且预算允许| F[定向补查]
  F -->|找到可用的新证据| W
  F -->|没有可用的新证据| S[保存报告、证据和轨迹]
  V -->|完成或预算不足| S
```

- **资源控制。** 可限制研究轮次、搜索次数、保留来源数和模型调用次数。软时间预算约束后续检索，收尾阶段仍可能继续执行。
- **引用补查。** `full` 模式遇到高严重度引用问题时，在预算内定向搜索缺失的事实、官方来源或文档版本。获得新证据后直接重写并复核。第二轮未找到新证据或重写失败时保留上一版报告。
- **任务恢复。** FastAPI 提供后台任务、SSE 进度、取消和恢复。使用同一 `run_id` 继续 SQLite 检查点。中断时正在执行的外部请求可能重跑。
- **证据检查。** 每条声明可以关联引用编号、来源摘录和核验问题。`linked` 表示词汇关联，支持程度需要结合原文判断。

完整流程和边界见[架构说明](docs/architecture.md)和[证据检查说明](docs/evidence.md)。

## 使用真实模型和搜索服务

在仓库根目录安装依赖。如果本地还没有 `.env`，从模板复制一份。

```powershell
uv sync --extra dev --frozen
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

以下是 DeepSeek 与 Tavily 的配置示例。将占位值替换成自己的 Key，并保存在本地 `.env`。

```dotenv
DRA_OPENAI_API_KEY=your-deepseek-key
DRA_OPENAI_MODEL=deepseek-flash
DRA_OPENAI_BASE_URL=https://api.deepseek.com
DRA_TAVILY_API_KEY=your-tavily-key
```

从命令行发起一次研究。

```powershell
uv run --frozen deep-research "根据 Git 官方文档，解释 git revert --no-commit 的行为" --profile full --max-iterations 2 --max-search-queries 4 --max-model-calls 6
```

也可以启动 API，在 [Swagger 页面](http://127.0.0.1:8000/docs) 提交研究任务。

```powershell
uv run --frozen uvicorn deep_research_agent.api:app --reload
```

| 接口 | 用途 |
| --- | --- |
| `GET /health` | 查看服务和配置状态 |
| `POST /research` | 同步执行研究并返回报告 |
| `POST /jobs` | 提交后台研究任务并获得 `run_id` |
| `GET /jobs/{run_id}` | 查看任务状态和已完成的步骤 |
| `GET /jobs/{run_id}/events` | 读取 SSE 进度 |
| `POST /jobs/{run_id}/cancel`、`POST /jobs/{run_id}/resume` | 取消任务或从检查点继续 |
| `GET /runs/{run_id}` | 获取报告、资源指标和执行轨迹 |
| `GET /runs/{run_id}/replay` | 打开已完成任务的协作回放与执行日志 |
| `GET /runs/{run_id}/evidence`、`GET /runs/{run_id}/inspect` | 获取声明级证据 JSON 或打开检查页面 |

如已配置 `.env` 和 Docker Compose，可用 `docker compose up --build` 启动。默认将 `./data` 挂载进容器，保存运行报告、任务记录和 SQLite 检查点。后台任务按本地单进程运行设计。更多操作见[运行说明](docs/runtime.md)。

## 评测与历史结果

项目支持完整流程 `full`、关闭语义核验的 `no_verification` 和直接检索一次的 `one_shot`。三种配置都检查引用编号。评测器输出 JSON 和 HTML，记录数据集哈希、配置、得分、耗时与 Token 用量。

以下为 `deepseek-flash` 与 Tavily 在同一份 [10 题评分集](data/evals/review-set-v1.jsonl) 上的 30 次历史运行。

| 运行配置 | 参考事实命中 | 平均质量代理分 | 平均 Token | P95 耗时 |
| --- | ---: | ---: | ---: | ---: |
| `full` | 20/30 | 0.8179 | 6,540 | 15.65 秒 |
| `no_verification` | 26/30 | 0.8509 | 4,569 | 16.08 秒 |
| `one_shot` | 25/30 | 0.8742 | 1,212 | 6.19 秒 |

该实验每题只允许一轮检索，93 次网页正文抓取都被当时环境的公网地址校验拦截，模型依赖搜索摘要。参考事实命中数由助手按官方资料和量表复核，质量代理分由程序计算。结果只适用于这批短事实题与当时的运行条件。新版定向补查已通过离线对照测试，真实检索收益仍待测量。

逐题得分、失败案例与完整复现命令见[历史评测报告](docs/benchmark-v1.md)，指标定义见[评测说明](docs/evaluation.md)。

## 本地检查

```powershell
uv run --frozen pytest
uv run --frozen ruff check .
uv run --frozen ruff format --check .
```

测试使用离线替身，无需模型或搜索服务的密钥。报告生成的 `metrics` 和 `trace` 可用于检查执行预算、工具错误与用量。各阶段输出和证据长度的默认限制见[成本与消融说明](docs/optimization.md)。

本项目采用 [MIT 许可证](LICENSE)。
