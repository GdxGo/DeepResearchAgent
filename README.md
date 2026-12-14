# DeepResearchAgent · 可评测的深度研究智能体

DeepResearchAgent 是一个面向开放式问题的研究工具。它用 LangGraph 拆解问题、并行检索网页、分析证据缺口，再生成可逐条查看来源的 Markdown 报告。每次运行都保存执行轨迹、资源用量和引用核验结果，便于排查失败和比较不同研究策略。

技术栈为 Python、LangGraph、FastAPI、SQLite、Tavily 和 OpenAI 兼容模型接口。

## 两分钟体验

准备 Python 3.11 或以上版本和 [uv](https://docs.astral.net/uv/)，在仓库根目录运行以下命令。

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

## 研究流程

```mermaid
flowchart LR
  Q[研究问题] --> P[规划]
  P --> R[搜索与网页正文提取]
  R --> E[保存正文快照并按阶段选段]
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
