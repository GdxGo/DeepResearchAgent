# 复现与维护 · 第十九阶段

[首页](../README.md) · [运行指南](guide.md) · [实验记录](experiments.md) · [自动检查](../.github/workflows/ci.yml)

本阶段整理演示、实验入口和恢复步骤，保留第十八阶段的行为与默认配置。最后一次分配策略实验见 [73e5652](https://github.com/GdxGo/DeepResearchAgent/commit/73e5652)。项目可从当前源码和锁文件继续开发。

## 只需演示时

在仓库根目录使用 Python 3.11+ 和 uv。下列示例不需要配置模型、搜索服务或数据库。安装依赖后可以离线运行。已有本地 E5 环境请在同步命令中保留 `--extra embedding`。

```powershell
uv sync --frozen --extra dev
uv run --frozen python -m examples.studio
uv run --frozen python -m examples.hotpot --baseline
uv run --frozen python -m examples.dispatch --baseline
uv run --frozen python -m examples.beir_bench --baseline
```

| 顺序 | 浏览器打开的本地文件 | 观察点 |
| --- | --- | --- |
| 1 | `data/evaluations/studio/index.html` | 复查 30 天与 14 天的冲突，打开报告看证据如何改变结论 |
| 2 | `data/evaluations/hotpot-v1/index.html` | 第 13 题中两人同选 P7，串行组接着查到了 P5 |
| 3 | `data/evaluations/dispatch-v1/index.html` | 上轮第 13 题补回 P5，切换“动态组丢失”查看第 8 题的反例 |
| 4 | `data/evaluations/beir-v1/index.html` | SciFact 选择 RRF 与 E5 对照，输入 1221 查看融合漏检 |

Studio 使用脚本模型执行研究图。HotpotQA 回放真实模型历史数据，公开记录隐去问题和模型原文。分配器重跑选页决策。BEIR 从相关性序列重算指标。以上命令均不发起新的付费推理。

## 验证源码

```powershell
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen pytest -ra
uv run --frozen python -m examples.offline_demo
uv run --frozen python -m deep_research_agent.engineering_bench
uv run --frozen python -m deep_research_agent.engineering_bench --tight
uv run --frozen python scripts/compare_budgets.py --check docs/engineering-v2-results.json
```

常规测试会跳过依赖 PostgreSQL 和 E5 的部分。收尾验证在 Windows、Python 3.13、本地 PostgreSQL 17 + pgvector 与缓存的 E5 上启用了两项集成检查，共通过 463 项。检查使用了独立测试模式，日常运行不必持续设置这些环境变量。

```powershell
# 先按运行指南配置 .env、数据库迁移与 E5 权重
uv sync --frozen --extra dev --extra embedding
$env:DRA_TEST_KB = "1"
$env:DRA_TEST_E5 = "1"
uv run --frozen --extra embedding pytest -ra
```

在独立终端执行集成检查，结束后关闭该终端。CI 使用 PostgreSQL 服务、离线模型替身和 Chrome，不下载私有运行档案或调用付费服务。详见 [CI 步骤](../.github/workflows/ci.yml)。

## 暂停与恢复服务

离线演示不需要启动服务。使用 Compose 的 MCP 部署时，先确认没有待执行、执行中或取消中的任务，再暂停。以下命令保留原容器、绑定目录和数据库卷。

```powershell
docker compose -f compose.yaml -f compose.mcp.yaml --profile knowledge ps
docker compose -f compose.yaml -f compose.mcp.yaml --profile knowledge stop
```

恢复已暂停的相同部署时执行以下命令。若只需要集成测试使用的数据库，可以只启动 `knowledge-db`。

```powershell
docker compose -f compose.yaml -f compose.mcp.yaml --profile knowledge start
docker compose -f compose.yaml -f compose.mcp.yaml --profile knowledge ps
# 等待服务状态为 healthy
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-RestMethod http://127.0.0.1:8000/health
```

新机器首次部署、代码有变更需重建镜像，或原容器已移除时，请按[运行指南](guide.md)配置依赖与启动服务。恢复任务的生命周期和重复外部请求风险见[后台任务说明](runtime.md)。

## 持久化数据

| 位置 | 用途与注意事项 |
| --- | --- |
| `.env` | API、数据库和 MCP 的本地配置，不随代码分发 |
| `data/jobs/`、`data/checkpoints.sqlite*`、`data/runs/`、`data/snapshots/` | 任务、断点、报告和来源快照。迁移前停止写入，一并保存 |
| `data/mcp-agent/` | 独立 MCP 部署的任务目录，区别于默认本机目录 |
| Compose 的 `knowledge-pg17` 卷 | PostgreSQL 知识库。迁移时另做数据库备份，源码压缩包不包含此卷 |
| `data/models/`、`data/evaluations/` | 权重、评测缓存及原始调用档案。公开摘要不能还原原始回答 |
| `data/benchmarks/`、`docs/` | 已跟踪的方案、数据和报告。公开基线变更应独立审阅 |

原始数据、模型权重、密钥和数据库不属于源码快照。迁移时不要将本地报告、账本或凭据提交到公开仓库。

## 暂停时的证据边界

- 六策略工程对照测量预算、编排和故障处理。脚本模型的通过率不能用作真实模型准确率。
- HotpotQA 已完成的真实对照仅含 24 题、每组每题一轮，使用受限候选段落。并行相对串行的质量差值区间包含零。
- 分配器的两项大样本离线实验共用 7,296 题。另有 [24 道预留题](../data/benchmarks/dispatch-v1.json) 未进行真实模型推理。未确认新预算前保持离线。
- 选择性回答已提供[人工盲评入口](selective-v1.md)，公开基线没有真实人工一致率。历史成绩和限制以分项报告为准。
