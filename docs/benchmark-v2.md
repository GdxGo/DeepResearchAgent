# 第五阶段 · 多智能体在低预算下会漏掉哪些证据？

把每题模拟模型调用上限从 12 次降至 6 次后，`react_team` 和 `shared_team` 各少通过 20 个场景。按场景 ID 配对，退化项完全相同，都需要从索引追查附录。`adaptive`、`full` 与 `multi_agent` 在两档预算下均通过 100 个场景。

本实验使用真实 LangGraph 工作流、脚本模型和冻结的检索环境，测量编排与证据流转。它不能估计真实模型的准确率、推理成本或开放域研究能力。[数据集](../data/benchmarks/engineering-v2.jsonl) · [机器可读结果与退化 ID](engineering-v2-results.json) · [判分代码](../src/deep_research_agent/engineering_bench.py)

## 离线复现

在仓库根目录安装依赖后运行，无需 API Key。

```powershell
uv sync --frozen --extra dev
uv run --frozen python -m deep_research_agent.engineering_bench
uv run --frozen python -m deep_research_agent.engineering_bench --tight
uv run --frozen python scripts/compare_budgets.py --check docs/engineering-v2-results.json
Start-Process .\data\evaluations\engineering-v2\comparison.html
```

每档结果位于 `data/evaluations/engineering-v2/{standard,tight}`。按策略打开 JSONL，找到对应的 `case_id`，用 `run_id` 定位同目录的 `runs/<run_id>.json`，可检查每轮工具调用。每档的 `matrix.json` 包含分类汇总和相对 `full` 的逐题变化。

跨预算比较会核对数据集哈希、脚本策略、预算、题目和汇总数据。CI 运行两档实验并对照已提交的 JSON，忽略本机耗时、临时路径和运行 ID。修改策略后可先去掉 `--check`，审阅结果变化再决定是否更新基线。要从头构造数据，可运行 `uv run --frozen python scripts/build_engineering_set.py`。

## 对照结果

每列从左到右依次为标准预算和低预算。其他上限固定为 4 轮、6 次查询、8 个来源。共运行 1,200 次，无硬预算超限。

| 策略 | 通过数 / 100 | 模拟模型调用 | 检索次数 | 每通过一题的调用数 |
| --- | ---: | ---: | ---: | ---: |
| one_shot | 80 → 80 | 100 → 100 | 100 → 100 | 1.25 → 1.25 |
| full | 100 → 100 | 420 → 420 | 180 → 180 | 4.20 → 4.20 |
| multi_agent | 100 → 100 | 480 → 460 | 180 → 180 | 4.80 → 4.60 |
| react_team | 100 → 80 | 560 → 460 | 160 → 140 | 5.60 → 5.75 |
| shared_team | 100 → 80 | 560 → 460 | 160 → 140 | 5.60 → 5.75 |
| adaptive | 100 → 100 | 420 → 400 | 160 → 160 | 4.20 → 4.00 |

- 标准预算下，`adaptive` 与 `shared_team` 的通过数和检索次数相同，模拟模型调用减少 25%。与 `full` 比较，两者调用次数相同，`adaptive` 少检索 20 次。
- 低预算下，`shared_team` 的调用总量减少，每通过一题的调用数却升至 5.75。计算时将失败项消耗一并计入分子，分母只统计通过项。
- 这组实验没有测出共享记忆相对普通 ReAct 团队的收益。冲突样本的两份记录能同时被检索到，未覆盖跨轮通信与冲突重开。参见[单独的协作演示](shared-team.md)。

### 从一条失败轨迹看差异

场景 `py-division-follow` 要求比较 `-7 // 3` 与 `int(-7 / 3)`。第一份记录给出 `-3`，第二份只提供附录地址，附录才给出 `-2`。

1. 低预算下，ReAct 团队预留写作与核验两次调用，规划后还剩三次研究员决策。一个研究员分两次检索主记录，第三次决策时已没有后续轮次消化新证据，调度器关闭搜索，研究员拒答。判分器记录缺失附录证据，类别为 `retrieval`。整个过程没有超预算。
2. `adaptive` 先批量查两份主记录，发现缺口后转入单研究员复查。研究员查附录并提交结果，随后完成写作和引用核验。
3. `one_shot` 两档都无法跟进附录。它在相同场景持续失败，因而在跨预算报告中属于“两档均失败”，不计入新增退化。

## 样本设计与判分边界

[构造脚本](../scripts/build_engineering_set.py) 执行 20 组固定的 Python 或 SQLite 实验，取得 40 个输出。每组生成单条、对照、追查附录、冲突、缺失五个场景。单条和缺失共用相同问题，只有可见证据变化。合计 80 个不同问题、100 个场景。组内样本有关联，不能当作 100 个独立的开放域问题。

脚本模型仅通过问题和工作流提供的信息选择检索键、跟踪附录和抽取结果。工具只收到冻结页面。模型和工具均不接收标准答案或场景标签。数据集包含判分字段，应通过专用离线入口运行。

- 有答案时逐行核对正文、来源 ID、所需记录集合和引用核验结果。多写、漏写、错引均失败。
- 冲突场景人工注入一条不同输出。必须标注 `CONFLICT` 并引用双方。该题考查披露分歧的能力，不要求判定哪方为真。
- 缺失场景要求实际读取缺失记录并主动拒答。执行报错、未检索、流程停滞或无决策的兜底拒答均不能得分。
- 所有场景必须满足硬预算。常规评测的词面代理分在这里只作辅助信息。脚本模型没有真实 token 和价格，单位成本字段保留为空。

## 真实模型历史记录复核

另行复核 [Review set v1](benchmark-v1.md) 中 10 道题、3 种策略的 30 条历史运行。原实验使用 deepseek-flash 和 Tavily，每题一次、最多一轮。下表保留原判定，按运行 ID 关联轨迹统计成本与失败信号。

| 策略 | 原评测通过 | 已覆盖参考事实 | 模型调用 | 每通过一题消耗的 token | 网页抓取失败 |
| --- | ---: | ---: | ---: | ---: | ---: |
| full | 5/10 | 20/30 | 40 | 13,079.8 | 36 |
| no_verification | 10/10 | 26/30 | 30 | 4,569.3 | 37 |
| one_shot | 10/10 | 25/30 | 10 | 1,211.6 | 20 |

`full` 的 5 次失败中，4 次引用核验未通过，另 1 次低于质量阈值且有主题缺失。三组共 93 次抓取全部被地址检查拦截，只能使用搜索摘要。各组引用通过条件不同，参考事实来自已有的辅助复核。通过率差异不能证明关闭核验能提高事实正确率。这批记录未测试新增的多智能体策略。

有原始实验文件和运行记录时，可在本地重新审计。原始文件未随仓库发布。

```powershell
uv run --frozen python -m deep_research_agent.audit_runs data/evaluations/review-set-v1
```

新旧评测都保留失败主分类和可追溯信号。信号可包含步骤、操作、研究员、任务及异常类型，可能出现在成功任务中。主分类按判分条件和轨迹规则选取，供定位问题，不证明根因。调用量或单价信息不完整时，相应单位成本显示为空。

要做新一轮线上对照，先配置模型与搜索服务并确认能抓取网页正文。以下命令会消耗 API 额度，本次未执行。

```powershell
uv run --frozen deep-research-eval data/evals/review-set-v1.jsonl --profiles full multi_agent react_team shared_team adaptive --max-iterations 4 --max-model-calls 12 --max-search-queries 6 --retrieval bm25
```
