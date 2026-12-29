# 多智能体开发与评测记录

[项目首页](../README.md) · [运行指南](guide.md) · [复现与维护](checkpoint.md)

以下为各阶段的独立实验。每节保留当时的约束、结果和重放命令。命令从仓库根目录执行，首次运行前请先按首页安装依赖。各实验题集、判分与预算不同，分数不适合跨表相减。

## 从协作到评测

| 阶段 | 解决的问题 | 方法与验证 |
| --- | --- | --- |
| 1 | 如何让研究员分头取证？ | [并行子任务与独立审查](multi-agent.md) |
| 2 | 如何在多步工具调用中切换任务？ | [ReAct 动作和交接](react-team.md) |
| 3 | 两个研究员得到不同结论时如何处理？ | [共享发现、消息与冲突复查](shared-team.md) |
| 4 | 剩余额度只够补查一次时如何分派？ | [自适应调度与预算预留](adaptive.md) |
| 5 | 怎样找出预算缩减后失效的场景？ | [六策略工程对照](benchmark-v2.md) |
| 6 | 如何检查单次协作的执行过程？ | [Studio 轨迹与架构](studio.md) |

## 后续实验导航

| 实验方向 | 方法与结果 |
| --- | --- |
| 成本与验证 | [7 · 配对评测](field-v3.md) · [8 · 复用](economy.md) · [9 · 成本诊断](field-v4.md) · [10 · 裁判校准](field-v5.md) |
| 恢复与纠错 | [11 · 证据追踪](multihop.md) · [12 · 工具故障](holdout-v1.md) · [13 · 答案纠错](repair-v1.md) · [14 · 研究员恢复](workers-v1.md) |
| 证据与问答 | [15 · 选择性回答](selective-v1.md) · [16 · BEIR](beir-v1.md) · [17 · HotpotQA](hotpot-v1.md) · [18 · 冲突重分配](dispatch-v1.md) |

## 第十八阶段 · 并行选页去重与任务重分配

比较原并行组、候选互斥和动态重分配。在 7,296 道 HotpotQA 题上强制两位研究员选择同一页，动态补位使完整证据覆盖率从 58.85% 提高到 78.82%。固定上轮 24 对真实提案回放，找回 1 题、丢失 1 题，覆盖仍为 22/24。本阶段只测证据获取，未重新生成答案。

[覆盖实验与反例](dispatch-v1.md) · [分配逻辑](../src/deep_research_agent/dispatch.py) · [离线统计](dispatch-v1-offline.json)

```powershell
uv run --frozen python -m examples.dispatch --baseline
Start-Process .\data\evaluations\dispatch-v1\index.html
```

![并行选页回放](dispatch-v1.png)

## 第十七阶段 · HotpotQA 多跳问答实测

从公开开发集固定抽取 12 道桥接题和 12 道比较题，用 DeepSeek Flash 完成 72 次作答。单次作答、串行 ReAct、并行双研究员的 Joint F1 分别为 0.4917、0.6496 和 0.6329。串行和并行都严格通过 10/24 题。并行耗时中位数比串行低 21.5%，两位研究员却有 22 道题选择了相同的段落。看板第 13 题展示这一行为如何导致关键材料漏检。

[三种策略和失败复盘](hotpot-v1.md) · [固定实验方案](../data/benchmarks/hotpot-v1.json) · [逐题指标](hotpot-v1-results.json)

```powershell
uv run --frozen python -m examples.hotpot --baseline
Start-Process .\data\evaluations\hotpot-v1\index.html
```

![多跳问答回放](hotpot-v1.png)

## 第十六阶段 · 公开检索基准与跨数据集评测

用 BEIR 的 SciFact 和 NFCorpus 完整测试集评估研究员的检索组件。623 条查询、8,816 篇文档，比较 BM25、本地 E5 和 RRF 融合。相对 BM25，融合的 nDCG@10 分别提升 0.0352 和 0.0296。SciFact 上 E5 的 Recall@10 仍高于融合。独立核验 1,869 组排名，结果仅代表检索质量。

[实验与漏检复盘](beir-v1.md) · [固定方案](../data/benchmarks/beir-v1.json) · [逐题相关性记录](beir-v1-results.json)

```powershell
uv run --frozen python -m examples.beir_bench --baseline
Start-Process .\data\evaluations\beir-v1\index.html
```

![BEIR 检索对照](beir-v1.png)

## 第十五阶段 · 选择性回答与评测校准

新增 12 道双问题，覆盖全部可答、部分可答、不可答和同级冲突，分别统计误拒答、过度作答、漏答与无依据断言。三种 BM25 检索策略完成 72 次离线对照，整题取两页通过 24/24，分问优先取两页通过 22/24。阅读器使用预标注片段，结果仅衡量检索覆盖。

[评测设计与失败复盘](selective-v1.md) · [题集](../data/benchmarks/selective-v1.jsonl) · [逐次数据](selective-v1-offline.json)

```powershell
uv run --frozen python -m examples.selective_offline --check
Start-Process .\data\evaluations\selective-v1-offline\index.html
Start-Process .\data\evaluations\selective-v1-offline\review.html
```

![选择性回答对照](selective-v1.png)

## 第十四阶段 · 研究员证据约束与任务恢复

通过 `--worker-recovery` 按每位研究员实际可见的正文限定提交编号。任务失败时提供具体反馈，在剩余预算内最多安排一次重试或转交。默认关闭。

在 12 道新编主档故障题上，两组都启用答案纠错。研究任务完成数从 13/36 提升至 36/36，资料齐全仍拒答从 7 题降到 0 题，严格通过从 4/12 提升到 11/12。真实恢复组全部首次提交成功。另用 168 次离线运行验证重试、转交和证据缺失时的拒答。

[实验设计与失败案例](workers-v1.md) · [新题集](../data/benchmarks/workers-v1.jsonl) · [真实对照统计](workers-v1-results.json)

```powershell
uv run --frozen python -m examples.worker_field --baseline
uv run --frozen python -m examples.worker_replay --check
Start-Process .\data\evaluations\workers-v1-public.html
Start-Process .\data\evaluations\workers-v1-offline\index.html
```

![研究员协作复盘](workers-v1.png)

## 第十三阶段 · 答案核验与自动纠错

新增可选的 `--answer-repair`。写作时只允许引用实际可见的正文。核验发现错误时，系统可在原有预算内重写一次，再次核验失败则回退。默认关闭。

在 12 道专门模拟主档不可用的新题上，严格通过从 0/12 到 8/12。纠错组 7 题首稿通过，1 题重写后通过。引用无正文来源的回答从 10 份降至 1 份，事实命中从 20/24 降至 18/24。另有 144 次离线故障注入，覆盖正常首稿、错误引用、预算不足与回退。

[实验设计与失败分析](repair-v1.md) · [题集](../data/benchmarks/repair-v1.jsonl) · [逐题统计](repair-v1-results.json)

```powershell
uv run --frozen python -m examples.repair_field --baseline
uv run --frozen python -m examples.repair --check
Start-Process .\data\evaluations\repair-v1-public.html
Start-Process .\data\evaluations\repair-v1-offline\index.html
```

![引用与纠错复盘](repair-v1.png)

## 第十二阶段 · 留出集泛化与工具故障评测

在 12 道新编中文题上，用 DeepSeek Flash 对照独立索引与受控目录追踪。两组分别通过 7/12 和 10/12，目录组研究 Token 减少 20.3%。目录组取齐了 12 题所需正文，但有两份回答引用了无正文的主档，未通过严格引用检查。样本较小，配对差异未达到统计显著。

[实验报告与失败复盘](holdout-v1.md) · [冻结资料](../data/benchmarks/holdout-v1.jsonl) · [逐次统计](holdout-v1-results.json)

以下命令离线复核统计，运行 96 次检索测试并生成交互看板。

```powershell
uv run --frozen python -m examples.holdout --baseline
Start-Process .\data\evaluations\holdout-v1-public.html
```

![留出集按题型对照](holdout-v1.png)

## 第十一阶段 · 多跳证据追踪与失败恢复

当资料正文指向另一份记录时，研究团队可沿显式索引追查正文、识别循环，并在首选路径失效时尝试备选来源。默认关闭，使用 `--max-reference-hops 2` 启用两跳追踪。

在 240 道冻结工程题上，低预算共享团队从 160 题通过提升到 240 题，自适应策略从 200 题提升到 240 题。两种策略、两档预算合计 960 次离线运行，检索总数增加 200 次。脚本模型结果只反映这组检索结构。

[原理、开销与边界](multihop.md) · [逐项对照数据](multihop-results.json)

```powershell
uv run --frozen python -m examples.multihop --demo
Start-Process .\data\evaluations\multihop\index.html
```

![多跳追踪与恢复路径](multihop.png)

## 第十阶段 · 扩展基准与裁判校准

在 12 道新题上对照原始调度和节省模式。两组各通过 11/12，研究 Token 减少 9.4%。按题配对重采样，平均每题节省约 562 Token，95% 区间约为 366–733。唯一共同失分题涉及续借期限与变化量的歧义，原分已保留。

新增 240 个工程场景，覆盖 3 种策略和两档预算，共 1,440 次离线运行。提供独立盲评、评分导入和一致性分析工具，尚无人工标注结果。

[实验报告与复现说明](field-v5.md) · [真实模型逐题数据](field-v5-results.json) · [工程回归基线](stress-v1-results.json)

```powershell
uv run --frozen python -m examples.calibrate --baseline
Start-Process .\data\evaluations\field-v5-public.html
uv run --frozen python -m examples.stress --check
```

![逐题 Token 差值与置信区间](field-v5.png)

## 第九阶段 · 真实成本对照与失败诊断

对 3 个冻结资料包各做两轮真实模型配对评测。原始调度和节省模式均通过 6/6，研究 Token 从 34,390 降至 29,900（减少 13.1%），检索从 35 次降至 15 次。研究员决策占 Token 降幅的 89.3%。样本较小，结果仅适用于这组资料。

[实验报告与四组消融](field-v4.md) · [逐次统计与步骤摘要](field-v4-results.json)。以下命令离线复核公开数据、七类模拟故障和消融结果，生成可交互的配对看板。

```powershell
uv run --frozen python -m examples.study --baseline
Start-Process .\data\evaluations\field-v4-public.html
```

![研究 Token 按阶段拆分](field-v4.png)

## 第八阶段 · 检索与上下文复用

为 `adaptive` 增加可选的 `--economy` 模式。离线回放 6 份历史研究计划时，首轮检索从 36 次降至 15 次，研究员用户消息缩短 30.3%，各组保留的来源一致。回放使用冻结资料和固定动作，真实模型费用仍需单独测量。

[调度规则、两组实验与局限](economy.md) · [公开样例逐项数据](economy-fixtures.json)。以下命令生成公开样例看板并运行 400 次离线回归。

```powershell
uv run --frozen python -m examples.economy_replay --regression
Start-Process .\data\evaluations\economy\fixtures.html
```

## 第七阶段 · 真实模型配对评测

在 3 个新建中文资料包上，两种策略各重复运行两次。自适应调度将研究请求从 42 次降至 30 次，研究 Token 减少 14.4%。由于未命中缓存的输入更多，估算研究费用略升 1.8%。两组均通过 6 次，同模型裁判在 9 个对照样例上给出了预期判断。

[实验方法、费用与限制](field-v3.md) · [逐次统计](field-v3-results.json)。执行以下命令可离线重建统计看板，无需密钥。

```powershell
uv run --frozen python -m deep_research_agent.field_report --baseline
Start-Process .\data\evaluations\field-v3-public.html
```
