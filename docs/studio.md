# DeepResearch Studio · 协作回放与评测看板

Studio 把已结束的研究任务做成可离线打开的 HTML。演示包含七段轨迹，来自三个 Atlas 协作案例和同一道附录追查题的四次运行。所有示例都通过项目的 LangGraph 工作流生成，使用脚本模型和固定资料，不需要密钥。

## 从一处冲突看研究员如何协作

在仓库根目录执行以下命令。

```powershell
uv sync --extra dev --frozen
uv run --frozen python -m examples.studio
Start-Process .\data\evaluations\studio\index.html
```

也可以直接在浏览器中打开命令打印的文件。脚本只使用示例数据和仓库中的[评测基线](engineering-v2-results.json)，不会扫描个人运行目录。

1. 打开默认案例，查看第 19 步。研究员 W1 已经提交保留 30 天的结论，W2 查到的附录却写着 14 天。共享记忆检测到冲突，重新打开 W1 的任务。
2. 点击“同轮消息”查看 W2 发出的提醒。回到橙色节点，选择“复查提交”，查看 W1 最终引用的 S1 和 S3。打开“查看报告”，可以看到保留期争议和已经确认的恢复窗口。引用核验通过仍可能有风险提示。
3. 切换到“恢复窗口交接”，查看 W1 如何把任务交给 W2。切换到“自适应补查”，展开动态调度事件，查看剩余调用额度和允许补查的研究员。
4. 下方日志可按事件类型或关键词筛选。播放进度跟随事件序号，采用固定播放间隔。原始单步耗时在事件详情中展示，不能用动画时长衡量并行性能。

## 从指标退化追到具体动作

![六种策略的低预算结果](studio-benchmark.png)

在评测看板中切换每题 12 次和 6 次的调用上限。展开 `shared_team`，查看由通过转为失败的 20 个场景。页面底部的 `py-division-follow` 可以直接回放当前预算下的两种策略。

| 观察点 | shared_team | adaptive |
| --- | --- | --- |
| 每题 12 次 | 补查附录，证据齐备 | 补查附录，证据齐备 |
| 每题 6 次 | 查到索引后拒答，缺少附录 | 批量检索主记录后补查附录，通过判分 |

看板汇总来自已提交的基线。生成演示时会复跑上述四个样例。脚本模型的耗时和调用次数只适合分析工作流，不能外推为真实模型费用或正确率。[完整方法与实验限制](benchmark-v2.md)

## 系统架构

```mermaid
flowchart TD
    Client["CLI / FastAPI"] --> Service["ResearchService"]
    Client --> Jobs["后台任务 · SSE · 取消与恢复"]
    Jobs --> Service
    Service --> G["LangGraph · 绑定索引与预算"]
    G -->|常规策略| Plan["问题拆解"]
    G -->|one_shot| Search["检索与网页快照"]
    Plan -->|full / multi_agent| Search
    Search -->|多轮| Review["全局分析或并行审查"]
    Review -->|证据不足且有额度| Search
    Plan -->|react_team / shared_team| Team["研究员决策与工具调用"]
    Plan -->|adaptive| Seed["首轮检索与动态调度"]
    Seed -->|需要补查| Team
    Team <-->|共享模式| Board["消息 · 事实 · 冲突复查"]
    Team -->|继续研究| Team
    Team -.-> Tools["网页 / BM25 / pgvector / MCP"]
    Search -.-> Tools
    Seed -.-> Tools
    Search -->|单轮| Write["合成报告"]
    Review --> Write
    Seed -->|证据已足| Write
    Team --> Write
    Write --> Verify["按策略核验引用"]
    Verify -->|允许修复| Search
    Verify --> Report["ResearchReport · JSON"]
    Write -->|跳过核验| Report
    Team -->|拒答| Report
    Report --> Studio["Studio · 回放与来源"]
    Report --> Eval["评测与轨迹诊断"]
    Eval --> Compare["逐题配对 · 成本 · CI 基线"]
    Compare --> Studio
    Jobs -.-> DB["SQLite 检查点"]
```

图中省略了部分异常终止路径。可在 Studio 的“系统架构”页点击节点定位实现。详细条件见 [graph.py](../src/deep_research_agent/graph.py)、[研究员调度](../src/deep_research_agent/react_team.py)和[自适应策略](adaptive.md)。

## 回放自己的任务

- 服务运行时访问 `GET /runs/{run_id}/replay`。该接口只展示一个已保存的任务。实时进度仍使用 `GET /jobs/{run_id}/events`，逐条声明检查使用 `GET /runs/{run_id}/inspect`。
- 本地导出时传入一个或多个已保存的 `ResearchReport` 文件。下例选取最近一份运行记录，也可以直接传入具体路径。

```powershell
$run = Get-ChildItem .\data\runs -File -Filter *.json | Sort-Object LastWriteTime -Descending | Select-Object -First 1
uv run --frozen python -m deep_research_agent.studio $run.FullName --benchmark docs/engineering-v2-results.json
Start-Process .\data\evaluations\studio\replay.html
```

不传 `--benchmark` 就只显示回放和架构。附带的评测看板展示独立的离线实验，导入的个人任务不会参与统计。没有研究员轮次的任务按事件顺序展示。

导出文件包含问题、回答、来源摘录、搜索词及选定事件字段。页面无需联网，脚本由内容哈希限定。分享前应检查数据，避免公开私人研究内容。公开演示请使用 `examples.studio`。

## 验证

`uv run --frozen pytest tests/test_studio.py` 检查协作事件、样例与基线的一致性、导出和 API 隔离。CI 另用 Chrome 与 Playwright 执行 [浏览器测试](../scripts/check_studio.cjs)，覆盖播放、筛选、详情跳转、预算切换和移动端页面宽度。
