# 第二阶段 · 研究员自主选工具与任务交接

`react_team` 适用于子任务需要不同工具、证据不足时需要转交同事的研究。默认仍使用 `full`。第一阶段的 `multi_agent` 继续支持并发审查和按需补查。

## 先看一次交接

在仓库根目录执行以下命令。演示不读取模型密钥，不需要数据库或联网。已有开发环境时可以直接使用虚拟环境里的 Python。

```powershell
uv run --frozen python -m examples.react_team_demo
```

演示用脚本模拟模型动作和搜索结果，真实执行研究图、调度、来源合并与报告存储。Atlas v2 是虚构产品。JSON 轨迹输出在 `data/evaluations/react-demo/`。

| 轮次 | 恢复时限任务 W1 | 保留期限任务 W2 |
|---|---|---|
| 1 | W1 搜索恢复规则，找到手册线索 | W2 搜索保留期限 |
| 2 | W1 把查阅恢复手册的任务交给 W2 | W2 提交 30 天的结论和 S2 |
| 3 | W2 根据交接记录查找手册 | 已完成 |
| 4 | W2 提交 48 小时的结论和 S3 | 已完成 |

整次运行有 6 次研究员决策，另有规划、写作、引用核验各 1 次，共 9 次模拟模型调用和 3 次搜索。轨迹中的 task_id 保持不变，worker_id 从 W1 变为 W2。该演示验证控制流程，不用于推断真实回答质量或成本。

## 使用真实模型

沿用 README 的模型配置。涉及网页检索时还需配置 Tavily。以下命令会使用真实外部服务并可能计费。仅知识库模式关闭网页搜索，选中的本地材料仍会发送到配置的模型服务。

```powershell
uv run --frozen deep-research "对比 Git reset 的三种模式，核实哪些模式会覆盖工作区文件，给出官方来源。" --profile react_team --retrieval bm25 --max-iterations 4 --max-model-calls 16

uv run --frozen deep-research "When may the client retry after E470? Check the exact policy text." --profile react_team --knowledge-only --knowledge-backend mcp_stdio --collection default --retrieval bm25 --max-iterations 4 --max-model-calls 16

uv run --frozen deep-research-eval data/evals/review-set-v1.jsonl --profiles full multi_agent react_team --retrieval bm25 --max-iterations 4 --max-model-calls 16 --max-search-queries 8
```

第二条命令需按 README 先导入 default 集合并配置 MCP。HTTP 模式使用 `--knowledge-backend mcp_http`。API 通过服务端配置选后端，POST /jobs 可提交以下 JSON。

```json
{
  "question": "比较 Git reset 三种模式，说明各自的证据来源。",
  "profile": "react_team",
  "retrieval": "bm25",
  "max_iterations": 4,
  "max_model_calls": 16,
  "max_search_queries": 8
}
```

## 决策与执行

每一轮是一个 LangGraph 节点。不同研究员并发决策，各自持有子任务历史和独立的检索排序缓存，共享已收集的来源。模型使用 JSON 模式返回一个 WorkerAction。宿主验证参数与当前允许的动作，再调用现有搜索或知识库接口。每轮结束保存结构化历史，下一轮将观察结果、当前任务和相关来源一起发给模型。

| 动作 | 模型提供的字段 | 宿主约束 |
|---|---|---|
| web_search | query | 仅在允许联网且有搜索额度时开放 |
| search_knowledge | query | 必须已绑定索引版本。同轮请求合批检索，仍按逻辑查询数扣费 |
| get_evidence | ref | 使用当轮目录中的 K 编号。宿主填充集合、索引、文档、快照与区间，检查返回标识及长度，最多展示 900 个字符 |
| handoff | target、note | 目标为另一位已有研究员。每个任务最多转交一次，保留历史和未解决事项 |
| finish | note、source_ids | 至少引用一个已收集且有内容的 S 编号，交给写作和核验阶段进一步检查 |
| abstain | note | 明确记录证据不足的事项 |

选择 MCP 后端时，研究员直接选择的 MCP 工具是 search_knowledge 和 get_evidence。宿主负责版本绑定与快照加载。默认 direct 后端直接访问同一套知识库接口。模型不能指定任意 MCP 方法、数据库版本、文档路径或偏移量。

### 预算、恢复与边界

- 最多 4 位研究员。给写作与核验保留 2 次模型调用，根据剩余预算合并主题，每位研究员每轮最多处理一个任务。建议至少 2 轮、5 次模型调用，交接任务建议 4 轮、16 次调用。额度只够收尾时仅允许提交或放弃。
- 网页和知识库共用搜索上限。按工具、规范化查询去重。原文读取由轮次和模型调用上限约束，重复读取同一任务的同一片段被拦截。一个任务累计两次无效动作后暂停。模型异常隔离到对应任务，取消信号向外传播。
- 任务历史随交接转移。接收方若同时持有多项任务，优先处理已执行步数较少的任务，剩余轮次不足时可出现未完成事项。没有任何带来源结论时直接拒答。部分完成时把剩余主题传给写作器，提交的笔记只作为线索。
- 首轮研究员决策发生在规划之后。每轮可从 SQLite 检查点恢复。中途停止可能重放当前轮尚未提交的外部调用。最终高风险引用仍可走原有定向补查流程。
- 检查 react_decide、react_action、react_round 和 get_evidence 事件，结合 web_search、knowledge_search 及最终报告判断工具是否成功。动作获准与工具实际返回分开记录。覆盖率按已提交结论的主题比例计算，不能替代人工事实核验。
- 轨迹包含查询、交接说明、来源标识和结论。分享运行文件前请先检查敏感信息。

## 验证

```powershell
uv run --frozen pytest tests/test_react_team.py -ra
```

启用 `DRA_TEST_KB=1` 后，数据库相关测试使用独立的临时 schema。真实 STDIO 测试使用 MCP 子进程与 PostgreSQL，研究员决策由脚本提供。模型协议测试用模拟 HTTP 响应验证 OpenAI 兼容的 JSON 解析与用量统计。真实模型效果需要另行比对同一组问题的引用支持率、未解决主题、调用费用与延迟。
