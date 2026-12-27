# 第四阶段 · 动态调度与推理预算

`adaptive` 用已有研究计划做第一轮检索，随后用确定性规则决定是否需要研究员、需要几位、哪些任务有额度继续补查。调度器本身不调用模型。原有 `full` 仍是默认策略，第三阶段的 [shared_team](shared-team.md) 可作为对照。

## 本地复现

```powershell
uv run --frozen python -m examples.adaptive_demo
uv run --frozen pytest tests/test_adaptive.py -ra
```

两组使用相同的虚构 Atlas 资料、脚本模型、研究计划和事实检查逻辑。输出保存在 `data/evaluations/adaptive-demo/`。下表统计规划、研究员、写作和核验在内的全部模型调用。

| 固定案例 | shared_team | adaptive | 每组搜索次数 | 每组命中预设事实 |
|---|---:|---:|---:|---:|
| 查询一个保留期限 | 5 | 3 | 1 | 1/1 |
| 比较两个独立主题 | 7 | 5 | 2 | 2/2 |
| 第二个主题需要补查手册 | 8 | 6 | 3 | 2/2 |
| 合计 | 20 | 14 | 6 | 5/5 |

三例共减少 6 次模拟调用。单主题样例省去搜索前决策与检索后复查。两个多主题样例各省去两位研究员的首轮检索决策。最后一例中，第一轮自动检索，第二轮两人审查，第三轮仅剩一人处理手册结果。

演示使用固定动作和固定 Token 计数。5/5 只指预设文本片段均出现。真实模型的准确率、推理费用和延迟需要独立评测。预先执行规划器的查询也可能多搜，尤其在规划质量较差或同时启用网页和本地语料时。

## 调度依据

1. 规划后先去除空白和重复子问题。按剩余查询额度和来源数上限截取首批查询。网页与知识库共用逻辑搜索上限。混合模式优先网页并用剩余额度访问已绑定的知识库，仅知识库模式不会使用网页。第一轮检索有自己的 SQLite 检查点。
2. 对每个主题计算正文词项匹配。中文用相邻双字，英文使用项目现有分词。只看已保存正文预览的前 4096 个字符。某一个来源匹配至少 60% 的有效词项时记为命中。标题和搜索摘要不计入。此信号只能辅助调度，不能判定事实正确。预览之外的证据可能漏计。
3. 单主题命中正文且未发现冲突、比较或核查信号时，可以直接写作并核验。多个主题命中同一来源且没有风险信号时，可以合并给一人。其余按独立主题数、并发上限和剩余调用数安排最多 4 人。出现缺口或冲突时，若轮次允许，初始分组为下一次决策留出额度。
4. 每轮根据可用额度排序。因冲突重新开启的任务优先，其次是正文匹配不足的任务。已完成任务退出。只有具备后续决策额度的研究员才会获得继续搜索、读取原文或转交任务的机会。其他人只能提交有来源的结论或明确放弃。
5. 保留共享消息、任务交接、冲突复查与引用核验。遇到限制时，按可用证据收尾或拒答。直接写作也会核验引用。若不足以完成写作和核验，停止检索并拒答。

## 使用真实模型

先按 README 配置模型、搜索和可选知识库。这些命令可能产生外部费用。

```powershell
uv run --frozen deep-research "比较 Git reset 三种模式对索引和工作区的影响，引用官方文档。" --profile adaptive --retrieval bm25 --max-workers 3 --max-iterations 4 --max-model-calls 12 --max-search-queries 8 --soft-token-budget 24000

uv run --frozen deep-research-eval data/evals/review-set-v1.jsonl --profiles full shared_team adaptive --retrieval bm25 --max-workers 3 --max-iterations 4 --max-model-calls 12 --max-search-queries 8
```

POST /jobs 可使用相同参数。

```json
{
  "question": "核实产品的保留期限、恢复时限和例外条款。",
  "profile": "adaptive",
  "max_workers": 3,
  "max_iterations": 4,
  "max_model_calls": 12,
  "max_search_queries": 8,
  "soft_token_budget": 24000
}
```

- max_workers 取 1 至 4，默认 4。soft_token_budget 可省略。这两个参数仅影响 adaptive。其他策略沿用它们原有的调度方法。
- 模型调用数与逻辑搜索次数受硬上限约束。Token 目标按已报告的输入和输出 Token 总量、非零用量调用的平均值估算未来可用调用数，和模型调用上限取较小值，并预留写作与核验两次调用。没有有效用量数据时依靠调用上限。
- Token 目标不会中断在途并发请求或阻止必要的写作与核验，真实用量可能超过目标。模型未报告用量时，token_target_exceeded 为 null。实际费用还取决于输入输出单价、缓存、搜索和供应商内部重试。
- max_iterations 包含首轮检索。仅 1 轮时无研究员复查，2 轮可审查已有结果，至少 3 轮才能进行一次补查并消费其结果。

## 查看调度和效果

运行报告的 metrics.supervision 与批量评测的逐题 supervision 包含 routes、worker_widths、worker_calls、soft_token_budget、token_target_exceeded、missing_usage_calls。第一条宽度代表初次分组，后续宽度代表每批实际发出的研究员调用，不应把初次分组重复计入调用总数。

展开 trace 中的 adaptive_route 事件可查看决策原因、匹配主题数、冲突数量、剩余查询额度与获准补查的任务。direct 表示跳过研究员审查，single_review 与 team 分别表示安排一位或多位研究员，review 是实际决策批次，abstain 表示无法支持回答。

评估真实收益时，固定同一批问题、模型、来源快照和硬预算，分别统计简单问题、跨来源比较和冲突案例。逐条核对事实与引用，结合真实 Token、P95 延迟、搜索次数和成功任务平均成本判断策略是否值得采用。命令行的在线对照不会自动冻结网页。
