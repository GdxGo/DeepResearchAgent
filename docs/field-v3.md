# 第七阶段 · 自适应调度节省了多少真实模型开销？

2026-12-27 使用 DeepSeek API 完成小规模配对实验。在相同资料、问题和预算下，`adaptive` 在全部 6 对运行中都用了更少的研究 Token。**研究请求减少 28.6%，Token 减少 14.4%，按缓存分类估算的研究费用却增加了约 1.8%。** 两组费用只差约 0.000142 美元，服务端缓存也没有独立控制，不能由此推断线上成本优劣。

[资料与评分清单](../data/benchmarks/field-v3.jsonl) · [逐次统计](field-v3-results.json) · [运行器](../src/deep_research_agent/field_eval.py) · [用量复核](../src/deep_research_agent/field_report.py)

![真实模型配对评测](field-v3.png)

## 研究结果

| 研究阶段 | shared_team | adaptive |
| --- | ---: | ---: |
| 通过 | 6/6 | 6/6 |
| 事实清单命中，含重复 | 14/14 | 14/14 |
| 研究请求 | 42 | 30 |
| 本地检索 | 9 | 36 |
| 输入 Token（缓存命中） | 13,952 | 6,272 |
| 输入 Token（未命中） | 24,729 | 25,854 |
| 输出 Token | 6,911 | 6,905 |
| 研究 Token 合计 | 45,592 | 39,031 |
| 研究耗时中位数 | 8.77 秒 | 7.69 秒 |
| 研究费用估算 | $0.007898 | $0.008040 |

`adaptive` 少用了 6,561 个 Token，但输入缓存命中率从对照组的 36.1% 降至 19.5%，未命中输入增加 1,125 个 Token。两组输出量接近，低价缓存命中的减少改变了成本排序。自适应策略每次用满 6 次本地查询。若接入按次计费的搜索服务，还应单独计算检索开销。

| 计费环节 | 请求 | Token | 估算美元 |
| --- | ---: | ---: | ---: |
| 研究，包括内部引用核验 | 72 | 84,623 | 0.015938 |
| 最终回答判分 | 12 | 11,967 | 0.002149 |
| 裁判对照检查 | 9 | 4,780 | 0.000985 |
| **合计** | **93** | **101,370** | **0.019072** |

用量来自服务端响应。按实验时的 [DeepSeek 官方计价说明](https://api-docs.deepseek.com/quick_start/pricing/)估算，所有请求均在周日非高峰时段。每百万 Token 的缓存命中输入、未命中输入、输出分别按 0.003、0.15、0.60 美元计算。费用以服务商账单为准。脚本保留该价格快照，按 UTC 工作日时段对高峰价翻倍，未自动排除中国法定节假日。其他日期运行前应核对费率。

## 实验设计

- **样本**　独立于前期脚本评测集，新建 6 个虚构中文资料包。取前 3 个试跑，测试跨区域及版本适用范围、同级来源冲突、部分信息缺失。其余 3 个未参与本次运行。只有 3 个不同问题和 7 项不同事实要求，重复运行不会增加独立样本数。
- **控制变量**　使用 `deepseek-flash`、温度 0、关闭思考模式。每个问题每种策略运行两次，第二轮交换执行顺序，相邻问题也交替先后。每次最多 7 次研究请求、6 次查询、4 轮研究，另有 1 次判分。各次运行不共享研究记忆。
- **证据范围**　研究模型只能看到问题和工具提供的资料，不能看到评分清单。每题独立检索，任何查询均返回同组三份正文。12 次运行都取得了完整资料。实验检验相同证据下的调度和推理，无法衡量开放网络检索效果。未调用付费搜索。
- **判分**　裁判在新上下文中接收问题、匿名回答、事实清单、原始资料和对应来源编号。隐藏策略名、轮次、轨迹和内部核验结论。要求全部事实成立、断言有据、逐项引用正确。程序另查必要引用和来源正文。裁判格式错误或清单长度不符时记为无效，并计入未通过。内部引用核验单独展示。
- **裁判检查**　观察到主实验高通过率后，追加 [9 条固定对照](../src/deep_research_agent/field_controls.py)。每题一条正确回答、一条事实或结论错误、一条引用错配。裁判接受 3 条正确答案，拒绝 6 条错误答案。该检查只说明裁判识别了这批明确错误。研究与判分共用同一模型，存在自评偏差，仍需人工标注或跨模型复核。
- **可追溯性**　按题目 ID 和重复序号配对。请求在 HTTP 发送前占用名额，SDK 自动重试关闭。回执按请求序号关联，与图内调用、输入输出 Token、来源正文和运行 ID 交叉核对。缺少回执、缓存分类不全或配对不完整时拒绝生成完整报告。

## 无需密钥，查看公开结果

在仓库根目录运行。第一条只打印计划，第二条从仓库的公开统计重算汇总并生成看板。CI 只使用离线数据和模拟接口。

```powershell
uv run --frozen python -m deep_research_agent.field_eval
uv run --frozen python -m deep_research_agent.field_report --baseline
Start-Process .\data\evaluations\field-v3-public.html
```

## 重新实验会产生费用

配置 `DRA_OPENAI_API_KEY`、`DRA_OPENAI_MODEL=deepseek-flash` 和 `DRA_OPENAI_BASE_URL=https://api.deepseek.com`。原始回答与事件只写入本地。必须同时提供 `--live` 和足够的 `--cap`，单个实验目录最多允许 100 次请求。目录存在时拒绝重跑。新目录会开始一笔独立预算。

```powershell
$dir = "data/evaluations/field-v3-new"
uv run --frozen python -m deep_research_agent.field_eval --live --cap 96 --limit 3 --repeats 2 --out $dir
uv run --frozen python -m deep_research_agent.field_report $dir
```

可选的裁判检查使用原始三题的固定回答，会先核算主实验用量。剩余名额不足 9 次时拒绝启动。完成后再次执行离线复核，更新本地看板。

```powershell
uv run --frozen python -m deep_research_agent.field_controls $dir --live --cap 96
uv run --frozen python -m deep_research_agent.field_report $dir
Start-Process "$dir/index.html"
```

研究运行器的 `--offset 3 --limit 3` 可选择另外三题。更换日期或模型版本也可能改变生成结果和费用。
