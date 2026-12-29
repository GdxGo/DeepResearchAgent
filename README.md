# DeepResearchAgent

[![CI](https://github.com/GdxGo/DeepResearchAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/GdxGo/DeepResearchAgent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-28679a)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-13786e)](LICENSE)

**一个能回放证据、比较协作策略的多智能体研究系统。** 输入开放式问题，系统拆解任务、检索网页或本地知识库、追踪相互矛盾的证据，最后生成带引用的 Markdown 报告。每次运行都记录工具调用、预算消耗和引用来源。

[离线演示与系统架构](docs/studio.md) · [运行指南与 API](docs/guide.md) · [18 个阶段的实验记录](docs/experiments.md) · [复现与维护](docs/checkpoint.md)

## 从一次冲突开始

研究员 W1 从主文档读到“保留 30 天”，W2 在附录里发现“保留 14 天”。打开 Studio 的橙色复查节点，可以追踪谁提出异议、共享了哪份证据，以及结论如何修改。

[![Studio 研究员协作回放，显示冲突复查、证据与执行轨迹](docs/studio-replay.png)](docs/studio.md)

安装 Python 3.11+ 和 [uv](https://docs.astral.net/uv/)，在仓库根目录运行。首次安装需要能获取依赖。演示使用真实 LangGraph 编排、脚本模型和固定资料，无需密钥、Docker 或外部搜索。

```powershell
uv sync --frozen --extra dev
uv run --frozen python -m examples.studio
Start-Process .\data\evaluations\studio\index.html
```

也可以直接在浏览器打开生成的 `data/evaluations/studio/index.html`。想观察取消与断点恢复，可运行 `uv run --frozen python -m examples.offline_demo`。使用本地 E5 的现有环境同步时请同时保留 `--extra embedding`。

## 系统如何工作

| 环节 | 实现 | 代码与说明 |
| --- | --- | --- |
| 任务与恢复 | FastAPI 后台任务、SSE 进度、SQLite 检查点，支持取消与恢复 | [任务生命周期](docs/runtime.md) · [任务管理](src/deep_research_agent/jobs.py) |
| 编排与协作 | LangGraph 控制检索和核验轮次，研究员选择工具、共享发现、复查冲突 | [研究图](src/deep_research_agent/graph.py) · [ReAct](docs/react-team.md) · [共享记忆](docs/shared-team.md) |
| 预算调度 | 根据证据缺口与剩余调用数分派研究员，并为写作和核验预留额度 | [自适应策略](docs/adaptive.md) · [调度代码](src/deep_research_agent/adaptive.py) |
| 检索与知识库 | 网页快照、BM25、本地 E5、pgvector 和 RRF 融合，可通过只读 MCP 工具取证 | [混合检索](docs/knowledge-week2.md) · [MCP 实测](docs/MCP功能总结.md) |
| 证据与纠错 | 声明关联原文片段，按研究员实际可见的正文校验引用，按需补查或重写 | [证据检查](docs/evidence.md) · [答案纠错](docs/repair-v1.md) · [研究员恢复](docs/workers-v1.md) |

常规研究默认使用 `full`。多研究员调度可选 `--profile adaptive`。真实研究需要配置模型服务和相应检索后端，可能产生费用。请参阅[启动与配置](docs/guide.md)。

## 多一位研究员，能带来什么？

在 HotpotQA 开发集抽取 12 道桥接题和 12 道比较题。三组均使用 DeepSeek Flash，每题最后读取 4 个段落，要求同时给出短答案和支持句。下表来自 72 次真实作答。

| 策略 | Joint F1 | 答案与支持句均完全匹配 | Token 总量 | 耗时中位数 |
| --- | ---: | ---: | ---: | ---: |
| 单次作答 | 0.4917 | 6/24 | 19,644 | 642 ms |
| 串行 ReAct | **0.6496** | 10/24 | 47,660 | 1,775 ms |
| 并行双研究员 | 0.6329 | 10/24 | 44,404 | 1,393.5 ms |

并行组比串行组的耗时中位数低 21.5%，Joint F1 差值的 95% 配对区间为 [−0.1444, 0.0917]，样本不足以确定质量优劣。两位研究员有 22 道题选择了相同页号。固定这些选择改用动态补位后，找回 1 题的必要材料，也丢失了 1 题。详见[问答对照](docs/hotpot-v1.md)和[选页回放](docs/dispatch-v1.md)。

这组实验使用受限的短答案流程，不能外推为开放网络研究成功率。协调策略尚未在预留新题上重新生成答案。

## 如何复核结果

| 问题 | 实验范围与结论 | 离线入口 |
| --- | --- | --- |
| 缩减预算会损失哪些任务？ | [100 个场景、6 种策略、2 档预算](docs/benchmark-v2.md)，共 1,200 次脚本运行，无硬预算超限 | `examples.studio` |
| 混合检索能否提高证据排名？ | [BEIR 两套完整测试集](docs/beir-v1.md)，623 条查询。RRF 相对 BM25 的 nDCG@10 分别提高 0.0352 和 0.0296 | `examples.beir_bench --baseline` |
| 能否同时答对并引用正确的句子？ | [HotpotQA 真实模型对照](docs/hotpot-v1.md)，按题查看答案得分、支持句与选页 | `examples.hotpot --baseline` |
| 重复选页后怎样补位？ | [7,296 题离线压力测试](docs/dispatch-v1.md)，强制同选时动态补位将证据覆盖率从 58.85% 提高到 78.82% | `examples.dispatch --baseline` |

在入口前加 `uv run --frozen python -m`。历史模型实验的公开回放使用已提交的统计与编号，不重新调用模型。完整验证命令、数据边界和恢复步骤见[维护记录](docs/checkpoint.md)。

项目代码使用 [MIT 许可](LICENSE)。第三方数据及衍生标注的出处与使用条件见各实验报告。
