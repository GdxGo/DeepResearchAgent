# M3 第一周 · STDIO 知识库服务

2026-12-16 在 Windows、Python 3.13.9、MCP Python SDK 1.30.0、PostgreSQL 17、pgvector 与本地 multilingual-e5-small 上实测。使用真实 MCP 子进程、LangGraph 和 SQLite，生成模型由离线抽取器替代。未调用 DeepSeek、Tavily 或 Codex 模型。

![两端实际日志生成的联合检查页](mcp-demo.png)

## 验收记录

| 阶段 | 实现与验证 |
|---|---|
| Day 1 | [统一接口](../src/deep_research_agent/knowledge/backend.py)、[请求响应模型](../src/deep_research_agent/knowledge/schemas.py)和[直连适配器](../src/deep_research_agent/knowledge/direct.py)。保留 direct 默认行为 |
| Day 2 | [知识库服务](../src/deep_research_agent/mcp_server.py)通过官方 Python SDK 注册工具。MCP Inspector CLI 实际发现 6 个工具 |
| Day 3 | 六个只读工具，集合白名单、不可变版本、文档分页、证据区间与快照校验 |
| Day 4 | [异步客户端](../src/deep_research_agent/mcp_integration/client.py)完成初始化、工具发现、Schema 校验和会话管理。连续 100 次真实混合检索全部成功，前三名一致，退出后未发现残留服务进程 |
| Day 5 | [MCP 适配器](../src/deep_research_agent/mcp_integration/backend.py)接入研究图。先取消任务再发布新版，重建服务后恢复任务仍读到旧版的八点，新版为九点 |
| Day 6 | 本机 Codex CLI 0.178.0-alpha.5 通过 app-server 发现 6 个工具，实际调用 get_index_stats、search_knowledge 和 get_evidence |
| Day 7 | [33 项新增测试](../tests/test_mcp.py)，本机合计 114 项通过。60 道题 × 3 种检索方式的双端结果全部一致 |

Ruff、格式检查、uv 锁、Alembic 差异检查、Git 空白检查和原有的离线取消恢复演示通过。CI 会收集新增用例，数据库测试使用隔离 schema。远程 GitHub Actions 未触发。

## 本地复现

在项目根目录执行。首次搭建需先按[建库说明](knowledge-week1.md)设置数据库密码、下载模型和导入 default 演示集合。

```powershell
uv sync --frozen --extra dev --extra embedding
docker compose up -d --wait knowledge-db
uv run --frozen alembic upgrade head
uv run --frozen --extra embedding python -m examples.mcp_demo
uv run --frozen --extra embedding python -m examples.codex_mcp_demo
Start-Process .\data\evaluations\mcp\joint-check.html
```

[Agent 演示](../examples/mcp_demo.py)使用独立空缓存，客户端不创建数据库引擎。服务端读取工作目录的数据库配置。[Codex 演示](../examples/codex_mcp_demo.py)使用临时 CODEX_HOME 和临时线程，通过实验接口 mcpServer/tool/call 调用工具。两端索引版本和首个片段一致后生成联合检查页。Codex 配置没有永久修改。若要长期使用，可参考 [TOML 示例](../examples/codex-mcp.example.toml)和 [Codex 官方接入文档](https://developers.openai.com/codex/mcp/)。

Inspector 可独立验证工具发现。本机 Node 24.11.1 出现引擎版本警告，工具清单仍成功返回。建议使用 Inspector 声明支持的 Node 版本。

```powershell
npx.cmd -y @modelcontextprotocol/inspector@2.19.0 --cli .\.venv\Scripts\python.exe -m deep_research_agent.mcp_server --method tools/list
```

常规研究和批量评测可加 `--knowledge-backend mcp_stdio --retrieval hybrid --collection default --knowledge-only`。常规命令仍向配置的生成模型发送问题和证据。API 从 DRA_KB_BACKEND 读取后端。单独选择后端不会改变普通网页前缀流程。

## 工具契约

[工具清单](../src/deep_research_agent/mcp_integration/tools.py)通过 [MCP Tools 协议](https://modelcontextprotocol.io/specification/latest/server/tools)暴露，附带输入输出 Schema。服务端只实现读取操作，未开放写入、删除或任意文件路径。

| 工具 | 参数及返回值 |
|---|---|
| list_collections | 空对象，返回白名单内有活跃版本的集合 |
| get_index_stats | collection，可选 index_version。返回发布版本、编码器、文档和向量数量 |
| list_versions | collection、offset、limit。按发布时间倒序分页，每页最多 100 版 |
| search_knowledge | collection、query，可选 index_version、additional_queries、retrieval、top_k。默认 hybrid，返回 5 条，最多 20 条 |
| get_document | collection、index_version、doc_id、snapshot_id。offset 与 limit 控制分页，每页最多 32768 字符。format 默认为 text，也可选择 snapshot_json |
| get_evidence | 相同的四项身份信息，加 start、end。Unicode 字符区间左闭右开，最多 8192 字符 |

例如提交 `{"collection":"default","query":"MCS 27 门限","retrieval":"hybrid","top_k":3}`，再从 hits[0].span 取后四个取证参数，结合顶层 collection 和 index_version 查询原文。服务端先验证集合与文档版本关系，再验证快照哈希和正文范围。

## 配置与边界

- DRA_MCP_SERVER_ROOT 默认是当前目录。子进程使用当前 Python 解释器，从目录内 .env 或环境读取数据库设置。DRA_MCP_COLLECTIONS 默认开放 default,research，逗号分隔，空值不开放任何集合。Codex 示例仅开放 default。
- 每个客户端启动独立子进程，共享持久化数据，各自加载 E5。适用于受信本地用户，集合白名单不提供多租户身份隔离。
- DRA_MCP_TIMEOUT_SECONDS 默认 30 秒，DRA_MCP_MAX_CONCURRENCY 默认 4。Windows 上首次加载 SciPy BLAS 曾阻塞至超时，改为在启动 STDIO 读取前加载后通过复测。
- 连接失败时不会自动改走数据库直连。允许联网的任务可继续网页流程。只查知识库且没有可用证据时拒答。编码器异常沿用同版 BM25 降级。检查 bind_index 和 knowledge_search 事件的 retrieval_details.backend 与 mcp_calls 可定位工具、耗时和状态。
- DRA_MCP_CACHE_DIR 默认为 data/mcp-cache。按需分页获取命中文档的完整快照，对序列化页面重算哈希后才缓存，单个序列化快照上限为 1600 万字符。MCP 模式的网页快照也保存在此目录。恢复任务请保留缓存、检查点与数据库历史版本，并使用相同后端。缓存和原始报告不应公开。
- 本周由程序选择工具。模型自主选工具、HTTP、独立容器、重试与熔断、正式并发对照属于下一周。

## 检索一致性

[脱敏结果](mcp-results.json)包含两个客户端的实际记录，Agent 写作可见区间为 [18000, 18025)，Codex 核验了同一快照的 [17765, 18025)。首次命中片段 ID 一致。

| 策略 | 开发集 Recall@5 | 留出集 Recall@5 | 留出集 MRR@5 | 留出集可见率 | 一致题数 |
|---|---:|---:|---:|---:|---:|
| BM25 | 58.82% | 62.50% | 0.625 | 62.50% | 60/60 |
| Dense | 100% | 100% | 1.000 | 100% | 60/60 |
| Hybrid | 100% | 100% | 1.000 | 100% | 60/60 |

开发集 40 题中 34 题可答，留出集 20 题中 16 题可答。召回率、排名和可见率只计算可答题。逐题一致性检查覆盖全部 60 题，比较索引版本、候选证据与次序、前五名 ID、上下文长度和离线抽取评分。搜索阶段调用 search_knowledge 180 次，get_document 70 次。没有检索降级。

一致性说明接入 STDIO 后保留了当前样本上的检索结果。留出集原句完整命中仍为 7/16，离线抽取器仍误答 4/4 道缺证据题。JSON 中的 STDIO P95 含校验和缓存填充，不能直接解释为协议额外耗时。

复现需有 eval-v2-dev 与 eval-v2-holdout。若未创建，先运行 `uv run --frozen --extra embedding python scripts/benchmark_hybrid.py --requests 0` 发布固定评测集合。[对照脚本](../scripts/benchmark_mcp.py)仅读已发布版本，版本不符即停止。

```powershell
$env:DRA_TEST_KB = "1"
$env:DRA_TEST_E5 = "1"
$env:HF_HUB_OFFLINE = "1"
uv run --frozen --extra dev --extra embedding pytest
uv run --frozen --extra embedding python scripts/benchmark_mcp.py
```

本机逐题记录位于 data/evaluations/mcp/calls.json，汇总为 parity.json。agent.json 和 codex.json 分别记录两端演示。
