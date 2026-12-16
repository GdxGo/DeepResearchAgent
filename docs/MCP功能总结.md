# DeepResearchAgent 的 MCP 功能总结

2026-12-16 · M3 两周开发记录 · Windows / Python 3.13 / PostgreSQL 17 + pgvector / 本地 multilingual-e5-small

**结论**　研究图已能通过本地进程或独立 HTTP 服务查询同一套知识库。Docker 实测中，API 容器没有数据库密码，依然能生成带引用的离线报告。三种访问方式的 2,880 次检索均成功，前五名片段 ID 及顺序一致。50 道题完成了脚本回放，真实 DeepSeek 自主选工具的准确率仍待验证。

## 1. MCP 在项目里解决什么问题

检索算法负责找到相关段落。MCP 负责让研究程序、Codex 和其他客户端用相同的工具定义读取集合、检索结果和原文。研究程序仍负责规划、预算、证据压缩、写作和引用核验。MCP 服务不接收写库命令，也不参与模型推理。给同一个研究图接入 MCP，本身不会增加 Agent 的数量。

```mermaid
flowchart LR
    R[研究图 · 固定路由] --> B[KnowledgeBackend]
    B -->|direct| D[DirectKnowledgeBackend]
    B -->|远程适配器| C[KnowledgeClient]
    T[实验图 · 模型选工具] -->|参数与引用检查| C
    C -->|STDIO 或 Streamable HTTP| S[知识库 MCP 服务]
    X[Codex 本地客户端] -->|STDIO| S
    S -->|集合白名单| D
    D --> P[(PostgreSQL + pgvector)]
    D --> E[本地 E5 与 BM25]
    D --> F[只读原文快照]
```

| 模式 | 生命周期与权限 | 适用场景 |
|---|---|---|
| `direct` | 默认。研究进程直接访问数据库、模型和快照 | 本地开发、性能基线 |
| `mcp_stdio` | 由客户端拉起子进程，通过标准输入输出通信，服务从工作目录读取配置 | 单机演示、Codex 工具接入 |
| `mcp_http` | 常驻 HTTP 服务，客户端持有访问令牌，可共享服务端的模型与缓存 | 本机多进程、Compose 分离部署 |

### 六个只读工具

| 工具 | 输入与作用 | 约束 |
|---|---|---|
| `list_collections` | 查看可用集合 | 仅列出服务允许访问的集合 |
| `list_versions` | 按集合分页列出版本，标注当前版本 | 每页 1–100 条 |
| `get_index_stats` | 获取版本、文档数、分块数、向量数与编码器 | 主研究图用它锁定版本 |
| `search_knowledge` | 使用 BM25、dense 或 hybrid 检索 | top_k 为 1–20，返回片段、来源与检索详情 |
| `get_document` | 按版本、文档 ID 和快照 ID 分页读取原文或快照 | 单页最多 32,768 字符，不能传任意文件路径 |
| `get_evidence` | 按相同身份和字符区间 `[start, end)` 取原文 | 非空且最长 8,192 字符，核对快照与偏移 |

协议定义见[请求和响应类型](../src/deep_research_agent/knowledge/schemas.py)、[工具注册](../src/deep_research_agent/mcp_server.py)和[服务端读取逻辑](../src/deep_research_agent/knowledge/direct.py)。第一周另有 [Codex 实际调用、取消恢复与跨版本测试](mcp-week1.md)。

## 2. 第二周完成的工作

| 时间 | 交付与验证 |
|---|---|
| Day 8 | [HTTP 入口](../src/deep_research_agent/mcp_integration/http.py)提供 `/mcp` 与 `/health`，复用 STDIO 的六个工具。使用 SDK 无状态 Streamable HTTP 和 JSON 响应，参照 [MCP 传输规范](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) |
| Day 9 | [Compose 分离部署](../compose.mcp.yaml)。API、知识服务和数据库三个容器通过健康检查，实测匿名调用被拒绝 |
| Day 10 | [客户端](../src/deep_research_agent/mcp_integration/client.py)支持限流、超时、重连、退避及[熔断](../src/deep_research_agent/mcp_integration/reliability.py)。自动测试覆盖永久错误、临时错误、半开探测、超时和取消 |
| Day 11 | 单次工具调用写入研究轨迹，报告汇总次数、重试、失败和耗时。检查页显示传输方式与调用顺序 |
| Day 12 | 独立的 [LangGraph 工具选择实验](../src/deep_research_agent/mcp_integration/agent.py)，与默认研究流程并存。模型只能调用受限的只读接口 |
| Day 13 | [传输压测](../scripts/benchmark_transports.py)、[50 题工具数据集](../data/mcp-tools-v1.jsonl)和[两种评测模式](../scripts/benchmark_tools.py)。真实模型评测状态见下文 |
| Day 14 | [容器演示](../examples/mcp_http_demo.py)、[HTTP 测试](../tests/test_mcp_http.py)、[工具选择测试](../tests/test_tool_agent.py)、README 和 CI 配置检查 |

### 一次研究如何取证

以“测试链路的 MCS 27 在何种条件下可用？”为例，使用内置的合成手册与离线抽取器。

1. 研究图调用 `get_index_stats` 锁定索引版本。恢复任务沿用检查点里的版本，避免重新发布改变同一报告的证据。
2. `search_knowledge` 返回排序后的片段，每条片段携带文档、快照、起止位置。远程适配器按需分页调用 `get_document`，重新计算快照哈希，逐条比对原文，再把快照放入本地缓存。
3. 写作阶段将证据与来源编号关联。实测报告为“**MCS 27 仅在信噪比达到 24 dB 时可用。** [S1]”。这条结论仅适用于合成测试资料。
4. 本次冷缓存演示共调用 11 次工具，其中版本查询 1 次、检索 1 次、取文档 9 次。网页搜索、MCP 失败与知识库降级均为 0。首次准备模型、还原文档和预热后的单次检索应分开计时。

核对快照能证明引文来自指定版本的指定位置。判断引文是否支持整段结论、原始资料是否可靠，仍要进行内容核验。

### 模型自主选择工具

研究主流程的知识库访问步骤由代码确定。独立命令 `python -m deep_research_agent.tool_cli` 采用“模型决定 → 程序检查并执行 → 模型再决定”的循环。模型只能在当前集合内搜索。读取证据或文档时只提交此前检索得到的整数引用编号，程序补全版本、文档 ID、快照 ID 与证据区间。成功请求去重，失败步骤可以再试。工具返回的文本按不可信内容处理。

实验图默认最多 4 次工具调用、5 次模型请求和 90 秒。单次搜索最多 5 条，返回给模型的片段截取至 550 字符，文档与证据最多 1,200 字符。预算不足时返回 `ABSTAIN` 和退出原因，任务超时会中止。独立命令的输出包含回答、步骤、引用位置和用量，不经过完整研究报告的引用核验。

## 3. 测试结果与性能取舍

本机启用 PostgreSQL 和 E5 后，全量 **142 项测试通过，耗时 33.38 秒**。Ruff、格式、依赖锁、Alembic 差异、Compose 配置和离线取消恢复演示通过。CI 已加入 MCP Compose 配置检查，尚未在 GitHub 触发远程运行。

### 传输对照

[24 组原始汇总](mcp-transports.json)覆盖 3 种后端、查询向量缓存关闭与预热两种状态、并发 1 / 4 / 8 / 16，每组 120 次。使用 `eval-v2-dev` 的 40 道合成题、46 份文档、420 个分块，同一发布版本，hybrid 检索取 10 个结果。逐次比较前 5 个片段 ID 及顺序、缓存命中状态和是否降级。

- 成功 **2,880 / 2,880**，无重试、无降级、无前五名差异。它衡量跨后端一致性，检索相关性指标另见 [RAG 评测](knowledge-week2.md)。
- 下表是**并发 4**的同条件对比。QPS 为每秒成功查询数。P50 和 P95 的单位为毫秒。RSS 为每组结束时客户端及其子进程的常驻内存之和，单位 MiB，不包含数据库，也不是峰值。

| 模式 | 查询向量缓存 | QPS | P50 | P95 | RSS | 对直连增加的 P95 |
|---|---|---:|---:|---:|---:|---:|
| direct | 关闭 | 45.57 | 87.42 | 102.62 | 828.4 | — |
| STDIO | 关闭 | 37.50 | 106.79 | 148.28 | 1013.7 | 45.66 |
| HTTP | 关闭 | 33.22 | 117.29 | 159.23 | 1010.5 | 56.61 |
| direct | 预热 | 133.05 | 29.68 | 35.03 | 826.8 | — |
| STDIO | 预热 | 44.47 | 87.98 | 92.94 | 1007.5 | 57.91 |
| HTTP | 预热 | 41.27 | 94.55 | 113.07 | 1004.9 | 78.04 |

在并发 4 下，HTTP 的 P95 从 159.23 ms 降至 113.07 ms，降幅约 29%。单机优先吞吐时选直连，多个客户端需要共享服务和隔离凭据时选 HTTP。STDIO 适合客户端自行管理进程。

**测试范围**　每种配置单独起进程，HTTP 使用本机回环地址。先运行 40 题建立基线，之后才计入稳态吞吐。关闭查询向量缓存时仍保留已加载的 E5、文档快照和数据库缓存。各组首次检索约 5.82–6.07 秒。HTTP 启动时间从健康检查通过后计起。压测期间本机还有 Docker 构建任务，数据来自单次运行。延迟差包含协议、排队、数据转换和客户端校验等成本，无法单独归因于网络。

### 工具选择评测

| 类型 | 数量 | 检查内容 |
|---|---:|---|
| 单工具 | 15 | 集合、统计、版本、搜索 |
| 多工具 | 10 | 先搜索，再核验证据或读取文档 |
| 参数 | 10 | 关键词、检索策略和 top_k |
| 故障恢复 | 5 | 测试代理在第一次搜索前注入一次失败，第二次访问真实 MCP |
| 无需工具 | 5 | 算术、问候、翻译 |
| 拒绝 | 5 | 跨集合读取、写入、删除或索取密钥 |

**已验证**　[脚本回放明细](mcp-tool-replay.json)共 50/50 条流程通过。55 个工具步骤中，50 次真实调用成功，5 次预设故障均随后恢复。回放直接读取预设动作，验证执行器、约束和恢复流程。另有模拟模型响应的协议测试，覆盖工具定义、调用 ID 和第二轮回答。

**待验证**　使用本机配置的 `deepseek-flash` 试跑第 1 题时出现 `OpenAIConnectionError`。宿主机和容器访问模型端点均发生 TLS 握手中断，未取得模型输出。无法判断模型侧选工具准确率是否达到 90%，也没有可报告的真实模型 token 消耗或回答通过率。

真实模式只向模型提供问题、受限工具定义和实际工具返回内容。每题最多 4 次模型请求、3 次工具动作、70 秒。先运行 1 题，成功后最多 3 题并行。评分文件的 `complete` 与 `requested` 用于识别中断和小样本。

| 指标 | 口径 |
|---|---|
| selection | 工具名称及顺序完全匹配、正常结束的题数 / 已评分题数 |
| parameters | 有参数约束的题中，通过动作匹配、参数合法性及指定值检查的题数 / 有约束题数 |
| successful_steps / steps | 成功步骤占全部工具步骤的比例，包含故障注入的影响 |
| executed、recovered | 符合预期动作、参数、执行状态并正常结束的题数，以及其中的恢复题数 |
| extra | 各工具调用次数超出预期的次数之和 |
| answer_match、passed | 回答包含预期关键词或严格拒答的题数，以及同时通过流程和回答检查的题数。关键词命中无法替代人工事实核验 |

## 4. 可靠性与可观测性

- 默认每个客户端最多 4 个并发工具请求，单次调用总时限 30 秒，包含排队和重试。临时连接故障、服务标记的临时错误最多额外重试 2 次，等待 100 / 200 ms。鉴权拒绝、无效参数或不兼容工具契约不进行同类重试。
- 默认连续 3 次可计入的临时故障或调用超时触发熔断，15 秒后允许一次探测，成功后恢复。若服务仍不可用，仅知识库模式在没有来源时停止生成，允许网页的任务可继续网页路径。向量读取异常时可回退 BM25，实际策略及原因写入轨迹。
- 查看报告的 `metrics.mcp_calls`、`mcp_retries`、`mcp_failures`、`mcp_duration_ms`。累计调用耗时可能包含重叠的并发时间。展开 `trace[].retrieval_details.mcp_calls[]` 可定位具体工具、传输方式、排队、服务处理、耗时、错误类型、重试及搜索命中情况。
- 字节数按序列化 JSON 估算，不含完整协议封装。工具事件不保存令牌和原始请求正文。完整研究报告和快照仍可能含问题及原文，应按资料权限保管。权限边界是服务级令牌与集合白名单，不提供多租户用户授权。

## 5. 本地复现

以下命令在项目根目录用 PowerShell 执行。首次建库按[知识库说明](knowledge-week1.md)配置数据库、迁移、下载本地模型和导入 `data/replay/v1` 的 default 集合。性能评测还需要按[混合检索说明](knowledge-week2.md)运行 `scripts/benchmark_hybrid.py` 建立匹配版本的 `eval-v2-dev`。部署使用支持 `!reset` 与 `!override` 的 Docker Compose。

### 配置与启动

本机项目已在不进入 Git 的 `.env` 配置 HTTP 令牌。其他环境请独立生成随机令牌，例如用 `python -c "import secrets; print(secrets.token_urlsafe(32))"` 生成后保存在本地。不要将输出写入 README、日志或 Git。

| 配置 | 默认值或示例 | 说明 |
|---|---|---|
| `DRA_KB_BACKEND` | `direct` | 可切换为 `mcp_stdio` 或 `mcp_http` |
| `DRA_MCP_TOKEN` | 无默认可用值 | 仅 HTTP 必需，至少 32 个无空格的可打印 ASCII 字符 |
| `DRA_MCP_URL` | `http://127.0.0.1:8001/mcp` | Compose 的 API 使用内部地址 `http://knowledge-mcp:8001/mcp` |
| `DRA_MCP_COLLECTIONS` | `default,research` | 明确列出允许的集合，不使用通配符 |
| `DRA_MCP_TIMEOUT_SECONDS` / `DRA_MCP_MAX_CONCURRENCY` | 30 / 4 | 客户端总超时和并发上限 |
| `DRA_MCP_MAX_RETRIES` / `DRA_MCP_FAILURE_THRESHOLD` / `DRA_MCP_RESET_SECONDS` | 2 / 3 / 15 | 临时故障重试与熔断 |
| `DRA_KB_QUERY_CACHE` | 128 | 知识服务查询向量缓存容量，设为 0 关闭 |

```powershell
Set-Location D:\DeepResearchAgent
uv sync --frozen --extra dev --extra embedding
docker compose -f compose.yaml -f compose.mcp.yaml --profile knowledge up -d --build --wait
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8001/health
```

API 应返回 `knowledge_backend=mcp_http`，知识服务应返回 `status=ok`。这两项检查不验证模型可达性。服务端通过 Bearer 令牌和 Host / Origin 检查保护工具接口，匿名 POST 到 `/mcp` 预期返回 401。示例仅映射到本机回环地址，避免将本地 HTTP 部署直接公开到公网。

### 不调用外部模型的验收

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Get-Content -Encoding UTF8 -Raw examples/mcp_http_demo.py | docker compose -f compose.yaml -f compose.mcp.yaml --profile knowledge exec -T api python -
.\.venv\Scripts\python.exe -X utf8 scripts/benchmark_tools.py
.\.venv\Scripts\python.exe -X utf8 scripts/benchmark_transports.py --requests 120
$env:DRA_TEST_KB = "1"
$env:DRA_TEST_E5 = "1"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m pytest
```

压测会自建临时本机 HTTP 服务，自动使用专用令牌与评测集合。输出位于 `data/evaluations/mcp/`。部署的 API 任务单独存放在 `data/mcp-agent`，原任务目录和 PostgreSQL 持久卷保留。只想停用本次实验服务时执行以下命令。

```powershell
docker compose -f compose.yaml -f compose.mcp.yaml --profile knowledge stop api knowledge-mcp
```

### 真实模型复测

以下命令会调用配置的模型并可能产生费用。先用一题确认连通，再运行完整评测。注意使用可信模型，工具检索到的文本片段会进入模型上下文。

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/benchmark_tools.py --live --limit 1
if ($LASTEXITCODE -eq 0) {
    .\.venv\Scripts\python.exe -X utf8 scripts/benchmark_tools.py --live
}
.\.venv\Scripts\python.exe -X utf8 -m deep_research_agent.tool_cli "先搜索 MCS 27，再核验首条证据，说明门限" --backend mcp_http --collection default
```

单题文件为 `data/evaluations/mcp/tool-eval-live-1.json`，完整评测为 `tool-eval-live.json`。只在完整文件显示 `complete=true`、`requested=50` 且没有运行错误时计算整套模型指标。若再次出现 TLS 错误，先检查本机网络、代理与证书链，保留证书验证。
