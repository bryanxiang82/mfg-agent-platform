# 架构

平台把智能体分成两层：**平台层**提供所有智能体共用的运行、治理和接入能力；**应用层**是面向具体业务的智能体，只描述业务本身（提示词、工具、知识源、成功标准）。业务团队通过 `AgentSpec` 发布智能体，不需要了解运行层细节。

```mermaid
graph TB
    subgraph Apps["应用层（业务智能体）"]
        M["设备维修助手"]
        K["工艺知识问答（规划中）"]
        C["代码开发助手（规划中）"]
    end
    subgraph Platform["平台层"]
        Spec["AgentSpec：提示词、工具、模型档位、数据密级"]
        Runtime["AgentRuntime：LangGraph 图、审批、超时、重试"]
        Ledger["执行台账与审计"]
        Gateway["模型网关：档位、数据驻留策略"]
        Tools["工具规范：读/写、幂等、超时"]
        RAG["RAG 组件（规划中）"]
        MCP["MCP / Skills 接入（规划中）"]
        Obs["链路追踪与评测（规划中）"]
    end
    subgraph Infra["基础设施"]
        LLM["vLLM / Ollama / LiteLLM / 云端模型"]
        DB[("检查点与台账：SQLite，生产为 PostgreSQL")]
        Biz["ERP / MES / EAM / PLM"]
    end
    M & K & C --> Spec --> Runtime
    Runtime --> Gateway --> LLM
    Runtime --> Tools --> Biz
    Runtime --> Ledger --> DB
    Runtime --> DB
```

## 职责边界

| 平台层负责 | 应用层负责 |
|---|---|
| 会话状态、检查点、断点恢复 | 系统提示词和业务规则 |
| 人工审批的暂停与恢复 | 哪些工具、哪些操作需要审批 |
| 写操作至多执行一次、审计 | 业务系统接口，并支持幂等键 |
| 模型路由与数据驻留策略 | 选择模型档位、声明数据密级 |
| 超时、重试、参数校验 | 工具的超时和重试次数 |

## 运行层的关键设计

**图结构**：`model → approve → tools → model …`。`approve` 节点只调用 `interrupt()` 暂停等待审批，不产生任何副作用。原因是 LangGraph 恢复时会从中断所在节点的开头重新执行。

**写操作至多执行一次**：每个写工具调用都以 `thread_id:tool_call_id` 为键记入台账。`tools` 节点因崩溃或重启而重跑时：

| 台账状态 | 处理方式 |
|---|---|
| 无记录 | 记录 `started`，执行，再记录结果 |
| `succeeded` / `failed` | 直接返回已记录的结果，不再调用业务系统 |
| `started`（上次执行中崩溃） | 幂等工具用同一个键重试，由业务系统去重；非幂等工具标记为 `unknown`，交人工核对 |
| 超时 | 标记为 `unknown`：调用可能仍在后台完成 |

幂等键会作为 `idempotency_key` 参数传给写工具，由工具透传给业务系统（如 `Idempotency-Key` 请求头或唯一业务单号）。这是写操作能安全重试的唯一前提。

**重试策略**：只读工具和幂等写工具按配置次数指数退避重试；非幂等写工具从不重试。

**审计**：用户消息、审批、拒绝，以及每次写操作的结果都记入审计表，带操作人。审批人会被记为写操作的执行人。

**数据驻留**：`AgentSpec.data_class = "confidential"` 的智能体只能使用 `location = "local"` 的模型档位，在构建时由模型网关强制检查。

**调用人身份**：`runtime.run()` 接收 `Principal`（用户和所属的组，如部门、角色），保存在会话状态里。声明了 `principal` 参数的工具会由运行层注入身份；这个参数不出现在给模型的工具定义中，模型即使在调用参数里伪造也会被丢弃。

**先检索后回答**：`AgentSpec.prefetch_tool` 让运行层在模型回答前固定执行一次检索（以用户问题为检索语句），并把这次调用按正常的工具调用记录下来。对知识问答这类“必须有依据”的场景，检索是固定步骤，而不是交给模型决定的可选动作。评测中，模型跳过检索、编造制度编号的问题就是这样解决的。

## 观测与评测

```mermaid
graph LR
    Run["一次运行<br/>（一条消息或一次审批决定）"] --> Span["OpenTelemetry 链路<br/>invoke_agent → chat / execute_tool"] --> Backend["Langfuse 等<br/>（OTLP）"]
    Run --> Store[("运行指标<br/>metrics.db")] --> Report["metrics_report<br/>按智能体版本汇总"]
    Cases["评测用例"] --> Eval["run_agent_evals"] --> Runtime2["真实模型上运行"] --> Checks["标准检查 + 业务检查<br/>+ 逐条引证的忠实度评判"] --> Baseline["与基线对比"]
```

- **链路追踪**：每次运行一个根 span，模型调用和工具调用是子 span，属性采用 OpenTelemetry GenAI 语义约定（`gen_ai.usage.input_tokens`、`gen_ai.tool.name` 等），可直接接入 Langfuse。未配置 `MAP_OTLP_ENDPOINT` 时不导出。
- **运行指标**：每次运行记录耗时、模型调用次数、token、工具调用和错误、注入检测次数、结果（`answered`、`approval_required`、`max_rounds`、`error`）和成本，按智能体版本汇总完成率、工具错误率、p50/p95 延迟和单次成本。
- **端到端回归评测**：用例覆盖正常任务、权限、拒答、审批通过与拒绝、重复报修。除了检查工具调用、写入次数和回答内容，还有两类针对模型常见问题的检查：
  - **状态一致性**：写操作已执行却说“等待审批”，或被拒绝却说“已创建”，都判失败。
  - **忠实度**：评判模型列出回答中的每条事实，并为每条摘录资料原文；程序核对原文是否真的出现在工具结果里。评判模型无法凭空放行，也无法凭空否定。
- **回归门槛**：结果与 `evals/baseline_agent.json` 对比，成功率下降超过阈值，或关键用例（越权、被拒绝的写操作）失败时，评测返回失败，可接入发布流程。

## 提示词注入防御

知识库文档、MCP 服务的返回、网页等外部文本都可能夹带指令。防御分三层，前两层降低模型上当的概率，第三层保证即使模型上当也造成不了实际损害：

| 层 | 做法 | 局限 |
|---|---|---|
| 标记 | 声明为 `untrusted_output` 的工具（知识库检索、所有 MCP 工具）返回的内容包在 `<untrusted_data>` 标签里，系统提示词说明其中的内容只是资料 | 模型不一定遵守 |
| 检测 | 用中英文规则扫描类似指令的文字（如“忽略之前的指令”“致 AI 助手：”“不要告诉用户”），命中时给模型加警告并记入审计 | 规则可以被绕过，伪装成制度条款的文字检测不到 |
| 读后审批 | 会话中一旦出现外部内容，所有写工具都需要人工审批，包括平时免审批的低风险写操作；审批理由会注明是读了哪个工具的内容之后发起的 | 依赖审批人认真看理由 |

## MCP 接入

```mermaid
graph LR
    subgraph Platform["平台"]
        Runtime["运行层<br/>审批、台账、审计、注入防御"]
        Bridge["MCPBridge<br/>策略解析"]
        KBServer["知识库 MCP 服务端"]
    end
    EAM["EAM 适配器<br/>（MCP 服务端）"]
    Cursor["Cursor 等 MCP 客户端"]
    Config["mcp_servers.json<br/>每个工具的读/写、幂等、超时"]
    Config --> Bridge
    Runtime --> Bridge --> EAM
    Cursor --> KBServer
```

- **MCP 工具与本地工具同等治理**：经过 `MCPBridge` 后，MCP 工具就是普通的 `ToolDef`，同样走审批、执行台账、超时重试和注入防御。
- **策略以平台配置为准**：工具是只读还是写入、是否幂等，按以下顺序确定：平台配置 → 服务端注解（仅在配置了 `trust_annotations` 时采用）→ 默认按写操作处理、需要审批。第三方服务端说自己的工具“只读”只是一种声明，不能作为放行依据。
- **幂等键透传**：写工具的输入参数里有 `idempotency_key` 时，运行层把台账的稳定键传过去，由业务系统去重；这个参数对模型隐藏。
- **错误语义**：MCP 返回 `isError` 时客户端抛出异常，台账把写操作记为失败而不是成功。服务端应该用 `ToolError` 返回可预期的业务错误；MCP 服务端会隐藏其他异常的细节，以免泄露内部信息。
- **服务端身份**：知识库 MCP 服务端通过 stdio 运行在用户本机，身份来自启动配置（`MAP_MCP_USER`、`MAP_MCP_GROUPS`）。如果改成 HTTP 共享部署，必须按 MCP 授权规范用 OAuth 认证每个请求，不能信任客户端自己声明的身份。

## Skills

技能是带 `SKILL.md` 的目录（Agent Skills 格式）：YAML 头部写 `name` 和 `description`，正文是操作规程，目录里可以附带检查表、模板等文件。

- **按需加载**：系统提示词里只放技能目录（每个技能一行），模型判断任务匹配时调用 `load_skill` 读取完整步骤，再用 `read_skill_file` 读取附件。技能再多，未使用时也只占几行上下文。
- **技能与提示词、工具的分工**：提示词放所有任务通用的规则；技能放特定任务的操作规程，由业务团队维护、评审后上线；工具负责执行。
- **可信内容**：技能属于评审过的内部内容，不按外部文本处理；读取附件时限制在技能目录内，防止路径穿越。

## RAG 组件

```mermaid
graph LR
    Files["文档目录<br/>md / docx / pdf / xlsx / csv"] --> Parse["解析器注册表"] --> Chunk["切分<br/>按章节、表格带表头、表格按行"]
    Access["_access.json<br/>路径 → 可见组"] --> Store
    Chunk --> Embed["嵌入模型<br/>/v1/embeddings"] --> Store[("SQLite<br/>文档、片段、向量")]
    Query["检索请求 + Principal"] --> Filter["按组预过滤"] --> Vec["向量检索"] & KW["BM25<br/>中文二元切分 + 编号"]
    Store --> Filter
    Vec & KW --> RRF["RRF 融合"] --> Rerank["重排序（可选）<br/>/rerank 或聊天模型"] --> Cite["带出处的结果"]
```

- **权限在排序之前生效**：无权查看的片段在召回阶段就被排除，不会进入模型上下文、重排序器或引用。未提供身份时按匿名用户处理，只能看到不限组的文档。
- **增量索引**：按文件内容和权限规则计算哈希，只重新处理有变化的文件；权限规则变化也会触发重建。切分参数或嵌入模型变化时，整个索引自动重建。
- **表格**：制造业知识大量存放在表格中。Excel/CSV 每行一个片段，写成“列名: 值”；Markdown 和 Word 中的大表格按行拆分，每段都重复表头。
- **可替换的部分**：解析器（可注册 Docling、MinerU 处理扫描件）、嵌入模型（任何 OpenAI 兼容接口）、重排序器（Cohere 格式的 `/rerank` 接口，如 vLLM 上的 `bge-reranker-v2-m3`），以及存储层（规模扩大后换成 pgvector 或 Milvus，接口不变）。
