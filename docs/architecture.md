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
