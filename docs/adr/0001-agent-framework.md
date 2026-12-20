# ADR 0001：智能体框架与模型接入选型

状态：已采纳（2026-12）

## 背景

平台面向制造业，需要：本地模型为主、部分调用云端模型；长任务可恢复；外部写操作需审批且不能重复执行；工具通过 MCP 接入；未来支持知识问答、业务流程办理和代码开发等多类智能体。

设计原则参考 Anthropic 的公开实践：
[Building effective agents](https://www.anthropic.com/research/building-effective-agents)、
[Effective harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents)、
[Harness design for long-running apps](https://www.anthropic.com/research/harness-design-long-running-apps)。

- 能用确定性工作流解决的，不用自主智能体；平台同时支持两种形态。
- 工具接口按 API 标准设计，描述、参数和错误返回都要清晰。
- 长任务的状态外置，每一步可恢复。
- 生成与评估分离，用评测集和明确的完成标准验收。
- 通过 MCP 和 Skills 扩展能力。

## 决定

| 层次 | 选择 |
|---|---|
| 编排与状态 | LangGraph（检查点 + `interrupt()`） |
| 模型接入 | OpenAI 兼容协议：开发用 Ollama，生产用 vLLM，经 LiteLLM 网关统一接入云端模型 |
| 状态存储 | 开发用 SQLite，生产用 PostgreSQL |
| 观测 | OpenTelemetry + Langfuse（可内网部署） |

## 备选方案

- **Pydantic AI + Temporal**：Temporal 的持久化执行更彻底，模型和工具调用作为 Activity，回放时不会重复执行。代价是多运维一套 Temporal 集群，并且要遵守它对工作流代码的确定性约束。目前的需求用 LangGraph 检查点加执行台账已能覆盖；出现跨小时、跨天的长任务时再评估。
- **Claude Agent SDK**：前沿，内置上下文压缩、子智能体和 Skills，但强绑定 Claude 模型，状态默认只存本地文件。适合作为后期代码开发助手的可插拔运行时，不适合作为整个平台的基座。
- **OpenAI Agents SDK**：与 Temporal 有正式集成，但多智能体和审批模型偏向 OpenAI 生态。

## 后果

- LangGraph 恢复时会从中断节点的开头重跑，因此审批节点必须无副作用，所有外部写操作通过执行台账保证至多执行一次，并向业务系统传幂等键。
- 运行层和业务应用之间只通过 `AgentSpec` 和工具规范交互，以后更换编排框架不影响业务智能体。
