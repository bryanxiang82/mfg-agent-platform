# mfg-agent-platform

[![tests](https://github.com/bryanxiang82/mfg-agent-platform/actions/workflows/tests.yml/badge.svg)](https://github.com/bryanxiang82/mfg-agent-platform/actions/workflows/tests.yml)

面向制造业的智能体平台：平台层提供共用的运行、治理和接入能力，业务智能体（设备维修、工艺知识问答、代码开发助手等）在其上通过配置发布。

设计原则与选型依据见 [docs/adr/0001-agent-framework.md](docs/adr/0001-agent-framework.md)，架构与职责边界见 [docs/architecture.md](docs/architecture.md)。

## 已有能力

- **持久化运行层**（LangGraph）：一个运行实例服务多个会话，状态按会话保存检查点，进程重启后会话历史和待审批操作都能恢复。
- **人工审批**：写操作默认需要审批；审批、拒绝都记入审计；用户发新消息时，待审批操作自动取消。
- **写操作至多执行一次**：写操作记入执行台账，崩溃或重放时不会重复写入业务系统；幂等工具收到稳定的幂等键，交给业务系统去重；结果不确定时标记为 `unknown`，交人工核对。
- **工具规范**：从 Python 类型自动生成参数结构并校验参数；按工具配置超时和重试次数，只有只读工具和幂等写工具会重试。
- **模型网关**：所有模型都走 OpenAI 兼容协议（Ollama、vLLM、LiteLLM 或云端 API）；密级为 `confidential` 的智能体只能使用本地模型。
- **示例智能体**：设备维修助手（`apps/maintenance`），可以查询设备状态并发起需审批的报修。

## 快速开始

需要 Python 3.13，本地运行 Ollama 并已拉取 `qwen3:8b`。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"

python -m pytest -q                       # 单元测试，不需要模型
python -m scripts.smoke_maintenance       # 在真实模型上跑一次报修流程
python -m apps.maintenance --user zhang   # 交互式对话
```

在 `qwen3:8b` 上的冒烟测试结果：智能体依次查询设备状态和未关闭的报修单，以紧急优先级发起报修并等待审批；审批后只创建了一张报修单，耗时约 30 秒。

## 配置

| 环境变量 | 作用 |
|---|---|
| `MAP_MODELS` | 模型档位（JSON），例如 `{"local": {"base_url": "http://vllm:8000/v1", "model": "Qwen3-32B"}}`；云端档位需设置 `"location": "cloud"` |
| `MAP_DEFAULT_MODEL` | 默认档位（默认 `local`，指向 `http://127.0.0.1:11434/v1` 上的 `qwen3:8b`） |
| `MAP_DATA_DIR` | 检查点和台账的存放目录（默认 `data/`） |

## 开发一个智能体

```python
from mfg_agent_platform.spec import AgentSpec
from mfg_agent_platform.tools import make_tool
from mfg_agent_platform.stores import build_runtime

def get_order(order_no: str) -> dict: ...
def hold_order(order_no: str, reason: str, idempotency_key: str = "") -> dict: ...

spec = AgentSpec(
    name="order-assistant",
    system_prompt="你是订单助手……",
    tools=[
        make_tool(get_order, "查询订单", retries=2),
        make_tool(hold_order, "冻结订单", side_effect="write", idempotent=True),
    ],
    data_class="confidential",
)
runtime = build_runtime(spec)
for event in runtime.run(thread_id="t1", message="冻结订单 SO-001", actor="zhang"):
    ...  # token / tool / approval_required / done
```

## 目录结构

```
src/mfg_agent_platform/
  runtime.py   LangGraph 运行层：审批、超时、重试、写操作至多一次
  ledger.py    执行台账与审计日志
  tools.py     工具规范：读/写、幂等、参数校验
  models.py    模型网关与数据驻留策略
  spec.py      AgentSpec：业务团队发布智能体的接口
  stores.py    检查点与台账的创建
  config.py    配置
apps/maintenance/  示例：设备维修助手（模拟 EAM 系统）
scripts/           真实模型上的冒烟测试
docs/              架构与选型记录
```

## 路线图

1. **RAG 组件**：从 agent-lab 迁移混合检索与引用溯源，增加制造业文档解析（PDF 表格、工艺卡）、重排序、按部门的访问权限，并建立检索评测集。
2. **接入与安全**：MCP 客户端和服务端、Skills、提示词注入防御（从 agent-lab 迁移）。
3. **服务化**：FastAPI 流式接口、身份认证、按用户隔离会话，以及 Docker Compose 环境（PostgreSQL + pgvector、vLLM、LiteLLM、Langfuse）。
4. **观测与评测**：OpenTelemetry 链路追踪、回归评测、任务成功率与成本看板。
5. **工作流形态**：确定性工作流与任务拆解（编排者-执行者、生成-评估），以及长任务的进度记录。
