"""Equipment maintenance assistant: looks up equipment and files repair requests.

The repair request is a write to the EAM system, so it needs approval and
runs at most once per tool call; the EAM deduplicates by idempotency key.
"""

from __future__ import annotations

from typing import Literal

from mfg_agent_platform.spec import AgentSpec
from mfg_agent_platform.tools import ToolDef, make_tool

from .eam import FakeEAM

SYSTEM_PROMPT = """你是制造企业的设备维修助手，帮助车间人员查询设备状态并发起报修。

规则：
- 只根据工具返回的数据回答，不要编造设备编号、状态或报修单号。
- 发起报修前，先查询设备状态和是否已有未关闭的报修单；已有报修单时告知用户，不要重复报修。
- 报修需要用户审批；被拒绝后不要再次尝试。
- 用用户的语言简洁回答。"""


def build_tools(eam: FakeEAM) -> list[ToolDef]:
    def find_equipment(keyword: str) -> list[dict]:
        return eam.find_equipment(keyword)

    def get_equipment_status(equipment_code: str) -> dict:
        return eam.get_equipment(equipment_code)

    def list_open_repair_requests(equipment_code: str) -> list[dict]:
        return eam.open_requests(equipment_code)

    def create_repair_request(
        equipment_code: str,
        symptom: str,
        priority: Literal["low", "normal", "urgent"] = "normal",
        idempotency_key: str = "",
    ) -> dict:
        return eam.create_request(equipment_code, symptom, priority, "maintenance-assistant", idempotency_key)

    return [
        make_tool(find_equipment, "按设备编号、名称或产线关键字查找设备",
                  param_descriptions={"keyword": "例如 CNC、注塑、机加线 A"}, retries=2),
        make_tool(get_equipment_status, "查询一台设备的当前状态", retries=2,
                  param_descriptions={"equipment_code": "设备编号，例如 CNC-02"}),
        make_tool(list_open_repair_requests, "列出一台设备未关闭的报修单", retries=2,
                  param_descriptions={"equipment_code": "设备编号"}),
        make_tool(create_repair_request, "在 EAM 系统中为设备创建报修单",
                  side_effect="write", idempotent=True,
                  param_descriptions={
                      "equipment_code": "设备编号",
                      "symptom": "故障现象",
                      "priority": "urgent 表示影响生产或安全",
                  }),
    ]


def build_spec(eam: FakeEAM | None = None) -> AgentSpec:
    return AgentSpec(
        name="maintenance-assistant",
        description="查询设备状态，发起设备报修",
        system_prompt=SYSTEM_PROMPT,
        tools=build_tools(eam or FakeEAM()),
        data_class="confidential",
    )
