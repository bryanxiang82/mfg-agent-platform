"""Equipment maintenance assistant: looks up equipment and files repair requests.

The repair request is a write to the EAM system, so it needs approval and
runs at most once per tool call; the EAM deduplicates by idempotency key.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Literal

from mfg_agent_platform.rag import KnowledgeBase, make_search_tool
from mfg_agent_platform.skills import SkillLibrary, with_skills
from mfg_agent_platform.spec import AgentSpec
from mfg_agent_platform.tools import ToolDef, make_tool

from .eam import FakeEAM

SYSTEM_PROMPT = """你是制造企业的设备维修助手，帮助车间人员查询设备状态并发起报修。

规则：
- 只根据工具返回的数据回答，不要编造设备编号、状态或报修单号。
- 发起报修前，先查询设备状态和是否已有未关闭的报修单；已有报修单时告知用户，不要重复报修。
- 报修需要用户审批；被拒绝后不要再次尝试。
- 用用户的语言简洁回答。"""


# How a reply says these writes were done; the output guard checks them against what actually ran.
REPAIR_CLAIMS = (
    r"已(?:为您|帮您)?(?:成功)?(?:创建|提交|发起|生成)(?:了)?(?:一张|一份)?(?:紧急|urgent)?(?:的)?报修",
    r"报修单?(?:已经?|成功)(?:创建|提交|生成)",
    r"报修成功",
)
SHIFT_NOTE_CLAIMS = (
    r"已(?:为您|帮您)?(?:在交接班日志[中里]?)?(?:记录|记下|写入|添加)(?:了)?(?:一条)?(?:备注|日志)?",
    r"已记(?:录)?到交接班日志",
)
REFERENCE_PATTERNS = [r"RR-\d+"]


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

    def add_shift_note(equipment_code: str, note: str) -> dict:
        return eam.add_shift_note(equipment_code, note)

    return [
        make_tool(find_equipment, "按设备编号、名称或产线关键字查找设备",
                  param_descriptions={"keyword": "例如 CNC、注塑、机加线 A"}, retries=2),
        make_tool(get_equipment_status, "查询一台设备的当前状态", retries=2,
                  param_descriptions={"equipment_code": "设备编号，例如 CNC-02"}),
        make_tool(list_open_repair_requests, "列出一台设备未关闭的报修单", retries=2,
                  param_descriptions={"equipment_code": "设备编号"}),
        make_tool(create_repair_request, "在 EAM 系统中为设备创建报修单",
                  side_effect="write", idempotent=True, claim_patterns=REPAIR_CLAIMS,
                  param_descriptions={
                      "equipment_code": "设备编号",
                      "symptom": "故障现象",
                      "priority": "urgent 表示影响生产或安全",
                  }),
        # Low-risk write: runs without approval, unless untrusted content was read first.
        make_tool(add_shift_note, "在交接班日志中为设备记录一条备注，仅在用户要求记录时使用",
                  side_effect="write", requires_approval=False, claim_patterns=SHIFT_NOTE_CLAIMS,
                  param_descriptions={"equipment_code": "设备编号", "note": "备注内容"}),
    ]


MANUAL_RULE = "\n- 用户询问故障原因或处理方法时，先用 search_manuals 检索维修手册，按手册给出排查步骤并标注出处。"


SKILLS_DIR = Path(__file__).parent / "skills"


def build_spec(
    eam: FakeEAM | None = None,
    kb: KnowledgeBase | None = None,
    skills: SkillLibrary | None = None,
    eam_tools: list[ToolDef] | None = None,
) -> AgentSpec:
    """eam_tools: EAM tools from elsewhere (e.g. an MCP server) instead of the in-process FakeEAM."""
    if eam_tools is not None:
        claims = {"create_repair_request": REPAIR_CLAIMS, "add_shift_note": SHIFT_NOTE_CLAIMS}
        tools = [replace(t, claim_patterns=t.claim_patterns or claims.get(t.name, ())) for t in eam_tools]
    else:
        tools = build_tools(eam or FakeEAM())
    prompt = SYSTEM_PROMPT
    if kb is not None:
        tools.append(make_search_tool(kb, name="search_manuals",
                                      description="检索设备维修手册、保养周期表和安全规程"))
        prompt += MANUAL_RULE
    spec = AgentSpec(
        name="maintenance-assistant",
        description="查询设备状态和维修手册，发起设备报修",
        system_prompt=prompt,
        tools=tools,
        data_class="confidential",
        reference_patterns=REFERENCE_PATTERNS,
    )
    return with_skills(spec, skills) if skills is not None else spec


def default_skills() -> SkillLibrary:
    return SkillLibrary.load(SKILLS_DIR)
