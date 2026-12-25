"""Equipment fault handling as a fixed workflow.

The steps are always the same, so they are code, not the model's choice:

  1. equipment status, manual search and open repair requests, in parallel
  2. the model reads them and returns a structured judgment (stop the
     machine? repair needed? priority? troubleshooting steps with citations)
  3. if a repair is needed and none is open: create one (needs approval)
  4. the reply is composed from the facts: the status as the EAM reports it,
     the steps the model took from the manual (citations checked against the
     actual passages), and the repair outcome as it actually happened

Compared with the free-running maintenance assistant, the manual search
cannot be skipped and the reply cannot claim a repair request that was not
created.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from mfg_agent_platform.rag import KnowledgeBase, make_search_tool
from mfg_agent_platform.rag.tool import parse_hits
from mfg_agent_platform.workflow import StepContext, Workflow

from .agent import build_tools
from .eam import FakeEAM


class Step(BaseModel):
    text: str = Field(description="一个排查或处置步骤，来自维修手册")
    citation: int | None = Field(default=None, description="该步骤依据的手册段落编号，如 1；没有依据时为 null")


class FaultAdvice(BaseModel):
    summary: str = Field(description="一句话判断故障可能的原因")
    stop_machine: bool = Field(description="是否应立即停机：持续报警、异响、冒烟、焦味等情况为 true")
    steps: list[Step] = Field(description="按顺序的排查步骤，只能来自维修手册段落", max_length=8)
    needs_repair: bool = Field(description="是否需要维修人员处理（需要创建报修单）")
    priority: Literal["low", "normal", "urgent"] = Field(description="urgent：影响生产或有安全隐患")
    ticket_symptom: str = Field(description="报修单的故障现象：现象 + 报警代码，不写推测的原因")


SYSTEM = """你是设备维修工程师。根据设备状态、维修手册段落和用户描述，判断故障并给出处置步骤。
排查步骤只能来自维修手册段落，并注明依据的段落编号；手册里没有的内容不要写进步骤。
用户说影响生产、设备处于报警或停机状态时，needs_repair 为 true。"""


def fault_workflow(ctx: StepContext, inputs: dict) -> dict:
    code, symptom = inputs["equipment_code"].strip().upper(), inputs["symptom"].strip()

    ctx.progress("查询设备状态、维修手册和已有报修单")
    status, manual, open_requests = ctx.tools([
        ("get_equipment_status", {"equipment_code": code}),
        ("search_manuals", {"query": f"{code} {symptom}"}),
        ("list_open_repair_requests", {"equipment_code": code}),
    ])
    if not status.ok:
        return {"reply": f"找不到设备 {code}，请确认设备编号。", "ok": False}
    equipment = status.data()
    passages = {h["n"]: h["source"] for h in parse_hits(manual.text)}

    ctx.progress("分析故障")
    advice: FaultAdvice = ctx.llm(
        SYSTEM,
        f"用户描述：{symptom}\n\n设备状态：\n{status.for_model()}\n\n维修手册段落：\n{manual.for_model()}",
        schema=FaultAdvice,
    )

    existing = open_requests.data() or []
    repair: dict = {"action": "none"}
    if existing:
        repair = {"action": "existing", "numbers": [r["number"] for r in existing]}
    elif advice.needs_repair:
        ctx.progress("创建报修单")
        result = ctx.tool("create_repair_request", equipment_code=code,
                          symptom=advice.ticket_symptom or symptom, priority=advice.priority)
        if result.ok:
            repair = {"action": "created", "number": result.data()["number"], "priority": advice.priority}
        elif "未执行" in result.text:
            repair = {"action": "rejected"}
        else:
            repair = {"action": "failed", "error": result.text}

    steps = [(s.text, s.citation if s.citation in passages else None) for s in advice.steps]
    return {
        "reply": compose_reply(equipment, advice, steps, passages, repair),
        "ok": True,
        "advice": advice.model_dump(),
        "repair": repair,
        "manual_passages": len(passages),
    }


def compose_reply(equipment: dict, advice: FaultAdvice, steps: list[tuple[str, int | None]],
                  passages: dict[int, str], repair: dict) -> str:
    lines = [f"**{equipment['code']}（{equipment['name']}）当前状态：{equipment['status']}**", "",
             f"判断：{advice.summary}"]
    if advice.stop_machine:
        lines.append("⚠️ 建议立即停机，不要继续加工。")
    if steps:
        lines += ["", "排查步骤（依据维修手册）："]
        lines += [f"{i}. {text}" + (f" [{c}]" if c else "") for i, (text, c) in enumerate(steps, 1)]
    else:
        lines += ["", "维修手册中没有找到对应的排查步骤，请联系设备工程师。"]
    outcomes = {
        "created": f"已创建报修单 {repair.get('number')}（优先级 {repair.get('priority')}）。",
        "existing": f"已有未关闭的报修单 {'、'.join(repair.get('numbers', []))}，未重复报修。",
        "rejected": "报修未执行：审批人拒绝了报修，没有创建报修单。",
        "failed": "报修失败，没有创建报修单，请稍后重试或直接在 EAM 中提交。",
        "none": "根据判断，暂不需要报修。",
    }
    lines += ["", "⚠️ 打开防护罩或检修前，必须执行挂牌上锁（LOTO）。", "", "报修：" + outcomes[repair["action"]]]
    cited = sorted({c for _, c in steps if c})
    if cited:
        lines += ["", "出处："] + [f"[{c}] {passages[c]}" for c in cited]
    return "\n".join(lines)


def build_fault_workflow(eam: FakeEAM, kb: KnowledgeBase) -> Workflow:
    tools = build_tools(eam) + [make_search_tool(kb, name="search_manuals",
                                                 description="检索设备维修手册、保养周期表和安全规程")]
    return Workflow("fault-handling", fault_workflow, tools, description="设备故障处置：查状态、查手册、判断、报修",
                    data_class="confidential")
