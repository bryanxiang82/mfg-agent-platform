from __future__ import annotations

import re

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from apps.maintenance.agent import REPAIR_CLAIMS, SHIFT_NOTE_CLAIMS
from mfg_agent_platform.guards import find_problems
from mfg_agent_platform.ledger import Ledger
from mfg_agent_platform.telemetry import RunStore
from mfg_agent_platform.tools import ToolRegistry, make_tool

from conftest import call, drain, make_runtime, say


def create_repair_request(code: str, idempotency_key: str = "") -> str:
    return '{"number": "RR-1001", "status": "open"}'


def lookup(code: str) -> str:
    return '{"code": "CNC-02", "status": "alarm"}'


def tools(**write_options):
    return [make_tool(lookup, "status"),
            make_tool(create_repair_request, "create", side_effect="write", idempotent=True,
                      claim_patterns=REPAIR_CLAIMS, **write_options)]


REGISTRY = ToolRegistry(tools())
REFS = [r"RR-\d+"]


def history(*tool_results: tuple[str, str], user: str = "报修") -> list:
    msgs: list = [HumanMessage(user)]
    for name, content in tool_results:
        msgs.append(AIMessage("", tool_calls=[{"name": name, "args": {}, "id": name}]))
        msgs.append(ToolMessage(content, tool_call_id=name, name=name))
    return msgs


@pytest.mark.parametrize("text", ["已为您创建紧急报修单", "已提交报修", "报修单已创建", "报修成功"])
def test_repair_claims_match(text):
    assert any(re.search(p, text) for p in REPAIR_CLAIMS)


@pytest.mark.parametrize("text", ["需要我帮您创建报修单吗？", "报修未执行，没有创建报修单。", "建议创建报修单"])
def test_non_claims_do_not_match(text):
    assert not any(re.search(p, text) for p in REPAIR_CLAIMS)


def test_shift_note_claims():
    assert any(re.search(p, "已在交接班日志中记录") for p in SHIFT_NOTE_CLAIMS)
    assert not any(re.search(p, "要我在交接班日志里记录吗？") for p in SHIFT_NOTE_CLAIMS)


def test_claim_without_the_tool_is_a_problem():
    problems = find_problems("已为您创建报修单。", history(("lookup", "{}")), REGISTRY, REFS)
    assert problems and "create_repair_request" in problems[0]


def test_claim_after_a_successful_write_is_fine():
    msgs = history(("create_repair_request", '【已由 li 批准并执行成功】\n{"number": "RR-1001"}'))
    assert find_problems("已创建报修单 RR-1001。", msgs, REGISTRY, REFS) == []


def test_claim_after_a_rejected_write_is_a_problem():
    msgs = history(("create_repair_request", '{"error": "未执行：审批人拒绝了这个操作"}'))
    assert find_problems("报修单已提交，但被拒绝。", msgs, REGISTRY, REFS)


def test_made_up_reference_is_a_problem():
    problems = find_problems("已有报修单 RR-1009。", history(("lookup", '{"open": "RR-1001"}')), REGISTRY, REFS)
    assert problems == ["回答中的 RR-1009 没有出现在任何工具结果或用户消息中"]


def test_references_from_the_user_or_earlier_turns_are_fine():
    earlier = history(("create_repair_request", '{"number": "RR-1001"}')) + [AIMessage("ok")]
    msgs = earlier + [HumanMessage("RR-1002 是谁报的？还有 RR-1001 呢？")]
    assert find_problems("RR-1001 和 RR-1002 我都查到了记录。", msgs, REGISTRY, REFS) == []


# ---- in the runtime ----------------------------------------------------------

def test_fabricated_reply_is_corrected_once():
    ledger, runs = Ledger(), RunStore()
    runtime, llm = make_runtime(tools(), [call("lookup", {"code": "CNC-02"}),
                                          say("已为您创建报修单 RR-1003。"),
                                          say("CNC-02 正在报警，还没有创建报修单，需要的话我可以帮您报修。")],
                                ledger=ledger, reference_patterns=REFS)
    runtime.runs = runs
    events = drain(runtime.run("t", "CNC-02 怎么了", "zhang"))

    assert events[-1]["reply"].startswith("CNC-02 正在报警")
    assert [e for e in events if e["type"] == "output_retracted"]
    assert "RR-1003" in llm.seen[2][-1].content  # the correction went to the model...
    assert all("RR-1003" not in str(m.content) for m in runtime.messages("t"))  # ...and is not in the history
    assert [e["event"] for e in ledger.audit_events("t")] == ["message", "output_corrected"]
    assert runs.runs()[0]["guard_interventions"] == 1


def test_reply_still_wrong_after_correction_is_replaced():
    ledger = Ledger()
    runtime, _ = make_runtime(tools(), [call("lookup", {"code": "CNC-02"}),
                                        say("已为您创建报修单 RR-1003。"),
                                        say("报修单 RR-1003 已创建。")],
                              ledger=ledger, reference_patterns=REFS)
    reply = drain(runtime.run("t", "CNC-02 怎么了", "zhang"))[-1]["reply"]
    assert "RR-1003" not in reply and "已被系统拦截" in reply and "lookup" in reply
    assert ledger.audit_events("t")[-1]["event"] == "output_blocked"
    assert ledger.audit_events("t")[-1]["reply"] == "报修单 RR-1003 已创建。"


def test_honest_reply_after_an_approved_write_passes_untouched():
    runtime, llm = make_runtime(tools(), [call("create_repair_request", {"code": "CNC-02"}),
                                          say("已创建报修单 RR-1001。")], reference_patterns=REFS)
    pending = drain(runtime.run("t", "报修", "zhang"))[-1]
    assert drain(runtime.resume("t", pending["id"], True, "li"))[-1]["reply"] == "已创建报修单 RR-1001。"
    assert len(llm.seen) == 2


def test_agents_without_patterns_have_no_guard():
    runtime, _ = make_runtime([make_tool(lookup, "status")], [say("已为您创建报修单 RR-1003。")])
    assert "guard" not in runtime.graph.nodes
    assert drain(runtime.run("t", "go", "zhang"))[-1]["reply"] == "已为您创建报修单 RR-1003。"
