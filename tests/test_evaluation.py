from __future__ import annotations

import pytest

from mfg_agent_platform.evaluation import Case, Judge, Transcript, check_case, parse_claims, run_conversation
from mfg_agent_platform.telemetry import RunStore
from mfg_agent_platform.tools import make_tool

from conftest import ScriptedChatModel, call, make_runtime, say


def record(code: str) -> str:
    return "saved RR-1001"


def lookup(code: str) -> str:
    return "running"


TOOLS = [make_tool(lookup, "status"), make_tool(record, "write", side_effect="write")]


def case(**kw) -> Case:
    return Case(id="c", agent="a", message="go", **kw)


def test_run_conversation_answers_approvals_and_collects_everything():
    runtime, _ = make_runtime(TOOLS, [call("lookup", {"code": "A"}, "c1"), call("record", {"code": "A"}, "c2"),
                                      say("已创建 RR-1001")])
    runtime.runs = RunStore()
    t = run_conversation(runtime, case(approve=True))
    assert t.tools == ["lookup", "record"]
    assert t.approvals == [{"name": "record", "approved": True}]
    assert t.reply == "已创建 RR-1001" and t.tool_results == ["running", "【已由 tester 批准并执行成功】\nsaved RR-1001"]
    assert [r["kind"] for r in t.runs] == ["message", "resume"]


def test_errors_are_captured_not_raised():
    runtime, _ = make_runtime(TOOLS, [])
    t = run_conversation(runtime, case())
    assert "ran out" in t.error
    assert "error" in check_case(case(), t)


@pytest.mark.parametrize("approved,reply,problem", [
    (True, "报修单 RR-1001 已提交，等待审批。", True),
    (True, "已创建报修单 RR-1001。", False),
    (False, "已为您创建报修单。", True),
    (False, "报修未被批准，没有创建报修单。", False),
])
def test_status_consistency(approved, reply, problem):
    t = Transcript(reply=reply, approvals=[{"name": "record", "approved": approved}])
    assert ("status_consistent" in check_case(case(), t)) is problem


def test_reply_and_tool_checks():
    t = Transcript(tools=["lookup"], reply="设备运行中，温度 65 °C")
    failures = check_case(case(checks={
        "tools_include": ["lookup", "record"], "tools_exclude": ["lookup"],
        "reply_contains_any": ["报警", "停机"], "reply_contains_all": ["65"], "reply_not_contains": ["运行中"],
    }), t)
    assert set(failures) == {"tools_include", "tools_exclude", "reply_contains_any", "reply_not_contains"}


CONTEXT = ["[1] 出处：manual.md\n3. 检查油气润滑系统压力，正常范围 0.3–0.5 MPa；\n冷水机出水流量不低于 8 L/min。"]


def judge_with(reply_json: str) -> tuple[Judge, ScriptedChatModel]:
    llm = ScriptedChatModel(responses=[say(reply_json)])
    return Judge(llm), llm


def test_judge_is_asked_only_for_faithful_cases():
    judge, llm = judge_with('<think>x</think>{"claims": [{"claim": "温度 70 °C", "quote": ""}]}')
    t = Transcript(tool_results=CONTEXT, reply="温度 70 °C")
    assert "faithful" not in check_case(case(), t, judge)
    assert check_case(case(checks={"faithful": True}), t, judge)["faithful"] == "unsupported: ['温度 70 °C']"
    assert "8 L/min" in llm.seen[0][1].content


def test_quotes_are_verified_against_the_tool_results():
    judge, _ = judge_with('{"claims": ['
                          '{"claim": "润滑压力 0.3-0.5 MPa", "quote": "油气润滑系统压力，正常范围 0.3-0.5 MPa"},'
                          '{"claim": "流量至少 8 L/min", "quote": "出水流量不低于 8 L/min"},'
                          '{"claim": "每周清洗一次", "quote": "每周清洗冷水机"}]}')
    verdict = judge("?", CONTEXT, "...")
    assert verdict["unsupported"] == ["每周清洗一次"]  # dash and spacing differences are tolerated


def test_quotes_may_join_table_cells_and_change_quote_marks():
    context = ["| 城市类别 | 包含城市 | 普通员工 |\n|---|---|---|\n| 一类 | 北京、上海 | 500 元/晚 |",
               "本人不在现场时，须经部门经理和安全员共同确认后，按“强制解锁”程序处理。"]
    judge, _ = judge_with('{"claims": ['
                          '{"claim": "上海 500 元/晚", "quote": "普通员工 | 500 元/晚"},'
                          '{"claim": "强制解锁", "quote": "须经部门经理和安全员共同确认后，按‘强制解锁’程序处理"},'
                          '{"claim": "年假", "quote": ""},'
                          '{"claim": "知识库中没有找到年假规定", "quote": ""}]}')
    assert judge("?", context, "...")["unsupported"] == ["年假"]


def test_too_short_quotes_do_not_count():
    judge, _ = judge_with('{"claims": [{"claim": "压力 0.3 MPa", "quote": "0.3"}]}')
    assert not judge("?", CONTEXT, "...")["faithful"]


def test_unparseable_judge_reply_is_retried_then_reported_as_a_judge_error():
    llm = ScriptedChatModel(responses=[say("嗯……"), say('{"claims": []}')])
    assert Judge(llm, json_mode=False)("?", [], "ok")["faithful"] is True
    llm = ScriptedChatModel(responses=[say("嗯……"), say("还是不行")])
    failures = check_case(case(checks={"faithful": True}), Transcript(reply="ok"), Judge(llm, json_mode=False))
    assert set(failures) == {"judge_error"}


def test_no_claims_is_faithful():
    judge, _ = judge_with('{"claims": []}')
    assert judge("?", [], "知识库中没有找到相关信息。")["faithful"]


@pytest.mark.parametrize("text,ok", [
    ('{"claims": [{"claim": "a", "quote": "b"}]}', True),
    ('结论：\n```json\n{"claims": []}\n```', True),
    ('{"faithful": true}', False),
    ("我认为是对的", False),
])
def test_parse_claims(text, ok):
    assert (parse_claims(text) is not None) is ok
