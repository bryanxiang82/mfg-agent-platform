from __future__ import annotations

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from apps.maintenance.eam import FakeEAM
from apps.maintenance.fault_workflow import build_fault_workflow
from apps.quality.workflows import EightD, build_quality_workflows, check_draft
from mfg_agent_platform.identity import Principal
from mfg_agent_platform.ledger import Ledger
from mfg_agent_platform.rag.tool import parse_hits
from mfg_agent_platform.workflow import WorkflowRuntime

from conftest import drain
from test_rag import docs, kb  # noqa: F401  (fixtures)
from test_workflow import FnChatModel

QUALITY = Principal("wang", frozenset({"quality"}))
OPERATOR = Principal("zhao", frozenset({"production"}))


def runtime(workflow, fn):
    llm = FnChatModel(fn=fn)
    return WorkflowRuntime(workflow, checkpointer=InMemorySaver(), ledger=Ledger(), llm=llm, retry_backoff_s=0), llm


def advice(**overrides) -> str:
    base = {"summary": "冷却不足导致主轴过热", "stop_machine": True, "needs_repair": True, "priority": "urgent",
            "ticket_symptom": "主轴温度过高，报警 AL-2041",
            "steps": [{"text": "检查冷水机流量不低于 8 L/min", "citation": 1},
                      {"text": "更换主轴", "citation": 9}]}
    return json.dumps({**base, **overrides}, ensure_ascii=False)


# ---- fault handling -----------------------------------------------------------

def test_fault_workflow_files_a_repair_after_approval(kb):  # noqa: F811
    eam = FakeEAM()
    rt, llm = runtime(build_fault_workflow(eam, kb), lambda _: advice())
    events = drain(rt.run("t", {"equipment_code": "cnc-02", "symptom": "主轴过热 AL-2041"}, "zhang"))
    assert {e["name"] for e in events if e["type"] == "tool"} == {
        "get_equipment_status", "search_manuals", "list_open_repair_requests"}
    pending = events[-1]
    assert pending["name"] == "create_repair_request" and pending["args"]["priority"] == "urgent"

    done = drain(rt.resume("t", pending["id"], True, "li"))[-1]
    reply = done["reply"]
    assert "已创建报修单 RR-1001（优先级 urgent）" in reply and "建议立即停机" in reply and "挂牌上锁" in reply
    assert "检查冷水机流量不低于 8 L/min [1]" in reply
    assert "更换主轴" in reply and "[9]" not in reply  # a citation to no real passage is dropped
    assert "[1] manual.md" in reply
    assert len(eam.requests) == 1 and len(llm.calls) == 1


def test_fault_workflow_does_not_duplicate_an_open_request(kb):  # noqa: F811
    eam = FakeEAM()
    eam.create_request("CNC-02", "温度偏高", "normal", "earlier", "k0")
    rt, _ = runtime(build_fault_workflow(eam, kb), lambda _: advice())
    done = drain(rt.run("t", {"equipment_code": "CNC-02", "symptom": "主轴过热"}, "zhang"))[-1]
    assert done["type"] == "done" and "已有未关闭的报修单 RR-1001，未重复报修" in done["reply"]
    assert len(eam.requests) == 1


def test_fault_workflow_reports_a_rejection_truthfully(kb):  # noqa: F811
    eam = FakeEAM()
    rt, _ = runtime(build_fault_workflow(eam, kb), lambda _: advice())
    pending = drain(rt.run("t", {"equipment_code": "CNC-02", "symptom": "主轴过热"}, "zhang"))[-1]
    reply = drain(rt.resume("t", pending["id"], False, "li"))[-1]["reply"]
    assert "报修未执行" in reply and "RR-" not in reply and not eam.requests


def test_fault_workflow_unknown_equipment(kb):  # noqa: F811
    rt, llm = runtime(build_fault_workflow(FakeEAM(), kb), lambda _: advice())
    assert "找不到设备 XYZ-9" in drain(rt.run("t", {"equipment_code": "XYZ-9", "symptom": "x"}, "zhang"))[-1]["reply"]
    assert llm.calls == []


# ---- quality analysis ---------------------------------------------------------

def analysis_model(prompt: str) -> str:
    if "拆成 2 到 4 个检索子任务" in prompt:
        return json.dumps({"subtasks": [{"topic": "质量报告", "query": "QR-2026-031 热电偶"},
                                        {"topic": "工艺参数", "query": "GS-2205 回火温度"}]}, ensure_ascii=False)
    if "子任务：质量报告" in prompt:
        if "热电偶漂移" not in prompt:
            return '{"facts": []}'
        return json.dumps({"facts": [{"text": "回火炉热电偶漂移，实际炉温偏高", "citation": 1},
                                     {"text": "编造的事实", "citation": 7}]}, ensure_ascii=False)
    if "子任务：工艺参数" in prompt:
        if "560" not in prompt:
            return '{"facts": []}'
        return json.dumps({"facts": [{"text": "GS-2205 回火温度 560 °C", "citation": 1}]}, ensure_ascii=False)
    if "根据各子任务摘出的事实" in prompt:
        return json.dumps({"conclusion": "回火温度偏高导致硬度不足", "causes": ["热电偶漂移"],
                           "actions": [], "gaps": ["缺少措施验证数据"]}, ensure_ascii=False)
    raise AssertionError(prompt[:200])


def test_quality_analysis_fans_out_and_keeps_only_real_citations(kb):  # noqa: F811
    rt, llm = runtime(build_quality_workflows(kb)["quality-analysis"], analysis_model)
    done = drain(rt.run("t", {"question": "GS-2205 硬度不足的原因？"}, QUALITY))[-1]
    facts = done["output"]["facts"]
    assert [f["text"] for f in facts] == ["回火炉热电偶漂移，实际炉温偏高", "GS-2205 回火温度 560 °C"]
    assert facts[0]["source"].startswith("quality/8d.md")
    assert "**结论**：回火温度偏高导致硬度不足" in done["reply"] and "编造的事实" not in done["reply"]
    assert len(llm.calls) == 4  # planner, two workers, aggregator


def test_quality_analysis_respects_access(kb):  # noqa: F811
    rt, llm = runtime(build_quality_workflows(kb)["quality-analysis"], analysis_model)
    done = drain(rt.run("t", {"question": "GS-2205 硬度不足的原因？"}, OPERATOR))[-1]
    assert done["output"]["facts"] == [] and "无法分析" in done["reply"]
    assert not any("根据各子任务摘出的事实" in c for c in llm.calls)  # no aggregation without facts


# ---- 8D draft -----------------------------------------------------------------

def draft(**overrides) -> EightD:
    base = {k: "资料中未提及" for k in EightD.model_fields}
    base.update(d2_problem="客户发现硬度不足 [E1]", d4_root_cause="回火炉热电偶漂移，实际炉温偏高 50 °C [E1]",
                d5_corrective_actions="更换热电偶并加装监控 [E1]")
    return EightD(**{**base, **overrides})


def test_check_draft_catches_missing_citations_fake_citations_and_numbers():
    evidence = "[E1] 根本原因：回火炉热电偶漂移，实际炉温偏高 50 °C。"
    assert check_draft(draft(), evidence, {1}) == []
    issues = check_draft(draft(d4_root_cause="热电偶漂移", d5_corrective_actions="更换 [E3]",
                               d6_verification="CPK 1.67，合格"), evidence, {1})
    assert any("D4" in i and "没有引用" in i for i in issues)
    assert any("E3" in i for i in issues)
    assert any("1.67" in i for i in issues)


def test_eight_d_revises_until_the_evaluator_is_satisfied(kb):  # noqa: F811
    drafts = iter([draft(d4_root_cause="热电偶漂移（无出处）"), draft()])

    def model(prompt: str) -> str:
        if "审核 8D 报告草稿" in prompt:
            return '{"issues": []}'
        return next(drafts).model_dump_json()

    rt, llm = runtime(build_quality_workflows(kb)["8d-draft"], model)
    done = drain(rt.run("t", {"issue": "QR-2026-031 热电偶 回火", "part_no": "GS-2205"}, QUALITY))[-1]
    out = done["output"]
    assert out["passed"] and out["rounds"] == 2
    assert any("D4" in i for i in out["issues_per_round"][0]) and out["issues_per_round"][1] == []
    assert "需要修改的问题" in [c for c in llm.calls if "起草 8D" in c][1]  # feedback reached the generator
    assert "审核通过" in done["reply"]


def test_eight_d_without_evidence_stops(tmp_path):
    from mfg_agent_platform.rag import KnowledgeBase
    from test_rag import HashEmbedder

    empty = KnowledgeBase(str(tmp_path / "empty.db"), HashEmbedder())
    rt, llm = runtime(build_quality_workflows(empty)["8d-draft"], lambda _: "{}")
    done = drain(rt.run("t", {"issue": "QR-2026-031 热电偶"}, QUALITY))[-1]
    assert "无法起草" in done["reply"] and llm.calls == []


def test_parse_hits_round_trip(kb):  # noqa: F811
    from mfg_agent_platform.rag.tool import format_hits
    text = format_hits(kb.retrieve("AL-2041 主轴", QUALITY, k=2))
    hits = parse_hits(text)
    assert [h["n"] for h in hits] == [1, 2] and "AL-2041" in hits[0]["content"]
    assert "只能依据以上资料" not in hits[-1]["content"]
