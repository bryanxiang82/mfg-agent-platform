from __future__ import annotations

import json

from langchain_core.messages import ToolMessage

from apps.maintenance.agent import build_spec
from apps.maintenance.eam import FakeEAM
from mfg_agent_platform.ledger import Ledger
from mfg_agent_platform.runtime import AgentRuntime
from langgraph.checkpoint.memory import InMemorySaver

from conftest import ScriptedChatModel, call, drain, say


def test_repair_request_flow_with_approval():
    eam = FakeEAM()
    llm = ScriptedChatModel(responses=[
        call("get_equipment_status", {"equipment_code": "CNC-02"}, "c1"),
        call("create_repair_request", {"equipment_code": "CNC-02", "symptom": "主轴过热报警",
                                       "priority": "urgent"}, "c2"),
        say("已创建报修单 RR-1001。"),
    ])
    runtime = AgentRuntime(build_spec(eam), checkpointer=InMemorySaver(), ledger=Ledger(), llm=llm)

    pending = drain(runtime.run("line-a", "CNC-02 主轴过热，帮我报修", "zhang"))[-1]
    assert pending["type"] == "approval_required"
    assert pending["args"]["priority"] == "urgent"

    assert drain(runtime.resume("line-a", pending["id"], True, "li"))[-1]["reply"] == "已创建报修单 RR-1001。"
    note, body = [m for m in runtime.messages("line-a") if isinstance(m, ToolMessage)][-1].content.split("\n", 1)
    assert note == "【已由 li 批准并执行成功】"
    request = json.loads(body)
    assert request["number"] == "RR-1001"
    assert list(eam.requests) == ["RR-1001"]


def test_eam_deduplicates_by_idempotency_key():
    eam = FakeEAM()
    first = eam.create_request("CNC-02", "overheating", "urgent", "x", "key-1")
    second = eam.create_request("CNC-02", "overheating", "urgent", "x", "key-1")
    assert second["number"] == first["number"] and second["duplicate"]
    assert len(eam.requests) == 1


def test_spec_is_pinned_to_local_models():
    assert build_spec().data_class == "confidential"


def test_manual_search_is_added_with_a_knowledge_base(tmp_path):
    from mfg_agent_platform.rag import KnowledgeBase
    from test_rag import HashEmbedder

    spec = build_spec(kb=KnowledgeBase(str(tmp_path / "kb.db"), HashEmbedder()))
    assert [t.name for t in spec.tools][-1] == "search_manuals"
    assert "search_manuals" in spec.system_prompt
    assert "search_manuals" not in build_spec().system_prompt
