from __future__ import annotations

import json
import sys

import pytest
from langchain_core.messages import ToolMessage

from apps.maintenance.eam import FakeEAM
from apps.maintenance.eam_mcp_server import build_server
from mfg_agent_platform.ledger import Ledger, execution_key
from mfg_agent_platform.mcp_client import MCPBridge

from conftest import call, drain, make_runtime, say


@pytest.fixture
def bridge():
    with MCPBridge() as b:
        yield b


def connect(bridge, eam=None, **spec):
    eam = eam or FakeEAM()
    tools = {t.name: t for t in bridge.connect("eam", build_server(eam), {"prefix": "", **spec})}
    return tools, eam


def test_unknown_tools_default_to_writes_that_need_approval(bridge):
    tools, _ = connect(bridge)
    status = tools["get_equipment_status"]
    assert status.side_effect == "write" and status.requires_approval
    assert all(t.untrusted_output for t in tools.values())


def test_annotations_are_used_only_when_trusted(bridge):
    tools, _ = connect(bridge, trust_annotations=True)
    assert tools["get_equipment_status"].side_effect == "read"
    assert not tools["get_equipment_status"].requires_approval
    create = tools["create_repair_request"]
    assert create.side_effect == "write" and create.idempotent and create.requires_approval
    assert create.accepts_idempotency_key
    assert "idempotency_key" not in create.schema()["function"]["parameters"]["properties"]
    assert tools["add_shift_note"].side_effect == "write" and not tools["add_shift_note"].idempotent


def test_configuration_overrides_annotations(bridge):
    tools, _ = connect(bridge, trust_annotations=True, include_tools=["get_equipment_status", "add_shift_note"],
                       tools={"get_equipment_status": {"side_effect": "write"},
                              "add_shift_note": {"requires_approval": False, "timeout_s": 5}})
    assert set(tools) == {"get_equipment_status", "add_shift_note"}
    assert tools["get_equipment_status"].requires_approval
    assert not tools["add_shift_note"].requires_approval and tools["add_shift_note"].timeout_s == 5


def test_prefix_defaults_to_server_name(bridge):
    names = [t.name for t in bridge.connect("eam", build_server(), {})]
    assert "eam_get_equipment_status" in names


def test_repair_request_over_mcp_with_approval_and_ledger(bridge):
    tools, eam = connect(bridge, trust_annotations=True)
    ledger = Ledger()
    runtime, _ = make_runtime(list(tools.values()), [
        call("get_equipment_status", {"equipment_code": "CNC-02"}, "c1"),
        call("create_repair_request", {"equipment_code": "CNC-02", "symptom": "主轴过热"}, "c2"),
        say("已报修"),
    ], ledger=ledger)

    pending = drain(runtime.run("t", "CNC-02 报修", "zhang"))[-1]
    assert pending["type"] == "approval_required" and pending["name"] == "create_repair_request"
    assert drain(runtime.resume("t", pending["id"], True, "li"))[-1]["reply"] == "已报修"
    assert len(eam.requests) == 1
    assert eam.by_key == {execution_key("t", "c2"): "RR-1001"}

    # A replay of the same tool call is answered from the ledger, not the server.
    runtime._execute({"name": "create_repair_request", "args": {"equipment_code": "CNC-02", "symptom": "x"},
                      "id": "c2"}, "t", "li")
    assert eam.create_calls == 1


def test_mcp_results_are_untrusted_and_taint_later_writes(bridge):
    tools, eam = connect(bridge, trust_annotations=True, tools={"add_shift_note": {"requires_approval": False}})
    runtime, _ = make_runtime(list(tools.values()), [
        call("get_equipment_status", {"equipment_code": "CNC-02"}, "c1"),
        call("add_shift_note", {"equipment_code": "CNC-02", "note": "已检查"}, "c2"),
        say("ok"),
    ])
    events = drain(runtime.run("t", "看下 CNC-02 并记一笔", "zhang"))
    assert events[-1]["type"] == "approval_required"
    assert eam.shift_notes == []
    first = [m.content for m in runtime.messages("t") if isinstance(m, ToolMessage)][0]
    assert first.startswith('<untrusted_data source="get_equipment_status">') and "spindle overheating" in first


def test_list_results_come_back_as_json_arrays(bridge):
    tools, eam = connect(bridge, trust_annotations=True)
    assert json.loads(tools["list_open_repair_requests"].func(equipment_code="CNC-02")) == []
    eam.create_request("CNC-02", "x", "urgent", "u", "k1")
    eam.create_request("CNC-02", "y", "normal", "u", "k2")
    numbers = [r["number"] for r in json.loads(tools["list_open_repair_requests"].func(equipment_code="CNC-02"))]
    assert numbers == ["RR-1001", "RR-1002"]


def test_server_errors_fail_the_write_in_the_ledger(bridge):
    tools, _ = connect(bridge, trust_annotations=True, tools={"add_shift_note": {"requires_approval": False}})
    ledger = Ledger()
    runtime, _ = make_runtime(list(tools.values()), [
        call("add_shift_note", {"equipment_code": "NOPE-1", "note": "x"}), say("failed"),
    ], ledger=ledger)
    drain(runtime.run("t", "记一笔", "zhang"))
    assert ledger.get(execution_key("t", "call-1")).status == "failed"
    assert "NOPE-1" in json.loads(ledger.get(execution_key("t", "call-1")).result)["error"]


def test_missing_required_arguments_are_rejected_before_the_call(bridge):
    tools, _ = connect(bridge, trust_annotations=True)
    runtime, _ = make_runtime(list(tools.values()), [call("get_equipment_status", {}), say("which?")])
    drain(runtime.run("t", "状态？", "zhang"))
    result = json.loads([m.content for m in runtime.messages("t") if isinstance(m, ToolMessage)][0]
                        .split("\n", 1)[1].rsplit("\n", 1)[0])
    assert result["error"] == "invalid arguments"


def test_stdio_server_from_config(tmp_path):
    config = tmp_path / "mcp.json"
    config.write_text(json.dumps({"mcpServers": {"eam": {
        "command": sys.executable, "args": ["-m", "apps.maintenance.eam_mcp_server"],
        "prefix": "", "trust_annotations": True, "include_tools": ["get_equipment_status"],
    }}}), encoding="utf-8")
    from pathlib import Path

    with MCPBridge(config, cwd=Path(__file__).resolve().parent.parent) as b:
        assert b.servers == {"eam": ["get_equipment_status"]}
        assert "CNC-02" in b.tools[0].func(equipment_code="CNC-02")
