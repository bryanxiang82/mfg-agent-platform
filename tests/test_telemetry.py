from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from mfg_agent_platform.config import ModelProfile
from mfg_agent_platform.telemetry import RunStats, RunStore
from mfg_agent_platform.tools import make_tool

from conftest import drain, make_runtime

_exporter = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(_exporter))
trace.set_tracer_provider(_provider)


@pytest.fixture(autouse=True)
def spans():
    _exporter.clear()
    yield _exporter
    _exporter.clear()


def reply(text="", calls=None, tokens=(100, 20)) -> AIMessage:
    return AIMessage(text, tool_calls=calls or [],
                     usage_metadata={"input_tokens": tokens[0], "output_tokens": tokens[1],
                                     "total_tokens": sum(tokens)})


def tool_call(name, args, call_id="c1"):
    return [{"name": name, "args": args, "id": call_id}]


def lookup(code: str) -> str:
    return "running"


def broken(code: str) -> str:
    raise ConnectionError("MES down")


def record(code: str) -> str:
    return "saved"


TOOLS = [make_tool(lookup, "status"), make_tool(broken, "broken read"),
         make_tool(record, "write", side_effect="write")]


def test_answered_run_is_recorded_with_tokens_and_tools(spans):
    runs = RunStore()
    runtime, _ = make_runtime(TOOLS, [reply(calls=tool_call("lookup", {"code": "A"})),
                                      reply("Running.", tokens=(150, 30))])
    runtime.runs = runs
    drain(runtime.run("t", "status?", "alice"))

    [r] = runs.runs()
    assert (r["outcome"], r["kind"], r["user"], r["agent"]) == ("answered", "message", "alice", "test")
    assert (r["llm_calls"], r["input_tokens"], r["output_tokens"]) == (2, 250, 50)
    assert (r["tool_calls"], r["tool_errors"]) == (1, 0)

    finished = {s.name: s for s in spans.get_finished_spans()}
    root = finished["invoke_agent test"]
    assert root.attributes["run.outcome"] == "answered" and root.attributes["gen_ai.usage.input_tokens"] == 250
    children = [s for s in spans.get_finished_spans() if s.parent and s.parent.span_id == root.context.span_id]
    assert sorted(s.name for s in children) == ["chat ScriptedChatModel", "chat ScriptedChatModel",
                                                "execute_tool lookup"]
    tool_span = finished["execute_tool lookup"]
    assert tool_span.attributes["gen_ai.tool.name"] == "lookup" and tool_span.attributes["tool.status"] == "ok"


def test_approval_pause_and_rejection_are_separate_runs():
    runs = RunStore()
    runtime, _ = make_runtime(TOOLS, [reply(calls=tool_call("record", {"code": "A"})), reply("Not saved.")])
    runtime.runs = runs
    pending = drain(runtime.run("t", "save it", "alice"))[-1]
    drain(runtime.resume("t", pending["id"], False, "bob"))

    first, second = runs.runs()
    assert (first["outcome"], first["kind"]) == ("approval_required", "message")
    assert (second["outcome"], second["kind"], second["user"]) == ("answered", "resume", "bob")
    assert '"status": "rejected"' in second["tools"]


def test_tool_errors_and_summary(spans):
    runs = RunStore()
    runtime, _ = make_runtime(TOOLS, [reply(calls=tool_call("broken", {"code": "A"})), reply("MES is down.")])
    runtime.runs = runs
    drain(runtime.run("t", "go", "alice"))
    tool_span = next(s for s in spans.get_finished_spans() if s.name == "execute_tool broken")
    assert tool_span.attributes["tool.status"] == "error"
    summary = runs.summary()["test@0.1.0"]
    assert summary["tool_error_rate"] == 1.0 and summary["completion_rate"] == 1.0


def test_hitting_the_round_limit_is_its_own_outcome():
    runs = RunStore()
    looping = [reply(calls=tool_call("lookup", {"code": "A"}, f"c{i}")) for i in range(2)]
    runtime, _ = make_runtime(TOOLS, looping, max_tool_rounds=2)
    runtime.runs = runs
    drain(runtime.run("t", "go", "alice"))
    assert runs.runs()[0]["outcome"] == "max_rounds"
    assert runs.summary()["test@0.1.0"]["completion_rate"] == 0.0


def test_model_failure_is_recorded_and_raised(spans):
    runs = RunStore()
    runtime, _ = make_runtime(TOOLS, [])  # the scripted model raises when it has nothing to say
    runtime.runs = runs
    with pytest.raises(Exception):
        drain(runtime.run("t", "go", "alice"))
    [r] = runs.runs()
    assert r["outcome"] == "error" and "ran out" in r["error"]
    root = next(s for s in spans.get_finished_spans() if s.name == "invoke_agent test")
    assert root.status.status_code == trace.StatusCode.ERROR


def test_cost_comes_from_the_model_profile():
    runs = RunStore()
    runtime, _ = make_runtime([], [reply("hi", tokens=(1_000_000, 500_000))])
    runtime.runs = runs
    runtime.profile = ModelProfile(base_url="x", model="m", input_price=2.0, output_price=8.0)
    drain(runtime.run("t", "hi", "alice"))
    assert runs.runs()[0]["cost"] == pytest.approx(6.0)


def test_summary_percentiles_per_agent_version():
    runs = RunStore()
    for i, seconds in enumerate([1, 2, 3, 4, 10]):
        s = RunStats("a", "1.0", f"t{i}", "u", "message", seconds=float(seconds))
        runs.save(s)
    runs.save(RunStats("a", "2.0", "t9", "u", "message", seconds=1.0, outcome="error"))
    summary = runs.summary()
    assert summary["a@1.0"]["p50_seconds"] == 3.0 and summary["a@1.0"]["p95_seconds"] == pytest.approx(8.8)
    assert summary["a@2.0"]["completion_rate"] == 0.0 and summary["a@2.0"]["errors"] == 1
