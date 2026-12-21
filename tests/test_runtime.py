from __future__ import annotations

import json
import threading

import pytest

from langchain_core.messages import ToolMessage

from mfg_agent_platform.ledger import Ledger, execution_key
from mfg_agent_platform.runtime import CANCELLED_RESULT, REJECTED_RESULT
from mfg_agent_platform.stores import sqlite_checkpointer
from mfg_agent_platform.tools import make_tool

from conftest import call, drain, make_runtime, say


class Backend:
    """Counts calls so tests can check how often the outside world was touched."""

    def __init__(self):
        self.lookups = 0
        self.writes: list[dict] = []
        self.keys: set[str] = set()

    def lookup(self, code: str) -> dict:
        self.lookups += 1
        return {"code": code, "status": "running"}

    def write(self, code: str, idempotency_key: str = "") -> dict:
        self.writes.append({"code": code, "key": idempotency_key})
        self.keys.add(idempotency_key)
        return {"created": code}


def tools_for(backend: Backend, idempotent: bool = True, **write_options):
    if idempotent:
        def write(code: str, idempotency_key: str = "") -> dict:
            return backend.write(code, idempotency_key)
    else:
        def write(code: str) -> dict:
            return backend.write(code)
    return [
        make_tool(backend.lookup, "Look up equipment", name="lookup"),
        make_tool(write, "Create a record", side_effect="write", idempotent=idempotent, **write_options),
    ]


def tool_results(runtime, thread="t") -> list[str]:
    return [m.content for m in runtime.messages(thread) if isinstance(m, ToolMessage)]


def test_direct_answer():
    runtime, _ = make_runtime([], [say("Hello")])
    events = drain(runtime.run("t", "hi", "alice"))
    assert events[-1] == {"type": "done", "reply": "Hello"}


def test_read_tool_runs_without_approval():
    backend = Backend()
    runtime, llm = make_runtime(tools_for(backend), [call("lookup", {"code": "CNC-01"}), say("Running.")])
    events = drain(runtime.run("t", "status?", "alice"))
    assert [e["type"] for e in events if e["type"] != "token"] == ["tool", "done"]
    assert backend.lookups == 1
    assert json.loads(tool_results(runtime)[0])["status"] == "running"
    assert "You are a test agent." in llm.seen[0][0].content


def test_write_waits_for_approval_and_runs_once_with_a_stable_key():
    backend, ledger = Backend(), Ledger()
    runtime, _ = make_runtime(tools_for(backend), [call("write", {"code": "CNC-02"}), say("Done.")], ledger=ledger)

    events = drain(runtime.run("t", "file it", "alice"))
    assert events[-1]["type"] == "approval_required"
    assert backend.writes == []

    events = drain(runtime.resume("t", events[-1]["id"], True, "bob"))
    assert events[-1] == {"type": "done", "reply": "Done."}
    assert backend.writes == [{"code": "CNC-02", "key": execution_key("t", "call-1")}]

    audit = [(e["actor"], e["event"]) for e in ledger.audit_events("t")]
    assert audit == [("alice", "message"), ("bob", "approved"), ("bob", "write_succeeded")]
    assert ledger.executions("succeeded")[0].actor == "bob"


def test_rejected_write_does_not_run():
    backend, ledger = Backend(), Ledger()
    runtime, _ = make_runtime(tools_for(backend), [call("write", {"code": "X"}), say("OK, not filed.")],
                              ledger=ledger)
    pending = drain(runtime.run("t", "file it", "alice"))[-1]
    drain(runtime.resume("t", pending["id"], False, "bob"))
    assert backend.writes == []
    assert tool_results(runtime) == [REJECTED_RESULT]
    assert ledger.audit_events("t")[-1]["event"] == "rejected"


def test_pending_approval_survives_a_restart(tmp_path):
    backend = Backend()
    db, ledger_db = str(tmp_path / "cp.db"), str(tmp_path / "ledger.db")
    first, _ = make_runtime(tools_for(backend), [call("write", {"code": "A"})],
                            checkpointer=sqlite_checkpointer(db), ledger=Ledger(ledger_db))
    pending = drain(first.run("t", "file it", "alice"))[-1]

    # A new process: fresh runtime objects on the same databases.
    second, _ = make_runtime(tools_for(backend), [say("Filed.")],
                             checkpointer=sqlite_checkpointer(db), ledger=Ledger(ledger_db))
    assert second.pending("t")["id"] == pending["id"]
    assert drain(second.resume("t", pending["id"], True, "bob"))[-1]["reply"] == "Filed."
    assert len(backend.writes) == 1


def test_replayed_tool_call_does_not_write_twice():
    backend, ledger = Backend(), Ledger()
    runtime, _ = make_runtime(tools_for(backend), [], ledger=ledger)
    tool_call = {"name": "write", "args": {"code": "A"}, "id": "call-9"}
    first = runtime._execute(tool_call, "t", "bob")
    second = runtime._execute(tool_call, "t", "bob")
    assert first == second
    assert len(backend.writes) == 1


def test_interrupted_non_idempotent_write_is_marked_unknown_not_retried():
    backend, ledger = Backend(), Ledger()
    runtime, _ = make_runtime(tools_for(backend, idempotent=False), [], ledger=ledger)
    key = execution_key("t", "call-1")
    # The process died after recording the start, before the result was saved.
    ledger.start(key, "t", "call-1", "write", {"code": "A"}, "bob")

    result = json.loads(runtime._execute({"name": "write", "args": {"code": "A"}, "id": "call-1"}, "t", "bob"))
    assert "outcome unknown" in result["error"]
    assert backend.writes == []
    assert ledger.get(key).status == "unknown"


def test_interrupted_idempotent_write_retries_with_the_same_key():
    backend, ledger = Backend(), Ledger()
    runtime, _ = make_runtime(tools_for(backend), [], ledger=ledger)
    key = execution_key("t", "call-1")
    ledger.start(key, "t", "call-1", "write", {"code": "A"}, "bob")

    runtime._execute({"name": "write", "args": {"code": "A"}, "id": "call-1"}, "t", "bob")
    assert backend.keys == {key}
    assert ledger.get(key).status == "succeeded"
    assert ledger.get(key).attempts == 2


def test_read_tool_is_retried_after_a_transient_error():
    attempts = []

    def flaky(code: str) -> str:
        attempts.append(code)
        if len(attempts) < 3:
            raise ConnectionError("MES unavailable")
        return "ok"

    runtime, _ = make_runtime([make_tool(flaky, "flaky read", retries=2)], [call("flaky", {"code": "A"}), say("ok")])
    drain(runtime.run("t", "go", "alice"))
    assert len(attempts) == 3
    assert tool_results(runtime) == ["ok"]


def test_failed_write_is_not_retried():
    attempts = []

    def failing(code: str) -> str:
        attempts.append(code)
        raise ConnectionError("EAM unavailable")

    tool = make_tool(failing, "w", side_effect="write", requires_approval=False, retries=3)
    ledger = Ledger()
    runtime, _ = make_runtime([tool], [call("failing", {"code": "A"}), say("failed")], ledger=ledger)
    drain(runtime.run("t", "go", "alice"))
    assert len(attempts) == 1
    assert "EAM unavailable" in tool_results(runtime)[0]
    assert ledger.executions("failed")


def test_slow_tool_times_out():
    release = threading.Event()

    def slow(code: str) -> str:
        release.wait(5)
        return "late"

    runtime, _ = make_runtime([make_tool(slow, "slow read", timeout_s=0.05)], [call("slow", {"code": "A"}), say("x")])
    try:
        drain(runtime.run("t", "go", "alice"))
        assert "timed out" in json.loads(tool_results(runtime)[0])["error"]
    finally:
        release.set()


def test_timed_out_write_is_marked_unknown():
    release = threading.Event()

    def slow_write(code: str, idempotency_key: str = "") -> str:
        release.wait(5)
        return "late"

    tool = make_tool(slow_write, "w", side_effect="write", idempotent=True, requires_approval=False,
                     timeout_s=0.05, retries=0)
    ledger = Ledger()
    runtime, _ = make_runtime([tool], [call("slow_write", {"code": "A"}), say("x")], ledger=ledger)
    try:
        drain(runtime.run("t", "go", "alice"))
        assert ledger.get(execution_key("t", "call-1")).status == "unknown"
    finally:
        release.set()


def test_invalid_arguments_go_back_to_the_model():
    backend = Backend()
    runtime, _ = make_runtime(tools_for(backend), [call("lookup", {}), say("Which code?")])
    drain(runtime.run("t", "status?", "alice"))
    assert json.loads(tool_results(runtime)[0])["error"] == "invalid arguments"
    assert backend.lookups == 0


def test_unknown_tool_goes_back_to_the_model():
    runtime, _ = make_runtime(tools_for(Backend()), [call("delete_all", {}), say("Sorry.")])
    drain(runtime.run("t", "go", "alice"))
    assert "unknown tool" in tool_results(runtime)[0]


def test_new_message_cancels_a_pending_approval():
    backend = Backend()
    runtime, _ = make_runtime(tools_for(backend), [call("write", {"code": "A"}), say("Never mind then.")])
    drain(runtime.run("t", "file it", "alice"))
    events = drain(runtime.run("t", "actually, don't", "alice"))
    assert events[-1]["reply"] == "Never mind then."
    assert tool_results(runtime) == [CANCELLED_RESULT]
    assert runtime.pending("t") is None
    assert backend.writes == []


def test_prefetch_runs_the_tool_before_the_model():
    queries = []

    def search(query: str) -> str:
        queries.append(query)
        return "资料：AL-2041 表示主轴温度超过 65 °C"

    runtime, llm = make_runtime([make_tool(search, "search")], [say("主轴温度超过 65 °C [1]")],
                                prefetch_tool="search")
    events = drain(runtime.run("t", "AL-2041 是什么报警？", "alice"))
    assert queries == ["AL-2041 是什么报警？"]
    assert events[0] == {"type": "tool", "name": "search", "args": {"query": "AL-2041 是什么报警？"}}
    assert "65 °C" in llm.seen[0][-1].content  # the model saw the result in its first call


def test_prefetch_tool_must_exist():
    with pytest.raises(ValueError, match="prefetch_tool"):
        make_runtime([], [], prefetch_tool="search")


def test_approved_write_results_say_so():
    backend = Backend()
    runtime, _ = make_runtime(tools_for(backend), [call("write", {"code": "A"}), say("ok")])
    pending = drain(runtime.run("t", "file it", "alice"))[-1]
    drain(runtime.resume("t", pending["id"], True, "bob"))
    assert tool_results(runtime)[0].startswith("【已由 bob 批准并执行成功】")


def test_threads_are_isolated():
    runtime, _ = make_runtime([], [say("one"), say("two")])
    drain(runtime.run("a", "hi", "alice"))
    drain(runtime.run("b", "hi", "bob"))
    assert [m.content for m in runtime.messages("a")] == ["hi", "one"]
    assert [m.content for m in runtime.messages("b")] == ["hi", "two"]


def test_tool_rounds_are_capped():
    backend = Backend()
    looping = [call("lookup", {"code": "A"}, f"c{i}") for i in range(3)]
    runtime, _ = make_runtime(tools_for(backend), looping, max_tool_rounds=3)
    events = drain(runtime.run("t", "go", "alice"))
    assert events[-1]["type"] == "done"
    assert backend.lookups == 3
