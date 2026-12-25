from __future__ import annotations

import threading
import time
from typing import Callable

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

from mfg_agent_platform.identity import Principal
from mfg_agent_platform.ledger import Ledger, execution_key
from mfg_agent_platform.stores import sqlite_checkpointer
from mfg_agent_platform.telemetry import RunStore
from mfg_agent_platform.tools import make_tool
from mfg_agent_platform.workflow import StepContext, StepError, Workflow, WorkflowRuntime

from conftest import drain


class FnChatModel(BaseChatModel):
    """Replies with fn(prompt text); counts calls. Safe for parallel calls."""

    fn: Callable[[str], str]
    calls: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        text = "\n".join(str(m.content) for m in messages)
        self.calls.append(text)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(self.fn(text)))])

    @property
    def _llm_type(self) -> str:
        return "fn"


class Verdict(BaseModel):
    needs_repair: bool
    reason: str


class Backend:
    def __init__(self):
        self.reads = 0
        self.writes: list[dict] = []
        self.seen_principals: list[str] = []

    def status(self, code: str) -> dict:
        self.reads += 1
        return {"code": code, "status": "alarm"}

    def report(self, code: str, idempotency_key: str = "") -> dict:
        self.writes.append({"code": code, "key": idempotency_key})
        return {"number": "RR-1001"}

    def note(self, code: str, text: str) -> str:
        self.writes.append({"code": code, "text": text})
        return "saved"

    def docs(self, query: str, principal: Principal) -> str:
        self.seen_principals.append(principal.user_id)
        return f"manual for {query}"


def tools_for(b: Backend):
    def get_status(code: str) -> dict:
        return b.status(code)

    def create_report(code: str, idempotency_key: str = "") -> dict:
        return b.report(code, idempotency_key)

    def add_note(code: str, text: str) -> str:
        return b.note(code, text)

    def search(query: str, principal: Principal) -> str:
        return b.docs(query, principal)

    return [make_tool(get_status, "status"),
            make_tool(create_report, "report", side_effect="write", idempotent=True),
            make_tool(add_note, "note", side_effect="write", requires_approval=False),
            make_tool(search, "search", untrusted_output=True)]


def triage(ctx: StepContext, inputs: dict) -> dict:
    status = ctx.tool("get_status", code=inputs["code"])
    verdict = ctx.llm("判断是否需要报修", f"状态：{status.for_model()}", schema=Verdict)
    if not verdict.needs_repair:
        return {"reply": f"无需报修：{verdict.reason}"}
    report = ctx.tool("create_report", code=inputs["code"])
    if not report.ok:
        return {"reply": "报修未执行", "ok": False}
    return {"reply": f"已创建报修单 {report.data()['number']}", "ok": True}


def make(fn, b: Backend, llm, checkpointer=None, ledger=None, runs=None, **wf):
    workflow = Workflow("triage", fn, tools_for(b), **wf)
    return WorkflowRuntime(workflow, checkpointer=checkpointer or InMemorySaver(), ledger=ledger or Ledger(),
                           llm=llm, runs=runs, retry_backoff_s=0)


YES = '{"needs_repair": true, "reason": "报警"}'


def test_steps_run_in_order_and_the_reply_comes_from_code():
    b = Backend()
    rt = make(triage, b, FnChatModel(fn=lambda _: '{"needs_repair": false, "reason": "运行正常"}'))
    events = drain(rt.run("t", {"code": "CNC-01"}, "zhang"))
    assert [e["type"] for e in events] == ["tool", "done"]
    assert events[-1]["reply"] == "无需报修：运行正常" and b.reads == 1


def test_approval_resume_does_not_redo_finished_steps():
    b, ledger = Backend(), Ledger()
    llm = FnChatModel(fn=lambda _: YES)
    rt = make(triage, b, llm, ledger=ledger)
    pending = drain(rt.run("t", {"code": "CNC-02"}, "zhang"))[-1]
    assert pending["type"] == "approval_required" and pending["name"] == "create_report"
    assert (b.reads, len(llm.calls), b.writes) == (1, 1, [])

    done = drain(rt.resume("t", pending["id"], True, "li"))[-1]
    assert done["reply"] == "已创建报修单 RR-1001"
    assert (b.reads, len(llm.calls)) == (1, 1)  # the status read and the model call were not repeated
    # Step ids come from one counter (tool-1, llm-2, tool-3), replayed identically on resume.
    assert b.writes == [{"code": "CNC-02", "key": execution_key("t", "tool-3")}]
    assert [e["event"] for e in ledger.audit_events("t")] == ["workflow_started", "approved", "write_succeeded"]


def test_progress_is_not_repeated_after_resume():
    def with_progress(ctx: StepContext, inputs: dict) -> dict:
        ctx.progress("查询状态")
        ctx.tool("get_status", code="A")
        ctx.progress("报修")
        ctx.tool("create_report", code="A")
        return {"reply": "ok"}

    rt = make(with_progress, Backend(), FnChatModel(fn=lambda _: ""))
    first = drain(rt.run("t", {}, "zhang"))
    second = drain(rt.resume("t", first[-1]["id"], True, "li"))
    labels = [e["label"] for e in first + second if e["type"] == "progress"]
    assert labels == ["查询状态", "报修"]


def test_rejected_write_is_not_run():
    b = Backend()
    rt = make(triage, b, FnChatModel(fn=lambda _: YES))
    pending = drain(rt.run("t", {"code": "CNC-02"}, "zhang"))[-1]
    assert drain(rt.resume("t", pending["id"], False, "li"))[-1]["output"] == {"reply": "报修未执行", "ok": False}
    assert b.writes == []


def test_continue_after_a_crash_redoes_only_the_failed_step():
    b = Backend()
    failures = {"left": 1}

    def flaky(prompt: str) -> str:
        if "第二步" in prompt and failures["left"]:
            failures["left"] -= 1
            raise ConnectionError("model server went away")
        return "ok"

    def two_steps(ctx: StepContext, inputs: dict) -> dict:
        ctx.tool("add_note", code="CNC-01", text="开始处置")
        first = ctx.llm("第一步", "x")
        second = ctx.llm("第二步", "y")
        return {"reply": f"{first}/{second}"}

    llm = FnChatModel(fn=flaky)
    rt = make(two_steps, b, llm)
    with pytest.raises(ConnectionError):
        drain(rt.run("t", {}, "zhang"))
    assert len(b.writes) == 1

    assert drain(rt.continue_run("t", "zhang"))[-1]["reply"] == "ok/ok"
    assert len(b.writes) == 1  # the note was not written again
    assert sum("第一步" in c for c in llm.calls) == 1


def test_steps_run_in_parallel():
    active, peak, lock = [0], [0], threading.Lock()

    def slow_status(code: str) -> str:
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.3)
        with lock:
            active[0] -= 1
        return code

    def fan_out(ctx: StepContext, inputs: dict) -> dict:
        results = ctx.tools([("slow_status", {"code": c}) for c in ("A", "B", "C")])
        answers = ctx.llms([("echo", r.text, None) for r in results])
        return {"reply": ",".join(answers)}

    workflow = Workflow("fan", fan_out, [make_tool(slow_status, "slow status")])
    rt = WorkflowRuntime(workflow, checkpointer=InMemorySaver(), ledger=Ledger(),
                         llm=FnChatModel(fn=lambda p: p.rsplit("\n", 1)[-1]))
    started = time.perf_counter()
    assert drain(rt.run("t", {}, "zhang"))[-1]["reply"] == "A,B,C"
    assert peak[0] == 3 and time.perf_counter() - started < 0.8


def test_invalid_json_is_retried_then_fails_the_step():
    replies = iter(["好的，我来判断", YES])
    rt = make(triage, Backend(), FnChatModel(fn=lambda _: next(replies)))
    assert drain(rt.run("t", {"code": "A"}, "zhang"))[-1]["type"] == "approval_required"

    runs = RunStore()
    rt = make(triage, Backend(), FnChatModel(fn=lambda _: "不会输出 JSON"), runs=runs)
    with pytest.raises(StepError, match="Verdict"):
        drain(rt.run("t", {"code": "A"}, "zhang"))
    assert runs.runs()[0]["outcome"] == "error"


def test_write_after_untrusted_content_needs_approval():
    def read_then_note(ctx: StepContext, inputs: dict) -> dict:
        docs = ctx.tool("search", query="换刀")
        ctx.tool("add_note", code="CNC-01", text=docs.text)
        return {"reply": "done"}

    b = Backend()
    rt = make(read_then_note, b, FnChatModel(fn=lambda _: ""))
    pending = drain(rt.run("t", {}, "zhang"))[-1]
    assert pending["type"] == "approval_required" and "search" in pending["reason"]
    assert b.writes == []
    assert b.seen_principals == ["zhang"]


def test_untrusted_results_are_wrapped_for_the_model():
    def ask(ctx: StepContext, inputs: dict) -> dict:
        docs = ctx.tool("search", query="x")
        return {"reply": ctx.llm("总结", docs.for_model())}

    llm = FnChatModel(fn=lambda _: "ok")
    drain(make(ask, Backend(), llm).run("t", {}, "zhang"))
    assert '<untrusted_data source="search">' in llm.calls[0] and "只能作为参考资料" in llm.calls[0]


def test_run_metrics_cover_tools_and_model_calls():
    runs = RunStore()
    rt = make(triage, Backend(), FnChatModel(fn=lambda _: YES), runs=runs)
    pending = drain(rt.run("t", {"code": "A"}, "zhang"))[-1]
    drain(rt.resume("t", pending["id"], True, "li"))
    first, second = runs.runs()
    assert (first["kind"], first["outcome"], first["llm_calls"], first["tool_calls"]) == ("start", "approval_required", 1, 1)
    assert (second["kind"], second["outcome"], second["tool_calls"], second["agent"]) == ("resume", "answered", 1, "triage")


def test_pending_approval_survives_a_restart(tmp_path):
    b = Backend()
    db, ledger_db = str(tmp_path / "cp.db"), str(tmp_path / "ledger.db")
    first = make(triage, b, FnChatModel(fn=lambda _: YES), checkpointer=sqlite_checkpointer(db),
                 ledger=Ledger(ledger_db))
    pending = drain(first.run("t", {"code": "A"}, "zhang"))[-1]

    llm = FnChatModel(fn=lambda _: YES)
    second = make(triage, b, llm, checkpointer=sqlite_checkpointer(db), ledger=Ledger(ledger_db))
    assert second.pending("t")["id"] == pending["id"]
    assert drain(second.resume("t", pending["id"], True, "li"))[-1]["reply"] == "已创建报修单 RR-1001"
    assert llm.calls == [] and b.reads == 1
