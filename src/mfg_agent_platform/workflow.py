"""Workflow runtime: fixed steps in code, the model only where judgment is needed.

Following "use workflows where the path is predictable": a workflow is a plain
Python function that calls tools and the model through a StepContext. Its
control flow (what runs, in what order, what happens next) is code, so steps
cannot be skipped and replies can be composed from facts.

Durability comes from LangGraph's functional API. Every tool call and model
call is a task whose result is checkpointed. When the workflow resumes after
an approval, or continues after the process died, the function runs again
from the top, but finished tasks return their saved results instead of
running again: a model is not asked twice, a search is not repeated, and
writes are additionally protected by the ledger. The function must therefore
be deterministic apart from what it gets from the context.

The same governance as the agent runtime applies: validated, timed-out,
retried tool calls through ToolExecutor; approval for write tools (and for
any write after untrusted content was read); the principal injected into
tools; untrusted results wrapped and scanned before they reach a model;
audit log, traces and run metrics.

    def triage(ctx: StepContext, inputs: dict) -> dict:
        status = ctx.tool("get_equipment_status", equipment_code=inputs["code"])
        manual, history = ctx.tools([("search_manuals", {"query": ...}),          # in parallel
                                     ("list_open_repair_requests", {...})])
        advice = ctx.llm(SYSTEM, f"...{manual.for_model()}", schema=Advice)
        ...
        return {"reply": "...", ...}
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_config, get_stream_writer
from langgraph.func import entrypoint, task
from langgraph.types import Command, interrupt
from opentelemetry import trace
from pydantic import BaseModel, ValidationError

from .config import ModelProfile
from .executor import ToolExecutor, failed
from .identity import Principal, as_principal
from .ledger import Ledger
from .models import DataClass, ModelGateway
from .runtime import REJECTED_RESULT, ApprovalError
from .safety import SAFETY_PROMPT, approval_reason, wrap_untrusted
from .telemetry import RunStats, RunStore, ToolCallStat, current_run, run_context, run_span, tracer
from .tools import ToolDef, ToolRegistry


class StepError(RuntimeError):
    """A step could not produce a usable result (e.g. the model never returned valid JSON)."""


@dataclass
class Workflow:
    name: str
    fn: Callable[["StepContext", dict], dict]
    tools: list[ToolDef] = field(default_factory=list)
    description: str = ""
    version: str = "0.1.0"
    model_profile: str | None = None
    data_class: DataClass = "internal"
    injection_defense: bool = True


@dataclass
class ToolResult:
    name: str
    ok: bool
    text: str
    untrusted: bool = False
    flags: list[str] = field(default_factory=list)

    def data(self) -> Any:
        """The result parsed as JSON, or None."""
        try:
            return json.loads(self.text)
        except (json.JSONDecodeError, TypeError):
            return None

    def for_model(self) -> str:
        """The text to put in a prompt: untrusted results are wrapped as data."""
        return wrap_untrusted(self.name, self.text)[0] if self.untrusted else self.text


class StepContext:
    """What a workflow function uses to act. Every call gets a step id from a
    counter, so a replay after resume produces the same ids (and ledger keys)."""

    def __init__(self, runtime: WorkflowRuntime, principal: Principal):
        self.runtime = runtime
        self.principal = principal
        self.tainted_by: list[str] = []
        self._seq = 0

    def _step_id(self, kind: str) -> str:
        self._seq += 1
        return f"{kind}-{self._seq}"

    def progress(self, label: str) -> None:
        # A task, so that a replay after resume does not show the same progress again.
        self.runtime.progress_task(label, self._step_id("progress")).result()

    def tool(self, name: str, **args: Any) -> ToolResult:
        return self.tools([(name, args)])[0]

    def tools(self, calls: list[tuple[str, dict]]) -> list[ToolResult]:
        """Run tool calls in parallel. Approvals are asked first, one at a time."""
        rt = self.runtime
        planned = []
        for name, args in calls:
            step_id = self._step_id("tool")
            reason = approval_reason(rt.tools.get(name), self.tainted_by if rt.defense else [])
            decision = interrupt({"name": name, "args": args, "reason": reason}) if reason else None
            planned.append((name, args, step_id, decision))

        futures = []
        for name, args, step_id, decision in planned:
            if decision is not None and not decision["approved"]:
                futures.append(None)
                continue
            actor = decision["by"] if decision else self.principal.user_id
            futures.append(rt.tool_task(name, args, step_id, actor, self.principal.to_dict()))

        results = []
        for (name, _, _, _), future in zip(planned, futures):
            if future is None:
                results.append(ToolResult(name, False, REJECTED_RESULT))
                continue
            out = future.result()
            tool_def = rt.tools.get(name)
            untrusted = bool(tool_def and tool_def.untrusted_output)
            if untrusted and name not in self.tainted_by:
                self.tainted_by.append(name)
            results.append(ToolResult(name, not failed(out["text"]), out["text"], untrusted, out["flags"]))
        return results

    def llm(self, system: str, user: str, schema: type[BaseModel] | None = None) -> Any:
        return self.llms([(system, user, schema)])[0]

    def llms(self, prompts: list[tuple[str, str, type[BaseModel] | None]]) -> list[Any]:
        """Model calls in parallel. With a schema, the reply is validated JSON returned as a model instance."""
        futures = [self.runtime.llm_task(system, user, schema, self._step_id("llm"))
                   for system, user, schema in prompts]
        return [schema.model_validate(f.result()) if schema else f.result()
                for (_, _, schema), f in zip(prompts, futures)]


_JSON_INSTRUCTION = ("\n\n只输出一个 JSON 对象，不要输出其他内容。JSON 必须符合下面的 JSON Schema：\n{schema}")


def _parse_json(text: str) -> Any:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no JSON object in the reply")
    return json.loads(match.group(0))


class WorkflowRuntime:
    def __init__(
        self,
        workflow: Workflow,
        *,
        checkpointer: BaseCheckpointSaver,
        ledger: Ledger,
        gateway: ModelGateway | None = None,
        llm: BaseChatModel | None = None,
        runs: RunStore | None = None,
        retry_backoff_s: float = 0.5,
        json_attempts: int = 2,
    ):
        self.workflow = workflow
        self.tools = ToolRegistry(workflow.tools)
        self.ledger = ledger
        self.runs = runs
        self.defense = workflow.injection_defense
        self.json_attempts = json_attempts
        self.executor = ToolExecutor(self.tools, ledger, retry_backoff_s)
        self.profile: ModelProfile | None = None
        if llm is None:
            gateway = gateway or ModelGateway()
            self.profile = gateway.check(workflow.model_profile, workflow.data_class)
            llm = gateway.chat_model(workflow.model_profile, workflow.data_class)
        self.llm = llm
        self.json_llm = llm.bind(response_format={"type": "json_object"})
        self.model_name = self.profile.model if self.profile else getattr(llm, "model_name", "") or type(llm).__name__

        self.tool_task = task(name="tool")(self._run_tool)
        self.llm_task = task(name="llm")(self._run_llm)
        self.progress_task = task(name="progress")(self._emit_progress)

        @entrypoint(checkpointer=checkpointer)
        def flow(payload: dict) -> dict:
            ctx = StepContext(self, Principal.from_dict(payload["principal"]))
            return workflow.fn(ctx, payload["inputs"])

        self.flow = flow

    # ---- tasks (results are checkpointed) -----------------------------------

    @staticmethod
    def _emit_progress(label: str, step_id: str) -> str:
        get_stream_writer()({"type": "progress", "label": label})
        return step_id

    def _run_tool(self, name: str, args: dict, step_id: str, actor: str, principal: dict) -> dict:
        thread_id = get_config()["configurable"]["thread_id"]
        write = get_stream_writer()
        write({"type": "tool", "name": name, "args": args})
        tool_def = self.tools.get(name)
        with tracer.start_as_current_span(f"execute_tool {name}", context=run_context()) as span:
            span.set_attributes({"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name,
                                 "workflow.step": step_id,
                                 "tool.side_effect": tool_def.side_effect if tool_def else "unknown"})
            started = time.perf_counter()
            text = self.executor.execute({"name": name, "args": args, "id": step_id}, thread_id, actor,
                                         Principal.from_dict(principal))
            span.set_attribute("tool.status", "error" if failed(text) else "ok")
            if failed(text):
                span.set_status(trace.StatusCode.ERROR)
        flags: list[str] = []
        if self.defense and tool_def and tool_def.untrusted_output:
            _, flags = wrap_untrusted(name, text)
            if flags:
                write({"type": "injection_detected", "name": name, "phrases": flags})
                self.ledger.audit(thread_id, Principal.from_dict(principal).user_id, "injection_detected",
                                  tool=name, phrases=flags)
        if stats := current_run.get():
            stats.tools.append(ToolCallStat(name, "error" if failed(text) else "ok", time.perf_counter() - started))
            stats.injection_flags += bool(flags)
        return {"text": text, "flags": flags}

    def _run_llm(self, system: str, user: str, schema: type[BaseModel] | None, step_id: str) -> Any:
        if self.defense and "<untrusted_data" in user:
            system = f"{system}\n\n{SAFETY_PROMPT}"
        if schema is not None:
            system += _JSON_INSTRUCTION.format(schema=json.dumps(schema.model_json_schema(), ensure_ascii=False))
        messages = [SystemMessage(system), HumanMessage(user)]
        model = self.json_llm if schema is not None else self.llm
        error = ""
        for _ in range(self.json_attempts if schema is not None else 1):
            reply = self._invoke(model, messages, step_id)
            text = reply.content if isinstance(reply.content, str) else ""
            if schema is None:
                return text
            try:
                return schema.model_validate(_parse_json(text)).model_dump()
            except (ValueError, ValidationError) as exc:
                error = str(exc)[:500]
                messages = [*messages, reply, HumanMessage(f"上面的输出不符合要求：{error}\n请只输出符合 Schema 的 JSON。")]
        raise StepError(f"{step_id}: the model did not return valid JSON for {schema.__name__}: {error}")

    def _invoke(self, model, messages, step_id: str):
        with tracer.start_as_current_span(f"chat {self.model_name}", context=run_context()) as span:
            span.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.request.model": self.model_name,
                                 "workflow.step": step_id})
            started = time.perf_counter()
            reply = model.invoke(messages)
            usage = getattr(reply, "usage_metadata", None) or {}
            span.set_attributes({"gen_ai.usage.input_tokens": usage.get("input_tokens", 0),
                                 "gen_ai.usage.output_tokens": usage.get("output_tokens", 0)})
        if stats := current_run.get():
            stats.record_llm(time.perf_counter() - started, usage.get("input_tokens", 0), usage.get("output_tokens", 0))
        return reply

    # ---- public API ---------------------------------------------------------

    def run(self, thread_id: str, inputs: dict, actor: Principal | str) -> Iterator[dict]:
        """Start the workflow; yields progress, tool, approval_required and done events."""
        principal = as_principal(actor)
        self.ledger.audit(thread_id, principal.user_id, "workflow_started", workflow=self.workflow.name)
        return self._stream(thread_id, {"inputs": inputs, "principal": principal.to_dict()},
                            self._new_stats(thread_id, principal.user_id, "start"))

    def resume(self, thread_id: str, approval_id: str, approved: bool, actor: Principal | str) -> Iterator[dict]:
        actor = as_principal(actor).user_id
        pending = self.pending(thread_id)
        if pending is None:
            raise ApprovalError("no step is waiting for approval")
        if approval_id != pending["id"]:
            raise ApprovalError(f"approval {approval_id!r} is not the pending one")
        self.ledger.audit(thread_id, actor, "approved" if approved else "rejected",
                          tool=pending["name"], args=pending["args"])
        return self._stream(thread_id, Command(resume={"approved": approved, "by": actor}),
                            self._new_stats(thread_id, actor, "resume"))

    def continue_run(self, thread_id: str, actor: Principal | str) -> Iterator[dict]:
        """Continue a run that stopped with an error (e.g. the process died); finished steps are not redone."""
        user = as_principal(actor).user_id
        self.ledger.audit(thread_id, user, "workflow_continued", workflow=self.workflow.name)
        return self._stream(thread_id, None, self._new_stats(thread_id, user, "continue"))

    def pending(self, thread_id: str) -> dict[str, Any] | None:
        state = self.flow.get_state(self._config(thread_id))
        if not state.interrupts:
            return None
        intr = state.interrupts[0]
        return {"id": intr.id, **intr.value}

    def output(self, thread_id: str) -> dict | None:
        state = self.flow.get_state(self._config(thread_id))
        return state.values if not state.next and isinstance(state.values, dict) else None

    def _config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def _new_stats(self, thread_id: str, user: str, kind: str) -> RunStats:
        return RunStats(self.workflow.name, self.workflow.version, thread_id, user, kind, self.model_name)  # type: ignore[arg-type]

    def _stream(self, thread_id: str, graph_input: Any, stats: RunStats) -> Iterator[dict]:
        config = self._config(thread_id)
        span = tracer.start_span(f"invoke_workflow {self.workflow.name}", attributes={
            "gen_ai.operation.name": "invoke_workflow", "gen_ai.agent.name": self.workflow.name,
            "gen_ai.agent.version": self.workflow.version, "gen_ai.conversation.id": thread_id,
            "enduser.id": stats.user, "run.kind": stats.kind,
        })
        stats_token, span_token = current_run.set(stats), run_span.set(span)
        started = time.perf_counter()
        try:
            for mode, data in self.flow.stream(graph_input, config, stream_mode=["custom", "updates"]):
                if mode == "custom":
                    yield data
            pending = self.pending(thread_id)
            if pending:
                stats.outcome = "approval_required"
                yield {"type": "approval_required", **pending}
                return
            output = self.output(thread_id) or {}
            stats.outcome = "answered"
            yield {"type": "done", "reply": output.get("reply", ""), "output": output}
        except Exception as exc:
            stats.outcome, stats.error = "error", f"{type(exc).__name__}: {exc}"
            span.record_exception(exc)
            span.set_status(trace.StatusCode.ERROR)
            self.ledger.audit(thread_id, stats.user, "workflow_failed", error=stats.error)
            raise
        finally:
            try:
                current_run.reset(stats_token)
                run_span.reset(span_token)
            except ValueError:  # the generator was closed from another context
                pass
            stats.seconds = time.perf_counter() - started
            if self.profile:
                stats.cost = (stats.input_tokens * self.profile.input_price
                              + stats.output_tokens * self.profile.output_price) / 1e6
            span.set_attributes({"run.outcome": stats.outcome, "gen_ai.usage.input_tokens": stats.input_tokens,
                                 "gen_ai.usage.output_tokens": stats.output_tokens, "run.cost": stats.cost})
            span.end()
            if self.runs is not None:
                self.runs.save(stats)
