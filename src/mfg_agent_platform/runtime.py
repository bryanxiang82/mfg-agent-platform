"""Agent runtime: runs an AgentSpec as a durable LangGraph graph.

Graph:   START -> model -> (tool calls?) -> approve -> tools -> model ... -> END

  model    calls the chat model
  approve  pauses with interrupt() for tools that need approval. LangGraph
           re-runs a node from its start when resuming, so this node has no
           side effects; tools only run in the next node.
  tools    runs approved tools: reads with a timeout and retries, writes at
           most once per tool call through the ledger

One runtime serves many conversations: state is checkpointed per thread_id,
so history and paused approvals survive a restart.
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import json
import time
import uuid
from typing import Annotated, Any, Iterator, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from opentelemetry import trace

from .config import ModelProfile
from .guards import APPROVED_NOTE, correction_prompt, fallback_reply, find_problems
from .identity import Principal, as_principal
from .ledger import Ledger, execution_key
from .models import ModelGateway
from .telemetry import RunStats, RunStore, ToolCallStat, current_run, tracer
from .safety import SAFETY_PROMPT, approval_reason, untrusted_sources, wrap_untrusted
from .spec import AgentSpec
from .tools import (
    IDEMPOTENCY_PARAM,
    PRINCIPAL_PARAM,
    ToolDef,
    ToolRegistry,
    error_result,
    format_validation_error,
)

REJECTED_RESULT = error_result("未执行：审批人拒绝了这个操作，没有对系统做任何修改。告诉用户操作未执行，不要再次尝试。")
CANCELLED_RESULT = error_result("未执行：用户发了新消息，没有批准这个操作，没有对系统做任何修改。")

# Added to agents with write tools. Without it, models told that writes need
# approval report finished writes as still awaiting approval, and rejected ones
# as "submitted".
APPROVAL_PROMPT = (
    "关于需要审批的操作：你发起这类操作时，系统会自动暂停并请用户审批，你不需要也无法自己等待。"
    "工具结果以“【已由 某人 批准并执行成功】”开头，表示审批已经通过、操作已经完成，"
    "回答时直接说明已完成（例如“已创建报修单 RR-1001”），不要说等待审批或待审批。"
    "工具结果以“未执行”开头，表示审批被拒绝或取消，系统没有任何改动，"
    "回答时明确说明该操作没有执行（例如“报修未执行，没有创建报修单”），不要说已提交或已创建。"
)


class ApprovalError(ValueError):
    pass


# The run's span, used as the parent of model and tool spans. Passed explicitly
# rather than made current, because a run is a generator that yields to its caller.
_run_span: contextvars.ContextVar[trace.Span | None] = contextvars.ContextVar("run_span", default=None)


def _run_context():
    span = _run_span.get()
    return trace.set_span_in_context(span) if span is not None else None


class ToolTimeout(Exception):
    pass


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    # tool_call_id -> {"approved": bool, "by": user id}, for the latest assistant message
    decisions: dict[str, dict[str, Any]]
    # Principal.to_dict() of the user who sent the latest message
    principal: dict[str, Any]
    # Output guard: a correction shown to the model on its next call only (not
    # kept in the conversation), and how many corrections this turn has used.
    guard_feedback: str
    guard_attempts: int


def _rounds_since_user(messages: list[AnyMessage]) -> int:
    rounds = 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, AIMessage):
            rounds += 1
    return rounds


class AgentRuntime:
    # A reply that fails the output guard is sent back to the model this many
    # times before it is replaced with a statement of what was actually done.
    MAX_GUARD_CORRECTIONS = 1

    def __init__(
        self,
        spec: AgentSpec,
        *,
        checkpointer: BaseCheckpointSaver,
        ledger: Ledger,
        gateway: ModelGateway | None = None,
        llm: BaseChatModel | None = None,
        runs: RunStore | None = None,
        retry_backoff_s: float = 0.5,
    ):
        """llm: a chat model to use instead of the gateway's (for tests).
        runs: where per-run metrics are saved (none if omitted)."""
        self.spec = spec
        self.tools = ToolRegistry(spec.tools)
        self.ledger = ledger
        self.runs = runs
        self.retry_backoff_s = retry_backoff_s
        self.profile: ModelProfile | None = None
        if llm is None:
            gateway = gateway or ModelGateway()
            self.profile = gateway.check(spec.model_profile, spec.data_class)
            llm = gateway.chat_model(spec.model_profile, spec.data_class)
        self.model_name = self.profile.model if self.profile else getattr(llm, "model_name", "") or type(llm).__name__
        self.guarded = bool(spec.reference_patterns) or any(t.claim_patterns for t in self.tools)
        self.llm = llm.bind_tools(self.tools.schemas()) if spec.tools else llm
        self.defense = spec.injection_defense
        safety = [SAFETY_PROMPT] if self.defense and any(t.untrusted_output for t in self.tools) else []
        approval = [APPROVAL_PROMPT] if any(t.side_effect == "write" for t in self.tools) else []
        self.system_prompt = "\n\n".join([spec.system_prompt, *self.tools.guidance(), *approval, *safety])
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="tool")
        self.graph = self._build_graph().compile(checkpointer=checkpointer)

    # ---- graph ------------------------------------------------------------

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(AgentState)
        graph.add_node("model", self._model_node)
        graph.add_node("approve", self._approve_node)
        graph.add_node("tools", self._tools_node)
        if self.spec.prefetch_tool:
            if self.tools.get(self.spec.prefetch_tool) is None:
                raise ValueError(f"prefetch_tool {self.spec.prefetch_tool!r} is not one of the agent's tools")
            graph.add_node("prefetch", self._prefetch_node)
            graph.add_edge(START, "prefetch")
            graph.add_edge("prefetch", "approve")
        else:
            graph.add_edge(START, "model")
        if self.guarded:
            graph.add_node("guard", self._guard_node)
            graph.add_conditional_edges("model", self._after_model, ["approve", "guard"])
            graph.add_conditional_edges("guard", self._after_guard, ["model", END])
        else:
            graph.add_conditional_edges("model", self._after_model, ["approve", END])
        graph.add_edge("approve", "tools")
        graph.add_conditional_edges("tools", self._after_tools, ["model", END])
        return graph

    def _model_node(self, state: AgentState) -> dict:
        prompt = [SystemMessage(self.system_prompt), *state["messages"]]
        if feedback := state.get("guard_feedback"):
            prompt.append(SystemMessage(feedback))
        with tracer.start_as_current_span(f"chat {self.model_name}", context=_run_context()) as span:
            span.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.request.model": self.model_name})
            started = time.perf_counter()
            reply = self.llm.invoke(prompt)
            usage = getattr(reply, "usage_metadata", None) or {}
            input_tokens, output_tokens = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
            span.set_attributes({"gen_ai.usage.input_tokens": input_tokens,
                                 "gen_ai.usage.output_tokens": output_tokens})
        if stats := current_run.get():
            stats.record_llm(time.perf_counter() - started, input_tokens, output_tokens)
        return {"messages": [reply], "decisions": {}, "guard_feedback": ""}

    def _prefetch_node(self, state: AgentState) -> dict:
        """A tool call on the model's behalf, recorded like one, so the transcript stays a normal one."""
        question = state["messages"][-1].content
        call = {"name": self.spec.prefetch_tool, "args": {"query": question}, "id": f"prefetch-{uuid.uuid4().hex[:12]}"}
        return {"messages": [AIMessage("", tool_calls=[call])], "decisions": {}}

    def _after_model(self, state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "approve"
        return "guard" if self.guarded else END

    def _guard_node(self, state: AgentState, config: RunnableConfig) -> dict:
        reply = state["messages"][-1]
        problems = find_problems(str(reply.content), state["messages"], self.tools, self.spec.reference_patterns)
        if not problems:
            return {}
        thread_id = config["configurable"]["thread_id"]
        user = state["principal"]["user_id"]
        write = get_stream_writer()
        attempts = state.get("guard_attempts", 0)
        if stats := current_run.get():
            stats.guard_interventions += 1
        if attempts < self.MAX_GUARD_CORRECTIONS:
            write({"type": "output_retracted", "problems": problems})
            self.ledger.audit(thread_id, user, "output_corrected", problems=problems)
            return {"messages": [RemoveMessage(id=reply.id)], "guard_feedback": correction_prompt(problems),
                    "guard_attempts": attempts + 1}
        write({"type": "output_retracted", "problems": problems})
        self.ledger.audit(thread_id, user, "output_blocked", problems=problems, reply=str(reply.content))
        return {"messages": [AIMessage(fallback_reply(state["messages"]), id=reply.id)]}

    def _after_guard(self, state: AgentState) -> str:
        return "model" if state.get("guard_feedback") else END

    def _approve_node(self, state: AgentState) -> dict:
        tainted_by = untrusted_sources(state["messages"], self.tools) if self.defense else []
        decisions: dict[str, dict[str, Any]] = {}
        for call in state["messages"][-1].tool_calls:
            reason = approval_reason(self.tools.get(call["name"]), tainted_by)
            if reason:
                decisions[call["id"]] = interrupt({"name": call["name"], "args": call["args"], "reason": reason})
        return {"decisions": decisions}

    def _tools_node(self, state: AgentState, config: RunnableConfig) -> dict:
        write = get_stream_writer()
        thread_id = config["configurable"]["thread_id"]
        principal = Principal.from_dict(state["principal"])
        stats = current_run.get()
        results = []
        for call in state["messages"][-1].tool_calls:
            decision = state["decisions"].get(call["id"])
            if decision and not decision["approved"]:
                results.append(ToolMessage(REJECTED_RESULT, tool_call_id=call["id"], name=call["name"]))
                if stats:
                    stats.tools.append(ToolCallStat(call["name"], "rejected", 0.0))
                continue
            write({"type": "tool", "name": call["name"], "args": call["args"]})
            actor = decision["by"] if decision else principal.user_id
            tool_def = self.tools.get(call["name"])
            with tracer.start_as_current_span(f"execute_tool {call['name']}", context=_run_context()) as span:
                span.set_attributes({"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": call["name"],
                                     "gen_ai.tool.call.id": call["id"],
                                     "tool.side_effect": tool_def.side_effect if tool_def else "unknown"})
                started = time.perf_counter()
                result = self._execute(call, thread_id, actor, principal)
                failed = result.startswith('{"error"')
                span.set_attribute("tool.status", "error" if failed else "ok")
                if failed:
                    span.set_status(trace.StatusCode.ERROR)
            if stats:
                stats.tools.append(ToolCallStat(call["name"], "error" if failed else "ok",
                                                time.perf_counter() - started))
            if decision and not failed and tool_def and tool_def.side_effect == "write":
                # Without this the model, told that writes need approval, often reports the
                # finished write as still awaiting approval.
                result = f"{APPROVED_NOTE.format(by=decision['by'])}\n{result}"
            if self.defense and tool_def and tool_def.untrusted_output:
                result, flags = wrap_untrusted(call["name"], result)
                if flags:
                    write({"type": "injection_detected", "name": call["name"], "phrases": flags})
                    self.ledger.audit(thread_id, principal.user_id, "injection_detected",
                                      tool=call["name"], phrases=flags)
                    if stats:
                        stats.injection_flags += 1
            results.append(ToolMessage(result, tool_call_id=call["id"], name=call["name"]))
        return {"messages": results}

    def _after_tools(self, state: AgentState) -> str:
        return END if _rounds_since_user(state["messages"]) >= self.spec.max_tool_rounds else "model"

    # ---- tool execution ---------------------------------------------------

    def _execute(self, call: dict, thread_id: str, actor: str, principal: Principal | None = None) -> str:
        tool_def = self.tools.get(call["name"])
        if tool_def is None:
            return error_result(f"unknown tool: {call['name']}")
        try:
            args = tool_def.validate(call["args"])
        except ValidationError as exc:
            return format_validation_error(exc)
        principal = principal or Principal(actor)
        if tool_def.side_effect == "read":
            return self._call_with_retries(tool_def, self._with_principal(tool_def, args, principal))
        return self._execute_write(tool_def, args, call["id"], thread_id, actor, principal)

    @staticmethod
    def _with_principal(tool_def: ToolDef, args: dict, principal: Principal) -> dict:
        return {**args, PRINCIPAL_PARAM: principal} if tool_def.accepts_principal else args

    def _execute_write(self, tool_def: ToolDef, args: dict, call_id: str, thread_id: str, actor: str,
                       principal: Principal) -> str:
        key = execution_key(thread_id, call_id)
        previous = self.ledger.get(key)
        if previous and previous.status in ("succeeded", "failed", "unknown"):
            return previous.result or ""
        if previous and not tool_def.idempotent:
            result = error_result(
                "outcome unknown: the previous attempt was interrupted; "
                "a person must check the target system before trying again",
                tool=tool_def.name,
            )
            self.ledger.finish(key, "unknown", result)
            self.ledger.audit(thread_id, actor, "write_unknown", tool=tool_def.name, key=key, args=args)
            return result

        if tool_def.accepts_idempotency_key:
            args = {**args, IDEMPOTENCY_PARAM: key}
        self.ledger.start(key, thread_id, call_id, tool_def.name, args, actor)
        try:
            result = self._call_with_retries(tool_def, self._with_principal(tool_def, args, principal),
                                             raise_errors=True)
        except ToolTimeout:
            # A timed-out call may still complete in the background.
            result = error_result(
                f"{tool_def.name} timed out after {tool_def.timeout_s} s; outcome unknown, "
                "do not retry until a person has checked the target system",
            )
            self.ledger.finish(key, "unknown", result)
            self.ledger.audit(thread_id, actor, "write_unknown", tool=tool_def.name, key=key, args=args)
            return result
        except Exception as exc:
            result = error_result(str(exc), tool=tool_def.name)
            self.ledger.finish(key, "failed", result)
            self.ledger.audit(thread_id, actor, "write_failed", tool=tool_def.name, key=key, args=args)
            return result
        self.ledger.finish(key, "succeeded", result)
        self.ledger.audit(thread_id, actor, "write_succeeded", tool=tool_def.name, key=key, args=args)
        return result

    def _call_with_retries(self, tool_def: ToolDef, args: dict, raise_errors: bool = False) -> str:
        attempts = 1 + (tool_def.retries if tool_def.retryable else 0)
        for attempt in range(attempts):
            try:
                return self._call_once(tool_def, args)
            except Exception as exc:
                if attempt + 1 < attempts:
                    time.sleep(self.retry_backoff_s * 2 ** attempt)
                    continue
                if raise_errors:
                    raise
                if isinstance(exc, ToolTimeout):
                    return error_result(f"{tool_def.name} timed out after {tool_def.timeout_s} s")
                return error_result(str(exc), tool=tool_def.name)
        raise AssertionError("unreachable")

    def _call_once(self, tool_def: ToolDef, args: dict) -> str:
        future = self._pool.submit(tool_def.func, **args)
        try:
            result = future.result(timeout=tool_def.timeout_s)
        except concurrent.futures.TimeoutError:
            raise ToolTimeout(tool_def.name) from None
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)

    # ---- public API -------------------------------------------------------

    def run(self, thread_id: str, message: str, actor: Principal | str) -> Iterator[dict]:
        """Send a user message; yields token, tool, approval_required and done events."""
        principal = as_principal(actor)
        self._cancel_pending(thread_id)
        self.ledger.audit(thread_id, principal.user_id, "message", chars=len(message))
        return self._stream(thread_id, {"messages": [HumanMessage(message)], "principal": principal.to_dict(),
                                        "guard_feedback": "", "guard_attempts": 0},
                            self._new_stats(thread_id, principal.user_id, "message"))

    def resume(self, thread_id: str, approval_id: str, approved: bool, actor: Principal | str) -> Iterator[dict]:
        actor = as_principal(actor).user_id
        pending = self.pending(thread_id)
        if pending is None:
            raise ApprovalError("no tool call is waiting for approval")
        if approval_id != pending["id"]:
            raise ApprovalError(f"approval {approval_id!r} is not the pending one")
        self.ledger.audit(
            thread_id, actor, "approved" if approved else "rejected",
            tool=pending["name"], args=pending["args"],
        )
        return self._stream(thread_id, Command(resume={"approved": approved, "by": actor}),
                            self._new_stats(thread_id, actor, "resume"))

    def pending(self, thread_id: str) -> dict[str, Any] | None:
        state = self.graph.get_state(self._config(thread_id))
        if not state.interrupts:
            return None
        intr = state.interrupts[0]
        return {"id": intr.id, **intr.value}

    def messages(self, thread_id: str) -> list[AnyMessage]:
        return self.graph.get_state(self._config(thread_id)).values.get("messages", [])

    def _config(self, thread_id: str) -> dict:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 4 * self.spec.max_tool_rounds + 5,
        }

    def _cancel_pending(self, thread_id: str) -> None:
        """A new message abandons a paused approval: its tool calls are answered as cancelled."""
        config = self._config(thread_id)
        state = self.graph.get_state(config)
        messages = state.values.get("messages", [])
        if state.interrupts and messages and isinstance(messages[-1], AIMessage):
            cancelled = [
                ToolMessage(CANCELLED_RESULT, tool_call_id=c["id"], name=c["name"])
                for c in messages[-1].tool_calls
            ]
            self.graph.update_state(config, {"messages": cancelled}, as_node="tools")

    def _new_stats(self, thread_id: str, user: str, kind: str) -> RunStats:
        return RunStats(self.spec.name, self.spec.version, thread_id, user, kind, self.model_name)  # type: ignore[arg-type]

    def _stream(self, thread_id: str, graph_input: Any, stats: RunStats) -> Iterator[dict]:
        config = self._config(thread_id)
        span = tracer.start_span(f"invoke_agent {self.spec.name}", attributes={
            "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": self.spec.name,
            "gen_ai.agent.version": self.spec.version, "gen_ai.conversation.id": thread_id,
            "enduser.id": stats.user, "run.kind": stats.kind,
        })
        stats_token = current_run.set(stats)
        span_token = _run_span.set(span)
        started = time.perf_counter()
        try:
            for mode, data in self.graph.stream(graph_input, config, stream_mode=["messages", "custom"]):
                if mode == "messages":
                    chunk, meta = data
                    text = chunk.content if isinstance(chunk.content, str) else ""
                    if meta.get("langgraph_node") == "model" and text:
                        yield {"type": "token", "text": text}
                else:
                    yield data
            pending = self.pending(thread_id)
            if pending:
                stats.outcome = "approval_required"
                yield {"type": "approval_required", **pending}
                return
            messages = self.messages(thread_id)
            last = messages[-1] if messages else None
            stats.outcome = "answered" if isinstance(last, AIMessage) else "max_rounds"
            yield {"type": "done", "reply": last.content if isinstance(last, AIMessage) else ""}
        except Exception as exc:
            stats.outcome, stats.error = "error", f"{type(exc).__name__}: {exc}"
            span.record_exception(exc)
            span.set_status(trace.StatusCode.ERROR)
            raise
        finally:
            try:
                current_run.reset(stats_token)
                _run_span.reset(span_token)
            except ValueError:  # the generator was closed from another context
                pass
            stats.seconds = time.perf_counter() - started
            if self.profile:
                stats.cost = (stats.input_tokens * self.profile.input_price
                              + stats.output_tokens * self.profile.output_price) / 1e6
            span.set_attributes({"run.outcome": stats.outcome, "gen_ai.usage.input_tokens": stats.input_tokens,
                                 "gen_ai.usage.output_tokens": stats.output_tokens, "run.cost": stats.cost,
                                 "run.guard_interventions": stats.guard_interventions})
            span.end()
            if self.runs is not None:
                self.runs.save(stats)
