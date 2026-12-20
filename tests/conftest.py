from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from mfg_agent_platform.ledger import Ledger
from mfg_agent_platform.runtime import AgentRuntime
from mfg_agent_platform.spec import AgentSpec


class ScriptedChatModel(BaseChatModel):
    """Returns scripted AIMessages in order and records what it was sent."""

    responses: list = Field(default_factory=list)
    seen: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(messages)
        if not self.responses:
            raise AssertionError("ScriptedChatModel ran out of responses")
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])

    def bind_tools(self, tools, **kwargs):
        return self

    @property
    def _llm_type(self) -> str:
        return "scripted"


def say(text: str) -> AIMessage:
    return AIMessage(text)


def call(name: str, args: dict, call_id: str = "call-1") -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


def make_runtime(tools, responses, checkpointer=None, ledger=None, **spec_options):
    llm = ScriptedChatModel(responses=list(responses))
    spec = AgentSpec(name="test", system_prompt="You are a test agent.", tools=list(tools), **spec_options)
    runtime = AgentRuntime(
        spec,
        checkpointer=checkpointer or InMemorySaver(),
        ledger=ledger or Ledger(),
        llm=llm,
        retry_backoff_s=0,
    )
    return runtime, llm


def drain(events) -> list[dict]:
    return list(events)
