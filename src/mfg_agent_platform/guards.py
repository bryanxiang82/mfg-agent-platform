"""Output guard: a reply may only state what actually happened.

Two checks on the final reply of a turn:

  claimed actions  a write tool can declare claim_patterns, phrases that say
                   its action was done ("已创建报修单"). If the reply matches
                   one but the tool did not succeed in this turn, the reply
                   claims an action that never happened.
  references       an agent can declare reference_patterns, identifiers such
                   as repair request numbers (RR-\\d+). Every one in the reply
                   must appear in a tool result or a user message of the
                   conversation; otherwise it was made up.

The runtime asks the model to correct a failing reply once, then replaces
it with a statement of what was actually done (see runtime.py).
"""

from __future__ import annotations

import re
from typing import Iterable

from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage

from .tools import ToolRegistry

# Put before the result of a write a person approved (runtime.py).
APPROVED_NOTE = "【已由 {by} 批准并执行成功】"
_APPROVED_PREFIX = APPROVED_NOTE.split("{")[0]


def _strip_wrappers(content: str) -> str:
    """The tool's own output, without the approval note or untrusted-data wrapper."""
    lines = content.split("\n")
    if lines and lines[0].startswith(_APPROVED_PREFIX):
        lines = lines[1:]
    if lines and lines[0].startswith("<untrusted_data"):
        lines = lines[1:]
    return "\n".join(lines).lstrip()


def succeeded(message: ToolMessage) -> bool:
    return not _strip_wrappers(str(message.content)).startswith('{"error"')


def turn_messages(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Messages since the latest user message."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i + 1:]
    return messages


def successful_tools(messages: Iterable[AnyMessage]) -> list[str]:
    return [m.name for m in messages if isinstance(m, ToolMessage) and m.name and succeeded(m)]


def find_problems(reply: str, messages: list[AnyMessage], tools: ToolRegistry,
                  reference_patterns: Iterable[str] = ()) -> list[str]:
    problems: list[str] = []
    done = set(successful_tools(turn_messages(messages)))
    for tool in tools:
        if tool.side_effect != "write" or tool.name in done:
            continue
        for pattern in tool.claim_patterns:
            if m := re.search(pattern, reply):
                problems.append(f"回答说“{m.group(0)}”，但本轮没有成功执行 {tool.name}")
                break

    evidence = "\n".join(str(m.content) for m in messages if isinstance(m, (ToolMessage, HumanMessage)))
    for pattern in reference_patterns:
        for ref in dict.fromkeys(re.findall(pattern, reply)):
            if ref not in evidence:
                problems.append(f"回答中的 {ref} 没有出现在任何工具结果或用户消息中")
    return problems


def correction_prompt(problems: list[str]) -> str:
    listed = "\n".join(f"- {p}" for p in problems)
    return ("系统检查发现你上一版回答与实际执行情况不一致：\n" f"{listed}\n"
            "请重新回答：只陈述工具结果中实际发生的事，不要声称执行了没有成功执行的操作，"
            "不要写出工具结果中没有的编号。需要执行操作时，调用相应的工具。")


def fallback_reply(messages: list[AnyMessage]) -> str:
    done = successful_tools(turn_messages(messages))
    actions = "、".join(dict.fromkeys(done)) if done else "无"
    return ("抱歉，我的回答与系统实际执行的情况不一致，已被系统拦截。"
            f"本轮实际成功执行的操作：{actions}。请重新描述你的需求，或在系统中直接查询结果。")
