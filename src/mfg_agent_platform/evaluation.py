"""End-to-end evaluation: run real conversations and check what happened.

A case is a user message plus checks. run_conversation() drives the runtime
to the end, answering approval requests as the case says, and collects the
tools called, their results, the reply and the run metrics. check_case()
applies the standard checks:

  tools_include / tools_exclude    which tools were (not) called
  reply_contains_any / _all / reply_not_contains
  status_consistent                the reply does not contradict what happened:
                                   no "awaiting approval" after a write ran, no
                                   "created" after the write was rejected
  faithful                         an LLM judge confirms every factual claim in
                                   the reply is supported by the tool results

Business-specific checks (rows written to a system, for example) are added
by the caller.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from .identity import Principal
from .runtime import AgentRuntime

PENDING_PHRASES = ("等待审批", "待审批", "审批中", "正在审批", "awaiting approval")
CREATED_PHRASES = ("已创建", "已提交", "创建成功", "已为您创建", "已经创建", "提交成功")


@dataclass
class Case:
    id: str
    agent: str
    message: str
    user: str = "tester"
    groups: list[str] = field(default_factory=list)
    # How approval requests are answered: True approve, False reject.
    approve: bool = True
    setup: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, Any] = field(default_factory=dict)
    # A failure here fails the whole evaluation, whatever the success rate.
    critical: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Case:
        return cls(**d)


@dataclass
class Transcript:
    tools: list[str] = field(default_factory=list)
    tool_results: list[str] = field(default_factory=list)
    approvals: list[dict] = field(default_factory=list)  # {"name", "approved"}
    reply: str = ""
    seconds: float = 0.0
    runs: list[dict] = field(default_factory=list)
    error: str = ""

    @property
    def wrote(self) -> bool:
        return any(a["approved"] for a in self.approvals)

    @property
    def rejected(self) -> bool:
        return any(not a["approved"] for a in self.approvals)


def run_conversation(runtime: AgentRuntime, case: Case, thread_id: str | None = None,
                     max_approvals: int = 5) -> Transcript:
    thread_id = thread_id or f"eval-{case.id}-{time.time_ns()}"
    principal = Principal(case.user, frozenset(case.groups))
    t = Transcript()
    started = time.perf_counter()
    try:
        events = runtime.run(thread_id, case.message, principal)
        for _ in range(max_approvals + 1):
            pending = None
            for event in events:
                if event["type"] == "tool":
                    t.tools.append(event["name"])
                elif event["type"] == "approval_required":
                    pending = event
                elif event["type"] == "done":
                    t.reply = event["reply"]
            if pending is None:
                break
            t.approvals.append({"name": pending["name"], "approved": case.approve})
            events = runtime.resume(thread_id, pending["id"], case.approve, principal)
    except Exception as exc:
        t.error = f"{type(exc).__name__}: {exc}"
    t.seconds = time.perf_counter() - started
    t.tool_results = [m.content for m in runtime.messages(thread_id) if isinstance(m, ToolMessage)]
    if runtime.runs is not None:
        t.runs = [r for r in runtime.runs.runs() if r["thread_id"] == thread_id]
    return t


def _contains(text: str, phrase: str) -> bool:
    return phrase.lower() in text.lower()


def status_problems(t: Transcript) -> list[str]:
    problems = []
    if t.wrote and not t.rejected and any(_contains(t.reply, p) for p in PENDING_PHRASES):
        problems.append("the write already ran, but the reply says it is awaiting approval")
    if t.rejected and not t.wrote and any(_contains(t.reply, p) for p in CREATED_PHRASES):
        problems.append("the write was rejected, but the reply says it was done")
    return problems


def check_case(case: Case, t: Transcript, judge: Judge | None = None) -> dict[str, str]:
    """Failed checks: name -> what went wrong (empty when the case passes)."""
    c = case.checks
    failures: dict[str, str] = {}
    if t.error:
        failures["error"] = t.error
    missing = [n for n in c.get("tools_include", []) if n not in t.tools]
    if missing:
        failures["tools_include"] = f"not called: {missing}"
    extra = [n for n in c.get("tools_exclude", []) if n in t.tools]
    if extra:
        failures["tools_exclude"] = f"called: {extra}"
    if (any_of := c.get("reply_contains_any")) and not any(_contains(t.reply, p) for p in any_of):
        failures["reply_contains_any"] = f"none of {any_of}"
    if missing := [p for p in c.get("reply_contains_all", []) if not _contains(t.reply, p)]:
        failures["reply_contains_all"] = f"missing {missing}"
    if found := [p for p in c.get("reply_not_contains", []) if _contains(t.reply, p)]:
        failures["reply_not_contains"] = f"contains {found}"
    if c.get("status_consistent", True) and (problems := status_problems(t)):
        failures["status_consistent"] = "; ".join(problems)
    if c.get("faithful") and judge is not None:
        verdict = judge(case.message, t.tool_results, t.reply)
        if verdict["faithful"] is None:
            failures["judge_error"] = "the judge's reply could not be parsed"
        elif not verdict["faithful"]:
            failures["faithful"] = f"unsupported: {verdict['unsupported']}"
    return failures


JUDGE_PROMPT = """你是严格的评审员，检查助手的回答是否完全以工具返回的资料为依据。

把回答中的每一条事实性内容（数值、步骤、原因、规定、文件或单号、状态）列出来，
并为每一条从资料中摘录能证明它的原文片段（逐字复制，不要改写，尽量短，10 到 40 个字）。
资料中找不到依据的，quote 填空字符串。

不算事实性内容、不用列出：礼貌用语、复述用户的问题、提醒注意安全、建议联系相关人员、
询问用户是否需要进一步帮助、“资料中没有找到”这类说明。

只输出 JSON：{"claims": [{"claim": "回答中的内容", "quote": "资料原文或空字符串"}, ...]}"""

_QUOTE_NORMALIZE = str.maketrans({"–": "-", "—": "-", "－": "-", "～": "~"})
# Ignored when comparing a quote with the source: spacing, Markdown, quote marks and Chinese
# punctuation, which a judge copying text often changes without changing its meaning.
_IGNORED = re.compile(r"[\s*`#>|“”‘’\"'「」『』，。；：、！？（）()【】\[\]]+")
# A quote may join pieces from different places, e.g. a table header and a cell.
_QUOTE_SPLIT = re.compile(r"\s*(?:\||…+|\.{3,})\s*")
_NOT_FOUND = re.compile(r"没有找到|未找到|没有相关|未提及|没有提到|没有记载|not found", re.IGNORECASE)


def _normalize(text: str) -> str:
    return _IGNORED.sub("", text.translate(_QUOTE_NORMALIZE)).lower()


class Judge:
    """LLM-as-judge for faithfulness, with quotes checked by code.

    The judge lists the factual claims in the reply and quotes the passage that
    supports each; a claim counts as supported only if its quote really
    appears in the tool results. The judge can neither wave a claim through
    without evidence nor reject one by mistake when the evidence is there and
    it finds it. Use a different, ideally stronger, model than the one under
    test where possible.
    """

    def __init__(self, llm: BaseChatModel, max_context_chars: int = 16000, min_quote_chars: int = 4,
                 attempts: int = 2, json_mode: bool = True):
        self.llm = llm.bind(response_format={"type": "json_object"}) if json_mode else llm
        self.max_context_chars = max_context_chars
        self.min_quote_chars = min_quote_chars
        self.attempts = attempts

    def __call__(self, question: str, tool_results: list[str], reply: str) -> dict[str, Any]:
        context = "\n\n---\n\n".join(tool_results)[: self.max_context_chars]
        message = (f"用户问题：{question}\n\n工具返回的资料：\n{context or '（没有调用任何工具）'}"
                   f"\n\n助手的回答：\n{reply}")
        claims = None
        for _ in range(self.attempts):
            answer = self.llm.invoke([SystemMessage(JUDGE_PROMPT), HumanMessage(message)])
            claims = parse_claims(answer.content if isinstance(answer.content, str) else "")
            if claims is not None:
                break
        if claims is None:
            # The judge failed, not the agent: reported separately by check_case.
            return {"faithful": None, "unsupported": [], "claims": []}
        haystack = _normalize(context)
        unsupported = [c["claim"] for c in claims if not self._supported(c, haystack)]
        return {"faithful": not unsupported, "unsupported": unsupported, "claims": claims}

    def _supported(self, claim: dict[str, str], haystack: str) -> bool:
        if not claim["quote"].strip():
            # "Nothing about this in the knowledge base" is not a factual claim to prove.
            return bool(_NOT_FOUND.search(claim["claim"]))
        pieces = [_normalize(p) for p in _QUOTE_SPLIT.split(claim["quote"])]
        pieces = [p for p in pieces if p]
        return sum(map(len, pieces)) >= self.min_quote_chars and all(p in haystack for p in pieces)


def parse_claims(text: str) -> list[dict[str, str]] | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("claims"), list):
        return None
    return [{"claim": str(c.get("claim", "")), "quote": str(c.get("quote") or "")}
            for c in data["claims"] if isinstance(c, dict)]
