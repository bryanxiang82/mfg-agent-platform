"""The knowledge-base search tool agents use."""

from __future__ import annotations

import re

from ..identity import Principal
from ..tools import ToolDef, make_tool
from .store import KnowledgeBase

ANSWER_RULES = (
    "只能依据以上资料回答，并用 [编号] 标注出处；资料中没有答案时，直接说明没有找到，不要猜测。"
)


NOT_FOUND = "没有找到相关资料（也可能是你没有查看相关文件的权限）。"
_HIT_HEADER = re.compile(r"^\[(\d+)\] 出处：(.+)$", re.MULTILINE)


def format_hits(hits) -> str:
    if not hits:
        return NOT_FOUND
    parts = [f"[{n}] 出处：{h.chunk.citation()}\n{h.chunk.content}" for n, h in enumerate(hits, 1)]
    return "\n\n".join(parts) + "\n\n" + ANSWER_RULES


def parse_hits(text: str) -> list[dict]:
    """The passages in a search result: [{"n": 1, "source": "...", "content": "..."}, ...]."""
    text = text.replace(ANSWER_RULES, "")
    headers = list(_HIT_HEADER.finditer(text))
    return [{"n": int(m.group(1)), "source": m.group(2).strip(),
             "content": text[m.end():headers[i + 1].start() if i + 1 < len(headers) else len(text)].strip()}
            for i, m in enumerate(headers)]


def make_search_tool(
    kb: KnowledgeBase,
    name: str = "search_knowledge",
    description: str = "检索企业知识库：设备手册、工艺规范、质量报告、安全规程和管理制度",
    k: int = 5,
) -> ToolDef:
    def search(query: str, principal: Principal) -> str:
        return format_hits(kb.retrieve(query, principal, k=k))

    return make_tool(
        search,
        description,
        name=name,
        untrusted_output=True,
        retries=1,
        param_descriptions={"query": "检索语句，包含设备编号、零件号、故障现象等关键词"},
        guidance=f"回答公司内部的设备、工艺、质量、安全或制度问题前，先用 {name} 检索，"
                 "并在回答中用 [编号] 标注出处。",
    )
