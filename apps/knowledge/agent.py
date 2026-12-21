"""Enterprise knowledge assistant: answers from the knowledge base, with citations.

What each user can find depends on their groups; the agent itself has no
access of its own.
"""

from __future__ import annotations

from mfg_agent_platform.rag import KnowledgeBase, make_search_tool
from mfg_agent_platform.spec import AgentSpec

SYSTEM_PROMPT = """你是制造企业的知识助手，回答员工关于设备、工艺、质量、安全和公司制度的问题。

规则：
- 系统会先按用户的问题检索一次知识库；资料不够时可以换关键词再检索。只根据检索到的资料回答，并用 [编号] 标注出处。
- 资料里没有答案时，明确说“知识库中没有找到”，不要凭常识补充数据或参数。
- 涉及安全操作时，提醒按规程执行。
- 用用户的语言简洁回答。"""


def build_spec(kb: KnowledgeBase) -> AgentSpec:
    return AgentSpec(
        name="knowledge-assistant",
        description="企业知识库问答，回答附出处",
        system_prompt=SYSTEM_PROMPT,
        tools=[make_search_tool(kb)],
        data_class="confidential",
        max_tool_rounds=4,
        prefetch_tool="search_knowledge",
    )
