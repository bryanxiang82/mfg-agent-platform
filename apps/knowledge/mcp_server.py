"""The knowledge base as an MCP server, for Cursor and other MCP clients.

python -m apps.knowledge.mcp_server   (stdio; launched by an MCP client)

Who is asking comes from the launch environment: MAP_MCP_USER and
MAP_MCP_GROUPS (comma-separated). That is sound for stdio, where the server
runs on the user's own machine under the user's own account. A server shared
over HTTP must not trust such settings; it would authenticate each request
with OAuth, as the MCP authorization spec describes, and map the token to
groups.

Set MAP_MCP_DOCS to re-ingest a folder on start (default: kb).
stdout carries the protocol, so nothing may print to it.
"""

from __future__ import annotations

import logging
import os
import sys

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from mfg_agent_platform.identity import Principal
from mfg_agent_platform.rag import KnowledgeBase
from mfg_agent_platform.rag.tool import format_hits

READ = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)


def principal_from_env() -> Principal:
    groups = os.environ.get("MAP_MCP_GROUPS", "")
    return Principal(os.environ.get("MAP_MCP_USER", "anonymous"),
                     frozenset(g.strip() for g in groups.split(",") if g.strip()))


def build_server(kb: KnowledgeBase, principal: Principal) -> MCPServer:
    server = MCPServer(
        "mfg-knowledge",
        instructions="制造企业知识库：设备手册、工艺规范、质量报告、安全规程和管理制度。回答时引用出处。",
    )

    @server.tool(annotations=READ)
    def search_knowledge(query: str, k: int = 5) -> str:
        """检索企业知识库，返回带出处的段落。检索语句应包含设备编号、零件号、故障现象等关键词。"""
        return format_hits(kb.retrieve(query, principal, k=max(1, min(k, 10))))

    @server.tool(annotations=READ)
    def list_documents() -> list[dict]:
        """列出当前用户有权查看的知识库文档"""
        return [{"source": d["source"], "title": d["title"], "chunks": d["chunks"]}
                for d in kb.documents() if principal.can_access(d["groups"])]

    return server


def main() -> None:
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    from mfg_agent_platform.stores import build_knowledge_base

    kb = build_knowledge_base("main")
    docs = os.environ.get("MAP_MCP_DOCS", "kb")
    if docs:
        kb.ingest_dir(docs)
    build_server(kb, principal_from_env()).run()


if __name__ == "__main__":
    main()
