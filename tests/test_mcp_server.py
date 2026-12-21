from __future__ import annotations

import anyio
import pytest
from mcp import Client

from apps.knowledge.mcp_server import build_server, principal_from_env
from mfg_agent_platform.identity import Principal

from test_rag import HashEmbedder, docs, kb  # noqa: F401  (fixtures)


def call_tool(server, name: str, args: dict):
    async def run():
        async with Client(server) as client:
            return await client.call_tool(name, args)

    return anyio.run(run)


def text(result) -> str:
    return "\n".join(b.text for b in result.content if getattr(b, "text", None))


def test_search_respects_the_configured_principal(kb):  # noqa: F811
    quality = build_server(kb, Principal("wang", frozenset({"quality"})))
    operator = build_server(kb, Principal("zhao", frozenset({"production"})))
    assert "热电偶漂移" in text(call_tool(quality, "search_knowledge", {"query": "QR-2026-031 热电偶"}))
    assert "热电偶漂移" not in text(call_tool(operator, "search_knowledge", {"query": "QR-2026-031 热电偶"}))


def test_list_documents_is_filtered(kb):  # noqa: F811
    result = call_tool(build_server(kb, Principal("zhao", frozenset())), "list_documents", {})
    sources = str(result.structured_content)
    assert "manual.md" in sources and "quality/8d.md" not in sources and "params.csv" not in sources


def test_tools_are_declared_read_only(kb):  # noqa: F811
    async def run():
        async with Client(build_server(kb, Principal("x"))) as client:
            return (await client.list_tools()).tools

    tools = anyio.run(run)
    assert {t.name for t in tools} == {"search_knowledge", "list_documents"}
    assert all(t.annotations.read_only_hint for t in tools)


@pytest.mark.parametrize("env,expected", [
    ({}, Principal("anonymous")),
    ({"MAP_MCP_USER": "wang", "MAP_MCP_GROUPS": "quality, engineering"},
     Principal("wang", frozenset({"quality", "engineering"}))),
])
def test_principal_from_env(monkeypatch, env, expected):
    monkeypatch.delenv("MAP_MCP_USER", raising=False)
    monkeypatch.delenv("MAP_MCP_GROUPS", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert principal_from_env() == expected
