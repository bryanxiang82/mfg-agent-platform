"""MCP client: tools from MCP servers become platform tools, under platform policy.

A remote tool gets the same treatment as a local one: approval, the write
ledger, timeouts, retries and injection defense. What decides that treatment
is the tool's policy, resolved in this order:

  1. the "tools" entry in our configuration (authoritative)
  2. the server's annotations (readOnlyHint, idempotentHint), only if the
     configuration sets "trust_annotations": a third-party server describing
     its own tools as harmless is a claim, not a guarantee
  3. "default_side_effect", which is "write": an unknown tool needs approval

Configuration (mcp_servers.json, the shape Cursor uses plus policy keys):

    {"mcpServers": {"eam": {
        "command": "{python}", "args": ["-m", "apps.maintenance.eam_mcp_server"],
                                            # {python}: the interpreter running the platform
        "prefix": "",                       # tool name prefix, default "<server>_"
        "include_tools": ["..."],           # optional allow-list
        "trust_annotations": false,
        "untrusted_output": true,           # results are outside text (default)
        "timeout_s": 30,
        "tools": {"get_equipment_status": {"side_effect": "read", "retries": 2},
                  "create_repair_request": {"side_effect": "write", "idempotent": true}}}}}

A write tool whose input schema has an `idempotency_key` property receives the
ledger's stable key, so the server can drop duplicates. A tool result with
isError raises, so a failed write is recorded as failed, not succeeded.

MCP is async and the runtime calls tools from worker threads, so connections
live on a background event loop (an anyio blocking portal).
"""

from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import AbstractContextManager
from functools import partial
from pathlib import Path
from typing import Any

from anyio.from_thread import BlockingPortal, start_blocking_portal
from mcp import Client, StdioServerParameters

from .tools import IDEMPOTENCY_PARAM, ToolDef

logger = logging.getLogger(__name__)


class MCPToolError(RuntimeError):
    pass


def _result_text(result: Any) -> str:
    """Prefer the structured result: for a list, the text content is one block per
    item (and nothing at all for an empty list). Non-object results arrive
    wrapped as {"result": value}."""
    data = result.structured_content
    if data is not None and not result.is_error:
        if isinstance(data, dict) and list(data) == ["result"]:
            data = data["result"]
        return json.dumps(data, ensure_ascii=False)
    return "\n".join(block.text for block in result.content if getattr(block, "text", None))


def resolve_policy(tool: Any, spec: dict[str, Any]) -> dict[str, Any]:
    """The side effect, idempotency and limits the platform applies to one MCP tool."""
    policy: dict[str, Any] = {"side_effect": spec.get("default_side_effect", "write"), "idempotent": False}
    hints = tool.annotations
    if spec.get("trust_annotations") and hints is not None:
        if hints.read_only_hint:
            policy["side_effect"] = "read"
        if hints.idempotent_hint:
            policy["idempotent"] = True
    policy.update(spec.get("tools", {}).get(tool.name, {}))
    return policy


class MCPBridge:
    """Connects to MCP servers and exposes their tools as ToolDefs (in .tools)."""

    def __init__(self, config_path: str | Path | None = None, cwd: str | Path | None = None):
        self.config_path = Path(config_path) if config_path else None
        self.cwd = Path(cwd or Path.cwd())
        self.tools: list[ToolDef] = []
        self.servers: dict[str, list[str]] = {}
        self._portal_cm: AbstractContextManager[BlockingPortal] | None = None
        self._portal: BlockingPortal | None = None
        self._clients: list[AbstractContextManager[Any]] = []

    # ---- lifecycle --------------------------------------------------------

    def start(self) -> MCPBridge:
        self._portal_cm = start_blocking_portal()
        self._portal = self._portal_cm.__enter__()
        if self.config_path is not None and self.config_path.exists():
            config = json.loads(self.config_path.read_text(encoding="utf-8"))
            for name, spec in config.get("mcpServers", {}).items():
                try:
                    self.connect(name, self._target(spec), spec)
                except Exception:
                    logger.exception("MCP server %r failed to start", name)
        return self

    def close(self) -> None:
        for cm in reversed(self._clients):
            try:
                cm.__exit__(None, None, None)
            except Exception:
                logger.exception("error closing an MCP connection")
        self._clients.clear()
        if self._portal_cm is not None:
            self._portal_cm.__exit__(None, None, None)
            self._portal_cm = self._portal = None

    def __enter__(self) -> MCPBridge:
        return self.start()

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # ---- connecting -------------------------------------------------------

    def _target(self, spec: dict[str, Any]) -> Any:
        if "url" in spec:
            return spec["url"]
        return StdioServerParameters(
            command=sys.executable if spec["command"] == "{python}" else spec["command"],
            args=spec.get("args", []),
            env={**os.environ, **spec.get("env", {})},
            cwd=str(self.cwd / spec.get("cwd", ".")),
        )

    def connect(self, server: str, target: Any, spec: dict[str, Any] | None = None) -> list[ToolDef]:
        """Connect to one server: stdio parameters, a URL, or an in-process MCPServer."""
        if self._portal is None:
            raise RuntimeError("call start() first")
        spec = spec or {}
        client_cm = self._portal.wrap_async_context_manager(Client(target))
        client = client_cm.__enter__()
        self._clients.append(client_cm)

        include = spec.get("include_tools")
        prefix = spec.get("prefix", f"{server}_")
        timeout = float(spec.get("timeout_s", 30))
        added: list[ToolDef] = []
        for tool in self._portal.call(client.list_tools).tools:
            if include is not None and tool.name not in include:
                continue
            policy = resolve_policy(tool, spec)
            schema = tool.input_schema or {"type": "object", "properties": {}}
            write = policy["side_effect"] == "write"
            injected = {IDEMPOTENCY_PARAM} if write and IDEMPOTENCY_PARAM in schema.get("properties", {}) else set()
            added.append(ToolDef(
                name=f"{prefix}{tool.name}",
                description=tool.description or tool.name,
                func=partial(self._call, client, tool.name, timeout),
                input_schema=schema,
                injected=frozenset(injected),
                side_effect=policy["side_effect"],
                requires_approval=policy.get("requires_approval", write),
                idempotent=bool(policy["idempotent"]),
                untrusted_output=policy.get("untrusted_output", spec.get("untrusted_output", True)),
                timeout_s=float(policy.get("timeout_s", timeout)),
                retries=int(policy.get("retries", 0)),
                guidance=policy.get("guidance", ""),
                claim_patterns=tuple(policy.get("claim_patterns", ())),
            ))
        self.tools.extend(added)
        self.servers[server] = [t.name for t in added]
        logger.info("MCP server %r: %s", server, self.servers[server])
        return added

    def _call(self, client: Client, tool_name: str, timeout: float, **arguments: Any) -> str:
        result = self._portal.call(partial(client.call_tool, tool_name, arguments, timeout))
        text = _result_text(result)
        if result.is_error:
            raise MCPToolError(text or f"{tool_name} failed")
        return text
