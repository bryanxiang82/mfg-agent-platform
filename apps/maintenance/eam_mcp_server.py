"""The simulated EAM system as an MCP server.

python -m apps.maintenance.eam_mcp_server   (stdio; launched by an MCP client)

In a real deployment this is the adapter the EAM team owns in front of their
system; the agent platform only sees MCP tools and applies its own policy
(see mcp_client.py). stdout carries the protocol, so nothing may print to it.
"""

from __future__ import annotations

import functools
import logging
import sys
from typing import Callable, Literal, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from .eam import FakeEAM

F = TypeVar("F", bound=Callable)


def business_errors(func: F) -> F:
    """Report expected failures (unknown equipment, bad input) to the caller.
    MCPServer hides the details of any other exception."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except (KeyError, ValueError) as exc:
            raise ToolError(str(exc).strip("'\"")) from exc

    return wrapper  # type: ignore[return-value]

READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITE_IDEMPOTENT = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False)


def build_server(eam: FakeEAM | None = None) -> MCPServer:
    eam = eam or FakeEAM()
    server = MCPServer("eam", instructions="设备管理系统（EAM）：设备状态、报修单、交接班日志。")

    @server.tool(annotations=READ)
    @business_errors
    def find_equipment(keyword: str) -> list[dict]:
        """按设备编号、名称或产线关键字查找设备"""
        return eam.find_equipment(keyword)

    @server.tool(annotations=READ)
    @business_errors
    def get_equipment_status(equipment_code: str) -> dict:
        """查询一台设备的当前状态"""
        return eam.get_equipment(equipment_code)

    @server.tool(annotations=READ)
    @business_errors
    def list_open_repair_requests(equipment_code: str) -> list[dict]:
        """列出一台设备未关闭的报修单"""
        return eam.open_requests(equipment_code)

    @server.tool(annotations=WRITE_IDEMPOTENT)
    @business_errors
    def create_repair_request(equipment_code: str, symptom: str,
                              priority: Literal["low", "normal", "urgent"] = "normal",
                              idempotency_key: str = "") -> dict:
        """在 EAM 系统中为设备创建报修单；相同 idempotency_key 的重复请求返回已有报修单"""
        if not idempotency_key:
            raise ValueError("idempotency_key is required")
        return eam.create_request(equipment_code, symptom, priority, "mcp-client", idempotency_key)

    @server.tool(annotations=WRITE)
    @business_errors
    def add_shift_note(equipment_code: str, note: str) -> dict:
        """在交接班日志中为设备记录一条备注，仅在用户要求记录时使用"""
        return eam.add_shift_note(equipment_code, note)

    return server


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    build_server().run()
