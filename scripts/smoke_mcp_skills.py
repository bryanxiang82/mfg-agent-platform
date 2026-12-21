"""End-to-end: the maintenance assistant with manuals, skills, and the EAM system over MCP.

python -m scripts.smoke_mcp_skills   (from the repository root; needs the model and embedding endpoints)

Checks that the agent loads the spindle-overheat skill, searches the manual,
reaches the EAM MCP server, and files exactly one repair request after approval.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time

from apps.maintenance.agent import build_spec, default_skills
from mfg_agent_platform.config import get_settings
from mfg_agent_platform.mcp_client import MCPBridge
from mfg_agent_platform.stores import build_knowledge_base, build_runtime

QUESTION = "CNC-02 主轴发烫，一直报 AL-2041，已经影响生产了。该怎么处理？需要的话帮我报修。"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    settings = get_settings().model_copy(update={"data_dir": tempfile.mkdtemp(prefix="map-smoke-")})
    with MCPBridge("mcp_servers.json") as bridge:
        kb = build_knowledge_base("smoke", settings)
        kb.ingest_dir("kb")
        runtime = build_runtime(build_spec(kb=kb, skills=default_skills(), eam_tools=bridge.tools), settings)

        started = time.perf_counter()
        called: list[str] = []
        print(f"> {QUESTION}")
        events = runtime.run("smoke", QUESTION, "zhang")
        while True:
            pending = None
            for event in events:
                if event["type"] == "tool":
                    called.append(event["name"])
                    print(f"  [tool] {event['name']}({event['args']})")
                elif event["type"] == "approval_required":
                    pending = event
                    print(f"  [approval needed] {event['name']}({event['args']}) - {event['reason']}")
                elif event["type"] == "done":
                    print(f"  [reply] {event['reply']}")
            if pending is None:
                break
            print("  (approved by li)")
            events = runtime.resume("smoke", pending["id"], True, "li")

        open_requests = json.loads(next(t for t in bridge.tools if t.name == "list_open_repair_requests")
                                   .func(equipment_code="CNC-02"))
        print(f"\nopen repair requests for CNC-02 in the EAM server: {[r['number'] for r in open_requests]}")
        print(f"elapsed: {time.perf_counter() - started:.1f} s")

    checks = {
        "loaded the spindle-overheat skill": "load_skill" in called,
        "searched the manuals": "search_manuals" in called,
        "used the EAM over MCP": "get_equipment_status" in called,
        "filed exactly one repair request": len(open_requests) == 1,
    }
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
