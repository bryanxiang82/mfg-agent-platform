"""Chat with the maintenance assistant.

python -m apps.maintenance [--thread NAME] [--user NAME] [--manuals kb] [--skills] [--mcp mcp_servers.json]

  --manuals  add manual search over a documents folder
  --skills   load the procedures in apps/maintenance/skills
  --mcp      reach the EAM system through the MCP servers in this file instead of in-process
"""

from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack

from mfg_agent_platform.mcp_client import MCPBridge
from mfg_agent_platform.stores import build_knowledge_base, build_runtime

from .agent import build_spec, default_skills


def print_events(events) -> dict | None:
    for event in events:
        if event["type"] == "token":
            print(event["text"], end="", flush=True)
        elif event["type"] == "tool":
            print(f"\n  [tool] {event['name']}({event['args']})")
        elif event["type"] == "injection_detected":
            print(f"\n  [injection detected in {event['name']}] {event['phrases']}")
        elif event["type"] == "approval_required":
            print(f"\n  [approval needed] {event['name']}({event['args']}) - {event['reason']}")
            return event
        elif event["type"] == "done":
            print()
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thread", default="demo")
    parser.add_argument("--user", default="operator")
    parser.add_argument("--manuals", help="documents folder for manual search, e.g. kb")
    parser.add_argument("--skills", action="store_true")
    parser.add_argument("--mcp", help="MCP server configuration, e.g. mcp_servers.json")
    args = parser.parse_args()

    with ExitStack() as stack:
        eam_tools = None
        if args.mcp:
            bridge = stack.enter_context(MCPBridge(args.mcp))
            if not bridge.tools:
                sys.exit(f"no MCP tools loaded from {args.mcp}")
            eam_tools = bridge.tools
        kb = None
        if args.manuals:
            kb = build_knowledge_base("main")
            kb.ingest_dir(args.manuals)
        spec = build_spec(kb=kb, skills=default_skills() if args.skills else None, eam_tools=eam_tools)
        runtime = build_runtime(spec)

        pending = runtime.pending(args.thread)
        if pending:
            print(f"Waiting for approval: {pending['name']}({pending['args']})")
        while True:
            if pending:
                answer = input("Approve? [y/n] ").strip().lower()
                pending = print_events(runtime.resume(args.thread, pending["id"], answer == "y", args.user))
                continue
            message = input("> ").strip()
            if message in ("", "exit", "quit"):
                break
            pending = print_events(runtime.run(args.thread, message, args.user))


if __name__ == "__main__":
    main()
