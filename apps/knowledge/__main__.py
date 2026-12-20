"""Chat with the knowledge assistant.

python -m apps.knowledge [--docs kb] [--user NAME] [--groups quality,engineering]
"""

from __future__ import annotations

import argparse

from mfg_agent_platform.identity import Principal
from mfg_agent_platform.stores import build_knowledge_base, build_runtime

from .agent import build_spec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", default="kb", help="documents folder to ingest")
    parser.add_argument("--thread", default="knowledge")
    parser.add_argument("--user", default="employee")
    parser.add_argument("--groups", default="", help="comma-separated groups, e.g. quality,engineering")
    args = parser.parse_args()

    kb = build_knowledge_base("main")
    print(f"ingest: {kb.ingest_dir(args.docs)}")
    runtime = build_runtime(build_spec(kb))
    principal = Principal(args.user, frozenset(g for g in args.groups.split(",") if g))
    while True:
        message = input("> ").strip()
        if message in ("", "exit", "quit"):
            break
        for event in runtime.run(args.thread, message, principal):
            if event["type"] == "tool":
                print(f"  [tool] {event['name']}({event['args']})")
            elif event["type"] == "done":
                print(event["reply"])


if __name__ == "__main__":
    main()
