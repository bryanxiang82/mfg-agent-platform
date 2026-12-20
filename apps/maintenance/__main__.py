"""Chat with the maintenance assistant: python -m apps.maintenance [--thread NAME] [--user NAME]"""

from __future__ import annotations

import argparse

from mfg_agent_platform.stores import build_runtime

from .agent import build_spec


def print_events(events) -> dict | None:
    for event in events:
        if event["type"] == "token":
            print(event["text"], end="", flush=True)
        elif event["type"] == "tool":
            print(f"\n  [tool] {event['name']}({event['args']})")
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
    args = parser.parse_args()

    runtime = build_runtime(build_spec())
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
