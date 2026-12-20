"""End-to-end run of the maintenance assistant on the configured model.

python -m scripts.smoke_maintenance   (from the repository root; needs the model endpoint, e.g. Ollama)
"""

from __future__ import annotations

import sys
import tempfile
import time

from apps.maintenance.agent import build_spec
from apps.maintenance.eam import FakeEAM
from mfg_agent_platform.config import Settings
from mfg_agent_platform.stores import build_runtime


def run(events) -> dict | None:
    for event in events:
        if event["type"] == "tool":
            print(f"  [tool] {event['name']}({event['args']})")
        elif event["type"] == "approval_required":
            print(f"  [approval needed] {event['name']}({event['args']})")
            return event
        elif event["type"] == "done":
            print(f"  [reply] {event['reply']}")
    return None


def main() -> int:
    eam = FakeEAM()
    settings = Settings(data_dir=tempfile.mkdtemp(prefix="map-smoke-"))
    runtime = build_runtime(build_spec(eam), settings)
    started = time.perf_counter()

    print("> CNC-02 主轴过热报警，影响生产了，帮我报修")
    pending = run(runtime.run("smoke", "CNC-02 主轴过热报警，影响生产了，帮我报修", "zhang"))
    if pending is None:
        print("FAIL: the agent did not ask to create a repair request")
        return 1
    print("  (approved by li)")
    run(runtime.resume("smoke", pending["id"], True, "li"))

    print(f"\nrepair requests in EAM: {list(eam.requests)}  (create calls: {eam.create_calls})")
    for e in runtime.ledger.audit_events("smoke"):
        print(f"  audit: {e['actor']:6} {e['event']}")
    print(f"elapsed: {time.perf_counter() - started:.1f} s")
    return 0 if len(eam.requests) == 1 and eam.create_calls == 1 else 1


if __name__ == "__main__":
    sys.exit(main())
