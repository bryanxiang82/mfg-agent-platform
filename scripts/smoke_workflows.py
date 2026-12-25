"""End-to-end run of the three workflows on the configured model.

python -m scripts.smoke_workflows   (from the repository root; needs the model and embedding endpoints)

  fault handling     fixed steps; repair filed after approval; reply composed from facts
  quality analysis   planner, parallel workers, aggregator; access-controlled
  8D draft           generator and evaluator in a loop
"""

from __future__ import annotations

import sys
import tempfile
import time

from langgraph.checkpoint.memory import InMemorySaver

from apps.maintenance.eam import FakeEAM
from apps.maintenance.fault_workflow import build_fault_workflow
from apps.quality.workflows import build_quality_workflows
from mfg_agent_platform.config import get_settings
from mfg_agent_platform.identity import Principal
from mfg_agent_platform.ledger import Ledger
from mfg_agent_platform.models import ModelGateway
from mfg_agent_platform.stores import build_knowledge_base
from mfg_agent_platform.workflow import WorkflowRuntime

QUALITY = Principal("wang", frozenset({"quality", "engineering"}))
OPERATOR = Principal("zhao", frozenset({"production"}))


def run(rt: WorkflowRuntime, thread: str, inputs: dict, user: Principal, approve: bool = True) -> dict:
    started = time.perf_counter()
    events = rt.run(thread, inputs, user)
    tools: list[str] = []
    while True:
        pending = None
        for e in events:
            if e["type"] == "progress":
                print(f"  · {e['label']}")
            elif e["type"] == "tool":
                tools.append(e["name"])
            elif e["type"] == "approval_required":
                pending = e
                print(f"  [approval needed] {e['name']}({e['args']})")
            elif e["type"] == "done":
                output = e["output"]
        if pending is None:
            break
        events = rt.resume(thread, pending["id"], approve, "li")
    output["_tools"], output["_seconds"] = tools, time.perf_counter() - started
    print("  " + output["reply"].replace("\n", "\n  "))
    print(f"  ({output['_seconds']:.1f} s)")
    return output


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    settings = get_settings().model_copy(update={"data_dir": tempfile.mkdtemp(prefix="map-smoke-")})
    kb = build_knowledge_base("smoke", settings)
    kb.ingest_dir("kb")
    gateway = ModelGateway(settings)

    def runtime(workflow) -> WorkflowRuntime:
        return WorkflowRuntime(workflow, checkpointer=InMemorySaver(), ledger=Ledger(), gateway=gateway)

    checks: dict[str, bool] = {}

    print("\n== fault handling: CNC-02")
    eam = FakeEAM()
    out = run(runtime(build_fault_workflow(eam, kb)), "f1",
              {"equipment_code": "CNC-02", "symptom": "主轴发烫，一直报 AL-2041，已经影响生产"}, QUALITY)
    checks["fault: manual searched"] = "search_manuals" in out["_tools"]
    checks["fault: one repair request filed"] = len(eam.requests) == 1
    checks["fault: reply states the real request number"] = "RR-1001" in out["reply"]
    checks["fault: at least one step cited"] = any(s.get("citation") for s in out["advice"]["steps"])

    flows = build_quality_workflows(kb)
    question = "输出齿轮轴 GS-2205 硬度不足是什么原因？采取了哪些措施？"
    print("\n== quality analysis (quality engineer)")
    out = run(runtime(flows["quality-analysis"]), "q1", {"question": question}, QUALITY)
    checks["analysis: facts from the 8D report"] = any(f["source"].startswith("quality/") for f in out["facts"])
    checks["analysis: thermocouple drift found"] = "热电偶" in out["reply"]
    print("\n== quality analysis (production operator)")
    out = run(runtime(flows["quality-analysis"]), "q2", {"question": question}, OPERATOR)
    checks["analysis: no 8D facts without access"] = not any(f["source"].startswith("quality/") for f in out["facts"])

    print("\n== 8D draft")
    out = run(runtime(flows["8d-draft"]), "d1",
              {"issue": "QR-2026-031 输出齿轮轴感应淬火硬度不足", "part_no": "GS-2205"}, QUALITY)
    checks["8D: draft produced"] = bool(out.get("draft"))
    checks["8D: evaluator passed it"] = bool(out.get("passed"))
    print(f"  issues per round: {out.get('issues_per_round')}")

    print()
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
