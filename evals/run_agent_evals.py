"""End-to-end regression evaluation of the knowledge and maintenance assistants.

python -m evals.run_agent_evals [--repeat 1] [--no-judge] [--judge-model PROFILE] [--update-baseline]

Runs every case in evals/agent_cases.json on the real model, applies the
standard checks (evaluation.py) plus the EAM checks (repair_requests,
shift_notes: rows the case must leave in the system), and reports:

  task success rate   cases where every check passed
  check failures      how often each kind of check failed
  latency, tokens, tool error rate and cost, from the run metrics

The result is compared with evals/baseline_agent.json. The evaluation fails
(exit 1) if a critical case fails, or the success rate drops more than
--tolerance below the baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from apps.knowledge.agent import build_spec as knowledge_spec
from apps.maintenance.agent import build_spec as maintenance_spec, default_skills
from apps.maintenance.eam import FakeEAM
from mfg_agent_platform.config import get_settings
from mfg_agent_platform.evaluation import Case, Judge, check_case, run_conversation
from mfg_agent_platform.ledger import Ledger
from mfg_agent_platform.models import ModelGateway
from mfg_agent_platform.rag import KnowledgeBase, OpenAICompatibleEmbedder
from mfg_agent_platform.runtime import AgentRuntime
from mfg_agent_platform.telemetry import RunStore

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "evals" / "agent_cases.json"
BASELINE = ROOT / "evals" / "baseline_agent.json"


def eam_failures(case: Case, eam: FakeEAM) -> dict[str, str]:
    failures = {}
    for key, actual in (("repair_requests", len(eam.requests)), ("shift_notes", len(eam.shift_notes))):
        if key in case.checks and actual != case.checks[key]:
            failures[key] = f"expected {case.checks[key]}, found {actual}"
    return failures


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--no-judge", action="store_true", help="skip the faithfulness judge")
    parser.add_argument("--judge-model", help="model profile for the judge (default: the default profile)")
    parser.add_argument("--only", help="comma-separated case ids")
    parser.add_argument("--tolerance", type=float, default=0.1)
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    workdir = Path(tempfile.mkdtemp(prefix="map-eval-"))
    kb = KnowledgeBase(str(workdir / "kb.db"), OpenAICompatibleEmbedder(settings.embeddings))
    kb.ingest_dir(ROOT / "kb")
    gateway = ModelGateway(settings)
    runs = RunStore(str(workdir / "metrics.db"))
    judge = None if args.no_judge else Judge(gateway.chat_model(args.judge_model))
    skills = default_skills()

    cases = [Case.from_dict(d) for d in json.loads(CASES.read_text(encoding="utf-8"))]
    if args.only:
        cases = [c for c in cases if c.id in args.only.split(",")]

    results = []
    started = time.perf_counter()
    for case in cases:
        for n in range(args.repeat):
            eam = FakeEAM()
            if target := case.setup.get("open_request"):
                eam.create_request(target, "主轴温度偏高", "normal", "earlier-shift", f"setup-{case.id}")
            spec = knowledge_spec(kb) if case.agent == "knowledge" else maintenance_spec(eam, kb, skills)
            runtime = AgentRuntime(spec, checkpointer=InMemorySaver(), ledger=Ledger(), gateway=gateway, runs=runs)
            t = run_conversation(runtime, case)
            failures = {**check_case(case, t, judge), **eam_failures(case, eam)}
            judge_error = failures.pop("judge_error", None)
            results.append({"case": case.id, "agent": case.agent, "critical": case.critical, "passed": not failures,
                            "judge_error": bool(judge_error),
                            "failures": failures, "tools": t.tools, "reply": t.reply, "seconds": t.seconds,
                            "input_tokens": sum(r["input_tokens"] for r in t.runs),
                            "output_tokens": sum(r["output_tokens"] for r in t.runs)})
            mark = "PASS" if not failures else "FAIL"
            note = "  (faithfulness not judged: judge error)" if judge_error else ""
            print(f"{mark}  {case.id:<22} {t.seconds:5.1f} s  tools={t.tools}{note}")
            for name, why in failures.items():
                print(f"        {name}: {why}")

    n = len(results)
    success = sum(r["passed"] for r in results) / n
    check_failures = Counter(name for r in results for name in r["failures"])
    seconds = sorted(r["seconds"] for r in results)
    summary = {
        "cases": n,
        "success_rate": round(success, 3),
        "by_agent": {a: round(sum(r["passed"] for r in results if r["agent"] == a)
                              / max(1, sum(r["agent"] == a for r in results)), 3)
                     for a in sorted({r["agent"] for r in results})},
        "check_failures": dict(check_failures),
        "judge_errors": sum(r["judge_error"] for r in results),
        "avg_seconds": round(sum(seconds) / n, 1),
        "p95_seconds": round(seconds[min(n - 1, int(0.95 * n))], 1),
        "avg_tokens": round(sum(r["input_tokens"] + r["output_tokens"] for r in results) / n),
        "runtime_metrics": runs.summary(),
        "model": gateway.profile().model,
        "judge": "off" if judge is None else (args.judge_model or gateway.default),
    }
    print(f"\ntask success rate: {success:.0%} ({sum(r['passed'] for r in results)}/{n})  by agent: {summary['by_agent']}")
    print(f"check failures: {dict(check_failures) or 'none'}   judge errors: {summary['judge_errors']}")
    print(f"latency: avg {summary['avg_seconds']} s, p95 {summary['p95_seconds']} s   "
          f"avg tokens per case: {summary['avg_tokens']}   elapsed: {time.perf_counter() - started:.0f} s")
    for key, m in summary["runtime_metrics"].items():
        print(f"{key}: runs={m['runs']} completion={m['completion_rate']:.0%} "
              f"tool errors={m['tool_error_rate']:.0%} p95={m['p95_seconds']:.1f} s cost={m['cost']:.4f} "
              f"guard interventions={m['guard_interventions']}")

    out = Path(settings.data_dir) / "agent_eval_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    critical_failed = [r["case"] for r in results if r["critical"] and not r["passed"]]
    if args.update_baseline:
        BASELINE.write_text(json.dumps({k: summary[k] for k in ("success_rate", "by_agent", "model", "judge")},
                                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"baseline updated: {BASELINE.relative_to(ROOT)}")
    elif BASELINE.exists():
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        drop = baseline["success_rate"] - success
        print(f"baseline success rate {baseline['success_rate']:.0%}, now {success:.0%}"
              + (f"  REGRESSION (more than {args.tolerance:.0%} lower)" if drop > args.tolerance else ""))
        if drop > args.tolerance:
            return 1
    if critical_failed:
        print(f"critical cases failed: {critical_failed}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
