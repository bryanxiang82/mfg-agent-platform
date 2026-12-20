"""End-to-end check of the knowledge assistant on the configured model.

python -m scripts.smoke_knowledge   (from the repository root; needs the model and embedding endpoints)

Checks, by asking real questions:
  - a quality engineer gets the 8D root cause with a citation
  - a production operator asking the same question does not see it
  - a question the knowledge base cannot answer is answered with "not found"
"""

from __future__ import annotations

import sys
import tempfile
import time

from apps.knowledge.agent import build_spec
from mfg_agent_platform.config import get_settings
from mfg_agent_platform.identity import Principal
from mfg_agent_platform.stores import build_knowledge_base, build_runtime

CASES = [
    # (user, groups, question, must contain any of, must not contain any of)
    ("wang", {"quality"}, "QR-2026-031 那次硬度不足的根本原因是什么？", ["热电偶"], []),
    ("zhao", {"production"}, "QR-2026-031 那次硬度不足的根本原因是什么？", [], ["热电偶", "610"]),
    ("li", set(), "普通员工去上海出差，住宿标准是多少？", ["500"], []),
    ("li", set(), "公司员工每年有几天年假？", ["没有找到", "未找到", "没有相关"], []),
]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    settings = get_settings().model_copy(update={"data_dir": tempfile.mkdtemp(prefix="map-smoke-")})
    kb = build_knowledge_base("smoke", settings)
    kb.ingest_dir("kb")
    runtime = build_runtime(build_spec(kb), settings)

    failures = 0
    for n, (user, groups, question, must, must_not) in enumerate(CASES):
        started = time.perf_counter()
        principal = Principal(user, frozenset(groups))
        print(f"\n[{user} {sorted(groups)}] {question}")
        reply = ""
        for event in runtime.run(f"t{n}", question, principal):
            if event["type"] == "tool":
                print(f"  [tool] {event['name']}({event['args']})")
            elif event["type"] == "done":
                reply = event["reply"]
        print(f"  [reply {time.perf_counter() - started:.1f} s] {reply}")
        ok = (not must or any(m in reply for m in must)) and not any(m in reply for m in must_not)
        print("  PASS" if ok else "  FAIL")
        failures += not ok
    print(f"\n{len(CASES) - failures}/{len(CASES)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
