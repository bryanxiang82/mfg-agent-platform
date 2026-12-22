"""Per agent version: completion rate, tool errors, latency, tokens and cost of recorded runs.

python -m scripts.metrics_report [--agent NAME] [--days 7]
"""

from __future__ import annotations

import argparse
import sys
import time

from mfg_agent_platform.config import get_settings
from mfg_agent_platform.telemetry import RunStore


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent")
    parser.add_argument("--days", type=float, default=7)
    args = parser.parse_args()

    summary = RunStore(get_settings().metrics_db).summary(args.agent, time.time() - args.days * 86400)
    if not summary:
        print("no runs recorded")
        return 0
    header = f"{'agent@version':<32}{'runs':>6}{'done':>7}{'tool err':>9}{'p50 s':>8}{'p95 s':>8}" \
             f"{'in tok':>8}{'out tok':>8}{'cost':>9}{'inject':>7}{'guard':>7}"
    print(header)
    for key, m in sorted(summary.items()):
        print(f"{key:<32}{m['runs']:>6}{m['completion_rate']:>7.0%}{m['tool_error_rate']:>9.0%}"
              f"{m['p50_seconds']:>8.1f}{m['p95_seconds']:>8.1f}{m['avg_input_tokens']:>8.0f}"
              f"{m['avg_output_tokens']:>8.0f}{m['cost']:>9.4f}{m['injection_flags']:>7}"
              f"{m['guard_interventions']:>7}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
