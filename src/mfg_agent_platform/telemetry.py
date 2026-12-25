"""Observability: traces for each run, and per-run metrics for reporting.

Traces (OpenTelemetry): one span per run ("invoke_agent"), with child spans
for each model call ("chat") and tool call ("execute_tool"). Attribute names
follow the OpenTelemetry GenAI semantic conventions (gen_ai.*), which
Langfuse and other backends map to their views. Without an OTLP endpoint
configured, spans go nowhere and cost almost nothing.

Metrics (RunStore): every run, meaning one user message or one approval
decision up to the next pause or answer, is saved with its duration, token
use, tool calls and errors, outcome and cost. summary() turns them into the
numbers to watch per agent version: completion rate, tool error rate,
latency percentiles, tokens and cost per run.
"""

from __future__ import annotations

import contextvars
import json
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from opentelemetry import trace

tracer = trace.get_tracer("mfg_agent_platform")

Outcome = Literal["answered", "approval_required", "max_rounds", "error"]
_configured = False
_configure_lock = threading.Lock()


def configure_tracing(endpoint: str, headers: dict[str, str] | None = None, service: str = "mfg-agent-platform"):
    """Export spans over OTLP/HTTP. Call once per process; later calls are ignored."""
    global _configured
    if not endpoint:
        return
    with _configure_lock:
        if _configured:
            return
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(resource=Resource.create({"service.name": service}))
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, headers=headers or {})))
        trace.set_tracer_provider(provider)
        _configured = True


@dataclass
class ToolCallStat:
    name: str
    status: Literal["ok", "error", "rejected"]
    seconds: float


@dataclass
class RunStats:
    agent: str
    version: str
    thread_id: str
    user: str
    kind: Literal["message", "resume", "start", "continue"]
    model: str = ""
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started: float = field(default_factory=time.time)
    seconds: float = 0.0
    llm_calls: int = 0
    llm_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    tools: list[ToolCallStat] = field(default_factory=list)
    injection_flags: int = 0
    # Replies the output guard sent back for correction or replaced.
    guard_interventions: int = 0
    outcome: Outcome = "answered"
    error: str = ""
    cost: float = 0.0

    def record_llm(self, seconds: float, input_tokens: int, output_tokens: int) -> None:
        self.llm_calls += 1
        self.llm_seconds += seconds
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens

    @property
    def tool_errors(self) -> int:
        return sum(t.status == "error" for t in self.tools)


current_run: contextvars.ContextVar[RunStats | None] = contextvars.ContextVar("current_run", default=None)
# The run's span, the parent of model, tool and step spans. Passed explicitly
# rather than made current, because a run is a generator that yields to its caller.
run_span: contextvars.ContextVar[trace.Span | None] = contextvars.ContextVar("run_span", default=None)


def run_context():
    span = run_span.get()
    return trace.set_span_in_context(span) if span is not None else None

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, agent TEXT NOT NULL, version TEXT NOT NULL, thread_id TEXT NOT NULL,
    user TEXT NOT NULL, kind TEXT NOT NULL, model TEXT NOT NULL, started REAL NOT NULL,
    seconds REAL NOT NULL, llm_calls INTEGER NOT NULL, llm_seconds REAL NOT NULL,
    input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, tool_calls INTEGER NOT NULL,
    tool_errors INTEGER NOT NULL, injection_flags INTEGER NOT NULL, outcome TEXT NOT NULL,
    error TEXT NOT NULL, cost REAL NOT NULL, tools TEXT NOT NULL,
    guard_interventions INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS runs_agent ON runs (agent, version, started);
"""
# Columns added after the first version, for databases created before them.
_MIGRATIONS = ["ALTER TABLE runs ADD COLUMN guard_interventions INTEGER NOT NULL DEFAULT 0"]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


class RunStore:
    def __init__(self, path: str = ":memory:"):
        if path != ":memory:":
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.executescript(_SCHEMA)
        columns = {row[1] for row in self._db.execute("PRAGMA table_info(runs)")}
        for statement in _MIGRATIONS:
            if statement.split("ADD COLUMN ")[1].split()[0] not in columns:
                self._db.execute(statement)
        self._lock = threading.Lock()

    def save(self, s: RunStats) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO runs (run_id, agent, version, thread_id, user, kind, model, started, "
                "seconds, llm_calls, llm_seconds, input_tokens, output_tokens, tool_calls, tool_errors, "
                "injection_flags, outcome, error, cost, tools, guard_interventions) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (s.run_id, s.agent, s.version, s.thread_id, s.user, s.kind, s.model, s.started, s.seconds,
                 s.llm_calls, s.llm_seconds, s.input_tokens, s.output_tokens, len(s.tools), s.tool_errors,
                 s.injection_flags, s.outcome, s.error, s.cost, json.dumps([asdict(t) for t in s.tools]),
                 s.guard_interventions),
            )

    def runs(self, agent: str | None = None, since: float = 0.0) -> list[dict[str, Any]]:
        query = "SELECT * FROM runs WHERE started >= ?" + (" AND agent = ?" if agent else "") + " ORDER BY started"
        with self._lock:
            cur = self._db.execute(query, (since, agent) if agent else (since,))
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def summary(self, agent: str | None = None, since: float = 0.0) -> dict[str, dict[str, Any]]:
        """Per agent and version. A run is completed when it answered or paused for approval."""
        groups: dict[str, list[dict]] = {}
        for r in self.runs(agent, since):
            groups.setdefault(f"{r['agent']}@{r['version']}", []).append(r)
        out = {}
        for key, rs in groups.items():
            n = len(rs)
            tool_calls = sum(r["tool_calls"] for r in rs)
            seconds = [r["seconds"] for r in rs]
            out[key] = {
                "runs": n,
                "completion_rate": sum(r["outcome"] in ("answered", "approval_required") for r in rs) / n,
                "errors": sum(r["outcome"] == "error" for r in rs),
                "max_rounds": sum(r["outcome"] == "max_rounds" for r in rs),
                "tool_error_rate": (sum(r["tool_errors"] for r in rs) / tool_calls) if tool_calls else 0.0,
                "p50_seconds": _percentile(seconds, 0.5),
                "p95_seconds": _percentile(seconds, 0.95),
                "avg_input_tokens": sum(r["input_tokens"] for r in rs) / n,
                "avg_output_tokens": sum(r["output_tokens"] for r in rs) / n,
                "avg_llm_calls": sum(r["llm_calls"] for r in rs) / n,
                "cost": sum(r["cost"] for r in rs),
                "cost_per_run": sum(r["cost"] for r in rs) / n,
                "injection_flags": sum(r["injection_flags"] for r in rs),
                "guard_interventions": sum(r["guard_interventions"] for r in rs),
            }
        return out
