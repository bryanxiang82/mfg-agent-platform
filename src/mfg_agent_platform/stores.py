"""Durable stores for the runtime: the LangGraph checkpointer and the ledger."""

from __future__ import annotations

import os
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from .config import Settings, get_settings
from .ledger import Ledger
from .models import ModelGateway
from .runtime import AgentRuntime
from .spec import AgentSpec


def sqlite_checkpointer(path: str) -> SqliteSaver:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


def build_runtime(spec: AgentSpec, settings: Settings | None = None) -> AgentRuntime:
    settings = settings or get_settings()
    return AgentRuntime(
        spec,
        checkpointer=sqlite_checkpointer(settings.checkpoint_db),
        ledger=Ledger(settings.ledger_db),
        gateway=ModelGateway(settings),
    )
