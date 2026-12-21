"""Builds the runtime and knowledge bases from settings."""

from __future__ import annotations

import os
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from .config import Settings, get_settings
from .ledger import Ledger
from .models import ModelGateway
from .rag import HttpReranker, KnowledgeBase, OpenAICompatibleEmbedder
from .runtime import AgentRuntime
from .spec import AgentSpec
from .telemetry import RunStore, configure_tracing


def sqlite_checkpointer(path: str) -> SqliteSaver:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


def build_knowledge_base(name: str, settings: Settings | None = None) -> KnowledgeBase:
    settings = settings or get_settings()
    reranker = None
    if settings.reranker:
        r = settings.reranker
        reranker = HttpReranker(r.base_url, r.model, r.api_key)
    return KnowledgeBase(settings.knowledge_db(name), OpenAICompatibleEmbedder(settings.embeddings),
                         reranker=reranker)


def build_runtime(spec: AgentSpec, settings: Settings | None = None) -> AgentRuntime:
    settings = settings or get_settings()
    configure_tracing(settings.otlp_endpoint, settings.otlp_headers)
    return AgentRuntime(
        spec,
        checkpointer=sqlite_checkpointer(settings.checkpoint_db),
        ledger=Ledger(settings.ledger_db),
        gateway=ModelGateway(settings),
        runs=RunStore(settings.metrics_db),
    )
