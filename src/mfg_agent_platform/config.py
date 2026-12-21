"""Platform settings, from environment variables (MAP_<NAME>) or a .env file.

Model profiles are JSON, e.g.
  MAP_MODELS='{"local": {"base_url": "http://vllm:8000/v1", "model": "Qwen3-32B"},
               "cloud": {"base_url": "https://...", "model": "...", "location": "cloud",
                         "api_key": "..."}}'
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelProfile(BaseModel):
    """An OpenAI-compatible endpoint: vLLM, Ollama, a LiteLLM proxy or a cloud API."""

    base_url: str
    model: str
    api_key: str = "not-needed"
    # Confidential data may only be sent to "local" endpoints.
    location: Literal["local", "cloud"] = "local"
    temperature: float = 0.0
    timeout_s: float = 120.0
    max_retries: int = 2
    # Price per million tokens (CNY), for cost reporting; for local models, an
    # amortized GPU cost if you want one.
    input_price: float = 0.0
    output_price: float = 0.0


class EmbeddingProfile(BaseModel):
    """An OpenAI-compatible /v1/embeddings endpoint."""

    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "bge-m3"
    api_key: str = "not-needed"
    # Task prefixes some models are trained with, e.g. "search_query: " for nomic-embed-text.
    query_prefix: str = ""
    document_prefix: str = ""
    batch_size: int = 32
    timeout_s: float = 60.0


class RerankerProfile(BaseModel):
    """A Cohere-style /rerank endpoint, e.g. bge-reranker-v2-m3 on vLLM."""

    base_url: str
    model: str
    api_key: str = ""


def _default_models() -> dict[str, ModelProfile]:
    return {"local": ModelProfile(base_url="http://127.0.0.1:11434/v1", model="qwen3:8b")}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MAP_", env_file=".env", extra="ignore")

    models: dict[str, ModelProfile] = _default_models()
    default_model: str = "local"
    embeddings: EmbeddingProfile = EmbeddingProfile()
    reranker: RerankerProfile | None = None
    data_dir: str = "data"
    # OpenTelemetry export, e.g. Langfuse: http://langfuse:3000/api/public/otel/v1/traces
    otlp_endpoint: str = ""
    # Headers for the exporter, e.g. {"Authorization": "Basic <base64 public:secret>"}
    otlp_headers: dict[str, str] = {}

    @property
    def checkpoint_db(self) -> str:
        return os.path.join(self.data_dir, "checkpoints.db")

    @property
    def ledger_db(self) -> str:
        return os.path.join(self.data_dir, "ledger.db")

    @property
    def metrics_db(self) -> str:
        return os.path.join(self.data_dir, "metrics.db")

    def knowledge_db(self, name: str) -> str:
        return os.path.join(self.data_dir, f"kb-{name}.db")


@lru_cache
def get_settings() -> Settings:
    return Settings()
