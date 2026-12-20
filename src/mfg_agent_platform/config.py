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


def _default_models() -> dict[str, ModelProfile]:
    return {"local": ModelProfile(base_url="http://127.0.0.1:11434/v1", model="qwen3:8b")}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MAP_", env_file=".env", extra="ignore")

    models: dict[str, ModelProfile] = _default_models()
    default_model: str = "local"
    data_dir: str = "data"

    @property
    def checkpoint_db(self) -> str:
        return os.path.join(self.data_dir, "checkpoints.db")

    @property
    def ledger_db(self) -> str:
        return os.path.join(self.data_dir, "ledger.db")


@lru_cache
def get_settings() -> Settings:
    return Settings()
