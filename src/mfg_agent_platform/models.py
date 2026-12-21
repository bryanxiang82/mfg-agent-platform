"""Model gateway: agents name a profile, the gateway builds the chat model.

Every profile is an OpenAI-compatible endpoint, so moving from Ollama on a
laptop to vLLM or a LiteLLM proxy in production is a configuration change.
The gateway also enforces data residency: an agent that handles confidential
data cannot be given a cloud model.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from .config import ModelProfile, Settings, get_settings

DataClass = Literal["public", "internal", "confidential"]


class ModelPolicyError(ValueError):
    pass


class ModelGateway:
    def __init__(self, settings: Settings | None = None):
        settings = settings or get_settings()
        self.profiles: dict[str, ModelProfile] = dict(settings.models)
        self.default = settings.default_model

    def profile(self, name: str | None = None) -> ModelProfile:
        name = name or self.default
        if name not in self.profiles:
            raise ModelPolicyError(f"unknown model profile {name!r}; known: {sorted(self.profiles)}")
        return self.profiles[name]

    def check(self, name: str | None, data_class: DataClass) -> ModelProfile:
        profile = self.profile(name)
        if data_class == "confidential" and profile.location != "local":
            raise ModelPolicyError(
                f"profile {name or self.default!r} is a {profile.location} model; "
                "confidential data may only use local models"
            )
        return profile

    def chat_model(self, name: str | None = None, data_class: DataClass = "internal") -> BaseChatModel:
        p = self.check(name, data_class)
        return ChatOpenAI(
            base_url=p.base_url,
            model=p.model,
            api_key=p.api_key,
            temperature=p.temperature,
            timeout=p.timeout_s,
            max_retries=p.max_retries,
            # Token usage while streaming; without it, usage is missing from streamed replies.
            stream_usage=True,
        )
