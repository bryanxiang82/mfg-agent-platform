from __future__ import annotations

import pytest

from mfg_agent_platform.config import ModelProfile, Settings
from mfg_agent_platform.models import ModelGateway, ModelPolicyError


def gateway() -> ModelGateway:
    return ModelGateway(Settings(models={
        "local": ModelProfile(base_url="http://vllm:8000/v1", model="qwen"),
        "cloud": ModelProfile(base_url="https://api.example.com/v1", model="big", location="cloud"),
    }))


def test_confidential_agents_cannot_use_cloud_models():
    with pytest.raises(ModelPolicyError, match="confidential"):
        gateway().chat_model("cloud", "confidential")


def test_local_and_internal_profiles_build_a_model():
    assert gateway().chat_model("local", "confidential").model_name == "qwen"
    assert gateway().chat_model("cloud", "internal").model_name == "big"


def test_unknown_profile_is_an_error():
    with pytest.raises(ModelPolicyError, match="unknown"):
        gateway().profile("missing")


def test_profiles_load_from_environment(monkeypatch):
    monkeypatch.setenv("MAP_MODELS", '{"gpu": {"base_url": "http://gpu/v1", "model": "qwen3-32b"}}')
    monkeypatch.setenv("MAP_DEFAULT_MODEL", "gpu")
    assert ModelGateway(Settings()).profile().model == "qwen3-32b"
