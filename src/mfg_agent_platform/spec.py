"""AgentSpec: what a business team provides to publish an agent on the platform."""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import DataClass
from .tools import ToolDef


@dataclass
class AgentSpec:
    name: str
    system_prompt: str
    tools: list[ToolDef] = field(default_factory=list)
    description: str = ""
    # Model profile from the gateway; None uses the platform default.
    model_profile: str | None = None
    # The most sensitive data the agent sees; "confidential" pins it to local models.
    data_class: DataClass = "internal"
    max_tool_rounds: int = 10
    version: str = "0.1.0"
