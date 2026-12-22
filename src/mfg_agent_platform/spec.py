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
    # A read tool run on every user message before the model answers, with the
    # message as its `query` argument: retrieval as a fixed step rather than a
    # choice the model may skip.
    prefetch_tool: str | None = None
    # Identifiers (regexes) a reply may only mention if a tool result or user
    # message contains them, e.g. r"RR-\d+" for repair request numbers.
    reference_patterns: list[str] = field(default_factory=list)
    # Spotlighting, detection and taint-based approval (see safety.py); off only for evaluations.
    injection_defense: bool = True
    version: str = "0.1.0"
