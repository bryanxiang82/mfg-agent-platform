"""Tool contract: what a tool does to the outside world decides how the runtime treats it.

  side_effect="read"   may be retried and replayed freely
  side_effect="write"  needs human approval by default, runs at most once per
                       tool call (see ledger.py), and is never retried unless
                       the tool is idempotent

A write tool that declares an `idempotency_key` parameter receives a key that
is stable for one tool call. Passing it to the business system (as an
Idempotency-Key header, a unique request number, ...) lets that system drop
duplicates, which is the only way to make a write safe to retry after a crash.
The parameter is filled in by the runtime and hidden from the model.

Likewise, a tool that declares a `principal` parameter receives the
identity.Principal the conversation runs on behalf of, for access checks.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, ValidationError, create_model

IDEMPOTENCY_PARAM = "idempotency_key"
PRINCIPAL_PARAM = "principal"
INJECTED_PARAMS = frozenset({IDEMPOTENCY_PARAM, PRINCIPAL_PARAM})


@dataclass
class ToolDef:
    """A tool the runtime can call.

    Parameters are described either by a pydantic model (Python tools, which
    are validated here) or by a ready-made JSON Schema (e.g. from an MCP
    server, which validates its own input).
    """

    name: str
    description: str
    func: Callable[..., Any]
    args_model: type[BaseModel] | None = None
    input_schema: dict | None = None
    # Parameters the runtime fills in (IDEMPOTENCY_PARAM, PRINCIPAL_PARAM);
    # hidden from the model and dropped if the model sends them.
    injected: frozenset[str] = frozenset()
    side_effect: Literal["read", "write"] = "read"
    requires_approval: bool = False
    # Retrying with the same idempotency key cannot cause a duplicate write.
    idempotent: bool = False
    # Results carry outside text (documents, web pages, other systems).
    untrusted_output: bool = False
    timeout_s: float = 30.0
    retries: int = 0
    # When and how to use the tool, added to the system prompt.
    guidance: str = ""
    # For write tools: regexes matching a reply that says the action was done,
    # checked by the output guard (guards.py).
    claim_patterns: tuple[str, ...] = ()
    tags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def accepts_idempotency_key(self) -> bool:
        return IDEMPOTENCY_PARAM in self.injected

    @property
    def accepts_principal(self) -> bool:
        return PRINCIPAL_PARAM in self.injected

    @property
    def retryable(self) -> bool:
        return self.side_effect == "read" or self.idempotent

    def parameters(self) -> dict:
        if self.args_model is not None:
            return self.args_model.model_json_schema()
        schema = dict(self.input_schema or {"type": "object", "properties": {}})
        schema["properties"] = {k: v for k, v in schema.get("properties", {}).items() if k not in self.injected}
        if "required" in schema:
            schema["required"] = [r for r in schema["required"] if r not in self.injected]
        return schema

    def schema(self) -> dict:
        """OpenAI function-calling schema."""
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters()},
        }

    def validate(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.args_model is not None:
            return self.args_model.model_validate(args).model_dump()
        args = {k: v for k, v in args.items() if k not in self.injected}
        missing = [r for r in self.parameters().get("required", []) if r not in args]
        if missing:
            raise ValidationError.from_exception_data(
                self.name, [{"type": "missing", "loc": (m,), "input": args} for m in missing]
            )
        return args


def make_tool(
    func: Callable[..., Any],
    description: str,
    *,
    name: str | None = None,
    side_effect: Literal["read", "write"] = "read",
    requires_approval: bool | None = None,
    idempotent: bool = False,
    untrusted_output: bool = False,
    timeout_s: float = 30.0,
    retries: int = 0,
    guidance: str = "",
    param_descriptions: dict[str, str] | None = None,
    claim_patterns: tuple[str, ...] = (),
) -> ToolDef:
    """Build a ToolDef from a typed Python function.

    Write tools require approval unless requires_approval=False is passed.
    """
    descriptions = param_descriptions or {}
    params = inspect.signature(func).parameters
    fields: dict[str, Any] = {}
    for pname, p in params.items():
        if pname in INJECTED_PARAMS:
            continue
        annotation = p.annotation if p.annotation is not inspect.Parameter.empty else str
        default = ... if p.default is inspect.Parameter.empty else p.default
        fields[pname] = (annotation, Field(default, description=descriptions.get(pname)))
    tool_name = name or func.__name__
    args_model = create_model(f"{tool_name}_args", **fields)
    injected = INJECTED_PARAMS & set(params)
    if idempotent and side_effect == "write" and IDEMPOTENCY_PARAM not in injected:
        raise ValueError(f"idempotent write tool {tool_name!r} must accept {IDEMPOTENCY_PARAM!r}")
    return ToolDef(
        name=tool_name,
        description=description,
        func=func,
        args_model=args_model,
        injected=frozenset(injected),
        side_effect=side_effect,
        requires_approval=(side_effect == "write") if requires_approval is None else requires_approval,
        idempotent=idempotent,
        untrusted_output=untrusted_output,
        timeout_s=timeout_s,
        retries=retries,
        guidance=guidance,
        claim_patterns=tuple(claim_patterns),
    )


def tool(description: str, **options: Any) -> Callable[[Callable[..., Any]], ToolDef]:
    """Decorator form of make_tool: the decorated name becomes the ToolDef."""

    def decorator(func: Callable[..., Any]) -> ToolDef:
        return make_tool(func, description, **options)

    return decorator


class ToolRegistry:
    def __init__(self, tools: list[ToolDef] | None = None) -> None:
        self._tools: dict[str, ToolDef] = {}
        for t in tools or []:
            self.register(t)

    def register(self, tool_def: ToolDef) -> None:
        if tool_def.name in self._tools:
            raise ValueError(f"duplicate tool name {tool_def.name!r}")
        self._tools[tool_def.name] = tool_def

    def get(self, name: str) -> ToolDef | None:
        return self._tools.get(name)

    def __iter__(self):
        return iter(self._tools.values())

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    def guidance(self) -> list[str]:
        return list(dict.fromkeys(t.guidance for t in self._tools.values() if t.guidance))


def error_result(message: str, **extra: Any) -> str:
    return json.dumps({"error": message, **extra}, ensure_ascii=False)


def format_validation_error(exc: ValidationError) -> str:
    problems = [f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in exc.errors()]
    return error_result("invalid arguments", details=problems)
