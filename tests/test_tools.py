from __future__ import annotations

import json
from typing import Literal

import pytest
from pydantic import ValidationError

from mfg_agent_platform.tools import ToolRegistry, format_validation_error, make_tool


def create_order(item: str, qty: int, mode: Literal["fast", "slow"] = "slow", idempotency_key: str = "") -> str:
    return "ok"


def test_schema_comes_from_type_hints_and_hides_idempotency_key():
    t = make_tool(create_order, "Create an order", side_effect="write", idempotent=True,
                  param_descriptions={"qty": "how many"})
    params = t.schema()["function"]["parameters"]
    assert set(params["properties"]) == {"item", "qty", "mode"}
    assert params["required"] == ["item", "qty"]
    assert params["properties"]["qty"]["type"] == "integer"
    assert params["properties"]["qty"]["description"] == "how many"
    assert params["properties"]["mode"]["enum"] == ["fast", "slow"]


def test_write_tools_need_approval_by_default():
    assert make_tool(create_order, "w", side_effect="write").requires_approval
    assert not make_tool(create_order, "w", side_effect="write", requires_approval=False).requires_approval
    assert not make_tool(create_order, "r").requires_approval


def test_idempotent_write_must_accept_a_key():
    def no_key(item: str) -> str:
        return item

    with pytest.raises(ValueError, match="idempotency_key"):
        make_tool(no_key, "w", side_effect="write", idempotent=True)


def test_only_reads_and_idempotent_writes_are_retryable():
    assert make_tool(create_order, "r").retryable
    assert make_tool(create_order, "w", side_effect="write", idempotent=True).retryable
    assert not make_tool(create_order, "w", side_effect="write").retryable


def test_validation_coerces_and_reports_errors():
    t = make_tool(create_order, "w")
    assert t.validate({"item": "bolt", "qty": "3"})["qty"] == 3
    with pytest.raises(ValidationError) as exc:
        t.validate({"item": "bolt", "qty": "many"})
    assert "qty" in json.loads(format_validation_error(exc.value))["details"][0]


def test_registry_rejects_duplicate_names():
    t = make_tool(create_order, "w")
    with pytest.raises(ValueError, match="duplicate"):
        ToolRegistry([t, t])
