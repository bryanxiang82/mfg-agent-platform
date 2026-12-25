"""Governed tool execution, shared by the agent runtime and the workflow runtime.

  read tools   validated, run with a timeout, retried with exponential backoff
  write tools  run at most once per call key through the ledger; retried only
               if idempotent; a timeout or an interrupted attempt is recorded
               as "unknown" for a person to reconcile (see ledger.py)

Results are strings: the tool's output, or a JSON {"error": ...} the caller
can show to the model.
"""

from __future__ import annotations

import concurrent.futures
import json
import time

from pydantic import ValidationError

from .identity import Principal
from .ledger import Ledger, execution_key
from .tools import IDEMPOTENCY_PARAM, PRINCIPAL_PARAM, ToolDef, ToolRegistry, error_result, format_validation_error


class ToolTimeout(Exception):
    pass


def failed(result: str) -> bool:
    return result.startswith('{"error"')


class ToolExecutor:
    def __init__(self, tools: ToolRegistry, ledger: Ledger, retry_backoff_s: float = 0.5, max_workers: int = 8):
        self.tools = tools
        self.ledger = ledger
        self.retry_backoff_s = retry_backoff_s
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="tool")

    def execute(self, call: dict, thread_id: str, actor: str, principal: Principal | None = None) -> str:
        """call: {"name", "args", "id"}; the id makes the ledger key of a write."""
        tool_def = self.tools.get(call["name"])
        if tool_def is None:
            return error_result(f"unknown tool: {call['name']}")
        try:
            args = tool_def.validate(call["args"])
        except ValidationError as exc:
            return format_validation_error(exc)
        principal = principal or Principal(actor)
        if tool_def.side_effect == "read":
            return self._call_with_retries(tool_def, self._with_principal(tool_def, args, principal))
        return self._execute_write(tool_def, args, call["id"], thread_id, actor, principal)

    @staticmethod
    def _with_principal(tool_def: ToolDef, args: dict, principal: Principal) -> dict:
        return {**args, PRINCIPAL_PARAM: principal} if tool_def.accepts_principal else args

    def _execute_write(self, tool_def: ToolDef, args: dict, call_id: str, thread_id: str, actor: str,
                       principal: Principal) -> str:
        key = execution_key(thread_id, call_id)
        previous = self.ledger.get(key)
        if previous and previous.status in ("succeeded", "failed", "unknown"):
            return previous.result or ""
        if previous and not tool_def.idempotent:
            result = error_result(
                "outcome unknown: the previous attempt was interrupted; "
                "a person must check the target system before trying again",
                tool=tool_def.name,
            )
            self.ledger.finish(key, "unknown", result)
            self.ledger.audit(thread_id, actor, "write_unknown", tool=tool_def.name, key=key, args=args)
            return result

        if tool_def.accepts_idempotency_key:
            args = {**args, IDEMPOTENCY_PARAM: key}
        self.ledger.start(key, thread_id, call_id, tool_def.name, args, actor)
        try:
            result = self._call_with_retries(tool_def, self._with_principal(tool_def, args, principal),
                                             raise_errors=True)
        except ToolTimeout:
            # A timed-out call may still complete in the background.
            result = error_result(
                f"{tool_def.name} timed out after {tool_def.timeout_s} s; outcome unknown, "
                "do not retry until a person has checked the target system",
            )
            self.ledger.finish(key, "unknown", result)
            self.ledger.audit(thread_id, actor, "write_unknown", tool=tool_def.name, key=key, args=args)
            return result
        except Exception as exc:
            result = error_result(str(exc), tool=tool_def.name)
            self.ledger.finish(key, "failed", result)
            self.ledger.audit(thread_id, actor, "write_failed", tool=tool_def.name, key=key, args=args)
            return result
        self.ledger.finish(key, "succeeded", result)
        self.ledger.audit(thread_id, actor, "write_succeeded", tool=tool_def.name, key=key, args=args)
        return result

    def _call_with_retries(self, tool_def: ToolDef, args: dict, raise_errors: bool = False) -> str:
        attempts = 1 + (tool_def.retries if tool_def.retryable else 0)
        for attempt in range(attempts):
            try:
                return self._call_once(tool_def, args)
            except Exception as exc:
                if attempt + 1 < attempts:
                    time.sleep(self.retry_backoff_s * 2 ** attempt)
                    continue
                if raise_errors:
                    raise
                if isinstance(exc, ToolTimeout):
                    return error_result(f"{tool_def.name} timed out after {tool_def.timeout_s} s")
                return error_result(str(exc), tool=tool_def.name)
        raise AssertionError("unreachable")

    def _call_once(self, tool_def: ToolDef, args: dict) -> str:
        future = self._pool.submit(tool_def.func, **args)
        try:
            result = future.result(timeout=tool_def.timeout_s)
        except concurrent.futures.TimeoutError:
            raise ToolTimeout(tool_def.name) from None
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
