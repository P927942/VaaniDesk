"""Tool registry: JSON-schema definitions for the LLM + validated, guarded dispatch."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from vaanidesk.agent.guardrails import check_confirmation
from vaanidesk.business import BusinessProfile
from vaanidesk.db.repository import AppointmentRepository
from vaanidesk.utils.clock import Clock

log = logging.getLogger(__name__)


@dataclass
class ToolContext:
    business: BusinessProfile
    repo: AppointmentRepository
    clock: Clock
    retriever: Any = None  # rag.retriever.Retriever | None
    caller_phone: str = ""
    call_id: str = ""
    last_user_text: Callable[[], str] = lambda: ""
    tool_log: list[dict] = field(default_factory=list)


@dataclass
class ToolResult:
    content: dict
    ok: bool = True
    control: str | None = None  # "end_call" | "transfer"

    def to_message(self) -> str:
        return json.dumps(self.content, ensure_ascii=False, default=str)


Handler = Callable[[ToolContext, dict], Awaitable[ToolResult]]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Handler

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


class ToolRegistry:
    def __init__(self, tools: list[Tool]):
        self.tools = {t.name: t for t in tools}

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    async def execute(self, ctx: ToolContext, name: str, raw_args: str) -> ToolResult:
        t0 = time.perf_counter()
        tool = self.tools.get(name)
        if tool is None:
            result = ToolResult({"error": f"unknown tool {name}"}, ok=False)
        else:
            try:
                args = json.loads(raw_args or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be an object")
            except (json.JSONDecodeError, ValueError) as e:
                result = ToolResult({"error": f"invalid JSON arguments: {e}"}, ok=False)
            else:
                guard = check_confirmation(name, args, ctx.last_user_text())
                if guard:
                    result = ToolResult({"error": guard}, ok=False)
                else:
                    try:
                        result = await tool.handler(ctx, args)
                    except Exception as e:  # never crash the call because of a tool
                        log.exception("tool %s failed", name)
                        result = ToolResult({"error": f"tool failed: {type(e).__name__}"}, ok=False)
        ms = (time.perf_counter() - t0) * 1000
        ctx.tool_log.append({"name": name, "args": raw_args, "ok": result.ok, "ms": round(ms, 1),
                             "result": result.content})
        return result
