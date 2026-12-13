"""The voice agent: an agentic LLM loop with streaming text and tool calls.

`stream_reply` yields speakable text the moment the model produces it. When the
model calls tools, we execute them (with guardrails), feed results back, and loop
until the model produces a final spoken answer.

History convention: assistant messages that carry tool_calls are stored with
content=None. All text actually SPOKEN in a response is appended by the
orchestrator as one assistant message (truncated if the caller interrupted).
This keeps the model's memory equal to what the caller heard.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass

from vaanidesk.agent.handoff import TOOLS as CONTROL_TOOLS
from vaanidesk.agent.prompts import PromptBuilder
from vaanidesk.agent.tools import availability, booking, knowledge
from vaanidesk.agent.tools.registry import ToolContext, ToolRegistry
from vaanidesk.llm.client import LLMClient, TextDelta, ToolCallRequest, Usage
from vaanidesk.llm.context import ConversationContext
from vaanidesk.utils.clock import mono_ms

log = logging.getLogger(__name__)


@dataclass(slots=True)
class ToolStarted:
    names: list[str]


@dataclass(slots=True)
class ToolFinished:
    name: str
    ok: bool
    ms: float


@dataclass(slots=True)
class ControlAction:
    kind: str  # "end_call" | "transfer"
    reason: str = ""


@dataclass(slots=True)
class LLMFirstToken:
    ts: float


AgentEvent = TextDelta | ToolStarted | ToolFinished | ControlAction | Usage | LLMFirstToken

FALLBACK_TEXT = "Sorry, I'm having trouble right now. Let me connect you to the front desk."


def default_registry() -> ToolRegistry:
    return ToolRegistry([availability.TOOL, *booking.TOOLS, knowledge.TOOL, *CONTROL_TOOLS])


class VoiceAgent:
    def __init__(self, llm: LLMClient, registry: ToolRegistry, tool_ctx: ToolContext,
                 prompts: PromptBuilder, max_tool_rounds: int = 4):
        self.llm = llm
        self.registry = registry
        self.ctx = tool_ctx
        self.prompts = prompts
        self.max_tool_rounds = max_tool_rounds
        self.usage = Usage(0, 0)

    async def stream_reply(self, history: ConversationContext) -> AsyncIterator[AgentEvent]:
        self.ctx.last_user_text = history.last_user_text
        first_token_sent = False
        for _round in range(self.max_tool_rounds + 1):
            system = {"role": "system", "content": self.prompts.build(self.ctx.caller_phone)}
            tool_calls: list[ToolCallRequest] = []
            try:
                async for ev in self.llm.stream_chat([system, *history.window()], self.registry.schemas()):
                    if isinstance(ev, TextDelta):
                        if not first_token_sent:
                            first_token_sent = True
                            yield LLMFirstToken(ts=mono_ms())
                        yield ev
                    elif isinstance(ev, ToolCallRequest):
                        tool_calls.append(ev)
                    elif isinstance(ev, Usage):
                        self.usage = Usage(self.usage.prompt_tokens + ev.prompt_tokens,
                                           self.usage.completion_tokens + ev.completion_tokens)
                        yield ev
            except Exception as e:
                log.exception("LLM call failed: %s", getattr(e, "body", None) or getattr(e, "message", e))
                yield TextDelta(FALLBACK_TEXT)
                yield ControlAction("transfer", "llm_error")
                return

            if not tool_calls:
                return

            if not first_token_sent:
                first_token_sent = True
                yield LLMFirstToken(ts=mono_ms())
            history.messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {**tc.extra, "id": tc.id, "type": "function",
                        "function": {**tc.function_extra, "name": tc.name, "arguments": tc.arguments}}
                    for tc in tool_calls
                ],
            })
            yield ToolStarted([tc.name for tc in tool_calls])
            for tc in tool_calls:
                t0 = mono_ms()
                result = await self.registry.execute(self.ctx, tc.name, tc.arguments)
                history.messages.append({"role": "tool", "tool_call_id": tc.id, "content": result.to_message()})
                yield ToolFinished(tc.name, result.ok, mono_ms() - t0)
                if result.control:
                    yield ControlAction(result.control, str(result.content.get("reason", "")))

        log.warning("max tool rounds exceeded")
        yield TextDelta(FALLBACK_TEXT)
        yield ControlAction("transfer", "max_tool_rounds")
