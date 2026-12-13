"""Streaming chat-completions client with tool calling, normalised into simple events."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from openai import AsyncOpenAI

from vaanidesk.config import LLMCfg


@dataclass(slots=True)
class TextDelta:
    text: str


@dataclass(slots=True)
class ToolCallRequest:
    id: str
    name: str
    arguments: str  # raw JSON string as produced by the model
    extra: dict = field(default_factory=dict)  # e.g. Gemini thought signatures - must be sent back
    function_extra: dict = field(default_factory=dict)


@dataclass(slots=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int


LLMEvent = TextDelta | ToolCallRequest | Usage

def _merge(dst: dict, src: dict) -> None:
    """Deep-merge streamed extra fields (later chunks win)."""
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _merge(dst[k], v)
        else:
            dst[k] = v


class LLMClient(ABC):
    @abstractmethod
    def stream_chat(self, messages: list[dict], tools: list[dict] | None = None) -> AsyncIterator[LLMEvent]:
        """Yield TextDelta as tokens arrive, then any ToolCallRequest(s), then Usage."""


class OpenAIChatClient(LLMClient):
    def __init__(self, api_key: str, cfg: LLMCfg, client: AsyncOpenAI | None = None):
        self.cfg = cfg
        self.client = client or AsyncOpenAI(api_key=api_key, base_url=cfg.base_url,
                                            timeout=cfg.request_timeout_s, max_retries=1)

    async def stream_chat(self, messages: list[dict], tools: list[dict] | None = None) -> AsyncIterator[LLMEvent]:
        kwargs: dict = {
            "model": self.cfg.chat_model,
            "messages": messages,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "stream": True,
        }
        if not self.cfg.is_gemini:  # OpenAI-only parameters
            kwargs["stream_options"] = {"include_usage": True}
        if self.cfg.reasoning_effort:
            kwargs["reasoning_effort"] = self.cfg.reasoning_effort
        if tools:
            kwargs["tools"] = tools
            if not self.cfg.is_gemini:
                kwargs["parallel_tool_calls"] = False
        stream = await self.client.chat.completions.create(**kwargs)

        calls: dict[int, dict] = {}
        usage: Usage | None = None
        try:
            async for chunk in stream:
                if chunk.usage:
                    usage = Usage(chunk.usage.prompt_tokens, chunk.usage.completion_tokens)
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    yield TextDelta(delta.content)
                for tc in delta.tool_calls or []:
                    idx = tc.index
                    if idx is None:  # some compatible providers omit the index
                        starts_new = bool(tc.id or (tc.function and tc.function.name))
                        idx = len(calls) if starts_new or not calls else max(calls)
                    slot = calls.setdefault(idx, {"id": "", "name": "", "arguments": "", "extra": {},
                        "function_extra": {}})
                    _merge(slot["extra"], getattr(tc, "model_extra", None) or {})
                    if tc.function is not None:
                        _merge(slot["function_extra"], getattr(tc.function, "model_extra", None) or {})
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function and tc.function.name:
                        slot["name"] += tc.function.name
                    if tc.function and tc.function.arguments:
                        slot["arguments"] += tc.function.arguments
        finally:
            # Closing the stream aborts the HTTP request -> no tokens billed after a barge-in.
            await stream.close()

        for n, idx in enumerate(sorted(calls)):
            c = calls[idx]
            # Some OpenAI-compatible providers omit tool-call ids; the history needs one.
            yield ToolCallRequest(id=c["id"] or f"call_{n}_{id(c)}", name=c["name"], arguments=c["arguments"] or "{}",
                extra=c["extra"], function_extra=c["function_extra"])
        if usage:
            yield usage
