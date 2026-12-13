"""OpenAI streaming parser: text deltas, fragmented tool-call arguments, usage, stream closing."""

from types import SimpleNamespace as NS

from vaanidesk.config import LLMCfg
from vaanidesk.llm.client import OpenAIChatClient, TextDelta, ToolCallRequest, Usage


def chunk(content=None, tool_calls=None, usage=None, choices=True):
    delta = NS(content=content, tool_calls=tool_calls)
    return NS(choices=[NS(delta=delta)] if choices else [], usage=usage)


def tc(index, id=None, name=None, args=None):
    return NS(index=index, id=id, function=NS(name=name, arguments=args))


class FakeStream:
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    def __aiter__(self):
        self._it = iter(self.chunks)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration from None

    async def close(self):
        self.closed = True


async def test_stream_parsing():
    stream = FakeStream([
        chunk(content="Let me "),
        chunk(content="check."),
        chunk(tool_calls=[tc(0, id="call_1", name="check_avail", args='{"da')]),
        chunk(tool_calls=[tc(0, name="ability", args='te": "2026-12-15"}')]),
        chunk(choices=False, usage=NS(prompt_tokens=50, completion_tokens=12)),
    ])
    captured = {}

    async def create(**kw):
        captured.update(kw)
        return stream

    client = OpenAIChatClient("k", LLMCfg(), client=NS(chat=NS(completions=NS(create=create))))
    events = [e async for e in client.stream_chat([{"role": "user", "content": "hi"}], tools=[{"x": 1}])]

    assert events[:2] == [TextDelta("Let me "), TextDelta("check.")]
    assert events[2] == ToolCallRequest("call_1", "check_availability", '{"date": "2026-12-15"}')
    assert events[3] == Usage(50, 12)
    assert stream.closed
    assert captured["stream"] and captured["parallel_tool_calls"] is False
    assert captured["stream_options"] == {"include_usage": True}


async def test_gemini_mode_uses_compatible_params_and_fills_missing_ids():
    stream = FakeStream([chunk(tool_calls=[tc(None, id=None, name="end_call", args="{}")])])
    captured = {}

    async def create(**kw):
        captured.update(kw)
        return stream

    cfg = LLMCfg(provider="gemini", gemini_model="gemini-x-flash", reasoning_effort="low")
    client = OpenAIChatClient("k", cfg, client=NS(chat=NS(completions=NS(create=create))))
    events = [e async for e in client.stream_chat([{"role": "user", "content": "bye"}], tools=[{"x": 1}])]

    assert captured["model"] == "gemini-x-flash" and captured["reasoning_effort"] == "low"
    assert "stream_options" not in captured and "parallel_tool_calls" not in captured
    assert events[0].name == "end_call" and events[0].id  # synthesized id
    assert cfg.base_url.startswith("https://generativelanguage.googleapis.com")
    assert cfg.embed_model == "gemini-embedding-001"
