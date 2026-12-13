"""Full call pipeline with fake providers: turn-taking, latency, barge-in, tools, call control."""

from __future__ import annotations

import asyncio

import pytest

from tests.fakes import FakeSTT, FakeTransport, FakeTTS, FakeVAD, ScriptedLLM
from vaanidesk.llm.client import ToolCallRequest
from vaanidesk.pipeline.events import CallEnded, Transcript, VADEvent, VADKind
from vaanidesk.pipeline.orchestrator import CallOrchestrator
from vaanidesk.turn.semantic_eot import EndOfTurnDetector
from vaanidesk.utils.clock import mono_ms


class Harness:
    def __init__(self, app_cfg, agent, speed: float = 0.05, tts_chunks: int = 3):
        self.transport = FakeTransport(playback_speed=speed)
        self.stt = FakeSTT()
        self.tts = FakeTTS(chunks=tts_chunks)
        self.orch = CallOrchestrator(
            cfg=app_cfg, transport=self.transport, stt=self.stt, tts=self.tts, vad=FakeVAD(), agent=agent,
            eot=EndOfTurnDetector(app_cfg.turn), handoff_number="+910000000000", write_trace=False,
        )
        self.task: asyncio.Task | None = None

    async def __aenter__(self):
        self.task = asyncio.create_task(self.orch.run())
        await self.wait_idle()  # greeting
        return self

    async def __aexit__(self, *exc):
        if not self.task.done():
            self.transport.inbound.put_nowait(CallEnded(reason="test_done"))
        await asyncio.wait_for(self.task, 3)

    async def wait_idle(self, timeout: float = 3.0):
        t0 = asyncio.get_running_loop().time()
        await asyncio.sleep(0.02)
        while self.orch.response is not None or self.orch._eot_task and not self.orch._eot_task.done():
            if asyncio.get_running_loop().time() - t0 > timeout:
                raise TimeoutError("agent never went idle")
            await asyncio.sleep(0.01)

    async def wait_for(self, cond, timeout: float = 3.0):
        t0 = asyncio.get_running_loop().time()
        while not cond():
            if asyncio.get_running_loop().time() - t0 > timeout:
                raise TimeoutError("condition not met")
            await asyncio.sleep(0.005)

    async def user_says(self, text: str, speech_ms: float = 300):
        """Simulate: VAD start -> final transcript (speech_final) -> VAD end."""
        now = mono_ms()
        q = self.orch.events
        await q.put(VADEvent(kind=VADKind.SPEECH_START, ts=now - speech_ms))
        await q.put(Transcript(text=text, is_final=True, speech_final=False, ts=now))
        await q.put(VADEvent(kind=VADKind.SPEECH_END, ts=now))
        await asyncio.sleep(0.03)  # endpointing delay
        await q.put(Transcript(text="", is_final=True, speech_final=True))

    def history_roles(self):
        return [m["role"] for m in self.orch.context.messages]


async def test_simple_turn_records_history_and_latency(app_cfg, make_agent):
    llm = ScriptedLLM([["Sure! ", "Which day ", "works for you?"]])
    async with Harness(app_cfg, make_agent(llm)) as h:
        assert h.tts.spoken[0] == "Hello, Sunrise Clinic."
        await h.user_says("I want to book an appointment.")
        await h.wait_for(lambda: h.orch.turns and h.orch.response is not None)
        await h.wait_idle()

        msgs = h.orch.context.messages
        assert [m["role"] for m in msgs] == ["assistant", "user", "assistant"]
        assert msgs[1]["content"] == "I want to book an appointment."
        assert msgs[2]["content"] == "Sure! Which day works for you?"
        lat = h.orch.turns[0]
        assert lat.voice_to_voice_ms is not None and lat.voice_to_voice_ms > 0
        assert all(v is not None for v in lat.stages().values())
        # system prompt + history were sent to the LLM
        assert llm.calls[0][0]["role"] == "system" and llm.calls[0][-1]["content"].startswith("I want")


async def test_barge_in_truncates_history_to_what_was_heard(app_cfg, make_agent):
    llm = ScriptedLLM([["Dr. Mehta is free tomorrow. ", "She has slots at 4, 5 and 6 PM. ",
                        "She also has Saturday morning slots. ", "Which one would you like?"]])
    # real-time playback: each sentence = 300 ms of audio
    async with Harness(app_cfg, make_agent(llm), speed=1.0) as h:
        await h.user_says("Doctor kab free hai?")
        # wait until the first sentence has finished playing
        await h.wait_for(lambda: h.orch.response and h.orch.response.played >= 1, timeout=4)
        now = mono_ms()
        await h.orch.events.put(VADEvent(kind=VADKind.SPEECH_START, ts=now))
        await asyncio.sleep(0.08)  # > min_speech_ms (50)
        await h.orch.events.put(Transcript(text="actually wait make it Saturday", is_final=False))
        await h.wait_for(lambda: h.transport.clears >= 1)

        assert h.orch.interruptions == 1
        assert h.orch.response is None
        last = h.orch.context.messages[-1]
        assert last["role"] == "assistant"
        assert last["content"].startswith("Dr. Mehta is free tomorrow.")
        assert "[caller interrupted]" in last["content"]
        assert "Which one would you like?" not in last["content"]  # never played
        assert h.orch.turns[-1].interrupted

        # the interrupting speech becomes the next user turn
        await h.orch.events.put(Transcript(text="actually wait make it Saturday", is_final=True))
        await h.orch.events.put(VADEvent(kind=VADKind.SPEECH_END, ts=mono_ms()))
        await h.wait_for(lambda: len(h.orch.turns) == 2)
        assert h.orch.context.messages[-1]["content"] == "actually wait make it Saturday"


async def test_backchannel_does_not_interrupt(app_cfg, make_agent):
    llm = ScriptedLLM([["Your appointment is on Tuesday. ", "Please arrive ten minutes early. ", "See you then."]])
    async with Harness(app_cfg, make_agent(llm), speed=1.0) as h:
        await h.user_says("When is my appointment?")
        await h.wait_for(lambda: h.orch.response and h.orch.response.audio_started)
        now = mono_ms()
        await h.orch.events.put(VADEvent(kind=VADKind.SPEECH_START, ts=now))
        await asyncio.sleep(0.08)
        await h.orch.events.put(Transcript(text="haan haan", is_final=True))
        await h.orch.events.put(VADEvent(kind=VADKind.SPEECH_END, ts=mono_ms()))
        await h.wait_idle(timeout=5)

        assert h.transport.clears == 0 and h.orch.interruptions == 0
        assert h.orch.backchannels_ignored == 1
        assert h.orch.context.messages[-1]["content"].endswith("See you then.")
        assert "haan haan" not in [m.get("content") for m in h.orch.context.messages]


async def test_user_continues_before_agent_speaks_merges_turns(app_cfg, make_agent):
    llm = ScriptedLLM([["Sure, which doctor?"], ["Okay, checking tomorrow."]], first_token_delay_s=0.3)
    async with Harness(app_cfg, make_agent(llm)) as h:
        await h.user_says("I want to book.")
        await h.wait_for(lambda: h.orch.response is not None)
        # caller keeps talking while the LLM is still thinking
        await h.user_says("For tomorrow please.")
        await h.wait_idle(timeout=5)
        users = [m["content"] for m in h.orch.context.messages if m["role"] == "user"]
        assert users == ["I want to book. For tomorrow please."]
        assert len(h.orch.turns) == 1


async def test_tool_call_uses_filler_and_records_tool_exchange(app_cfg, make_agent):
    llm = ScriptedLLM([
        [ToolCallRequest("c1", "check_availability", '{"date": "2026-12-15", "doctor_id": "dr_mehta"}')],
        ["Dr. Mehta is free at 5 PM tomorrow. ", "Shall I book it?"],
    ])
    async with Harness(app_cfg, make_agent(llm)) as h:
        await h.user_says("Is Dr Mehta free tomorrow?")
        await h.wait_for(lambda: h.orch.turns and h.orch.response is not None)
        await h.wait_idle()
        assert h.tts.spoken[1] == "One moment."  # filler masked the tool latency
        roles = h.history_roles()
        assert roles == ["assistant", "user", "assistant", "tool", "assistant"]
        assert h.orch.agent.ctx.tool_log[0]["name"] == "check_availability"
        assert h.orch.turns[0].used_tools and h.orch.turns[0].filler_used


async def test_end_call_hangs_up_after_goodbye_plays(app_cfg, make_agent):
    llm = ScriptedLLM([["Thank you for calling, goodbye!"], [ToolCallRequest("c1", "end_call", "{}")], []])
    llm.rounds = [["Thank you for calling, goodbye!", ToolCallRequest("c1", "end_call", "{}")], []]
    h = Harness(app_cfg, make_agent(llm))
    task = asyncio.create_task(h.orch.run())
    await h.wait_idle()
    await h.user_says("That's all, bye.")
    await asyncio.wait_for(task, 3)
    assert h.transport.hung_up
    assert h.orch.context.messages[-1]["content"] == "Thank you for calling, goodbye!"
    # hang-up happened only after the goodbye's playback mark came back
    assert h.transport.marks_played[-1] == h.transport.marks_sent[-1]


async def test_transfer_to_human(app_cfg, make_agent):
    llm = ScriptedLLM([[ToolCallRequest("c1", "transfer_to_human", '{"reason": "billing"}')],
                       ["Connecting you to the front desk now."]])
    h = Harness(app_cfg, make_agent(llm))
    task = asyncio.create_task(h.orch.run())
    await h.wait_idle()
    await h.user_says("I want to talk to a person about my bill.")
    await asyncio.wait_for(task, 3)
    assert h.transport.transferred_to == "+910000000000"
    assert h.orch.outcome == "transferred"


async def test_llm_failure_falls_back_gracefully(app_cfg, make_agent):
    class BrokenLLM(ScriptedLLM):
        async def stream_chat(self, messages, tools=None):
            raise RuntimeError("provider down")
            yield  # pragma: no cover

    h = Harness(app_cfg, make_agent(BrokenLLM([])))
    h.orch.handoff_number = ""  # transfer unavailable -> callback message then hang up
    task = asyncio.create_task(h.orch.run())
    await h.wait_idle()
    await h.user_says("Hello?")
    await asyncio.wait_for(task, 5)
    assert any("trouble" in s for s in h.tts.spoken)
    assert h.orch.outcome == "transfer_unavailable" and h.transport.hung_up


@pytest.mark.parametrize("text,expected_wait", [("I want to book for", 250), ("I want to book.", 10)])
async def test_semantic_eot_delays_commit_when_caller_trails_off(app_cfg, make_agent, text, expected_wait):
    llm = ScriptedLLM([["Okay."]])
    async with Harness(app_cfg, make_agent(llm)) as h:
        t0 = mono_ms()
        await h.user_says(text)
        await h.wait_for(lambda: h.orch.turns, timeout=3)
        waited = h.orch.turns[0].turn_commit - t0
        assert waited >= expected_wait
        if expected_wait == 10:
            assert waited < 200
