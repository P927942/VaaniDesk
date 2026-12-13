"""Call orchestrator: wires transport, VAD, STT, turn-taking, agent and TTS for one call.

Concurrency model
-----------------
* Producer tasks (inbound audio, STT reader, 50 ms ticker, EOT timers) only PUBLISH
  events to a single asyncio.Queue.
* One consumer loop (`_handle`) owns all conversation state and processes events
  strictly in order - no locks, no races.
* Each agent reply runs as a cancellable task (`_run_response`) that streams
  LLM text -> sentence chunks -> TTS -> transport, placing a playback mark after
  every sentence so we always know what the caller actually heard.

Lifecycle of a turn
-------------------
caller speaks -> VAD SPEECH_START -> STT interim/final -> speech_final
  -> semantic end-of-turn check (wait longer if the caller trailed off)
  -> CommitTurn -> agent streams reply -> first sentence -> TTS -> audio out
caller talks over agent -> BargeInDetector -> clear audio, cancel LLM + TTS,
  truncate history to what was heard.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
from datetime import datetime

from vaanidesk.agent.agent import ControlAction, LLMFirstToken, ToolFinished, ToolStarted, VoiceAgent
from vaanidesk.config import AppCfg
from vaanidesk.llm.client import TextDelta
from vaanidesk.llm.context import ConversationContext, spoken_text
from vaanidesk.llm.sentence_chunker import SentenceChunker
from vaanidesk.observability import metrics
from vaanidesk.observability.cost import estimate_cost
from vaanidesk.observability.latency import TurnLatency, percentile
from vaanidesk.observability.tracing import write_call_trace
from vaanidesk.pipeline.events import (
    AudioIn,
    CallEnded,
    CommitTurn,
    Event,
    MarkPlayed,
    ResponseFinished,
    STTError,
    Tick,
    Transcript,
    UtteranceEnd,
    VADEvent,
    VADKind,
)
from vaanidesk.pipeline.session import Response
from vaanidesk.speech.stt.base import StreamingSTT
from vaanidesk.speech.tts.base import StreamingTTS
from vaanidesk.speech.vad import VoiceActivityDetector
from vaanidesk.transport.audio_codec import ulaw_duration_ms
from vaanidesk.transport.base import AudioTransport
from vaanidesk.turn.barge_in import BACKCHANNELS, BargeInDetector
from vaanidesk.turn.endpointing import UtteranceBuffer
from vaanidesk.turn.semantic_eot import EndOfTurnDetector
from vaanidesk.turn.text import words
from vaanidesk.utils.clock import mono_ms

log = logging.getLogger(__name__)

TICK_S = 0.05


class CallOrchestrator:
    def __init__(
        self,
        *,
        cfg: AppCfg,
        transport: AudioTransport,
        stt: StreamingSTT,
        tts: StreamingTTS,
        vad: VoiceActivityDetector,
        agent: VoiceAgent,
        eot: EndOfTurnDetector,
        handoff_number: str = "",
        write_trace: bool = True,
    ):
        self.cfg = cfg
        self.transport = transport
        self.stt = stt
        self.tts = tts
        self.vad = vad
        self.agent = agent
        self.eot = eot
        self.handoff_number = handoff_number
        self.write_trace = write_trace

        self.events: asyncio.Queue[Event] = asyncio.Queue()
        self.context = ConversationContext()
        self.buffer = UtteranceBuffer()
        self.barge = BargeInDetector(cfg.barge_in)

        self.response: Response | None = None
        self._response_seq = 0
        self._commit_gen = 0
        self._eot_task: asyncio.Task | None = None
        self._tasks: list[asyncio.Task] = []
        self._stop = False

        self.user_speaking = False
        self.last_speech_end: float | None = None
        self.stt_final_ts: float | None = None
        self.last_commit_ts = 0.0
        self.last_activity = mono_ms()
        self.talkover_text = ""
        self.reprompts = 0

        self.started_ts = mono_ms()
        self.started_at = datetime.now().astimezone()
        self.turns: list[TurnLatency] = []
        self.transcript: list[dict] = []
        self.interruptions = 0
        self.backchannels_ignored = 0
        self.outcome = "completed"

    # ------------------------------------------------------------------ lifecycle
    async def run(self) -> None:
        metrics.ACTIVE_CALLS.inc()
        try:
            await self.stt.start()
            await self.tts.start()
            self._tasks = [
                asyncio.create_task(self._inbound_loop(), name="inbound"),
                asyncio.create_task(self._stt_loop(), name="stt"),
                asyncio.create_task(self._ticker(), name="ticker"),
            ]
            await self._say_static(self.cfg.conversation.greeting)
            while not self._stop:
                ev = await self.events.get()
                try:
                    await self._handle(ev)
                except Exception:
                    log.exception("error handling %s", type(ev).__name__)
                    metrics.ERRORS.labels("orchestrator").inc()
        except Exception:
            log.exception("call failed")
            self.outcome = "error"
            metrics.ERRORS.labels("call").inc()
        finally:
            await self._shutdown()

    async def _shutdown(self) -> None:
        self._stop = True  # a call that crashed must not count as active
        if self.response:
            await self._cancel_response(rollback=False, clear_audio=False)
        if self._eot_task:
            self._eot_task.cancel()
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        with contextlib.suppress(Exception):
            await self.stt.close()
        with contextlib.suppress(Exception):
            await self.tts.close()
        metrics.ACTIVE_CALLS.dec()
        summary = self.summary()
        metrics.CALLS_TOTAL.labels(self.outcome).inc()
        metrics.CALL_COST_INR.observe(summary["cost"]["total_inr"])
        if self.write_trace:
            with contextlib.suppress(Exception):
                write_call_trace(self.cfg.path(self.cfg.runs_dir), self.transport.call_id or "call", summary)

    # ------------------------------------------------------------------ producers
    async def _inbound_loop(self) -> None:
        async for ev in self.transport.events():
            if isinstance(ev, AudioIn):
                await self.stt.send_audio(ev.pcm16)
                vad_ev = self.vad.process(ev.pcm16, ev.ts)
                if vad_ev is not None:
                    await self.events.put(vad_ev)
            else:
                await self.events.put(ev)
                if isinstance(ev, CallEnded):
                    return
        await self.events.put(CallEnded(reason="transport_closed"))

    async def _stt_loop(self) -> None:
        retries = 0
        while not self._stop:
            async for ev in self.stt.events():
                await self.events.put(ev)
            if self._stop or retries >= 3:
                return
            retries += 1
            log.warning("STT stream ended; reconnecting (attempt %d)", retries)
            await asyncio.sleep(0.2 * retries)
            try:
                await self.stt.start()
            except Exception:
                log.exception("STT reconnect failed")

    async def _ticker(self) -> None:
        while not self._stop:
            await asyncio.sleep(TICK_S)
            await self.events.put(Tick())

    # ------------------------------------------------------------------ consumer
    async def _handle(self, ev: Event) -> None:
        if isinstance(ev, VADEvent):
            await self._on_vad(ev)
        elif isinstance(ev, Transcript):
            await self._on_transcript(ev)
        elif isinstance(ev, UtteranceEnd):
            if self.buffer.has_content() and not self._agent_speaking():
                self.stt_final_ts = self.stt_final_ts or ev.ts
                self._schedule_eot()
        elif isinstance(ev, CommitTurn):
            await self._on_commit(ev)
        elif isinstance(ev, MarkPlayed):
            await self._on_mark(ev)
        elif isinstance(ev, ResponseFinished):
            if self.response and self.response.id == ev.response_id:
                await self._check_complete()
        elif isinstance(ev, Tick):
            await self._on_tick(ev)
        elif isinstance(ev, STTError):
            log.warning("STT error: %s", ev.message)
            metrics.ERRORS.labels("stt").inc()
        elif isinstance(ev, CallEnded):
            log.info("call ended: %s", ev.reason)
            if ev.reason == "caller_hangup" and self.outcome == "completed" and self.response:
                self.outcome = "caller_hung_up_midway"
            self._stop = True

    def _agent_speaking(self) -> bool:
        return self.response is not None and self.response.audio_started

    # ---- VAD
    async def _on_vad(self, ev: VADEvent) -> None:
        self.last_activity = ev.ts
        if ev.kind == VADKind.SPEECH_START:
            self.user_speaking = True
            self._commit_gen += 1  # invalidate any pending commit: the caller is still talking
            if self.response and not self.response.audio_started and not self.response.static:
                # Caller resumed before we said anything -> drop the half-built reply and merge turns.
                await self._cancel_response(rollback=True)
            elif self._agent_speaking():
                self.talkover_text = ""
                self.barge.on_speech_start(ev.ts)
        else:
            self.user_speaking = False
            self.last_speech_end = ev.ts
            if self._agent_speaking():
                content = [w for w in words(self.talkover_text) if w not in BACKCHANNELS]
                if not content:
                    # Noise burst or backchannel that ended - keep talking. If real words were
                    # heard, stay armed: the final transcript decides.
                    self.barge.on_speech_end()
            else:
                await self.stt.finalize()
                if self.buffer.has_content():
                    self._schedule_eot()

    # ---- STT
    async def _on_transcript(self, ev: Transcript) -> None:
        self.last_activity = ev.ts
        if self._agent_speaking():
            if not ev.text:
                return
            self.talkover_text = ev.text
            if not self.barge.active:  # VAD missed it, but STT heard words: treat as speech
                self.barge.on_speech_start(ev.ts - self.cfg.barge_in.min_speech_ms)
            decision = self.barge.check(ev.ts, ev.text, is_final=ev.is_final)
            if decision.interrupt:
                await self._interrupt(decision.reason)
            else:
                if decision.reason == "backchannel" and ev.is_final:
                    self.backchannels_ignored += 1
                    metrics.BACKCHANNELS_IGNORED.inc()
                    self.barge.reset()
                return  # talk-over that is not an interruption is not a new turn

        if ev.is_final:
            if ev.text:
                self.buffer.add_final(ev.text, ev.language)
                if self.response and not self.response.audio_started and not self.response.static:
                    await self._cancel_response(rollback=True)
            if (ev.speech_final or not self.user_speaking) and self.buffer.has_content():
                self.stt_final_ts = ev.ts
                self._schedule_eot()
        elif ev.text:
            self.buffer.add_interim(ev.text)

    # ---- end of turn
    def _schedule_eot(self) -> None:
        text = self.buffer.text
        if not text:
            return
        self._commit_gen += 1
        gen = self._commit_gen
        if self._eot_task and not self._eot_task.done():
            self._eot_task.cancel()
        self._eot_task = asyncio.create_task(self._eot_then_commit(gen, text))

    async def _eot_then_commit(self, gen: int, text: str) -> None:
        decision = await self.eot.evaluate(text)
        await asyncio.sleep(decision.wait_ms / 1000.0)
        await self.events.put(CommitTurn(generation=gen))

    async def _on_commit(self, ev: CommitTurn) -> None:
        if ev.generation != self._commit_gen or self.user_speaking or self._agent_speaking():
            return
        text = self.buffer.take()
        if not text:
            return
        if self.response:  # a reply still generating (should be rare) - replace it
            await self._cancel_response(rollback=False)
        speech_end = self.last_speech_end if (self.last_speech_end or 0) > self.last_commit_ts else None
        lat = TurnLatency(turn=len(self.turns) + 1, user_text=text, user_speech_end=speech_end,
                          stt_final=self.stt_final_ts or ev.ts, turn_commit=ev.ts)
        self.turns.append(lat)
        self.last_commit_ts = ev.ts
        self.stt_final_ts = None
        self.reprompts = 0
        self.transcript.append({"role": "user", "text": text})
        log.info("user turn: %s", text, extra={"turn": lat.turn})

        checkpoint = self.context.checkpoint()
        self.context.add_user(text)
        self._response_seq += 1
        resp = Response(id=self._response_seq, history_checkpoint=checkpoint, user_text=text, latency=lat)
        self.response = resp
        resp.task = asyncio.create_task(self._run_response(resp), name=f"response-{resp.id}")

    # ---- response generation (runs as its own task)
    async def _run_response(self, resp: Response) -> None:
        lat = resp.latency
        chunker = SentenceChunker()
        try:
            async for ev in self.agent.stream_reply(self.context):
                if isinstance(ev, LLMFirstToken):
                    if lat:
                        lat.mark("llm_first_token", ev.ts)
                elif isinstance(ev, TextDelta):
                    for sentence in chunker.push(ev.text):
                        await self._speak(resp, sentence)
                elif isinstance(ev, ToolStarted):
                    resp.tools_ran = True
                    if lat:
                        lat.used_tools = True
                    for sentence in chunker.flush():
                        await self._speak(resp, sentence)
                    if not resp.sentences:  # mask tool latency with a short filler
                        if lat:
                            lat.filler_used = True
                        await self._speak(resp, self._filler())
                elif isinstance(ev, ToolFinished):
                    metrics.TOOL_CALLS.labels(ev.name, str(ev.ok).lower()).inc()
                elif isinstance(ev, ControlAction):
                    resp.pending_control = ev
            for sentence in chunker.flush():
                await self._speak(resp, sentence)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("response %d failed", resp.id)
            metrics.ERRORS.labels("response").inc()
        resp.generation_done = True
        await self.events.put(ResponseFinished(response_id=resp.id))

    async def _speak(self, resp: Response, text: str) -> None:
        text = text.strip()
        if not text:
            return
        idx = len(resp.sentences)
        resp.sentences.append(text)
        if idx == 0 and resp.latency:
            resp.latency.mark("first_sentence", mono_ms())
        ctx_id = f"{self.transport.call_id or 'call'}-r{resp.id}-s{idx}"
        resp.current_tts_ctx = ctx_id
        total = 0
        try:
            async for chunk in self.tts.synthesize(text, ctx_id):
                if not resp.audio_started:
                    now = mono_ms()
                    resp.audio_started = True
                    resp.play_start_ts = now
                    if resp.latency:
                        resp.latency.mark("first_audio", now)
                    if self.vad.speaking:  # caller already talking as we start: arm barge-in
                        self.barge.on_speech_start(now)
                await self.transport.send_audio(chunk)
                total += len(chunk)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("TTS failed for sentence %d", idx)
            metrics.ERRORS.labels("tts").inc()
            return  # no mark for a sentence that produced no audio
        resp.audio_ms.append(ulaw_duration_ms(total))
        await self.transport.send_mark(f"r{resp.id}:{idx}")
        resp.marks_sent = idx + 1

    def _filler(self) -> str:
        lang = "hi" if (self.buffer.last_language or "").startswith("hi") else "en"
        options = self.cfg.conversation.filler_phrases.get(lang) or self.cfg.conversation.filler_phrases.get("en")
        return random.choice(options or ["One moment."])

    # ---- playback progress
    async def _on_mark(self, ev: MarkPlayed) -> None:
        resp = self.response
        if resp is None or not ev.name.startswith(f"r{resp.id}:"):
            return  # stale mark (e.g. echoed back after a clear)
        try:
            idx = int(ev.name.split(":", 1)[1])
        except ValueError:
            return
        resp.played = max(resp.played, idx + 1)
        resp.play_start_ts = ev.ts
        self.last_activity = ev.ts
        await self._check_complete()

    async def _check_complete(self) -> None:
        resp = self.response
        if resp is None or not resp.complete:
            return
        self.response = None
        self.barge.reset()
        self.last_activity = mono_ms()
        text = " ".join(resp.sentences)
        self.context.add_assistant(text)
        self.transcript.append({"role": "assistant", "text": text})
        self._record_latency(resp)
        if resp.pending_control:
            await self._do_control(resp.pending_control)
        elif self.buffer.has_content() and not self.user_speaking:
            self._schedule_eot()  # caller finished a turn while we were still talking

    # ---- barge-in
    async def _interrupt(self, reason: str) -> None:
        resp = self.response
        if resp is None:
            return
        now = mono_ms()
        # Compute what was heard BEFORE clearing: Twilio echoes pending marks after a clear.
        heard = spoken_text(resp.sentences, resp.played, resp.partial_fraction(now))
        self.response = None
        await self.transport.clear()
        await self._stop_task(resp)
        self.context.sanitize()
        self.context.add_assistant(heard, interrupted=True)
        self.transcript.append({"role": "assistant", "text": heard, "interrupted": True})
        if resp.latency:
            resp.latency.interrupted = True
        self._record_latency(resp)
        self.interruptions += 1
        self.talkover_text = ""
        self.barge.reset()
        metrics.INTERRUPTIONS.labels(reason).inc()
        log.info("barge-in (%s); caller heard: %r", reason, heard)

    async def _stop_task(self, resp: Response) -> None:
        if resp.task and not resp.task.done():
            resp.task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await resp.task
        if resp.current_tts_ctx:
            with contextlib.suppress(Exception):
                await self.tts.cancel(resp.current_tts_ctx)

    async def _cancel_response(self, rollback: bool, clear_audio: bool = True) -> None:
        resp = self.response
        if resp is None:
            return
        self.response = None
        await self._stop_task(resp)
        if clear_audio and resp.audio_started:
            await self.transport.clear()
        self.context.sanitize()
        if rollback and not resp.tools_ran:
            self.context.rollback(resp.history_checkpoint)
            self.buffer.restore(resp.user_text)
            if self.turns and resp.latency is self.turns[-1]:
                self.turns.pop()
            if self.transcript and self.transcript[-1].get("role") == "user":
                self.transcript.pop()

    # ---- timers
    async def _on_tick(self, ev: Tick) -> None:
        now = ev.ts
        if self._agent_speaking() and self.barge.active:
            decision = self.barge.check(now, self.talkover_text)
            if decision.interrupt:
                await self._interrupt(decision.reason)
                return
        if (now - self.started_ts) / 1000 > self.cfg.conversation.max_call_s and not self.response:
            self.outcome = "max_duration"
            await self._say_static("We have reached the call time limit. Thank you for calling, goodbye!",
                                   control=ControlAction("end_call"))
            return
        idle = (now - self.last_activity) / 1000
        if (not self.response and not self.user_speaking and not self.buffer.has_content()
                and idle > self.cfg.conversation.silence_reprompt_s):
            if self.reprompts < self.cfg.conversation.max_reprompts:
                self.reprompts += 1
                await self._say_static("Hello, are you still there?")
            else:
                self.outcome = "silence_timeout"
                await self._say_static("I'll end the call now. Please call back anytime. Goodbye!",
                                       control=ControlAction("end_call"))

    # ---- static speech (greeting, reprompts, goodbyes)
    async def _say_static(self, text: str, control: ControlAction | None = None) -> None:
        self._response_seq += 1
        resp = Response(id=self._response_seq, history_checkpoint=self.context.checkpoint(), static=True,
                        pending_control=control)
        self.response = resp
        self.last_activity = mono_ms()

        async def _run() -> None:
            try:
                chunker = SentenceChunker(first_clause_min_chars=10_000)
                for sentence in chunker.push(text) + chunker.flush():
                    await self._speak(resp, sentence)
            finally:
                resp.generation_done = True
                await self.events.put(ResponseFinished(response_id=resp.id))

        resp.task = asyncio.create_task(_run(), name=f"static-{resp.id}")

    # ---- call control
    async def _do_control(self, action: ControlAction) -> None:
        if action.kind == "end_call":
            await self.transport.hangup()
            self._stop = True
        elif action.kind == "transfer":
            ok = await self.transport.transfer(self.handoff_number)
            if ok:
                self.outcome = "transferred"
                self._stop = True
            else:
                self.outcome = "transfer_unavailable"
                await self._say_static(
                    "Sorry, nobody is available right now. Our team will call you back shortly. Goodbye!",
                    control=ControlAction("end_call"),
                )

    # ---- metrics & summary
    def _record_latency(self, resp: Response) -> None:
        lat = resp.latency
        if lat is None:
            return
        v2v = lat.voice_to_voice_ms
        if v2v is not None:
            metrics.VOICE_TO_VOICE_MS.observe(v2v)
        for stage, ms in lat.stages().items():
            if ms is not None:
                metrics.STAGE_MS.labels(stage).observe(ms)
        log.info("turn %d latency: v2v=%s stages=%s", lat.turn, v2v and round(v2v), lat.stages())

    def summary(self) -> dict:
        duration = (mono_ms() - self.started_ts) / 1000
        v2v = [t.voice_to_voice_ms for t in self.turns if t.voice_to_voice_ms is not None]
        usage = self.agent.usage
        cost = estimate_cost(self.cfg.cost, stt_seconds=self.stt.audio_seconds,
                             prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens,
                             tts_chars=self.tts.characters, call_seconds=duration)
        return {
            "call_id": self.transport.call_id,
            "started_at": self.started_at.isoformat(),
            "duration_s": round(duration, 1),
            "outcome": self.outcome,
            "turns": len(self.turns),
            "interruptions": self.interruptions,
            "backchannels_ignored": self.backchannels_ignored,
            "latency": {
                "p50_ms": percentile(v2v, 50), "p95_ms": percentile(v2v, 95),
                "per_turn": [t.summary() for t in self.turns],
            },
            "tokens": {"prompt": usage.prompt_tokens, "completion": usage.completion_tokens},
            "cost": cost.as_dict(duration),
            "tools": self.agent.ctx.tool_log,
            "transcript": self.transcript,
        }
