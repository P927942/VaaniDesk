"""Load test: N simultaneous synthetic phone calls against a running server.

Each virtual caller speaks the exact Twilio Media Streams protocol, streams audio in
real time (20 ms frames), echoes playback marks at the moment the audio would have
finished playing, and measures CLIENT-SIDE latency: last frame of caller speech ->
first frame of agent reply audio.

    # record a short WAV of yourself, e.g. "I want to book a general physician tomorrow evening"
    python loadtest/concurrent_calls.py --wav loadtest/audio/utterance.wav --calls 20 --turns 3

NOTE: this hits real STT/LLM/TTS providers - it costs money. Start small.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import statistics
import sys
import time
import uuid
import wave
from pathlib import Path

import numpy as np
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vaanidesk.observability.latency import percentile  # noqa: E402
from vaanidesk.transport.audio_codec import float_to_pcm16, pcm16_to_ulaw, resample  # noqa: E402

FRAME = 160  # 20 ms @ 8 kHz
SILENCE = pcm16_to_ulaw(b"\x00\x00" * FRAME)


def load_wav_ulaw_frames(path: str) -> list[bytes]:
    with wave.open(path, "rb") as w:
        rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise SystemExit("WAV must be 16-bit PCM")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    x = resample(x, rate, 8000)
    ulaw = pcm16_to_ulaw(float_to_pcm16(x))
    return [ulaw[i:i + FRAME].ljust(FRAME, SILENCE[:1]) for i in range(0, len(ulaw), FRAME)]


class VirtualCaller:
    def __init__(self, idx: int, url: str, utterance: list[bytes], turns: int):
        self.idx = idx
        self.url = url
        self.utterance = utterance
        self.turns = turns
        self.sid = "MZ" + uuid.uuid4().hex
        self.latencies: list[float] = []
        self.errors: list[str] = []
        self._speech: list[bytes] = []
        self._play_until = 0.0  # when queued agent audio finishes playing (monotonic s)
        self._pending_marks = 0
        self._last_media = 0.0
        self._first_reply: asyncio.Future | None = None
        self._speech_end: float | None = None
        self.ws = None
        self.lock = asyncio.Lock()

    async def send(self, obj: dict) -> None:
        async with self.lock:
            await self.ws.send(json.dumps(obj))

    async def uplink(self) -> None:
        nxt = time.monotonic()
        while True:
            last = False
            if self._speech:
                frame = self._speech.pop(0)
                last = not self._speech
            else:
                frame = SILENCE
            await self.send({"event": "media", "streamSid": self.sid,
                             "media": {"track": "inbound", "payload": base64.b64encode(frame).decode()}})
            if last:
                self._speech_end = time.monotonic()
            nxt += 0.02
            await asyncio.sleep(max(0.0, nxt - time.monotonic()))

    async def downlink(self) -> None:
        loop = asyncio.get_running_loop()
        async for raw in self.ws:
            msg = json.loads(raw)
            ev = msg.get("event")
            now = time.monotonic()
            if ev == "media":
                n = len(base64.b64decode(msg["media"]["payload"]))
                self._play_until = max(self._play_until, now) + n / 8000.0
                self._last_media = now
                fut = self._first_reply
                if fut is not None and not fut.done() and self._speech_end is not None:
                    fut.set_result(now)
            elif ev == "mark":
                self._pending_marks += 1
                name = msg["mark"]["name"]
                delay = max(0.0, self._play_until - now)

                def echo(name: str = name) -> None:
                    self._pending_marks -= 1
                    asyncio.ensure_future(self.send({"event": "mark", "streamSid": self.sid, "mark": {"name": name}}))

                loop.call_later(delay, echo)
            elif ev == "clear":
                self._play_until = now

    async def wait_agent_idle(self, quiet_s: float = 1.0, timeout: float = 30) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            now = time.monotonic()
            if self._pending_marks == 0 and now > self._play_until + quiet_s and now - self._last_media > quiet_s:
                return
            await asyncio.sleep(0.1)

    async def run(self) -> None:
        try:
            async with websockets.connect(self.url, max_size=2**22) as ws:
                self.ws = ws
                await self.send({"event": "connected"})
                await self.send({"event": "start", "streamSid": self.sid,
                                 "start": {"streamSid": self.sid, "callSid": f"CA-load-{self.idx}-{uuid.uuid4().hex[:6]}",
                                           "customParameters": {"caller": f"+9199000{self.idx:05d}"}}})
                up = asyncio.create_task(self.uplink())
                down = asyncio.create_task(self.downlink())
                await self.wait_agent_idle()  # let the greeting play
                for _ in range(self.turns):
                    self._speech_end = None
                    self._first_reply = asyncio.get_running_loop().create_future()
                    self._speech = list(self.utterance)
                    try:
                        reply_at = await asyncio.wait_for(self._first_reply, timeout=15)
                        self.latencies.append((reply_at - self._speech_end) * 1000)
                    except TimeoutError:
                        self.errors.append("no reply within 15 s")
                    await self.wait_agent_idle()
                await self.send({"event": "stop", "streamSid": self.sid})
                up.cancel()
                down.cancel()
        except Exception as e:
            self.errors.append(f"{type(e).__name__}: {e}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://localhost:8000/media")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--calls", type=int, default=5)
    ap.add_argument("--turns", type=int, default=2)
    ap.add_argument("--ramp-s", type=float, default=0.2, help="delay between starting calls")
    args = ap.parse_args()

    utterance = load_wav_ulaw_frames(args.wav)
    callers = [VirtualCaller(i, args.url, utterance, args.turns) for i in range(args.calls)]
    t0 = time.time()
    tasks = []
    for c in callers:
        tasks.append(asyncio.create_task(c.run()))
        await asyncio.sleep(args.ramp_s)
    await asyncio.gather(*tasks)

    lat = [x for c in callers for x in c.latencies]
    errs = [e for c in callers for e in c.errors]
    print(f"\nConcurrent calls: {args.calls}   turns/call: {args.turns}   wall: {time.time() - t0:.1f}s")
    print(f"Replies measured: {len(lat)}   errors: {len(errs)}")
    if lat:
        print(f"Client-side voice-to-voice latency: p50 {percentile(lat, 50)} ms   p95 {percentile(lat, 95)} ms   "
              f"mean {statistics.mean(lat):.0f} ms   max {max(lat):.0f} ms")
    for e in errs[:10]:
        print("  error:", e)


if __name__ == "__main__":
    asyncio.run(main())
