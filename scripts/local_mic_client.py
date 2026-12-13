"""Talk to VaaniDesk from your laptop mic - no phone number or Twilio account needed.

This client speaks the exact Twilio Media Streams protocol (start / media / mark / clear),
so the server cannot tell it apart from a real phone call. Marks are echoed only after
the audio before them has actually played through your speakers, just like Twilio.

    pip install -e ".[client]"
    uvicorn vaanidesk.main:app --port 8000        # in another terminal
    python scripts/local_mic_client.py

USE HEADPHONES - otherwise the agent hears itself and interrupts itself.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import json
import threading
import uuid

import _path  # noqa: F401  (adds src/ to sys.path)
import numpy as np
import websockets

from vaanidesk.transport.audio_codec import (
    float_to_pcm16,
    pcm16_to_float,
    pcm16_to_ulaw,
    resample,
    ulaw_to_pcm16,
)

DEVICE_RATE = 16000
LINE_RATE = 8000
FRAME = 160  # 20 ms at 8 kHz


class PlaybackBuffer:
    """Thread-safe audio FIFO with Twilio-style marks."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.chunks: collections.deque[np.ndarray] = collections.deque()
        self.written = 0
        self.played = 0
        self.marks: collections.deque[tuple[int, str]] = collections.deque()

    def write(self, x: np.ndarray) -> None:
        with self.lock:
            self.chunks.append(x)
            self.written += len(x)

    def add_mark(self, name: str) -> list[str]:
        with self.lock:
            if self.written <= self.played:
                return [name]
            self.marks.append((self.written, name))
            return []

    def read(self, n: int) -> tuple[np.ndarray, list[str]]:
        out = np.zeros(n, dtype=np.float32)
        filled = 0
        with self.lock:
            while filled < n and self.chunks:
                c = self.chunks[0]
                take = min(n - filled, len(c))
                out[filled:filled + take] = c[:take]
                filled += take
                if take == len(c):
                    self.chunks.popleft()
                else:
                    self.chunks[0] = c[take:]
            self.played += filled
            done = []
            while self.marks and self.marks[0][0] <= self.played:
                done.append(self.marks.popleft()[1])
        return out, done

    def clear(self) -> list[str]:
        with self.lock:
            self.chunks.clear()
            self.played = self.written
            done = [m for _, m in self.marks]
            self.marks.clear()
        return done


async def run(url: str, caller: str) -> None:
    import sounddevice as sd

    loop = asyncio.get_running_loop()
    mic_q: asyncio.Queue[np.ndarray] = asyncio.Queue()
    playback = PlaybackBuffer()
    stream_sid = "MZ" + uuid.uuid4().hex
    call_sid = "CA-local-" + uuid.uuid4().hex[:8]

    async with websockets.connect(url, max_size=2**22) as ws:
        send_lock = asyncio.Lock()

        async def send(obj: dict) -> None:
            async with send_lock:
                await ws.send(json.dumps(obj))

        def echo_marks(names: list[str]) -> None:
            for name in names:
                asyncio.run_coroutine_threadsafe(
                    send({"event": "mark", "streamSid": stream_sid, "mark": {"name": name}}), loop)

        def mic_cb(indata, frames, t, status):  # audio thread
            loop.call_soon_threadsafe(mic_q.put_nowait, indata[:, 0].copy())

        def spk_cb(outdata, frames, t, status):  # audio thread
            data, marks = playback.read(frames)
            outdata[:, 0] = data
            if marks:
                echo_marks(marks)

        await send({"event": "connected", "protocol": "Call", "version": "1.0.0"})
        await send({"event": "start", "streamSid": stream_sid,
                    "start": {"streamSid": stream_sid, "callSid": call_sid,
                              "customParameters": {"caller": caller},
                              "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1}}})

        async def uplink() -> None:
            pending = np.zeros(0, dtype=np.float32)
            while True:
                x = resample(await mic_q.get(), DEVICE_RATE, LINE_RATE)
                pending = np.concatenate([pending, x])
                while len(pending) >= FRAME:
                    frame, pending = pending[:FRAME], pending[FRAME:]
                    payload = base64.b64encode(pcm16_to_ulaw(float_to_pcm16(frame))).decode()
                    await send({"event": "media", "streamSid": stream_sid,
                                "media": {"track": "inbound", "payload": payload}})

        async def downlink() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                ev = msg.get("event")
                if ev == "media":
                    pcm = ulaw_to_pcm16(base64.b64decode(msg["media"]["payload"]))
                    playback.write(resample(pcm16_to_float(pcm), LINE_RATE, DEVICE_RATE))
                elif ev == "mark":
                    echo_marks(playback.add_mark(msg["mark"]["name"]))
                elif ev == "clear":
                    echo_marks(playback.clear())
                    print("  [agent interrupted]")

        with sd.InputStream(samplerate=DEVICE_RATE, channels=1, dtype="float32", blocksize=320, callback=mic_cb), \
             sd.OutputStream(samplerate=DEVICE_RATE, channels=1, dtype="float32", blocksize=320, callback=spk_cb):
            print("Connected. Speak now (Ctrl+C to hang up). Use headphones!")
            try:
                await asyncio.gather(uplink(), downlink())
            finally:
                await send({"event": "stop", "streamSid": stream_sid})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://localhost:8000/media")
    ap.add_argument("--caller", default="+919812345678")
    args = ap.parse_args()
    try:
        asyncio.run(run(args.url, args.caller))
    except KeyboardInterrupt:
        print("\nhung up")


if __name__ == "__main__":
    main()
