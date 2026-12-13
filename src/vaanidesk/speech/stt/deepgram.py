"""Deepgram live streaming STT over WebSocket (nova-3, multilingual code-switching)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from urllib.parse import urlencode

from websockets.asyncio.client import ClientConnection, connect

from vaanidesk.config import STTCfg
from vaanidesk.pipeline.events import Event, STTError, Transcript, UtteranceEnd
from vaanidesk.speech.stt.base import StreamingSTT

log = logging.getLogger(__name__)

DEEPGRAM_URL = "wss://api.deepgram.com/v1/listen"


class DeepgramSTT(StreamingSTT):
    def __init__(self, api_key: str, cfg: STTCfg, sample_rate: int = 8000):
        self.api_key = api_key
        self.cfg = cfg
        self.sample_rate = sample_rate
        self._ws: ClientConnection | None = None
        self._queue: asyncio.Queue[Event | None] = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        self.audio_seconds = 0.0

    def _url(self) -> str:
        params = {
            "model": self.cfg.model,
            "language": self.cfg.language,
            "encoding": "linear16",
            "sample_rate": self.sample_rate,
            "channels": 1,
            "interim_results": "true",
            "smart_format": "true",
            "punctuate": "true",
            "endpointing": self.cfg.endpointing_ms,
            "utterance_end_ms": self.cfg.utterance_end_ms,
            "vad_events": "true",
        }
        return f"{DEEPGRAM_URL}?{urlencode(params)}"

    async def start(self) -> None:
        self._ws = await connect(
            self._url(),
            additional_headers={"Authorization": f"Token {self.api_key}"},
            open_timeout=5,
            max_size=2**22,
        )
        self._tasks = [
            asyncio.create_task(self._reader(), name="deepgram-reader"),
            asyncio.create_task(self._keepalive(), name="deepgram-keepalive"),
        ]

    async def send_audio(self, pcm16: bytes) -> None:
        if self._ws is None:
            return
        self.audio_seconds += len(pcm16) / 2 / self.sample_rate
        try:
            await self._ws.send(pcm16)
        except Exception as e:  # connection dropped
            await self._queue.put(STTError(message=f"send failed: {e}"))
            self._ws = None

    async def finalize(self) -> None:
        """Deepgram 'Finalize': flush buffered audio into a final transcript immediately."""
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.send(json.dumps({"type": "Finalize"}))

    async def _keepalive(self) -> None:
        while self._ws is not None:
            await asyncio.sleep(self.cfg.keepalive_s)
            with contextlib.suppress(Exception):
                if self._ws is not None:
                    await self._ws.send(json.dumps({"type": "KeepAlive"}))

    async def _reader(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "Results":
                    alt = msg["channel"]["alternatives"][0]
                    text = alt.get("transcript", "").strip()
                    langs = alt.get("languages") or []
                    if text or msg.get("speech_final"):
                        await self._queue.put(
                            Transcript(
                                text=text,
                                is_final=bool(msg.get("is_final")),
                                speech_final=bool(msg.get("speech_final")),
                                language=langs[0] if langs else None,
                            )
                        )
                elif mtype == "UtteranceEnd":
                    await self._queue.put(UtteranceEnd())
                elif mtype == "Error":
                    await self._queue.put(STTError(message=str(msg)))
        except Exception as e:
            log.warning("deepgram reader stopped: %s", e)
            await self._queue.put(STTError(message=str(e)))
        finally:
            await self._queue.put(None)

    async def events(self) -> AsyncIterator[Event]:
        while True:
            ev = await self._queue.get()
            if ev is None:
                return
            yield ev

    async def close(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.send(json.dumps({"type": "CloseStream"}))
                await ws.close()
        for t in self._tasks:
            t.cancel()
