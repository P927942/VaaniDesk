"""Cartesia Sonic streaming TTS over a single persistent WebSocket per call.

Each sentence is its own `context_id`, so we can (a) cancel precisely on barge-in and
(b) place a playback mark after every sentence. Output is requested directly as
8 kHz mu-law, which Twilio plays without any transcoding.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from urllib.parse import urlencode

from websockets.asyncio.client import ClientConnection, connect

from vaanidesk.config import TTSCfg
from vaanidesk.speech.tts.base import StreamingTTS, detect_tts_language

log = logging.getLogger(__name__)

CARTESIA_URL = "wss://api.cartesia.ai/tts/websocket"
_DONE = object()


class TTSFailure(RuntimeError):
    pass


class CartesiaTTS(StreamingTTS):
    def __init__(self, api_key: str, cfg: TTSCfg, sample_rate: int = 8000):
        self.api_key = api_key
        self.cfg = cfg
        self.sample_rate = sample_rate
        self._ws: ClientConnection | None = None
        self._reader_task: asyncio.Task | None = None
        self._streams: dict[str, asyncio.Queue] = {}
        self._connect_lock = asyncio.Lock()
        self.characters = 0

    async def start(self) -> None:
        await self._ensure_connected()

    async def _ensure_connected(self) -> None:
        async with self._connect_lock:
            if self._ws is not None:
                return
            qs = urlencode({"api_key": self.api_key, "cartesia_version": self.cfg.cartesia_version})
            self._ws = await connect(f"{CARTESIA_URL}?{qs}", open_timeout=5, max_size=2**23)
            self._reader_task = asyncio.create_task(self._reader(self._ws), name="cartesia-reader")

    async def _reader(self, ws: ClientConnection) -> None:
        try:
            async for raw in ws:
                msg = json.loads(raw)
                q = self._streams.get(msg.get("context_id", ""))
                if q is None:
                    continue  # cancelled or unknown context
                mtype = msg.get("type")
                if mtype == "chunk" and msg.get("data"):
                    q.put_nowait(base64.b64decode(msg["data"]))
                elif mtype == "done":
                    q.put_nowait(_DONE)
                elif mtype == "error":
                    q.put_nowait(TTSFailure(str(msg.get("error", msg))))
        except Exception as e:
            log.warning("cartesia reader stopped: %s", e)
        finally:
            if self._ws is ws:
                self._ws = None
            for q in self._streams.values():
                q.put_nowait(TTSFailure("connection closed"))

    async def synthesize(self, text: str, context_id: str, language: str | None = None) -> AsyncIterator[bytes]:
        await self._ensure_connected()
        assert self._ws is not None
        q: asyncio.Queue = asyncio.Queue()
        self._streams[context_id] = q
        self.characters += len(text)
        request = {
            "model_id": self.cfg.model,
            "transcript": text,
            "voice": {"mode": "id", "id": self.cfg.voice_id},
            "language": language or detect_tts_language(text, self.cfg.default_language),
            "context_id": context_id,
            "output_format": {"container": "raw", "encoding": "pcm_mulaw", "sample_rate": self.sample_rate},
            "continue": False,
        }
        try:
            await self._ws.send(json.dumps(request))
            while True:
                item = await q.get()
                if item is _DONE:
                    return
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            self._streams.pop(context_id, None)

    async def cancel(self, context_id: str) -> None:
        q = self._streams.pop(context_id, None)
        if q is not None:
            q.put_nowait(_DONE)
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.send(json.dumps({"context_id": context_id, "cancel": True}))

    async def close(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()
        if self._reader_task:
            self._reader_task.cancel()
