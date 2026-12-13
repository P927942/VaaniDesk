"""Twilio Media Streams transport (bidirectional, via <Connect><Stream>).

Protocol reference: inbound messages are JSON with `event` in
{connected, start, media, mark, stop}. Outbound we send `media`, `mark` and `clear`.
Audio both ways is base64 8 kHz mu-law.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import AsyncIterator
from xml.sax.saxutils import escape

from fastapi import WebSocket, WebSocketDisconnect

from vaanidesk.pipeline.events import AudioIn, CallEnded, Event, MarkPlayed
from vaanidesk.transport.audio_codec import ulaw_to_pcm16
from vaanidesk.transport.base import AudioTransport

log = logging.getLogger(__name__)


class TwilioTransport(AudioTransport):
    def __init__(self, ws: WebSocket, account_sid: str = "", auth_token: str = ""):
        self.ws = ws
        self.stream_sid = ""
        self.call_sid = ""
        self._send_lock = asyncio.Lock()
        self._closed = False
        self.params: dict = {}
        self._account_sid = account_sid
        self._auth_token = auth_token

    async def start(self) -> None:
        while True:
            msg = json.loads(await self.ws.receive_text())
            ev = msg.get("event")
            if ev == "connected":
                continue
            if ev == "start":
                start = msg["start"]
                self.stream_sid = start["streamSid"]
                self.call_sid = start.get("callSid", "")
                self.call_id = self.call_sid or self.stream_sid
                self.params = start.get("customParameters", {}) or {}
                self.caller = self.params.get("caller", "")
                log.info("twilio stream started", extra={"call_id": self.call_id})
                return
            raise RuntimeError(f"unexpected first Twilio event: {ev}")

    async def events(self) -> AsyncIterator[Event]:
        try:
            while True:
                msg = json.loads(await self.ws.receive_text())
                ev = msg.get("event")
                if ev == "media":
                    if msg["media"].get("track", "inbound") != "inbound":
                        continue
                    yield AudioIn(pcm16=ulaw_to_pcm16(base64.b64decode(msg["media"]["payload"])))
                elif ev == "mark":
                    yield MarkPlayed(name=msg["mark"]["name"])
                elif ev == "stop":
                    yield CallEnded(reason="caller_hangup")
                    return
        except WebSocketDisconnect:
            yield CallEnded(reason="socket_closed")
        finally:
            self._closed = True

    async def _send(self, payload: dict) -> None:
        if self._closed:
            return
        async with self._send_lock:
            try:
                await self.ws.send_text(json.dumps(payload))
            except Exception:  # socket already gone
                self._closed = True

    async def send_audio(self, ulaw: bytes) -> None:
        await self._send(
            {"event": "media", "streamSid": self.stream_sid,
             "media": {"payload": base64.b64encode(ulaw).decode()}}
        )

    async def send_mark(self, name: str) -> None:
        await self._send({"event": "mark", "streamSid": self.stream_sid, "mark": {"name": name}})

    async def clear(self) -> None:
        await self._send({"event": "clear", "streamSid": self.stream_sid})

    def _rest_client(self):
        real_sid = self._account_sid.startswith("AC") and len(self._account_sid) == 34
        real_call = self.call_sid.startswith("CA") and len(self.call_sid) == 34
        if not (real_sid and self._auth_token and real_call):
            return None  # placeholders, or a local test client that isn't a real Twilio call
        from twilio.rest import Client

        return Client(self._account_sid, self._auth_token)

    async def hangup(self) -> None:
        client = self._rest_client()
        if client:
            try:
                await asyncio.to_thread(lambda: client.calls(self.call_sid).update(status="completed"))
            except Exception:
                log.exception("twilio hangup via REST failed")
        # With <Connect><Stream>, closing the socket also ends the stream and the call.
        self._closed = True
        try:
            await self.ws.close()
        except Exception:
            pass

    async def transfer(self, number: str) -> bool:
        client = self._rest_client()
        if not client or not number:
            return False
        twiml = f"<Response><Dial>{escape(number)}</Dial></Response>"
        try:
            await asyncio.to_thread(lambda: client.calls(self.call_sid).update(twiml=twiml))
            return True
        except Exception:
            log.exception("twilio transfer failed")
            return False
