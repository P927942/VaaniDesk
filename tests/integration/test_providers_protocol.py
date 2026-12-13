"""Deepgram / Cartesia clients against local mock WebSocket servers (protocol-level tests)."""

from __future__ import annotations

import asyncio
import base64
import json

from websockets.asyncio.server import serve

from vaanidesk.config import STTCfg, TTSCfg
from vaanidesk.pipeline.events import Transcript, UtteranceEnd
from vaanidesk.speech.stt import deepgram
from vaanidesk.speech.tts import cartesia


async def test_deepgram_client_parses_results(monkeypatch):
    seen = {}

    async def handler(ws):
        seen["auth"] = ws.request.headers.get("Authorization")
        seen["path"] = ws.request.path
        audio = await ws.recv()
        seen["audio_len"] = len(audio)
        await ws.send(json.dumps({"type": "Results", "is_final": False, "speech_final": False,
                                  "channel": {"alternatives": [{"transcript": "kal shaam"}]}}))
        await ws.send(json.dumps({"type": "Results", "is_final": True, "speech_final": True,
                                  "channel": {"alternatives": [{"transcript": "kal shaam 5 baje", "languages": ["hi"]}]}}))
        await ws.send(json.dumps({"type": "UtteranceEnd"}))
        await asyncio.sleep(0.2)

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(deepgram, "DEEPGRAM_URL", f"ws://127.0.0.1:{port}/v1/listen")
        stt = deepgram.DeepgramSTT("KEY", STTCfg())
        await stt.start()
        await stt.send_audio(b"\x00\x00" * 160)
        events = []
        async for ev in stt.events():
            events.append(ev)
            if isinstance(ev, UtteranceEnd):
                break
        await stt.close()

    assert seen["auth"] == "Token KEY"
    assert "model=nova-3" in seen["path"] and "language=multi" in seen["path"] and "encoding=linear16" in seen["path"]
    assert seen["audio_len"] == 320
    assert isinstance(events[0], Transcript) and not events[0].is_final
    assert events[1].text == "kal shaam 5 baje" and events[1].speech_final and events[1].language == "hi"
    assert stt.audio_seconds == 0.02


async def test_cartesia_client_streams_and_cancels(monkeypatch):
    requests = []

    async def handler(ws):
        async for raw in ws:
            msg = json.loads(raw)
            requests.append(msg)
            if msg.get("cancel"):
                continue
            for _ in range(3):
                await ws.send(json.dumps({"type": "chunk", "context_id": msg["context_id"],
                                          "data": base64.b64encode(b"\x7f" * 400).decode(), "done": False}))
            await ws.send(json.dumps({"type": "done", "context_id": msg["context_id"], "done": True}))

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(cartesia, "CARTESIA_URL", f"ws://127.0.0.1:{port}/tts/websocket")
        tts = cartesia.CartesiaTTS("KEY", TTSCfg(voice_id="v1"))
        await tts.start()
        chunks = [c async for c in tts.synthesize("Hello there.", "ctx1")]
        hindi = [c async for c in tts.synthesize("कल शाम 5 बजे।", "ctx2")]
        await tts.cancel("ctx3")
        await asyncio.sleep(0.05)
        await tts.close()

    assert chunks == [b"\x7f" * 400] * 3 and len(hindi) == 3
    r0 = requests[0]
    assert r0["output_format"] == {"container": "raw", "encoding": "pcm_mulaw", "sample_rate": 8000}
    assert r0["language"] == "en" and requests[1]["language"] == "hi"
    assert r0["voice"] == {"mode": "id", "id": "v1"} and r0["continue"] is False
    assert requests[2] == {"context_id": "ctx3", "cancel": True}
    assert tts.characters == len("Hello there.") + len("कल शाम 5 बजे।")
