"""HTTP + WebSocket API with the real Twilio protocol handling (providers faked)."""

from __future__ import annotations

import base64
import json

from fastapi.testclient import TestClient

from tests.fakes import FakeSTT, FakeTTS, FakeVAD, ScriptedLLM
from vaanidesk.main import app
from vaanidesk.pipeline.orchestrator import CallOrchestrator
from vaanidesk.turn.semantic_eot import EndOfTurnDetector


def test_voice_webhook_returns_stream_twiml():
    with TestClient(app) as client:
        r = client.post("/voice", data={"From": "+919812345678", "CallSid": "CA123"})
        assert r.status_code == 200
        assert "<Connect><Stream url=\"wss://" in r.text and "/media\"" in r.text
        assert '<Parameter name="caller" value="+919812345678" />' in r.text


def test_health_and_metrics():
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["status"] == "ok" and "providers_configured" in h
        assert "vaani_voice_to_voice_ms" in client.get("/metrics").text


def test_media_stream_speaks_twilio_protocol(app_cfg, make_agent):
    with TestClient(app) as client:
        services = app.state.services

        def build_call(transport):
            return CallOrchestrator(cfg=app_cfg, transport=transport, stt=FakeSTT(), tts=FakeTTS(),
                                    vad=FakeVAD(), agent=make_agent(ScriptedLLM([])),
                                    eot=EndOfTurnDetector(app_cfg.turn), write_trace=False)

        services.build_call = build_call
        with client.websocket_connect("/media") as ws:
            ws.send_text(json.dumps({"event": "connected"}))
            ws.send_text(json.dumps({"event": "start", "start": {
                "streamSid": "MZ1", "callSid": "CA1", "customParameters": {"caller": "+919812345678"}}}))
            ws.send_text(json.dumps({"event": "media", "media": {"track": "inbound",
                                                                  "payload": base64.b64encode(b"\xff" * 160).decode()}}))
            media, mark = 0, None
            while mark is None:
                msg = json.loads(ws.receive_text())
                assert msg["streamSid"] == "MZ1"
                if msg["event"] == "media":
                    assert base64.b64decode(msg["media"]["payload"])
                    media += 1
                elif msg["event"] == "mark":
                    mark = msg["mark"]["name"]
            assert media >= 1 and mark.startswith("r1:")  # greeting audio followed by its playback mark
            ws.send_text(json.dumps({"event": "mark", "streamSid": "MZ1", "mark": {"name": mark}}))
            ws.send_text(json.dumps({"event": "stop", "streamSid": "MZ1"}))
