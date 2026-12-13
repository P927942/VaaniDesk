"""Web UI: page is served, a browser-style call shows up in /api/live, appointments list works."""

from __future__ import annotations

import base64
import json

from fastapi.testclient import TestClient

from tests.fakes import FakeSTT, FakeTTS, FakeVAD, ScriptedLLM
from vaanidesk.main import app
from vaanidesk.pipeline.orchestrator import CallOrchestrator
from vaanidesk.turn.semantic_eot import EndOfTurnDetector


def test_ui_page_is_served():
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200 and "VaaniDesk" in r.text and "Start call" in r.text


def test_live_call_state_and_appointments(app_cfg, make_agent):
    with TestClient(app) as client:
        def build_call(transport):
            return CallOrchestrator(cfg=app_cfg, transport=transport, stt=FakeSTT(), tts=FakeTTS(), vad=FakeVAD(),
                                    agent=make_agent(ScriptedLLM([])), eot=EndOfTurnDetector(app_cfg.turn),
                                    write_trace=False)

        app.state.services.build_call = build_call
        with client.websocket_connect("/media") as ws:
            ws.send_text(json.dumps({"event": "start", "start": {"streamSid": "MZ9", "callSid": "CA-web-test1",
                                                                  "customParameters": {"caller": "+919812345678"}}}))
            mark = None
            while mark is None:  # greeting audio, then its playback mark
                msg = json.loads(ws.receive_text())
                if msg["event"] == "mark":
                    mark = msg["mark"]["name"]
            ws.send_text(json.dumps({"event": "mark", "streamSid": "MZ9", "mark": {"name": mark}}))
            live = {}
            for _ in range(50):  # wait for the greeting to be recorded
                live = client.get("/api/live/CA-web-test1").json()
                if live["transcript"]:
                    break
            assert live["active"] is True
            assert live["transcript"][0] == {"role": "assistant", "text": "Hello, Sunrise Clinic."}
            assert {"turns", "tools", "interruptions", "agent_speaking"} <= live.keys()
            ws.send_text(json.dumps({"event": "media", "media": {"payload": base64.b64encode(b"\xff" * 160).decode()}}))
            ws.send_text(json.dumps({"event": "stop", "streamSid": "MZ9"}))

        assert client.get("/api/live/does-not-exist").status_code == 404
        assert client.get("/api/appointments").json() == []


def test_access_code_and_call_limit(app_cfg, make_agent):
    with TestClient(app) as client:
        sec = app.state.services.settings.secrets
        old_code, old_max = sec.demo_access_code, sec.max_active_calls
        sec.demo_access_code = "s3cret"
        try:
            with client.websocket_connect("/media") as ws:
                ws.send_text(json.dumps({"event": "start", "start": {"streamSid": "MZ1", "callSid": "CA-web-x",
                                                                      "customParameters": {"access_code": "nope"}}}))
                msg = ws.receive()
                assert msg["type"] == "websocket.close" and msg["code"] == 4401
            sec.demo_access_code = ""
            sec.max_active_calls = 0
            with client.websocket_connect("/media") as ws:
                ws.send_text(json.dumps({"event": "start", "start": {"streamSid": "MZ2", "callSid": "CA-web-y"}}))
                msg = ws.receive()
                assert msg["type"] == "websocket.close" and msg["code"] == 4429
        finally:
            sec.demo_access_code, sec.max_active_calls = old_code, old_max
        twiml = client.post("/voice", data={"From": "+919812345678"}).text
        assert '<Parameter name="access_code"' in twiml
