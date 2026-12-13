"""Web UI: the browser call page plus small JSON endpoints it polls for live call state."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import HTMLResponse

from vaanidesk.utils.clock import mono_ms

router = APIRouter()
PAGE = Path(__file__).resolve().parents[1] / "web" / "index.html"
MAX_KEPT_CALLS = 10


def register_call(app, call_id: str, orchestrator) -> None:
    """Remember recent calls so the UI can show their live state (newest 10 kept)."""
    calls = getattr(app.state, "calls", None)
    if calls is None:
        calls = OrderedDict()
        app.state.calls = calls
    calls[call_id] = orchestrator
    while len(calls) > MAX_KEPT_CALLS:
        calls.popitem(last=False)


def active_calls(app) -> int:
    return sum(1 for orch in (getattr(app.state, "calls", None) or {}).values() if not orch._stop)


@router.get("/", response_class=HTMLResponse)
async def call_page() -> HTMLResponse:
    return HTMLResponse(PAGE.read_text(encoding="utf-8"))


@router.get("/api/live/{call_id}")
async def live_call(call_id: str, request: Request) -> dict:
    orch = (getattr(request.app.state, "calls", None) or {}).get(call_id)
    if orch is None:
        raise HTTPException(status_code=404, detail="call not found")
    return jsonable_encoder({
        "active": not orch._stop,
        "outcome": orch.outcome,
        "agent_speaking": orch._agent_speaking(),
        "user_speaking": orch.user_speaking,
        "duration_s": round((mono_ms() - orch.started_ts) / 1000, 1),
        "transcript": orch.transcript,
        "turns": [t.summary() for t in orch.turns],
        "tools": orch.agent.ctx.tool_log[-20:],
        "interruptions": orch.interruptions,
        "backchannels_ignored": orch.backchannels_ignored,
    })


@router.get("/api/appointments")
async def appointments(request: Request) -> list[dict]:
    services = request.app.state.services
    items = sorted(await services.repo.all(), key=lambda a: a.start)
    out = []
    for a in items:
        doctor = services.business.doctor(a.doctor_id)
        out.append(a.to_public(doctor.name if doctor else a.doctor_id))
    return out
