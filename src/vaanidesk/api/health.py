"""Health and Prometheus metrics endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

router = APIRouter()


@router.get("/health")
async def health(request: Request) -> dict:
    s = request.app.state.services
    sec = s.settings.secrets
    return {
        "status": "ok",
        "storage": sec.storage_backend,
        "knowledge_base": s.retriever is not None,
        "providers_configured": {
            "llm": f"{s.settings.app.llm.provider}:{s.settings.app.llm.chat_model}",
            "llm_key": bool(s.settings.llm_api_key),
            "deepgram": bool(sec.deepgram_api_key),
            "cartesia": bool(sec.cartesia_api_key),
            "twilio": bool(sec.twilio_account_sid and sec.twilio_auth_token),
        },
    }


@router.get("/metrics")
async def prometheus_metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest().decode(), media_type=CONTENT_TYPE_LATEST)
