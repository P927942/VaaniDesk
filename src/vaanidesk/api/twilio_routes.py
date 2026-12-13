"""Twilio endpoints.

POST /voice  - Twilio "A call comes in" webhook. Returns TwiML that opens a
               bidirectional media stream to /media.
WS   /media  - The media stream. One CallOrchestrator per connection.
"""

from __future__ import annotations

import hmac
import logging
from xml.sax.saxutils import quoteattr

from fastapi import APIRouter, HTTPException, Request, WebSocket
from fastapi.responses import Response

from vaanidesk.api.ui import active_calls, register_call
from vaanidesk.transport.twilio_ws import TwilioTransport

log = logging.getLogger(__name__)
router = APIRouter()


@router.post("/voice")
async def voice_webhook(request: Request) -> Response:
    services = request.app.state.services
    sec = services.settings.secrets
    form = dict(await request.form())

    if sec.validate_twilio_signature:
        from twilio.request_validator import RequestValidator

        url = f"https://{sec.public_host}{request.url.path}"
        signature = request.headers.get("X-Twilio-Signature", "")
        if not RequestValidator(sec.twilio_auth_token).validate(url, form, signature):
            raise HTTPException(status_code=403, detail="invalid Twilio signature")

    caller = str(form.get("From", ""))
    stream_url = f"wss://{sec.public_host}/media"
    twiml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response><Connect>"
        f"<Stream url={quoteattr(stream_url)}>"
        f"<Parameter name=\"caller\" value={quoteattr(caller)} />"
        f"<Parameter name=\"access_code\" value={quoteattr(sec.demo_access_code)} />"
        "</Stream>"
        "</Connect></Response>"
    )
    return Response(content=twiml, media_type="application/xml")


@router.websocket("/media")
async def media_stream(ws: WebSocket) -> None:
    services = ws.app.state.services
    sec = services.settings.secrets
    await ws.accept()
    transport = TwilioTransport(ws, sec.twilio_account_sid, sec.twilio_auth_token)
    try:
        await transport.start()
    except Exception:
        log.exception("media stream failed to start")
        await ws.close()
        return
    if sec.demo_access_code and not hmac.compare_digest(
        str(transport.params.get("access_code", "")), sec.demo_access_code
    ):
        log.warning("call refused: wrong access code", extra={"call_id": transport.call_id})
        await ws.close(code=4401, reason="wrong access code")
        return
    if active_calls(ws.app) >= sec.max_active_calls:
        log.warning("call refused: too many active calls", extra={"call_id": transport.call_id})
        await ws.close(code=4429, reason="too many active calls")
        return
    orchestrator = services.build_call(transport)
    register_call(ws.app, transport.call_id, orchestrator)  # lets the web UI show this call live
    await orchestrator.run()
