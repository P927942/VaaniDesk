"""FastAPI entrypoint.  Run:  uvicorn vaanidesk.main:app --host 0.0.0.0 --port 8000"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from vaanidesk import __version__
from vaanidesk.api import health, twilio_routes, ui
from vaanidesk.config import get_settings
from vaanidesk.services import Services
from vaanidesk.utils.logging import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.secrets.log_level)
    app.state.services = await Services.create(settings)
    try:
        yield
    finally:
        await app.state.services.close()


app = FastAPI(title="VaaniDesk", version=__version__, lifespan=lifespan)
app.include_router(health.router)
app.include_router(twilio_routes.router)
app.include_router(ui.router)
