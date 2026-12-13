"""Dependency wiring: shared services (built once) and per-call pipelines."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI

from vaanidesk.agent.agent import VoiceAgent, default_registry
from vaanidesk.agent.prompts import PromptBuilder
from vaanidesk.agent.tools.registry import ToolContext
from vaanidesk.business import BusinessProfile, load_business
from vaanidesk.config import GEMINI_BASE_URL, Settings
from vaanidesk.db.repository import AppointmentRepository, InMemoryAppointmentRepository
from vaanidesk.llm.client import LLMClient, OpenAIChatClient
from vaanidesk.pipeline.orchestrator import CallOrchestrator
from vaanidesk.rag.embeddings import Embedder, HashEmbedder, OpenAIEmbedder
from vaanidesk.rag.retriever import InMemoryVectorStore, PgVectorStore, Retriever
from vaanidesk.speech.stt.deepgram import DeepgramSTT
from vaanidesk.speech.tts.cartesia import CartesiaTTS
from vaanidesk.speech.vad import VoiceActivityDetector
from vaanidesk.transport.base import AudioTransport
from vaanidesk.turn.semantic_eot import EndOfTurnDetector
from vaanidesk.utils.clock import Clock

log = logging.getLogger(__name__)


def make_embedder(name: str, settings: Settings) -> Embedder:
    """Rebuild the embedder an index was built with (stored as "<provider>:<model>")."""
    provider, _, model = name.partition(":")
    if provider == "openai":
        return OpenAIEmbedder(settings.secrets.openai_api_key, model=model)
    if provider == "gemini":
        return OpenAIEmbedder(settings.secrets.google_api_key, model=model, base_url=GEMINI_BASE_URL)
    return HashEmbedder()


def default_embedder(settings: Settings) -> tuple[Embedder, str]:
    llm = settings.app.llm
    return (OpenAIEmbedder(settings.llm_api_key, model=llm.embed_model, base_url=llm.base_url),
            f"{llm.provider}:{llm.embed_model}")


@dataclass
class Services:
    settings: Settings
    business: BusinessProfile
    repo: AppointmentRepository
    clock: Clock
    llm: LLMClient
    openai: AsyncOpenAI
    retriever: Retriever | None = None
    engine: Any = None
    extra: dict = field(default_factory=dict)

    @classmethod
    async def create(cls, settings: Settings) -> Services:
        app, sec = settings.app, settings.secrets
        business = load_business(app.path(app.business_profile))
        clock = Clock(business.timezone)
        openai_client = AsyncOpenAI(api_key=settings.llm_api_key or "missing", base_url=app.llm.base_url,
                                    timeout=app.llm.request_timeout_s, max_retries=1)
        llm = OpenAIChatClient(settings.llm_api_key, app.llm, client=openai_client)

        engine = None
        retriever = None
        if sec.storage_backend == "postgres":
            from vaanidesk.db.engine import init_engine
            from vaanidesk.db.repository import PostgresAppointmentRepository

            engine, sf = await init_engine(sec.database_url)
            repo: AppointmentRepository = PostgresAppointmentRepository(sf, business.tz)
            retriever = Retriever(default_embedder(settings)[0], PgVectorStore(sf))
        else:
            repo = InMemoryAppointmentRepository()
            index_path = app.path(app.knowledge_index)
            if index_path.exists():
                store, embedder_name = InMemoryVectorStore.load(index_path)
                retriever = Retriever(make_embedder(embedder_name, settings), store)
            else:
                log.warning("no knowledge index at %s - run `make ingest`", index_path)
        return cls(settings=settings, business=business, repo=repo, clock=clock, llm=llm,
                   openai=openai_client, retriever=retriever, engine=engine)

    def build_agent(self, caller_phone: str = "", call_id: str = "") -> VoiceAgent:
        app = self.settings.app
        ctx = ToolContext(business=self.business, repo=self.repo, clock=self.clock, retriever=self.retriever,
                          caller_phone=caller_phone, call_id=call_id)
        prompts = PromptBuilder(app.path(app.system_prompt), self.business, self.clock)
        return VoiceAgent(self.llm, default_registry(), ctx, prompts, app.llm.max_tool_rounds)

    def build_eot(self) -> EndOfTurnDetector:
        app = self.settings.app
        template = app.path(app.eot_prompt).read_text(encoding="utf-8")
        return EndOfTurnDetector(app.turn, llm_client=self.openai, prompt_template=template, model=app.llm.chat_model)

    def build_call(self, transport: AudioTransport) -> CallOrchestrator:
        app, sec = self.settings.app, self.settings.secrets
        return CallOrchestrator(
            cfg=app,
            transport=transport,
            stt=DeepgramSTT(sec.deepgram_api_key, app.stt, app.audio.sample_rate),
            tts=CartesiaTTS(sec.cartesia_api_key, app.tts, app.audio.sample_rate),
            vad=VoiceActivityDetector(app.vad, app.audio.sample_rate),
            agent=self.build_agent(transport.caller, transport.call_id),
            eot=self.build_eot(),
            handoff_number=sec.handoff_number,
        )

    async def close(self) -> None:
        if self.engine is not None:
            await self.engine.dispose()
