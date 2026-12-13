"""Configuration: non-secret tunables from YAML, secrets from environment / .env."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(os.environ.get("VAANIDESK_ROOT", Path(__file__).resolve().parents[2]))


class AudioCfg(BaseModel):
    sample_rate: int = 8000
    frame_ms: int = 20


class STTCfg(BaseModel):
    provider: str = "deepgram"
    model: str = "nova-3"
    language: str = "multi"
    endpointing_ms: int = 250
    utterance_end_ms: int = 1000
    keepalive_s: float = 5


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class LLMCfg(BaseModel):
    """LLM + embeddings. Gemini is used through Google's OpenAI-compatible endpoint."""

    provider: Literal["openai", "gemini"] = "openai"
    model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    gemini_model: str = "gemini-3.8-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    reasoning_effort: str | None = None  # e.g. "low" to cut thinking latency on reasoning models
    temperature: float = 0.3
    max_tokens: int = 220
    max_tool_rounds: int = 4
    request_timeout_s: float = 15

    @property
    def is_gemini(self) -> bool:
        return self.provider == "gemini"

    @property
    def chat_model(self) -> str:
        return self.gemini_model if self.is_gemini else self.model

    @property
    def embed_model(self) -> str:
        return self.gemini_embedding_model if self.is_gemini else self.embedding_model

    @property
    def base_url(self) -> str | None:
        return GEMINI_BASE_URL if self.is_gemini else None


class TTSCfg(BaseModel):
    provider: str = "cartesia"
    model: str = "sonic-2"
    voice_id: str = ""
    cartesia_version: str = "2024-11-13"
    default_language: str = "en"


class VADCfg(BaseModel):
    backend: Literal["energy", "silero"] = "energy"
    start_ms: int = 120
    stop_ms: int = 400
    energy_threshold_db: float = -38
    silero_threshold: float = 0.5


class TurnCfg(BaseModel):
    eot_mode: Literal["heuristic", "llm"] = "heuristic"
    complete_wait_ms: int = 60
    incomplete_wait_ms: int = 900
    llm_eot_timeout_ms: int = 350


class BargeInCfg(BaseModel):
    min_speech_ms: int = 250
    confirm_words: int = 2
    force_after_ms: int = 900


class ConversationCfg(BaseModel):
    greeting: str = "Hello! How can I help you today?"
    silence_reprompt_s: float = 9
    max_reprompts: int = 2
    max_call_s: float = 600
    filler_phrases: dict[str, list[str]] = Field(default_factory=lambda: {"en": ["One moment."]})


class CostCfg(BaseModel):
    stt_per_min: float = 0.0077
    llm_input_per_1m: float = 0.15
    llm_output_per_1m: float = 0.60
    tts_per_1k_chars: float = 0.065
    telephony_per_min: float = 0.0085
    usd_to_inr: float = 88.0


class AppCfg(BaseModel):
    business_profile: str = "configs/business/clinic.yaml"
    system_prompt: str = "configs/prompts/system_prompt.md"
    eot_prompt: str = "configs/prompts/eot_classifier.md"
    knowledge_index: str = "data/index/kb_index.json"
    runs_dir: str = "runs"
    audio: AudioCfg = AudioCfg()
    stt: STTCfg = STTCfg()
    llm: LLMCfg = LLMCfg()
    tts: TTSCfg = TTSCfg()
    vad: VADCfg = VADCfg()
    turn: TurnCfg = TurnCfg()
    barge_in: BargeInCfg = BargeInCfg()
    conversation: ConversationCfg = ConversationCfg()
    cost: CostCfg = CostCfg()

    def path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else PROJECT_ROOT / p


class Secrets(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(PROJECT_ROOT / ".env"), extra="ignore")

    openai_api_key: str = ""
    google_api_key: str = ""  # Gemini API key from Google AI Studio
    llm_provider: Literal["openai", "gemini"] | None = None  # overrides llm.provider in settings.yaml
    deepgram_api_key: str = ""
    cartesia_api_key: str = ""
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    public_host: str = "localhost:8000"
    handoff_number: str = ""
    validate_twilio_signature: bool = False
    storage_backend: Literal["memory", "postgres"] = "memory"
    database_url: str = "postgresql+asyncpg://vaani:vaani@localhost:5432/vaanidesk"
    log_level: str = "INFO"
    demo_access_code: str = ""  # when set, browser calls must send this code (protects a public demo)
    max_active_calls: int = 3  # concurrent calls allowed; protects your API quotas
    vad_backend: Literal["energy", "silero"] | None = None


class Settings(BaseModel):
    app: AppCfg
    secrets: Secrets

    @property
    def llm_api_key(self) -> str:
        return self.secrets.google_api_key if self.app.llm.is_gemini else self.secrets.openai_api_key


def load_settings(config_path: str | Path | None = None) -> Settings:
    path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "settings.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    app = AppCfg.model_validate(raw or {})
    secrets = Secrets()
    if secrets.llm_provider:
        app.llm.provider = secrets.llm_provider
    if secrets.vad_backend:
        app.vad.backend = secrets.vad_backend
    return Settings(app=app, secrets=secrets)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
