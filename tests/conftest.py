from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from vaanidesk.agent.agent import VoiceAgent, default_registry
from vaanidesk.agent.prompts import PromptBuilder
from vaanidesk.agent.tools.registry import ToolContext
from vaanidesk.business import load_business
from vaanidesk.config import AppCfg, BargeInCfg, ConversationCfg, TurnCfg, load_settings
from vaanidesk.db.repository import InMemoryAppointmentRepository
from vaanidesk.utils.clock import FixedClock

ROOT = Path(__file__).resolve().parents[1]
MONDAY = datetime.fromisoformat("2026-12-14T09:30:00+05:30")


@pytest.fixture
def app_cfg() -> AppCfg:
    cfg = load_settings(ROOT / "configs" / "settings.yaml").app
    cfg.runs_dir = str(ROOT / "runs" / "test")
    cfg.turn = TurnCfg(eot_mode="heuristic", complete_wait_ms=10, incomplete_wait_ms=250)
    cfg.barge_in = BargeInCfg(min_speech_ms=50, confirm_words=2, force_after_ms=400)
    cfg.conversation = ConversationCfg(greeting="Hello, Sunrise Clinic.", silence_reprompt_s=60,
                                       filler_phrases={"en": ["One moment."]})
    return cfg


@pytest.fixture
def business():
    return load_business(ROOT / "configs" / "business" / "clinic.yaml")


@pytest.fixture
def clock():
    return FixedClock(MONDAY)


@pytest.fixture
def repo():
    return InMemoryAppointmentRepository()


@pytest.fixture
def tool_ctx(business, repo, clock):
    return ToolContext(business=business, repo=repo, clock=clock, caller_phone="+919812345678", call_id="t")


@pytest.fixture
def make_agent(business, tool_ctx, clock):
    def _make(llm):
        prompts = PromptBuilder(ROOT / "configs" / "prompts" / "system_prompt.md", business, clock)
        return VoiceAgent(llm, default_registry(), tool_ctx, prompts, max_tool_rounds=4)

    return _make
