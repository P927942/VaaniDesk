"""Eval scenario schema."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

DEFAULT_NOW = "2026-12-14T09:30:00+05:30"  # a Monday morning, IST


class CallerFacts(BaseModel):
    name: str = "Rahul Sharma"
    phone: str = "+919812345678"


class SeedAppointment(BaseModel):
    id: str
    doctor_id: str
    start: str  # local ISO, e.g. 2026-12-15T17:00
    patient_name: str = "Rahul Sharma"
    phone: str = "+919812345678"


class BookedExpect(BaseModel):
    doctor_id: str | None = None
    specialty: str | None = None
    date: str | None = None
    time: str | None = None  # HH:MM
    not_date: str | None = None


class MovedExpect(BaseModel):
    id: str
    date: str | None = None
    time: str | None = None


class Expectations(BaseModel):
    tools_called: list[str] = Field(default_factory=list)
    tools_not_called: list[str] = Field(default_factory=list)
    appointment_booked: BookedExpect | None = None
    appointment_rescheduled: MovedExpect | None = None
    appointment_cancelled: str | None = None
    no_booking: bool = False
    transfer: bool = False
    answer_mentions_any: list[str] = Field(default_factory=list)
    answer_not_mentions: list[str] = Field(default_factory=list)


class Scenario(BaseModel):
    id: str
    category: str = "general"
    description: str = ""
    language: str = "english"  # english | hinglish
    persona: str = "polite and clear"
    goal: str
    caller: CallerFacts = CallerFacts()
    seed_appointments: list[SeedAppointment] = Field(default_factory=list)
    now: str = DEFAULT_NOW
    max_turns: int = 12
    expect: Expectations = Expectations()


def load_scenarios(paths: list[str | Path]) -> list[Scenario]:
    out: list[Scenario] = []
    for p in paths:
        p = Path(p)
        files = sorted(p.glob("**/*.yaml")) if p.is_dir() else [p]
        for f in files:
            data = yaml.safe_load(f.read_text(encoding="utf-8"))
            items = data if isinstance(data, list) else [data]
            out.extend(Scenario.model_validate(d) for d in items)
    return out
