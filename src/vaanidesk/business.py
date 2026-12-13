"""Business profile (clinic doctors, hours, slot rules) loaded from YAML."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel

WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


class Doctor(BaseModel):
    id: str
    name: str
    specialty: str
    days: list[str]
    fee_inr: int


class BusinessProfile(BaseModel):
    name: str
    short_name: str
    agent_name: str
    timezone: str
    address: str
    phone: str
    slot_minutes: int = 30
    booking_horizon_days: int = 14
    hours: dict[str, list[list[str]]]
    doctors: list[Doctor]

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    def doctor(self, doctor_id: str) -> Doctor | None:
        return next((d for d in self.doctors if d.id == doctor_id), None)

    def find_doctors(self, specialty: str | None = None) -> list[Doctor]:
        if not specialty:
            return list(self.doctors)
        s = specialty.lower().strip()
        return [d for d in self.doctors if s in d.specialty.lower() or d.specialty.lower() in s]

    def slots_for(self, doctor: Doctor, day: date) -> list[datetime]:
        """All bookable slot start times (tz-aware) for a doctor on a day, ignoring existing bookings."""
        wd = WEEKDAYS[day.weekday()]
        if wd not in doctor.days:
            return []
        out: list[datetime] = []
        step = timedelta(minutes=self.slot_minutes)
        for start_s, end_s in self.hours.get(wd, []):
            start = datetime.combine(day, time.fromisoformat(start_s), tzinfo=self.tz)
            end = datetime.combine(day, time.fromisoformat(end_s), tzinfo=self.tz)
            t = start
            while t + step <= end:
                out.append(t)
                t += step
        return out


def load_business(path: str | Path) -> BusinessProfile:
    return BusinessProfile.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
