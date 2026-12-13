"""Builds the system prompt with live date context and business data."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from vaanidesk.business import WEEKDAYS, BusinessProfile
from vaanidesk.utils.clock import Clock

_HINDI_REL = {0: "today / aaj", 1: "tomorrow / kal", 2: "day after / parso"}


class PromptBuilder:
    def __init__(self, template_path: str | Path, business: BusinessProfile, clock: Clock):
        self.template = Path(template_path).read_text(encoding="utf-8")
        self.business = business
        self.clock = clock

    def build(self, caller_phone: str = "") -> str:
        b = self.business
        now = self.clock.now()
        date_lines = []
        for i in range(b.booking_horizon_days + 1):
            d = (now + timedelta(days=i)).date()
            tag = f" ({_HINDI_REL[i]})" if i in _HINDI_REL else ""
            closed = "" if b.hours.get(WEEKDAYS[d.weekday()]) else " - CLINIC CLOSED"
            date_lines.append(f"- {d.strftime('%A')} {d.isoformat()}{tag}{closed}")
        doctor_lines = [
            f"- {d.name} (id: {d.id}) - {d.specialty}, available {', '.join(x.title() for x in d.days)}, "
            f"fee Rs {d.fee_inr}"
            for d in b.doctors
        ]
        hours_lines = []
        for wd in WEEKDAYS:
            ranges = b.hours.get(wd) or []
            hours_lines.append(f"- {wd.title()}: " + (", ".join(f"{s}-{e}" for s, e in ranges) or "closed"))
        return self.template.format(
            agent_name=b.agent_name,
            business_name=b.name,
            now_human=now.strftime("%A %d %B %Y, %I:%M %p"),
            timezone=b.timezone,
            date_table="\n".join(date_lines),
            doctor_table="\n".join(doctor_lines),
            hours_table="\n".join(hours_lines),
            address=b.address,
            caller_phone=caller_phone or "unknown (ask for it)",
        )
