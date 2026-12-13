"""check_availability tool."""

from __future__ import annotations

from datetime import date, datetime, timedelta

from vaanidesk.agent.tools.registry import Tool, ToolContext, ToolResult
from vaanidesk.business import Doctor

PART_OF_DAY = {"morning": (0, 12), "afternoon": (12, 16), "evening": (16, 24)}


def spoken_time(dt: datetime) -> str:
    return dt.strftime("%I:%M %p").lstrip("0")


async def free_slots(ctx: ToolContext, doctor: Doctor, day: date, part: str | None = None) -> list[datetime]:
    now = ctx.clock.now()
    booked = await ctx.repo.booked_starts(doctor.id, day)
    slots = [s for s in ctx.business.slots_for(doctor, day) if s > now + timedelta(minutes=30) and s not in booked]
    if part in PART_OF_DAY:
        lo, hi = PART_OF_DAY[part]
        slots = [s for s in slots if lo <= s.hour < hi]
    return slots


async def check_availability(ctx: ToolContext, args: dict) -> ToolResult:
    try:
        day = date.fromisoformat(args["date"])
    except (KeyError, ValueError):
        return ToolResult({"error": "date must be YYYY-MM-DD"}, ok=False)
    today = ctx.clock.now().date()
    if day < today:
        return ToolResult({"error": "that date is in the past"}, ok=False)
    if day > today + timedelta(days=ctx.business.booking_horizon_days):
        return ToolResult({"error": f"bookings open only {ctx.business.booking_horizon_days} days ahead"}, ok=False)

    if args.get("doctor_id"):
        d = ctx.business.doctor(args["doctor_id"])
        doctors = [d] if d else []
    else:
        doctors = ctx.business.find_doctors(args.get("specialty"))
    if not doctors:
        return ToolResult({"error": "no matching doctor",
                           "available_specialties": sorted({d.specialty for d in ctx.business.doctors})}, ok=False)

    part = args.get("part_of_day")
    results = []
    for d in doctors:
        slots = await free_slots(ctx, d, day, part)
        entry = {"doctor_id": d.id, "doctor_name": d.name, "specialty": d.specialty, "fee_inr": d.fee_inr,
                 "slots": [s.strftime("%Y-%m-%dT%H:%M") for s in slots[:6]],
                 "spoken": [spoken_time(s) for s in slots[:6]]}
        if not slots:
            # Look ahead so the agent can offer the next option instead of a dead end.
            for offset in range(1, ctx.business.booking_horizon_days + 1):
                nd = day + timedelta(days=offset)
                nxt = await free_slots(ctx, d, nd, part)
                if nxt:
                    entry["next_available"] = {"date": nd.isoformat(), "weekday": nd.strftime("%A"),
                                               "slots": [s.strftime("%Y-%m-%dT%H:%M") for s in nxt[:3]],
                                               "spoken": [spoken_time(s) for s in nxt[:3]]}
                    break
        results.append(entry)
    return ToolResult({"date": day.isoformat(), "weekday": day.strftime("%A"), "results": results})


TOOL = Tool(
    name="check_availability",
    description="Find free appointment slots for a date. Filter by doctor_id or specialty and optionally part of day.",
    parameters={
        "type": "object",
        "properties": {
            "date": {"type": "string", "description": "YYYY-MM-DD"},
            "doctor_id": {"type": "string", "description": "e.g. dr_mehta"},
            "specialty": {"type": "string", "description": "e.g. dermatologist, pediatrician"},
            "part_of_day": {"type": "string", "enum": ["morning", "afternoon", "evening"]},
        },
        "required": ["date"],
    },
    handler=check_availability,
)
