"""Booking tools: book, find, reschedule, cancel."""

from __future__ import annotations

from datetime import datetime

from vaanidesk.agent.tools.availability import free_slots
from vaanidesk.agent.tools.registry import Tool, ToolContext, ToolResult
from vaanidesk.db.models import Appointment
from vaanidesk.db.repository import SlotTaken


def _parse_start(ctx: ToolContext, value: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return dt.replace(tzinfo=ctx.business.tz) if dt.tzinfo is None else dt.astimezone(ctx.business.tz)


async def _validate_slot(ctx: ToolContext, doctor_id: str, start: datetime) -> str | None:
    doctor = ctx.business.doctor(doctor_id)
    if doctor is None:
        return "unknown doctor_id"
    if start not in await free_slots(ctx, doctor, start.date()):
        return "slot not available - call check_availability and offer a returned slot"
    return None


def _public(ctx: ToolContext, a: Appointment) -> dict:
    d = ctx.business.doctor(a.doctor_id)
    return a.to_public(d.name if d else a.doctor_id)


async def book_appointment(ctx: ToolContext, args: dict) -> ToolResult:
    name = (args.get("patient_name") or "").strip()
    if len(name) < 2:
        return ToolResult({"error": "ask for the patient's name first"}, ok=False)
    start = _parse_start(ctx, args.get("start_time", ""))
    if start is None:
        return ToolResult({"error": "start_time must be YYYY-MM-DDTHH:MM"}, ok=False)
    err = await _validate_slot(ctx, args.get("doctor_id", ""), start)
    if err:
        return ToolResult({"error": err}, ok=False)
    appt = Appointment(patient_name=name, phone=args.get("phone") or ctx.caller_phone,
                       doctor_id=args["doctor_id"], start=start, created_by_call=ctx.call_id)
    try:
        await ctx.repo.create(appt)
    except SlotTaken:
        return ToolResult({"error": "slot was just taken by someone else - offer another"}, ok=False)
    return ToolResult({"booked": True, **_public(ctx, appt)})


async def find_appointments(ctx: ToolContext, args: dict) -> ToolResult:
    phone = args.get("phone") or ctx.caller_phone
    found = await ctx.repo.find(phone=phone, name=args.get("patient_name", ""))
    now = ctx.clock.now()
    upcoming = [a for a in found if a.start >= now]
    return ToolResult({"appointments": [_public(ctx, a) for a in upcoming]})


async def reschedule_appointment(ctx: ToolContext, args: dict) -> ToolResult:
    appt = await ctx.repo.get(args.get("appointment_id", ""))
    if appt is None or appt.status != "booked":
        return ToolResult({"error": "appointment not found - use find_appointments"}, ok=False)
    start = _parse_start(ctx, args.get("new_start_time", ""))
    if start is None:
        return ToolResult({"error": "new_start_time must be YYYY-MM-DDTHH:MM"}, ok=False)
    err = await _validate_slot(ctx, appt.doctor_id, start)
    if err:
        return ToolResult({"error": err}, ok=False)
    try:
        updated = await ctx.repo.reschedule(appt.id, start)
    except SlotTaken:
        return ToolResult({"error": "slot was just taken - offer another"}, ok=False)
    return ToolResult({"rescheduled": True, **_public(ctx, updated)})


async def cancel_appointment(ctx: ToolContext, args: dict) -> ToolResult:
    appt = await ctx.repo.get(args.get("appointment_id", ""))
    if appt is None or appt.status != "booked":
        return ToolResult({"error": "appointment not found - use find_appointments"}, ok=False)
    updated = await ctx.repo.cancel(appt.id)
    return ToolResult({"cancelled": True, **_public(ctx, updated)})


_CONFIRM = {"type": "boolean", "description": "true ONLY after the caller explicitly confirmed the read-back"}

TOOLS = [
    Tool(
        name="book_appointment",
        description="Book an appointment in a slot returned by check_availability. Requires caller confirmation.",
        parameters={
            "type": "object",
            "properties": {
                "patient_name": {"type": "string"},
                "doctor_id": {"type": "string"},
                "start_time": {"type": "string", "description": "YYYY-MM-DDTHH:MM from check_availability"},
                "phone": {"type": "string", "description": "only if different from the calling number"},
                "caller_confirmed": _CONFIRM,
            },
            "required": ["patient_name", "doctor_id", "start_time", "caller_confirmed"],
        },
        handler=book_appointment,
    ),
    Tool(
        name="find_appointments",
        description="Find the caller's upcoming appointments (by calling number, or a given phone/name).",
        parameters={
            "type": "object",
            "properties": {"phone": {"type": "string"}, "patient_name": {"type": "string"}},
        },
        handler=find_appointments,
    ),
    Tool(
        name="reschedule_appointment",
        description="Move an existing appointment to a new free slot (same doctor). Requires caller confirmation.",
        parameters={
            "type": "object",
            "properties": {
                "appointment_id": {"type": "string"},
                "new_start_time": {"type": "string", "description": "YYYY-MM-DDTHH:MM"},
                "caller_confirmed": _CONFIRM,
            },
            "required": ["appointment_id", "new_start_time", "caller_confirmed"],
        },
        handler=reschedule_appointment,
    ),
    Tool(
        name="cancel_appointment",
        description="Cancel an existing appointment. Requires caller confirmation.",
        parameters={
            "type": "object",
            "properties": {"appointment_id": {"type": "string"}, "caller_confirmed": _CONFIRM},
            "required": ["appointment_id", "caller_confirmed"],
        },
        handler=cancel_appointment,
    ),
]
