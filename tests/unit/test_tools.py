import json
from datetime import datetime

from vaanidesk.agent.agent import default_registry
from vaanidesk.db.models import Appointment

REG = default_registry()


async def call(ctx, name, user_said="", **args):
    ctx.last_user_text = lambda: user_said
    return await REG.execute(ctx, name, json.dumps(args))


async def test_availability_respects_doctor_days(tool_ctx):
    # Dr. Rao (dermatologist) does not work Tuesdays -> no slots, but suggests next day
    r = await call(tool_ctx, "check_availability", date="2026-12-15", specialty="dermatologist")
    entry = r.content["results"][0]
    assert entry["slots"] == []
    assert entry["next_available"]["date"] == "2026-12-16"


async def test_availability_part_of_day_and_past(tool_ctx):
    r = await call(tool_ctx, "check_availability", date="2026-12-15", doctor_id="dr_mehta", part_of_day="evening")
    assert r.ok and all(s.endswith(("T16:00", "T16:30", "T17:00", "T17:30", "T18:00", "T18:30"))
                        for s in r.content["results"][0]["slots"])
    past = await call(tool_ctx, "check_availability", date="2026-12-01")
    assert not past.ok


async def test_today_excludes_slots_too_soon(tool_ctx):
    # now = Monday 09:30 -> 10:00 slot is within 30 minutes and must not be offered
    r = await call(tool_ctx, "check_availability", date="2026-12-14", doctor_id="dr_mehta")
    assert "2026-12-14T10:00" not in r.content["results"][0]["slots"]
    assert "2026-12-14T10:30" in r.content["results"][0]["slots"]


async def test_booking_requires_confirmation(tool_ctx, repo):
    args = dict(patient_name="Rahul", doctor_id="dr_mehta", start_time="2026-12-15T17:00")
    r = await call(tool_ctx, "book_appointment", user_said="5 PM", caller_confirmed=True, **args)
    assert not r.ok and "NOT EXECUTED" in r.content["error"]
    assert await repo.all() == []
    r = await call(tool_ctx, "book_appointment", user_said="haan, book kar do", caller_confirmed=True, **args)
    assert r.ok and r.content["booked"]
    assert len(await repo.all()) == 1


async def test_double_booking_prevented(tool_ctx):
    args = dict(patient_name="Asha", doctor_id="dr_mehta", start_time="2026-12-15T17:00", caller_confirmed=True)
    assert (await call(tool_ctx, "book_appointment", "yes", **args)).ok
    second = await call(tool_ctx, "book_appointment", "yes", **{**args, "patient_name": "Bina"})
    assert not second.ok


async def test_invalid_slot_rejected(tool_ctx):
    r = await call(tool_ctx, "book_appointment", "yes", patient_name="Asha", doctor_id="dr_rao",
                   start_time="2026-12-15T11:00", caller_confirmed=True)  # Rao doesn't work Tuesday
    assert not r.ok


async def test_find_reschedule_cancel(tool_ctx, repo, business):
    await repo.create(Appointment(id="apt_x", patient_name="Rahul", phone="+91 98123 45678", doctor_id="dr_mehta",
                                  start=datetime(2026, 12, 15, 17, 0, tzinfo=business.tz)))
    found = await call(tool_ctx, "find_appointments")
    assert found.content["appointments"][0]["appointment_id"] == "apt_x"
    moved = await call(tool_ctx, "reschedule_appointment", "yes", appointment_id="apt_x",
                       new_start_time="2026-12-16T18:00", caller_confirmed=True)
    assert moved.ok and moved.content["start"] == "2026-12-16T18:00"
    cancelled = await call(tool_ctx, "cancel_appointment", "haan cancel kar do", appointment_id="apt_x",
                           caller_confirmed=True)
    assert cancelled.ok and (await repo.get("apt_x")).status == "cancelled"


async def test_bad_json_and_unknown_tool_are_handled(tool_ctx):
    tool_ctx.last_user_text = lambda: ""
    r = await REG.execute(tool_ctx, "check_availability", "{not json")
    assert not r.ok
    r = await REG.execute(tool_ctx, "launch_rocket", "{}")
    assert not r.ok
    assert len(tool_ctx.tool_log) == 2


async def test_control_tools(tool_ctx):
    assert (await call(tool_ctx, "end_call")).control == "end_call"
    assert (await call(tool_ctx, "transfer_to_human", reason="billing")).control == "transfer"


def test_prompt_contains_dates_and_doctors(make_agent):
    from tests.fakes import ScriptedLLM

    agent = make_agent(ScriptedLLM([]))
    prompt = agent.prompts.build("+919812345678")
    assert "Tuesday 2026-12-15 (tomorrow / kal)" in prompt
    assert "Sunday 2026-12-20 - CLINIC CLOSED" in prompt
    assert "dr_rao" in prompt and "{" not in prompt.split("## Today")[1][:50]
