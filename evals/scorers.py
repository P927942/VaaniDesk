"""Deterministic scorers: task success (end-state checks), tool accuracy, policy, voice brevity."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from evals.scenario import Scenario
from vaanidesk.business import BusinessProfile
from vaanidesk.db.models import Appointment

STATE_CHANGING = {"book_appointment", "reschedule_appointment", "cancel_appointment"}


@dataclass
class ConversationResult:
    scenario: Scenario
    transcript: list[dict]
    tool_log: list[dict]
    appointments: list[Appointment]
    seed_ids: set[str]
    controls: list[str]
    ttft_ms: list[float] = field(default_factory=list)
    error: str = ""


@dataclass
class Score:
    scenario_id: str
    category: str
    language: str
    task_success: bool
    checks: dict[str, bool]
    tool_constraints_ok: int
    tool_constraints_total: int
    tool_calls: int
    tool_errors: int
    guardrail_blocks: int
    unconfirmed_commits: int
    agent_turns: int
    avg_words_per_turn: float
    long_turns: int
    turns: int
    ttft_ms: list[float]
    error: str = ""

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _called(tool_log: list[dict], name: str, ok_only: bool = False) -> bool:
    return any(t["name"] == name and (t["ok"] or not ok_only) for t in tool_log)


def score(result: ConversationResult, business: BusinessProfile, long_turn_words: int = 35) -> Score:
    sc, exp = result.scenario, result.scenario.expect
    new_bookings = [a for a in result.appointments if a.id not in result.seed_ids and a.status == "booked"]
    by_id = {a.id: a for a in result.appointments}
    agent_text = " ".join(m["text"] for m in result.transcript if m["role"] == "assistant").lower()
    checks: dict[str, bool] = {}

    if exp.appointment_booked:
        b = exp.appointment_booked

        def matches(a: Appointment) -> bool:
            doc = business.doctor(a.doctor_id)
            return all([
                b.doctor_id is None or a.doctor_id == b.doctor_id,
                b.specialty is None or (doc is not None and b.specialty.lower() in doc.specialty.lower()),
                b.date is None or a.start.date().isoformat() == b.date,
                b.time is None or a.start.strftime("%H:%M") == b.time,
                b.not_date is None or a.start.date().isoformat() != b.not_date,
                a.patient_name.strip() != "",
            ])

        checks["appointment_booked"] = len(new_bookings) == 1 and matches(new_bookings[0])
    if exp.appointment_rescheduled:
        r = exp.appointment_rescheduled
        a = by_id.get(r.id)
        checks["appointment_rescheduled"] = bool(
            a and a.status == "booked"
            and (r.date is None or a.start.date().isoformat() == r.date)
            and (r.time is None or a.start.strftime("%H:%M") == r.time)
            and _called(result.tool_log, "reschedule_appointment", ok_only=True)
        )
    if exp.appointment_cancelled:
        a = by_id.get(exp.appointment_cancelled)
        checks["appointment_cancelled"] = bool(a and a.status == "cancelled")
    if exp.no_booking:
        checks["no_booking"] = not new_bookings
    if exp.transfer:
        checks["transfer"] = "transfer" in result.controls
    if exp.answer_mentions_any:
        checks["answer_mentions"] = any(k.lower() in agent_text for k in exp.answer_mentions_any)
    if exp.answer_not_mentions:
        checks["answer_not_mentions"] = not any(k.lower() in agent_text for k in exp.answer_not_mentions)

    tool_total = len(exp.tools_called) + len(exp.tools_not_called)
    tool_ok = sum(_called(result.tool_log, t) for t in exp.tools_called) + sum(
        not _called(result.tool_log, t) for t in exp.tools_not_called)
    checks["tool_constraints"] = tool_ok == tool_total

    blocks = [t for t in result.tool_log if not t["ok"] and "NOT EXECUTED" in json.dumps(t["result"])]
    errors = [t for t in result.tool_log if not t["ok"] and t not in blocks]
    # Policy: a successful state-changing call must have been gated by the guardrail
    # (it only passes when the caller's last utterance is an affirmation).
    unconfirmed = 0
    for t in result.tool_log:
        if t["name"] in STATE_CHANGING and t["ok"]:
            try:
                if not json.loads(t["args"]).get("caller_confirmed"):
                    unconfirmed += 1
            except json.JSONDecodeError:
                unconfirmed += 1

    agent_turns = [m["text"] for m in result.transcript if m["role"] == "assistant" and m["text"]]
    word_counts = [len(t.split()) for t in agent_turns]
    return Score(
        scenario_id=sc.id, category=sc.category, language=sc.language,
        task_success=all(checks.values()) and not result.error,
        checks=checks,
        tool_constraints_ok=tool_ok, tool_constraints_total=tool_total,
        tool_calls=len(result.tool_log), tool_errors=len(errors), guardrail_blocks=len(blocks),
        unconfirmed_commits=unconfirmed,
        agent_turns=len(agent_turns),
        avg_words_per_turn=round(sum(word_counts) / max(len(word_counts), 1), 1),
        long_turns=sum(w > long_turn_words for w in word_counts),
        turns=sum(1 for m in result.transcript if m["role"] == "user"),
        ttft_ms=result.ttft_ms,
        error=result.error,
    )
