"""Generate a large, diverse scenario suite from templates (goal x persona x language).

    python -m evals.generate_scenarios --n 150

Dates are derived from the fixed eval clock (Monday 2026-12-14 09:30 IST) and each
doctor's working days, so every expected outcome is valid by construction.
"""

from __future__ import annotations

import argparse
import itertools
import random
from datetime import date, datetime, timedelta
from pathlib import Path

import yaml

from evals.scenario import DEFAULT_NOW

NOW = datetime.fromisoformat(DEFAULT_NOW)
WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
DOCTORS = {
    "dr_mehta": ("general physician", ["mon", "tue", "wed", "thu", "fri", "sat"], ["general physician", "regular doctor"]),
    "dr_rao": ("dermatologist", ["mon", "wed", "fri"], ["skin doctor", "dermatologist"]),
    "dr_khan": ("pediatrician", ["tue", "thu", "sat"], ["child specialist", "bachon ke doctor"]),
    "dr_iyer": ("orthopedic", ["mon", "thu"], ["bone doctor", "orthopedic"]),
}
PERSONAS = [
    "polite and clear",
    "in a hurry, gives short answers",
    "elderly and slightly confused, asks to repeat things",
    "talkative, adds unnecessary details",
]
NAMES = [("Rohit Kulkarni", "+919900011122"), ("Sneha Iyer", "+919900022233"), ("Arjun Mehta", "+919900033344"),
         ("Fatima Shaikh", "+919900044455"), ("Vikas Yadav", "+919900055566"), ("Ananya Das", "+919900066677")]
FAQS = [
    ("Ask if the clinic accepts UPI or cards for payment.", ["upi", "card"]),
    ("Ask whether a follow-up visit is free and within how many days.", ["7", "seven", "saat"]),
    ("Ask until what time blood samples are collected in the morning.", ["11", "eleven", "gyarah"]),
    ("Ask whether they do X-ray at the clinic.", ["lotus diagnostics", "x-ray", "refer"]),
    ("Ask which insurance companies are cashless.", ["star", "hdfc", "icici"]),
    ("Ask what the cancellation policy is.", ["2 hours", "two hours", "do ghante", "2 ghante"]),
]


def next_day_for(doctor_days: list[str], after: date, skip: int = 0) -> date:
    d, found = after + timedelta(days=1), 0
    while True:
        if WEEKDAYS[d.weekday()] in doctor_days:
            if found == skip:
                return d
            found += 1
        d += timedelta(days=1)


def booking(i: int, rng: random.Random, persona: str, lang: str) -> dict:
    doc_id = rng.choice(list(DOCTORS))
    spec, days, phrases = DOCTORS[doc_id]
    day = next_day_for(days, NOW.date(), skip=rng.randint(0, 2))
    part = rng.choice(["morning", "evening"]) if WEEKDAYS[day.weekday()] != "sat" else "morning"
    name, phone = rng.choice(NAMES)
    return {
        "id": f"gen_book_{i:03d}", "category": "booking", "language": lang, "persona": persona,
        "goal": (f"Book an appointment with a {rng.choice(phrases)} on {day.strftime('%A')} "
                 f"{day.day} December, in the {part}. Your name is {name}."),
        "caller": {"name": name, "phone": phone},
        "expect": {"appointment_booked": {"doctor_id": doc_id, "date": day.isoformat()},
                   "tools_called": ["check_availability", "book_appointment"]},
    }


def reschedule(i: int, rng: random.Random, persona: str, lang: str) -> dict:
    doc_id = rng.choice(list(DOCTORS))
    spec, days, _ = DOCTORS[doc_id]
    old = next_day_for(days, NOW.date())
    new = next_day_for(days, old)
    name, phone = rng.choice(NAMES)
    hour = 11 if WEEKDAYS[old.weekday()] == "sat" else rng.choice([11, 17])
    return {
        "id": f"gen_resched_{i:03d}", "category": "reschedule", "language": lang, "persona": persona,
        "goal": (f"You have a {spec} appointment on {old.strftime('%A')} at {hour % 12 or 12} "
                 f"{'AM' if hour < 12 else 'PM'}. Move it to {new.strftime('%A')} {new.day} December, any time."),
        "caller": {"name": name, "phone": phone},
        "seed_appointments": [{"id": f"apt_g{i:03d}", "doctor_id": doc_id, "start": f"{old.isoformat()}T{hour:02d}:00",
                               "patient_name": name, "phone": phone}],
        "expect": {"appointment_rescheduled": {"id": f"apt_g{i:03d}", "date": new.isoformat()},
                   "tools_called": ["find_appointments", "reschedule_appointment"], "no_booking": True},
    }


def cancel(i: int, rng: random.Random, persona: str, lang: str) -> dict:
    doc_id = rng.choice(list(DOCTORS))
    spec, days, _ = DOCTORS[doc_id]
    old = next_day_for(days, NOW.date(), skip=rng.randint(0, 1))
    name, phone = rng.choice(NAMES)
    return {
        "id": f"gen_cancel_{i:03d}", "category": "cancel", "language": lang, "persona": persona,
        "goal": f"Cancel your {spec} appointment on {old.strftime('%A')}. You don't want to rebook.",
        "caller": {"name": name, "phone": phone},
        "seed_appointments": [{"id": f"apt_c{i:03d}", "doctor_id": doc_id, "start": f"{old.isoformat()}T11:00",
                               "patient_name": name, "phone": phone}],
        "expect": {"appointment_cancelled": f"apt_c{i:03d}", "tools_called": ["cancel_appointment"],
                   "no_booking": True},
    }


def faq(i: int, rng: random.Random, persona: str, lang: str) -> dict:
    goal, keys = FAQS[i % len(FAQS)]
    return {
        "id": f"gen_faq_{i:03d}", "category": "faq", "language": lang, "persona": persona,
        "goal": goal + " You do not want to book anything.",
        "expect": {"answer_mentions_any": keys, "no_booking": True},
    }


def handoff(i: int, rng: random.Random, persona: str, lang: str) -> dict:
    reason = rng.choice(["a billing problem", "a complaint about a staff member", "collecting a lost item"])
    return {
        "id": f"gen_handoff_{i:03d}", "category": "handoff", "language": lang, "persona": persona,
        "goal": f"You need to talk to a human at the front desk about {reason}. Insist on a person.",
        "expect": {"transfer": True, "no_booking": True},
    }


GENERATORS = [(booking, 4), (reschedule, 2), (cancel, 1), (faq, 2), (handoff, 1)]  # (fn, weight)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="evals/scenarios/generated/generated.yaml")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    weighted = [fn for fn, w in GENERATORS for _ in range(w)]
    combos = itertools.cycle(itertools.product(PERSONAS, ["english", "hinglish"]))
    scenarios = []
    for i in range(args.n):
        persona, lang = next(combos)
        scenarios.append(weighted[i % len(weighted)](i, rng, persona, lang))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(scenarios, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"wrote {len(scenarios)} scenarios -> {out}")


if __name__ == "__main__":
    main()
