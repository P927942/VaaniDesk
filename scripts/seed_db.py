"""Seed a few existing appointments into Postgres (to demo reschedule / cancel flows).

    python scripts/seed_db.py --phone +919812345678
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, time, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vaanidesk.business import WEEKDAYS, load_business  # noqa: E402
from vaanidesk.config import get_settings  # noqa: E402
from vaanidesk.db.engine import init_engine  # noqa: E402
from vaanidesk.db.models import Appointment  # noqa: E402
from vaanidesk.db.repository import PostgresAppointmentRepository, SlotTaken  # noqa: E402


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phone", required=True, help="your test phone number")
    ap.add_argument("--name", default="Rahul Sharma")
    args = ap.parse_args()

    s = get_settings()
    business = load_business(s.app.path(s.app.business_profile))
    engine, sf = await init_engine(s.secrets.database_url)
    repo = PostgresAppointmentRepository(sf, business.tz)

    doctor = business.doctor("dr_mehta")
    day = datetime.now(business.tz).date() + timedelta(days=1)
    while WEEKDAYS[day.weekday()] not in doctor.days:
        day += timedelta(days=1)
    start = datetime.combine(day, time(17, 0), tzinfo=business.tz)
    try:
        appt = await repo.create(Appointment(patient_name=args.name, phone=args.phone, doctor_id=doctor.id,
                                             start=start, created_by_call="seed"))
        print("seeded", appt.to_public(doctor.name))
    except SlotTaken:
        print("slot already seeded")
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
