"""Appointment storage. In-memory (dev, tests, evals) and Postgres implementations."""

from __future__ import annotations

import asyncio
import re
from abc import ABC, abstractmethod
from dataclasses import replace
from datetime import date, datetime, timedelta

from vaanidesk.db.models import Appointment


class SlotTaken(Exception):
    pass


def normalize_phone(phone: str) -> str:
    digits = re.sub(r"\D", "", phone or "")
    return digits[-10:] if len(digits) >= 10 else digits


class AppointmentRepository(ABC):
    @abstractmethod
    async def booked_starts(self, doctor_id: str, day: date) -> set[datetime]: ...

    @abstractmethod
    async def create(self, appt: Appointment) -> Appointment: ...

    @abstractmethod
    async def get(self, appt_id: str) -> Appointment | None: ...

    @abstractmethod
    async def find(self, phone: str = "", name: str = "") -> list[Appointment]: ...

    @abstractmethod
    async def reschedule(self, appt_id: str, new_start: datetime) -> Appointment: ...

    @abstractmethod
    async def cancel(self, appt_id: str) -> Appointment: ...

    @abstractmethod
    async def all(self) -> list[Appointment]: ...


class InMemoryAppointmentRepository(AppointmentRepository):
    def __init__(self, seed: list[Appointment] | None = None):
        self._items: dict[str, Appointment] = {a.id: a for a in (seed or [])}
        self._lock = asyncio.Lock()

    def _active_at(self, doctor_id: str, start: datetime, exclude: str = "") -> bool:
        return any(
            a.doctor_id == doctor_id and a.start == start and a.status == "booked" and a.id != exclude
            for a in self._items.values()
        )

    async def booked_starts(self, doctor_id: str, day: date) -> set[datetime]:
        return {
            a.start for a in self._items.values()
            if a.doctor_id == doctor_id and a.status == "booked" and a.start.date() == day
        }

    async def create(self, appt: Appointment) -> Appointment:
        async with self._lock:
            if self._active_at(appt.doctor_id, appt.start):
                raise SlotTaken(appt.start.isoformat())
            self._items[appt.id] = appt
            return appt

    async def get(self, appt_id: str) -> Appointment | None:
        return self._items.get(appt_id)

    async def find(self, phone: str = "", name: str = "") -> list[Appointment]:
        p, n = normalize_phone(phone), name.lower().strip()
        out = []
        for a in self._items.values():
            if a.status != "booked":
                continue
            if (p and normalize_phone(a.phone) == p) or (n and n in a.patient_name.lower()):
                out.append(a)
        return sorted(out, key=lambda a: a.start)

    async def reschedule(self, appt_id: str, new_start: datetime) -> Appointment:
        async with self._lock:
            a = self._items[appt_id]
            if self._active_at(a.doctor_id, new_start, exclude=appt_id):
                raise SlotTaken(new_start.isoformat())
            self._items[appt_id] = replace(a, start=new_start)
            return self._items[appt_id]

    async def cancel(self, appt_id: str) -> Appointment:
        a = self._items[appt_id]
        self._items[appt_id] = replace(a, status="cancelled")
        return self._items[appt_id]

    async def all(self) -> list[Appointment]:
        return list(self._items.values())


class PostgresAppointmentRepository(AppointmentRepository):
    def __init__(self, session_factory, tz):
        self.sf = session_factory
        self.tz = tz

    def _to_domain(self, r) -> Appointment:
        return Appointment(
            id=r.id, patient_name=r.patient_name, phone=r.phone, doctor_id=r.doctor_id,
            start=r.start.astimezone(self.tz), status=r.status, created_by_call=r.created_by_call,
        )

    async def booked_starts(self, doctor_id: str, day: date) -> set[datetime]:
        from sqlalchemy import select

        from vaanidesk.db.models import AppointmentRow

        lo = datetime.combine(day, datetime.min.time(), tzinfo=self.tz)
        async with self.sf() as s:
            rows = await s.execute(
                select(AppointmentRow.start).where(
                    AppointmentRow.doctor_id == doctor_id,
                    AppointmentRow.status == "booked",
                    AppointmentRow.start >= lo,
                    AppointmentRow.start < lo + timedelta(days=1),
                )
            )
            return {r[0].astimezone(self.tz) for r in rows}

    async def create(self, appt: Appointment) -> Appointment:
        from sqlalchemy.exc import IntegrityError

        from vaanidesk.db.models import AppointmentRow

        async with self.sf() as s:
            s.add(AppointmentRow(
                id=appt.id, patient_name=appt.patient_name, phone=appt.phone, doctor_id=appt.doctor_id,
                start=appt.start, status=appt.status, created_by_call=appt.created_by_call,
            ))
            try:
                await s.commit()
            except IntegrityError as e:
                raise SlotTaken(appt.start.isoformat()) from e
        return appt

    async def get(self, appt_id: str) -> Appointment | None:
        from vaanidesk.db.models import AppointmentRow

        async with self.sf() as s:
            r = await s.get(AppointmentRow, appt_id)
            return self._to_domain(r) if r else None

    async def find(self, phone: str = "", name: str = "") -> list[Appointment]:
        from sqlalchemy import or_, select

        from vaanidesk.db.models import AppointmentRow

        conds = []
        p = normalize_phone(phone)
        if p:
            conds.append(AppointmentRow.phone.like(f"%{p}"))
        if name.strip():
            conds.append(AppointmentRow.patient_name.ilike(f"%{name.strip()}%"))
        if not conds:
            return []
        async with self.sf() as s:
            rows = await s.execute(
                select(AppointmentRow).where(AppointmentRow.status == "booked", or_(*conds))
                .order_by(AppointmentRow.start)
            )
            return [self._to_domain(r) for r in rows.scalars()]

    async def reschedule(self, appt_id: str, new_start: datetime) -> Appointment:
        from sqlalchemy.exc import IntegrityError

        from vaanidesk.db.models import AppointmentRow

        async with self.sf() as s:
            r = await s.get(AppointmentRow, appt_id)
            if r is None:
                raise KeyError(appt_id)
            r.start = new_start
            try:
                await s.commit()
            except IntegrityError as e:
                raise SlotTaken(new_start.isoformat()) from e
            return self._to_domain(r)

    async def cancel(self, appt_id: str) -> Appointment:
        from vaanidesk.db.models import AppointmentRow

        async with self.sf() as s:
            r = await s.get(AppointmentRow, appt_id)
            if r is None:
                raise KeyError(appt_id)
            r.status = "cancelled"
            await s.commit()
            return self._to_domain(r)

    async def all(self) -> list[Appointment]:
        from sqlalchemy import select

        from vaanidesk.db.models import AppointmentRow

        async with self.sf() as s:
            rows = await s.execute(select(AppointmentRow))
            return [self._to_domain(r) for r in rows.scalars()]
