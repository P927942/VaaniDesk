"""Domain models + SQLAlchemy tables (Postgres backend)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, DateTime, Float, Index, Integer, String, Text, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

EMBED_DIM = 1536  # text-embedding-3-small


def new_id() -> str:
    return "apt_" + uuid.uuid4().hex[:8]


@dataclass
class Appointment:
    patient_name: str
    phone: str
    doctor_id: str
    start: datetime  # tz-aware
    id: str = field(default_factory=new_id)
    status: str = "booked"  # booked | cancelled
    created_by_call: str = ""

    def to_public(self, doctor_name: str = "") -> dict:
        return {
            "appointment_id": self.id,
            "patient_name": self.patient_name,
            "doctor_id": self.doctor_id,
            "doctor_name": doctor_name,
            "start": self.start.strftime("%Y-%m-%dT%H:%M"),
            "spoken_time": self.start.strftime("%A %d %B, %I:%M %p"),
            "status": self.status,
        }


class Base(DeclarativeBase):
    pass


class AppointmentRow(Base):
    __tablename__ = "appointments"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    patient_name: Mapped[str] = mapped_column(String(120))
    phone: Mapped[str] = mapped_column(String(32), index=True)
    doctor_id: Mapped[str] = mapped_column(String(64), index=True)
    start: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    status: Mapped[str] = mapped_column(String(16), default="booked")
    created_by_call: Mapped[str] = mapped_column(String(64), default="")

    # A doctor's slot can hold only one active booking - enforced by the database,
    # so two simultaneous calls can never double-book.
    __table_args__ = (
        Index("uq_active_slot", "doctor_id", "start", unique=True, postgresql_where=text("status = 'booked'")),
    )


class CallRow(Base):
    __tablename__ = "calls"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    duration_s: Mapped[float] = mapped_column(Float)
    turns: Mapped[int] = mapped_column(Integer)
    interruptions: Mapped[int] = mapped_column(Integer)
    p50_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    cost_inr: Mapped[float] = mapped_column(Float)
    outcome: Mapped[str] = mapped_column(String(32))
    summary: Mapped[dict] = mapped_column(JSON)


class KBChunkRow(Base):
    __tablename__ = "kb_chunks"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source: Mapped[str] = mapped_column(String(200))
    title: Mapped[str] = mapped_column(String(300))
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBED_DIM))
