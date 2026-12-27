import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


def _uuid() -> str:
    return uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(UTC)


class Video(Base):
    __tablename__ = "videos"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    original_filename: Mapped[str] = mapped_column(String(255))
    stroke_type: Mapped[str] = mapped_column(String(32), default="serve")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    # Metadata of the uploaded file, from ffprobe.
    duration_s: Mapped[float] = mapped_column(Float)
    fps: Mapped[float] = mapped_column(Float)
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    size_bytes: Mapped[int] = mapped_column(Integer)

    analyses: Mapped[list["Analysis"]] = relationship(
        back_populates="video", cascade="all, delete-orphan", order_by="Analysis.created_at"
    )


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # queued -> processing -> completed | failed
    status: Mapped[str] = mapped_column(String(16), default="queued")
    stage: Mapped[str] = mapped_column(String(32), default="queued")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    error: Mapped[str | None] = mapped_column(Text)

    # Optional user-selected segment (seconds) when automatic serve detection needs help.
    segment_start_s: Mapped[float | None] = mapped_column(Float)
    segment_end_s: Mapped[float | None] = mapped_column(Float)

    result: Mapped[dict[str, Any] | None] = mapped_column(JSON)

    video: Mapped[Video] = relationship(back_populates="analyses")
    feedback: Mapped["Feedback | None"] = relationship(
        back_populates="analysis", cascade="all, delete-orphan", uselist=False
    )
    reference: Mapped["Reference | None"] = relationship(
        back_populates="analysis", cascade="all, delete-orphan", uselist=False
    )


class Feedback(Base):
    """AI coaching feedback for one analysis, generated on request."""

    __tablename__ = "feedback"

    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    # generating -> completed | failed
    status: Mapped[str] = mapped_column(String(16), default="generating")
    error: Mapped[str | None] = mapped_column(Text)
    content: Mapped[dict[str, Any] | None] = mapped_column(JSON)

    analysis: Mapped[Analysis] = relationship(back_populates="feedback")


class Reference(Base):
    """An analysis the player marked as a reference serve to compare against (for example a professional)."""

    __tablename__ = "references"

    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), primary_key=True)
    name: Mapped[str] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    analysis: Mapped[Analysis] = relationship(back_populates="reference")
