"""Runs feedback generation in the background so the request returns at once."""

import logging
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import select

from app.coaching.feedback import FeedbackError, Generator, claude_generator, generate_feedback
from app.config import get_settings
from app.db import SessionLocal
from app.models import Analysis, Feedback

log = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="feedback")


def _default_generator() -> Generator:
    settings = get_settings()
    return claude_generator(settings.feedback_model, settings.anthropic_api_key or None)


_generator_factory = _default_generator


def set_generator_factory(factory) -> None:
    """Lets tests replace the Claude API with a fake."""
    global _generator_factory
    _generator_factory = factory


def recover() -> None:
    """Jobs interrupted by a restart cannot resume; mark them failed so the player can retry."""
    with SessionLocal() as session:
        for row in session.scalars(select(Feedback).where(Feedback.status == "generating")):
            row.status, row.error = "failed", "Feedback generation was interrupted. Try again."
        session.commit()


def enqueue(analysis_id: str) -> None:
    _executor.submit(run, analysis_id)


def run(analysis_id: str) -> None:
    with SessionLocal() as session:
        analysis = session.get(Analysis, analysis_id)
        row = analysis.feedback if analysis else None
        if row is None:
            return
        try:
            row.content = generate_feedback(analysis.result or {}, _generator_factory())
            row.status, row.error = "completed", None
        except FeedbackError as exc:
            row.status, row.error = "failed", str(exc)
        except Exception:
            log.exception("Feedback for %s failed", analysis_id)
            row.status, row.error = "failed", "Something went wrong while writing the feedback. Try again."
        session.commit()
