"""Background processing so uploads return immediately while videos are analysed.

A thread pool inside the API process keeps local development simple. The job function only needs an
analysis id, so it can move to a dedicated queue (RQ, Celery, Arq) without changes to the pipeline.
"""

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from sqlalchemy import select

from app import storage
from app.config import get_settings
from app.db import SessionLocal
from app.models import Analysis
from app.pipeline.pose import MediaPipePoseEstimator, PoseEstimator
from app.pipeline.runner import PipelineInputs, run
from app.pipeline.video import VideoError

log = logging.getLogger(__name__)

_executor: ThreadPoolExecutor | None = None
def _default_estimator() -> MediaPipePoseEstimator:
    settings = get_settings()
    workers = settings.pose_workers or min(4, max(1, (os.cpu_count() or 2) // 2))
    return MediaPipePoseEstimator(settings.pose_model_path, workers=workers)


_estimator_factory = _default_estimator


def set_estimator_factory(factory) -> None:
    """Lets tests swap the pose model for a fake one."""
    global _estimator_factory
    _estimator_factory = factory


def start() -> None:
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=get_settings().worker_threads, thread_name_prefix="analysis")
    # Pick up jobs interrupted by a restart.
    with SessionLocal() as session:
        pending = session.scalars(select(Analysis.id).where(Analysis.status.in_(["queued", "processing"]))).all()
    for analysis_id in pending:
        enqueue(analysis_id)


def stop() -> None:
    global _executor
    if _executor is not None:
        _executor.shutdown(wait=False, cancel_futures=True)
        _executor = None


def enqueue(analysis_id: str) -> None:
    if _executor is None:
        start()
    assert _executor is not None
    _executor.submit(process, analysis_id)


def process(analysis_id: str, estimator: PoseEstimator | None = None) -> None:
    settings = get_settings()
    with SessionLocal() as session:
        analysis = session.get(Analysis, analysis_id)
        if analysis is None:
            return
        video_row = analysis.video
        analysis.status, analysis.stage, analysis.progress, analysis.error = "processing", "preparing", 0.0, None
        session.commit()

        last_write = 0.0

        def progress(stage: str, value: float) -> None:
            nonlocal last_write
            now = time.monotonic()
            if stage != analysis.stage or now - last_write > 0.5:
                analysis.stage, analysis.progress = stage, round(value, 3)
                session.commit()
                last_write = now

        segment = None
        if analysis.segment_start_s is not None and analysis.segment_end_s is not None:
            segment = (analysis.segment_start_s, analysis.segment_end_s)

        try:
            inputs = PipelineInputs(
                original=storage.find_original(video_row.id),
                normalized=storage.normalized_path(video_row.id),
                pose_out=storage.pose_path(analysis.id),
                overlay_out=storage.overlay_path(analysis.id),
                stroke_type=video_row.stroke_type,
                segment_s=segment,
                max_dimension=settings.normalize_max_dimension,
                max_fps=settings.normalize_max_fps,
            )
            result = run(inputs, estimator or _estimator_factory(), progress)
        except VideoError as exc:
            _fail(session, analysis, str(exc))
            return
        except Exception:
            log.exception("Analysis %s failed", analysis_id)
            _fail(session, analysis, "Something went wrong while analysing this video. Please try again.")
            return

        analysis.result = result
        analysis.status, analysis.stage, analysis.progress = "completed", "completed", 1.0
        analysis.completed_at = datetime.now(UTC)
        session.commit()
        _improve_bodies(analysis.id, video_row.id, result.get("serves") or [])
        _find_racket(analysis.id, video_row.id, result, float(video_row.fps or 0))


def _improve_bodies(analysis_id: str, video_id: str, serves: list[dict]) -> None:
    """Start improving the serves' bodies with HMR 2.0 in the background, where it is set up."""
    from app.body import hmr

    try:
        hmr.enqueue_analysis(analysis_id, video_id, serves)
    except Exception:  # noqa: BLE001 - the analysis is done either way
        log.exception("Could not start HMR for %s", analysis_id)


def _find_racket(analysis_id: str, video_id: str, result: dict, fps: float) -> None:
    """Start finding the racket through each serve in the background (slow-motion video only, after HMR)."""
    from app import storage
    from app.coaching import racket

    hand = (result.get("handedness") or {}).get("side", "right")
    try:
        for serve in result.get("serves") or []:
            racket.enqueue(f"{analysis_id}:{serve['number']}", storage.normalized_path(video_id),
                           storage.pose_path(analysis_id), serve, hand, fps)
    except Exception:  # noqa: BLE001 - the analysis is done either way
        log.exception("Could not start racket tracking for %s", analysis_id)


def _fail(session, analysis: Analysis, message: str) -> None:
    analysis.status, analysis.stage, analysis.error = "failed", "failed", message
    analysis.completed_at = datetime.now(UTC)
    session.commit()
