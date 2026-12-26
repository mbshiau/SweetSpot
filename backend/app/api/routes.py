import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import storage, worker
from app.config import get_settings
from app.db import get_session
from app.coaching import service as coaching
from app.models import Analysis, Feedback, Video
from app.pipeline.video import VideoError, probe
from app.schemas import AnalysisOut, FeedbackOut, AnalysisSummary, ReanalyzeRequest, VideoOut

router = APIRouter(prefix="/api")

STROKE_TYPES = {"serve"}  # Forehand and backhand come in a later phase.


@router.get("/health")
def health() -> dict:
    settings = get_settings()
    return {"status": "ok", "pose_model_available": settings.pose_model_path.exists(),
            "feedback_model": settings.feedback_model}


@router.post("/videos", response_model=AnalysisOut, status_code=201)
async def upload_video(
    file: UploadFile = File(...),
    stroke_type: str = Form("serve"),
    session: Session = Depends(get_session),
) -> AnalysisOut:
    settings = get_settings()
    if stroke_type not in STROKE_TYPES:
        raise HTTPException(400, f"Only serve analysis is available right now (got '{stroke_type}').")

    filename = Path(file.filename or "video").name
    extension = Path(filename).suffix.lower()
    if extension not in settings.allowed_extensions:
        raise HTTPException(400, "Unsupported file type. Upload an MP4 or MOV video.")

    video = Video(id=uuid.uuid4().hex, original_filename=filename, stroke_type=stroke_type,
                  duration_s=0, fps=0, width=0, height=0, size_bytes=0)
    destination = storage.original_path(video.id, extension)

    # Stream to disk in chunks, enforcing the size limit without holding the file in memory.
    limit = settings.max_upload_mb * 1024 * 1024
    size = 0
    with destination.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                out.close()
                storage.delete_video(video.id, [])
                raise HTTPException(413, f"The video is larger than {settings.max_upload_mb} MB. Trim it to the serve.")
            out.write(chunk)

    try:
        info = probe(destination)
    except VideoError as exc:
        storage.delete_video(video.id, [])
        raise HTTPException(400, str(exc)) from exc
    if info.duration_s > settings.max_duration_s:
        storage.delete_video(video.id, [])
        raise HTTPException(
            400,
            f"The video is {info.duration_s:.0f} seconds long. Upload clips of up to "
            f"{settings.max_duration_s:.0f} seconds containing individual serves.",
        )

    video.duration_s, video.fps, video.width, video.height = info.duration_s, info.fps, info.width, info.height
    video.size_bytes = size
    analysis = Analysis(video=video)
    session.add_all([video, analysis])
    session.commit()

    worker.enqueue(analysis.id)
    return _full(analysis)


@router.get("/analyses", response_model=list[AnalysisSummary])
def list_analyses(limit: int = 50, session: Session = Depends(get_session)) -> list[AnalysisSummary]:
    rows = session.scalars(select(Analysis).order_by(Analysis.created_at.desc()).limit(min(limit, 200))).all()
    return [_summary(a) for a in rows]


@router.get("/analyses/{analysis_id}", response_model=AnalysisOut)
def get_analysis(analysis_id: str, session: Session = Depends(get_session)) -> AnalysisOut:
    return _full(_get(session, analysis_id))


@router.post("/analyses/{analysis_id}/reanalyze", response_model=AnalysisOut, status_code=201)
def reanalyze(analysis_id: str, body: ReanalyzeRequest, session: Session = Depends(get_session)) -> AnalysisOut:
    """Analyse the same video again: a user-selected part of it, or (with no segment) the whole video."""
    source = _get(session, analysis_id)
    if body.start_s is None:
        analysis = Analysis(video=source.video)
    else:
        if body.start_s >= source.video.duration_s:
            raise HTTPException(400, "The segment starts after the end of the video.")
        analysis = Analysis(
            video=source.video, segment_start_s=body.start_s, segment_end_s=min(body.end_s, source.video.duration_s)
        )
    session.add(analysis)
    session.commit()
    worker.enqueue(analysis.id)
    return _full(analysis)


@router.delete("/analyses/{analysis_id}", status_code=204)
def delete_analysis(analysis_id: str, session: Session = Depends(get_session)) -> None:
    analysis = _get(session, analysis_id)
    video = analysis.video
    if len(video.analyses) == 1:
        storage.delete_video(video.id, [analysis.id])
        session.delete(video)
    else:
        storage.delete_analysis(analysis.id)
        session.delete(analysis)
    session.commit()


@router.get("/analyses/{analysis_id}/video")
def get_video(analysis_id: str, session: Session = Depends(get_session)) -> FileResponse:
    analysis = _get(session, analysis_id)
    path = storage.normalized_path(analysis.video_id)
    if not path.exists():
        raise HTTPException(404, "The video is still being prepared.")
    return FileResponse(path, media_type="video/mp4")


@router.get("/analyses/{analysis_id}/overlay")
def get_overlay(analysis_id: str, session: Session = Depends(get_session)) -> FileResponse:
    analysis = _get(session, analysis_id)
    path = storage.overlay_path(analysis.id)
    if analysis.status != "completed" or not path.exists():
        raise HTTPException(404, "The annotated video is not ready yet.")
    name = Path(analysis.video.original_filename).stem + "-serve-analysis.mp4"
    return FileResponse(path, media_type="video/mp4", filename=name)


@router.get("/analyses/{analysis_id}/pose")
def get_pose(analysis_id: str, session: Session = Depends(get_session)) -> FileResponse:
    analysis = _get(session, analysis_id)
    path = storage.pose_path(analysis.id)
    if analysis.status != "completed" or not path.exists():
        raise HTTPException(404, "Pose data is not ready yet.")
    return FileResponse(path, media_type="application/json")


@router.get("/analyses/{analysis_id}/pose3d")
def get_pose3d(analysis_id: str, session: Session = Depends(get_session)) -> FileResponse:
    analysis = _get(session, analysis_id)
    path = storage.pose3d_path(analysis.id)
    if analysis.status != "completed" or not path.exists():
        raise HTTPException(404, "3D pose data is not available for this analysis. Analyse the video again to create it.")
    return FileResponse(path, media_type="application/json")


@router.get("/analyses/{analysis_id}/feedback", response_model=FeedbackOut)
def get_feedback(analysis_id: str, session: Session = Depends(get_session)) -> Feedback:
    analysis = _get(session, analysis_id)
    if analysis.feedback is None:
        raise HTTPException(404, "No feedback has been generated for this analysis yet.")
    return analysis.feedback


@router.post("/analyses/{analysis_id}/feedback", response_model=FeedbackOut, status_code=202)
def create_feedback(analysis_id: str, session: Session = Depends(get_session)) -> Feedback:
    """Generate coaching feedback (or regenerate it) in the background; poll the GET endpoint for the result."""
    analysis = _get(session, analysis_id)
    if analysis.status != "completed" or not (analysis.result or {}).get("serves"):
        raise HTTPException(409, "Feedback needs a completed analysis with at least one serve.")
    if analysis.feedback is not None:
        if analysis.feedback.status == "generating":
            return analysis.feedback
        session.delete(analysis.feedback)
        session.flush()
    analysis.feedback = Feedback(analysis_id=analysis.id)
    session.commit()
    coaching.enqueue(analysis.id)
    return analysis.feedback


def _get(session: Session, analysis_id: str) -> Analysis:
    analysis = session.get(Analysis, analysis_id)
    if analysis is None:
        raise HTTPException(404, "Analysis not found.")
    return analysis


def _summary(analysis: Analysis) -> AnalysisSummary:
    result = analysis.result or {}
    serves = result.get("serves")
    return AnalysisSummary(
        id=analysis.id,
        video=VideoOut.model_validate(analysis.video),
        status=analysis.status,
        stage=analysis.stage,
        progress=analysis.progress,
        error=analysis.error,
        created_at=analysis.created_at,
        completed_at=analysis.completed_at,
        segment=None if analysis.segment_start_s is None else [analysis.segment_start_s, analysis.segment_end_s],
        serve_count=None if serves is None else len(serves),
        suitability=((result.get("quality") or {}).get("suitability") or {}).get("level"),
        confidence=(serves[0]["confidence"]["level"] if serves else None),
    )


def _full(analysis: Analysis) -> AnalysisOut:
    return AnalysisOut(**_summary(analysis).model_dump(), result=analysis.result)
