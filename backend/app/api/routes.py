import json
import uuid
from pathlib import Path

from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import detail, player, pro_library, storage, worker
from app.body import hmr
from app.body import service as body
from app.config import get_settings
from app.db import get_session
from app.coaching import racket, scores
from app.coaching import service as coaching
from app.models import Analysis, Feedback, Reference, Video
from app.pipeline.video import VideoError, probe
from app.schemas import AnalysisOut, FeedbackOut, ReferenceDetail, ReferenceOut, AnalysisSummary, ReanalyzeRequest, VideoOut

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


@router.get("/analyses/{analysis_id}/strokes/removed")
def get_removed_strokes(analysis_id: str, session: Session = Depends(get_session)) -> list[int]:
    """The groundstrokes the player removed (not groundstrokes: a volley, a scramble), by number."""
    _get(session, analysis_id)
    return _removed_strokes(analysis_id)


@router.put("/analyses/{analysis_id}/strokes/{number}/removed")
def set_stroke_removed(analysis_id: str, number: int, removed: bool = Body(..., embed=True),
                       session: Session = Depends(get_session)) -> list[int]:
    """Remove a groundstroke (removed: true) or bring it back (false); returns the removed numbers."""
    analysis = _get(session, analysis_id)
    numbers = {s["number"] for s in (analysis.result or {}).get("groundstrokes", [])}
    if number not in numbers:
        raise HTTPException(404, f"There is no groundstroke {number} in this analysis.")
    current = set(_removed_strokes(analysis_id))
    current = current | {number} if removed else current - {number}
    path = storage.removed_strokes_path(analysis_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(current)))
    return sorted(current)


def _removed_strokes(analysis_id: str) -> list[int]:
    path = storage.removed_strokes_path(analysis_id)
    try:
        return sorted(int(n) for n in json.loads(path.read_text()))
    except (FileNotFoundError, ValueError, TypeError):
        return []


@router.get("/player", response_model=player.Player)
def get_player() -> player.Player:
    """The player's own settings (see app.player)."""
    return player.load()


@router.put("/player", response_model=player.Player)
def set_player(body: player.Player) -> player.Player:
    return player.save(body)


@router.get("/body")
def body_available() -> dict:
    """Whether the realistic body can be built (the SMPL model file is installed)."""
    return {"available": body.available()}


@router.get("/body/faces")
def body_faces() -> Response:
    if not body.available():
        raise HTTPException(404, "The SMPL body model is not installed.")
    # Not cached by the browser: the triangles change if a different body model is installed.
    return Response(body.faces(), media_type="application/octet-stream", headers={"Cache-Control": "no-cache"})


def _serve(analysis: Analysis, number: int) -> dict:
    serves = (analysis.result or {}).get("serves") or []
    serve = next((s for s in serves if s["number"] == number), None)
    if serve is None:
        raise HTTPException(404, f"Serve {number} not found.")
    return serve


@router.get("/analyses/{analysis_id}/serves/{number}/body")
def get_body(analysis_id: str, number: int, session: Session = Depends(get_session)) -> dict:
    analysis = _get(session, analysis_id)
    serve = _serve(analysis, number)
    key = f"{analysis.id}:{number}"
    # Analyses made before HMR was set up get their bodies improved when they are next looked at.
    hmr.enqueue(key, storage.normalized_path(analysis.video.id), storage.pose_path(analysis.id),
                storage.pose3d_path(analysis.id), serve, storage.body_dir(analysis.id))
    return {**body.status(key, storage.body_dir(analysis.id), number), "improving": hmr.improving(key)}


def _detail_state(analysis: Analysis, serve: dict) -> dict:
    """Where one serve's detailed analysis (the HMR body, then racket tracking) stands."""
    key, pose3d = f"{analysis.id}:{serve['number']}", storage.pose3d_path(analysis.id)
    state = body_state = hmr.state(key, pose3d, serve["number"])
    if state in ("done", "failed", "idle") and racket.busy(key):
        state = "running" if key in hmr.running else "queued"
    # Which part is waiting or under way: the 3D body first, then the racket.
    step = None if state not in ("queued", "running") else "racket" if body_state == "done" else "body"
    return {"number": serve["number"], "state": state, "step": step,
            "error": hmr.failure(pose3d, serve["number"]) if state == "failed" else None}


@router.get("/analyses/{analysis_id}/serves/detail")
def get_serves_detail(analysis_id: str, session: Session = Depends(get_session)) -> dict:
    """Where each serve's detailed analysis stands (see POST .../serves/{number}/analyze)."""
    analysis = _get(session, analysis_id)
    serves = (analysis.result or {}).get("serves") or []
    # A server restart loses the queue: put back any serve still to do.
    if analysis.status == "completed":
        detail.queue(analysis.id, analysis.video.id, analysis.result, float(analysis.video.fps or 0))
    return {"serves": [_detail_state(analysis, s) for s in serves]}


@router.post("/analyses/{analysis_id}/serves/{number}/analyze", status_code=202)
def analyze_serve(analysis_id: str, number: int, session: Session = Depends(get_session)) -> dict:
    """Queue the serve's detailed analysis: the HMR body, then racket tracking. A serve that failed is tried again."""
    analysis = _get(session, analysis_id)
    serve = _serve(analysis, number)
    if not hmr.available():
        raise HTTPException(409, "HMR 2.0 is not set up on this server, so serves cannot be analysed in detail.")
    pose2d, pose3d = storage.pose_path(analysis.id), storage.pose3d_path(analysis.id)
    hmr.forget_failure(pose3d, number)
    racket.forget_failure(pose2d, number)
    detail.queue(analysis.id, analysis.video.id, analysis.result, float(analysis.video.fps or 0), {number})
    return _detail_state(analysis, serve)


@router.get("/analyses/{analysis_id}/serves/{number}/scores")
def get_scores(analysis_id: str, number: int, session: Session = Depends(get_session)) -> dict:
    """The serve's technique scored, part by part, against Carlos Alcaraz (see app.coaching.scores)."""
    analysis = _get(session, analysis_id)
    serve = _serve(analysis, number)
    folder = storage.body_dir(analysis.id)
    hand = (analysis.result.get("handedness") or {}).get("side", "right")
    racket_info = racket.info(f"{analysis.id}:{number}", storage.normalized_path(analysis.video.id),
                              storage.pose_path(analysis.id), serve, hand, float(analysis.video.fps or 0))
    result = scores.score_serve(serve, analysis.result, folder, storage.pose3d_path(analysis.id),
                                body.meta(folder, number), racket_info)
    if result is None:
        raise HTTPException(404, "This serve could not be measured in 3D, or there is no reference to score against.")
    return result


@router.post("/analyses/{analysis_id}/serves/{number}/body", status_code=202)
def build_body(analysis_id: str, number: int, session: Session = Depends(get_session)) -> dict:
    """Fit the realistic body to one serve. It runs in the background; poll the GET for progress."""
    analysis = _get(session, analysis_id)
    serve = _serve(analysis, number)
    if not body.available():
        raise HTTPException(409, "The SMPL body model is not installed. See backend/app/body/__init__.py.")
    pose3d = storage.pose3d_path(analysis.id)
    if not pose3d.exists():
        raise HTTPException(409, "This analysis has no 3D pose. Analyse the video again first.")
    return body.start(f"{analysis.id}:{number}", pose3d, serve, storage.body_dir(analysis.id))


@router.get("/analyses/{analysis_id}/serves/{number}/body.bin")
def get_body_data(analysis_id: str, number: int, session: Session = Depends(get_session)) -> FileResponse:
    analysis = _get(session, analysis_id)
    return _body_file(storage.body_dir(analysis.id), number)


@router.get("/references/{ref_id}/serves/{number}/body")
def get_reference_body(ref_id: str, number: int, session: Session = Depends(get_session)) -> dict:
    info = body.meta(_reference_body_dir(ref_id, session), number)
    return {"status": "ready", "meta": info} if info else {"status": "missing"}


@router.get("/references/{ref_id}/serves/{number}/body.bin")
def get_reference_body_data(ref_id: str, number: int, session: Session = Depends(get_session)) -> FileResponse:
    return _body_file(_reference_body_dir(ref_id, session), number)


def _reference_body_dir(ref_id: str, session: Session) -> Path:
    folder = pro_library.folder(ref_id)
    if folder is not None:
        return folder / "body"
    if session.get(Reference, ref_id) is None:
        raise HTTPException(404, "Reference not found.")
    return storage.body_dir(ref_id)


def _body_file(folder: Path, number: int) -> FileResponse:
    if body.meta(folder, number) is None:
        raise HTTPException(404, "No body has been built for this serve.")
    # Bodies are rebuilt in place (a newer fit, HMR): the browser must check for a newer one each time (a quick
    # "not modified" when there is none) rather than keep showing the one it has.
    return FileResponse(body.files(folder, number)[1], media_type="application/octet-stream",
                        headers={"Cache-Control": "no-cache"})


@router.get("/references", response_model=list[ReferenceOut])
def list_references(session: Session = Depends(get_session)) -> list[ReferenceOut]:
    """The pros that ship with the app, then the serves you marked as references yourself."""
    rows = session.scalars(select(Reference).order_by(Reference.name)).all()
    return [_builtin(p) for p in pro_library.all_pros()] + [_reference(r) for r in rows]


@router.get("/references/{ref_id}", response_model=ReferenceDetail)
def get_reference(ref_id: str, session: Session = Depends(get_session)) -> ReferenceDetail:
    pro = pro_library.get(ref_id)
    if pro is not None:
        return ReferenceDetail(**_builtin(pro).model_dump(), result=pro["result"])
    ref = session.get(Reference, ref_id)
    if ref is None:
        raise HTTPException(404, "Reference not found.")
    return ReferenceDetail(**_reference(ref).model_dump(), result=ref.analysis.result or {})


@router.get("/references/{ref_id}/pose3d")
def get_reference_pose3d(ref_id: str, session: Session = Depends(get_session)) -> FileResponse:
    path = pro_library.pose3d_path(ref_id)
    if path is None:
        if session.get(Reference, ref_id) is None:
            raise HTTPException(404, "Reference not found.")
        path = storage.pose3d_path(ref_id)
        if not path.exists():
            raise HTTPException(404, "3D pose data is not available for this reference. Analyse the video again to create it.")
    return FileResponse(path, media_type="application/json")


def _builtin(pro: dict) -> ReferenceOut:
    return ReferenceOut(
        id=pro["id"],
        analysis_id=None,
        builtin=True,
        source=pro.get("source"),
        name=pro["name"],
        serve_count=len(pro["result"]["serves"]),
        camera_view=pro.get("camera_view"),
        handedness=pro.get("handedness"),
        created_at=None,
        default_serve=pro.get("default_serve"),
    )


def _reference(ref: Reference) -> ReferenceOut:
    result = ref.analysis.result or {}
    return ReferenceOut(
        id=ref.analysis_id,
        analysis_id=ref.analysis_id,
        builtin=False,
        name=ref.name,
        serve_count=len(result.get("serves") or []),
        camera_view=((result.get("quality") or {}).get("camera_view") or {}).get("label"),
        handedness=(result.get("handedness") or {}).get("side"),
        created_at=ref.created_at,
    )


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
        reference_name=analysis.reference.name if analysis.reference else None,
    )


def _full(analysis: Analysis) -> AnalysisOut:
    return AnalysisOut(**_summary(analysis).model_dump(), result=analysis.result)
