"""File storage for uploaded videos and generated artifacts.

Everything goes through this module so the local filesystem can later be swapped for object storage
(S3, GCS, R2) without touching the pipeline or the API.
"""

import shutil
from pathlib import Path

from app.config import get_settings


def _root() -> Path:
    return get_settings().data_dir


def video_dir(video_id: str) -> Path:
    path = _root() / "videos" / video_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def analysis_dir(analysis_id: str) -> Path:
    path = _root() / "analyses" / analysis_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def original_path(video_id: str, extension: str) -> Path:
    return video_dir(video_id) / f"original{extension}"


def find_original(video_id: str) -> Path:
    matches = sorted(video_dir(video_id).glob("original.*"))
    if not matches:
        raise FileNotFoundError(f"No original video stored for {video_id}")
    return matches[0]


def normalized_path(video_id: str) -> Path:
    """Upright, browser-playable H.264 copy of the upload that the pipeline and the player both use."""
    return video_dir(video_id) / "normalized.mp4"


def pose_path(analysis_id: str) -> Path:
    return analysis_dir(analysis_id) / "pose.json"


def pose3d_path(analysis_id: str) -> Path:
    return analysis_dir(analysis_id) / "pose3d.json"


def body_dir(analysis_id: str) -> Path:
    """Realistic bodies built for this analysis's serves (see app/body/service.py)."""
    return analysis_dir(analysis_id) / "body"


def removed_strokes_path(analysis_id: str) -> Path:
    """The groundstrokes the player has said are not groundstrokes (a volley, a scramble), by number."""
    return analysis_dir(analysis_id) / "removed_strokes.json"


def overlay_path(analysis_id: str) -> Path:
    return analysis_dir(analysis_id) / "overlay.mp4"


def delete_analysis(analysis_id: str) -> None:
    shutil.rmtree(_root() / "analyses" / analysis_id, ignore_errors=True)


def delete_video(video_id: str, analysis_ids: list[str]) -> None:
    shutil.rmtree(_root() / "videos" / video_id, ignore_errors=True)
    for analysis_id in analysis_ids:
        delete_analysis(analysis_id)
