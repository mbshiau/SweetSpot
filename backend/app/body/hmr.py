"""Improve the realistic body of an uploaded serve with HMR 2.0, in the background.

HMR 2.0 (4D-Humans) reads the whole body's joint rotations from the video's pixels. The body fit then starts from
them, rather than from rest, and uses them to tell the player's left side from the right where the 2D tracking
mixed them up (see app.body.service.build). It is not one of the app's dependencies: it is large, slow on a
laptop (seconds per frame) and its weights are for non-commercial use. It runs, through scripts/hmr_poses.py, with
the Python of its own environment in `settings.hmr_dir` (venv/ and, as its home folder, home/ with the downloaded
weights under home/.cache/4DHumans). Without that folder nothing here runs, and bodies are built as before.

One serve is read at a time, from just before the trophy position to just after contact (where the hitting arm
turns fastest), and its body is rebuilt when it is done. A serve whose reading failed is marked and not retried.
"""

import logging
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.config import BACKEND_DIR, get_settings

log = logging.getLogger(__name__)

SCRIPT = BACKEND_DIR / "scripts" / "hmr_poses.py"
# The stretch of each serve read, around the trophy position and contact (s).
BEFORE_TROPHY_S = 0.15
AFTER_CONTACT_S = 0.35
# Frames read per second of video: the fit blends between them.
READ_FPS = 15
# A run that takes longer than this has stalled (for example the machine is out of memory).
TIMEOUT_S = 45 * 60

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hmr")
_lock = threading.Lock()
_pending: set[str] = set()
# The job running now (a serve's HMR reading, or racket tracking: app.coaching.racket shares this queue).
running: set[str] = set()


def python() -> Path:
    return get_settings().hmr_dir / "venv" / "bin" / "python"


def available() -> bool:
    return python().exists() and SCRIPT.exists()


def poses_path(pose3d_path: Path, serve: int) -> Path:
    """Where a serve's HMR reading is stored, beside its 3D pose (app.body.service.build looks for it there)."""
    return pose3d_path.with_name(f"hmr_serve_{serve}.npz")


def _failed_path(pose3d_path: Path, serve: int) -> Path:
    return pose3d_path.with_name(f"hmr_serve_{serve}.failed")


def window(serve: dict) -> tuple[float, float]:
    times = {p["key"]: p["time"] for p in serve["phases"]}
    contact = serve["contact_time"]
    start = times.get("trophy", contact - 0.6) - BEFORE_TROPHY_S
    return max(0.0, start), contact + AFTER_CONTACT_S


def needed(pose3d_path: Path, serve: int) -> bool:
    return (available() and pose3d_path.exists() and not poses_path(pose3d_path, serve).exists()
            and not _failed_path(pose3d_path, serve).exists())


def state(key: str, pose3d_path: Path, serve: int) -> str:
    """Where the serve's detailed analysis stands: "unavailable" (HMR is not set up here), "done", "running",
    "queued", "failed" or "idle" (not started, for example when the server restarted before its turn)."""
    if not available():
        return "unavailable"
    with _lock:
        # `running` also holds racket tracking (which shares this queue); only this serve's HMR job counts here.
        if key in _pending:
            return "running" if key in running else "queued"
    if poses_path(pose3d_path, serve).exists():
        return "done"
    return "failed" if _failed_path(pose3d_path, serve).exists() else "idle"


def failure(pose3d_path: Path, serve: int) -> str | None:
    path = _failed_path(pose3d_path, serve)
    return path.read_text() if path.exists() else None


def forget_failure(pose3d_path: Path, serve: int) -> None:
    """Let a serve whose reading failed be tried again."""
    _failed_path(pose3d_path, serve).unlink(missing_ok=True)


def improving(key: str) -> bool:
    """Whether HMR is still to read (or reading) this serve."""
    with _lock:
        return key in _pending


def enqueue(key: str, video: Path, pose2d: Path, pose3d: Path, serve: dict, body_folder: Path) -> bool:
    """Read the serve with HMR and rebuild its body, in the background, unless that is done or under way."""
    if not needed(pose3d, serve["number"]):
        return False
    with _lock:
        if key in _pending:
            return True
        _pending.add(key)
    _executor.submit(_run, key, video, pose2d, pose3d, serve, body_folder)
    return True


def enqueue_analysis(analysis_id: str, video_id: str, serves: list[dict]) -> None:
    """Improve the body of every serve of an analysis (those not done yet), one after another."""
    from app import storage

    for serve in serves:
        enqueue(f"{analysis_id}:{serve['number']}", storage.normalized_path(video_id), storage.pose_path(analysis_id),
                storage.pose3d_path(analysis_id), serve, storage.body_dir(analysis_id))


def _run(key: str, video: Path, pose2d: Path, pose3d: Path, serve: dict, body_folder: Path) -> None:
    from app.body import service

    number = serve["number"]
    with _lock:
        running.add(key)
    try:
        out = poses_path(pose3d, number)
        if not out.exists():
            read(video, pose2d, *window(serve), out)
        if service.available():
            service.build(pose3d, serve, body_folder)
    except Exception as e:  # noqa: BLE001 - the body stays as it was
        log.exception("HMR could not improve the body for %s", key)
        _failed_path(pose3d, number).write_text(str(e) or e.__class__.__name__)
    finally:
        with _lock:
            _pending.discard(key)
            running.discard(key)


def read(video: Path, pose2d: Path, t0: float, t1: float, out: Path) -> None:
    """Run HMR 2.0 on the video from t0 to t1 (s), writing its reading to `out`."""
    import json

    fps = float(json.loads(pose2d.read_text())["fps"])
    step = max(1, round(fps / READ_FPS))
    home = get_settings().hmr_dir / "home"
    env = {**os.environ, "HOME": str(home), "PYOPENGL_PLATFORM": "darwin" if sys.platform == "darwin" else "egl"}
    log.info("Reading %s %.2f-%.2f s with HMR 2.0", video.name, t0, t1)
    done = subprocess.run(
        [str(python()), str(SCRIPT), str(video), str(pose2d), f"{t0:.3f}", f"{t1:.3f}", str(out), "--step", str(step)],
        env=env, capture_output=True, text=True, timeout=TIMEOUT_S, check=False,
    )
    if done.returncode != 0 or not out.exists():
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-1:] or ["no output"]
        raise RuntimeError(f"HMR 2.0 failed: {tail[0]}")
