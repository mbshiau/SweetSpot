"""Racket speed and whip, from the racket found in the video (scripts/racket_track.py).

A COCO object detector finds the racket's box in each frame around the swing; its tip is the corner furthest from
the hitting wrist. Its speed is measured along the image (2D), in metres a second, the scale coming from the racket
itself: a standard racket is 68.5 cm long, and its box is about that long where it lies across the picture. Moving
toward or away from the camera does not show, so speeds read low, most of all filmed from the front or behind.

Whip is how many times faster the racket tip moves than the hitting hand, at their quickest: the wrist and forearm
turning the racket over at the end of the chain. Measured in the same picture, so the scale and most of the
direction error cancel out.

The racket moves about a metre between frames near contact at 30 frames a second, so its quickest moment falls
between frames and the box smears: the on-screen speed reads well low. Racket speed is therefore taken as whip (a
ratio, which mostly survives both) times the hand's speed in 3D from the fitted body; the on-screen speed is kept as
a check. Below 60 frames a second both are marked rough; below MIN_FPS they are not measured.

Runs in the background, one serve at a time and after HMR (it shares HMR's environment and queue), and needs the
detector's weights in that environment's torch cache.
"""

import json
import logging
import os
import subprocess
from pathlib import Path

import numpy as np

from app.body import hmr
from app.config import BACKEND_DIR, get_settings

log = logging.getLogger(__name__)

SCRIPT = BACKEND_DIR / "scripts" / "racket_track.py"
WEIGHTS = "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
# Slower video is not read at all; below ROUGH_BELOW_FPS the measures are marked rough.
MIN_FPS = 24
ROUGH_BELOW_FPS = 55
RACKET_M = 0.685
# The stretch read: from the trophy position (where the racket lies still and big, for the scale) to just after
# contact.
BEFORE_TROPHY_S = 0.1
AFTER_CONTACT_S = 0.1
# Where the quickest racket and hand are looked for, around contact (s).
PEAK_BEFORE_S = 0.2
PEAK_AFTER_S = 0.05
# Of the frames in that stretch, how many must show the racket for its speed to count.
MIN_FOUND = 0.6
TIMEOUT_S = 30 * 60
WRIST = {"left": 15, "right": 16}

_pending: set[str] = set()


def available() -> bool:
    weights = get_settings().hmr_dir / "home" / ".cache" / "torch" / "hub" / "checkpoints" / WEIGHTS
    return hmr.python().exists() and SCRIPT.exists() and weights.exists()


def track_path(pose2d: Path, serve: int) -> Path:
    return pose2d.with_name(f"racket_serve_{serve}.json")


def _failed_path(pose2d: Path, serve: int) -> Path:
    return pose2d.with_name(f"racket_serve_{serve}.failed")


def forget_failure(pose2d: Path, serve: int) -> None:
    """Let a serve whose racket could not be followed be tried again."""
    _failed_path(pose2d, serve).unlink(missing_ok=True)


def busy(key: str) -> bool:
    with hmr._lock:
        return key in _pending


def contact_time(serve: dict) -> float | None:
    times = {p["key"]: p["time"] for p in serve.get("phases") or []}
    return serve.get("contact_time", times.get("contact"))


def window(serve: dict) -> tuple[float, float]:
    times = {p["key"]: p["time"] for p in serve["phases"]}
    contact = contact_time(serve)
    return max(0.0, times.get("trophy", contact - 0.6) - BEFORE_TROPHY_S), contact + AFTER_CONTACT_S


def status(key: str, pose2d: Path, serve: int, fps: float) -> str:
    """"slow_video", "unavailable", "pending", "failed" or "ready"."""
    if fps < MIN_FPS:
        return "slow_video"
    if track_path(pose2d, serve).exists():
        return "ready"
    if _failed_path(pose2d, serve).exists():
        return "failed"
    if not available():
        return "unavailable"
    return "pending"


def enqueue(key: str, video: Path, pose2d: Path, serve: dict, hand: str, fps: float) -> None:
    """Find the racket through the serve in the background, unless that is done, under way or not possible."""
    if status(key, pose2d, serve["number"], fps) != "pending":
        return
    if contact_time(serve) is None or not video.exists() or not pose2d.exists():
        return
    with hmr._lock:
        if key in _pending:
            return
        _pending.add(key)
    hmr._executor.submit(_run, key, video, pose2d, serve, hand)


def _run(key: str, video: Path, pose2d: Path, serve: dict, hand: str) -> None:
    number = serve["number"]
    with hmr._lock:
        hmr.running.add(key)
    try:
        out = track_path(pose2d, number)
        t0, t1 = window(serve)
        env = {**os.environ, "HOME": str(get_settings().hmr_dir / "home")}
        log.info("Finding the racket in %s %.2f-%.2f s", video.name, t0, t1)
        done = subprocess.run(
            [str(hmr.python()), "-I", str(SCRIPT), str(video), str(pose2d), f"{t0:.3f}", f"{t1:.3f}", str(out),
             "--hand", hand],
            env=env, capture_output=True, text=True, timeout=TIMEOUT_S, check=False,
        )
        if done.returncode != 0 or not out.exists():
            tail = (done.stderr or done.stdout or "").strip().splitlines()[-1:] or ["no output"]
            raise RuntimeError(f"Racket tracking failed: {tail[0]}")
    except Exception as e:  # noqa: BLE001 - the racket rows say it could not be measured
        log.exception("Could not find the racket for %s", key)
        _failed_path(pose2d, number).write_text(str(e) or e.__class__.__name__)
    finally:
        with hmr._lock:
            _pending.discard(key)
            hmr.running.discard(key)


def measure(track: dict, pose2d: dict, contact: float) -> dict | None:
    """Racket speed on screen (m/s, along the picture: a check, see the module notes) and whip (racket tip speed over hand speed) at their quickest around
    contact, each {"value", "time"}; None when the racket was not found often enough there."""
    fps = float(track["fps"])
    frames = track["frames"]
    if len(frames) < 5:
        return None
    t = np.array([f["time"] for f in frames])
    width, height = pose2d["width"], pose2d["height"]
    w = WRIST[track.get("hand", "right")]

    def wrist_at(time: float) -> np.ndarray | None:
        lm = pose2d["frames"][int(round(time * fps))] if int(round(time * fps)) < len(pose2d["frames"]) else None
        return np.array([lm[w][0] * width, lm[w][1] * height]) if lm else None

    tips = np.full((len(frames), 2), np.nan)
    hands = np.full((len(frames), 2), np.nan)
    diagonals = []
    for i, f in enumerate(frames):
        wrist = wrist_at(f["time"])
        if wrist is not None:
            hands[i] = wrist
        if f["box"] is None or wrist is None:
            continue
        x1, y1, x2, y2 = f["box"]
        corners = np.array([[x1, y1], [x2, y1], [x1, y2], [x2, y2]])
        tips[i] = corners[np.argmax(np.linalg.norm(corners - wrist, axis=1))]
        diagonals.append(np.hypot(x2 - x1, y2 - y1))

    near = (t >= contact - PEAK_BEFORE_S) & (t <= contact + PEAK_AFTER_S)
    if not near.any() or np.isfinite(tips[near, 0]).mean() < MIN_FOUND or len(diagonals) < 5:
        return None
    # The racket's length in pixels: where it lies across the picture its box diagonal is longest (short of the
    # blurred, oversized boxes near contact).
    metres_per_px = RACKET_M / float(np.percentile(diagonals, 80))

    def speeds(points: np.ndarray) -> np.ndarray:
        """Speed between neighbouring frames that both have a point (px/s), at the later one; NaN elsewhere."""
        out = np.full(len(points), np.nan)
        step = np.linalg.norm(np.diff(points, axis=0), axis=1) / np.diff(t)
        out[1:] = step
        return out

    tip_speed, hand_speed = speeds(tips), speeds(hands)
    if not np.isfinite(tip_speed[near]).any() or not np.isfinite(hand_speed[near]).any():
        return None
    i_tip = np.flatnonzero(near)[np.nanargmax(tip_speed[near])]
    i_hand = np.flatnonzero(near)[np.nanargmax(hand_speed[near])]
    return {
        "racket_speed_2d": {"value": float(tip_speed[i_tip] * metres_per_px), "time": float(t[i_tip])},
        "racket_whip": {"value": float(tip_speed[i_tip] / hand_speed[i_hand]), "time": float(t[i_tip])},
    }


def load(pose2d_path: Path, serve: int) -> dict | None:
    path = track_path(pose2d_path, serve)
    return json.loads(path.read_text()) if path.exists() else None


def info(key: str, video: Path, pose2d: Path, serve: dict, hand: str, fps: float) -> dict:
    """The serve's racket measures for scoring, {"status", "fps", "values"}; starts finding the racket when it is
    still to do."""
    enqueue(key, video, pose2d, serve, hand, fps)
    state = status(key, pose2d, serve["number"], fps)
    values = None
    if state == "ready":
        track = load(pose2d, serve["number"])
        values = measure(track, json.loads(pose2d.read_text()), contact_time(serve)) if track else None
    return {"status": state, "fps": fps, "values": values}
