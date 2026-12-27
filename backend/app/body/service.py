"""Building the realistic body for one serve in the background, and reading the stored result.

A built body is two files in a folder: serve_<n>.json (frame timing) and serve_<n>.bin (vertex positions for
every frame, little-endian int16 millimetres, frames x vertices x 3).
"""

import json
import logging
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from app.config import get_settings

log = logging.getLogger(__name__)
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="body")
_jobs: dict[str, dict] = {}
_lock = threading.Lock()
# Raise when the fitting changes, so bodies built earlier are rebuilt (they then count as missing).
FIT_VERSION = 18
# Seconds of motion kept before the starting position and after the follow-through.
MARGIN_S = 0.25


SMPL_DIR = Path(__file__).resolve().parents[2] / "models" / "smpl"


def model_path() -> Path | None:
    configured = get_settings().smpl_model_path
    if configured is not None:
        return configured if configured.exists() else None
    return next((p for p in (SMPL_DIR / "SMPL_MALE.pkl", SMPL_DIR / "SMPL_NEUTRAL.pkl") if p.exists()), None)


def pose_prior_path() -> Path | None:
    """SMPLify's pose prior (gmm_08.pkl), next to the SMPL model, if installed: it makes fitted poses more natural."""
    path = SMPL_DIR / "gmm_08.pkl"
    return path if path.exists() else None


def _pose_prior():
    from app.body.smpl import load_pose_prior

    path = pose_prior_path()
    return load_pose_prior(str(path)) if path else None


def available() -> bool:
    return model_path() is not None


def _model():
    from app.body.smpl import load

    model = load(str(model_path()))
    if not getattr(model, "head_smoothed", False):
        model.smooth_head()
        model.head_smoothed = True
    return model


def faces() -> bytes:
    """The mesh triangles, as little-endian uint16 vertex ids."""
    return _model().faces.astype("<u2").tobytes()


def files(folder: Path, serve: int) -> tuple[Path, Path]:
    return folder / f"serve_{serve}.json", folder / f"serve_{serve}.bin"


def meta(folder: Path, serve: int, current_only: bool = False) -> dict | None:
    """The stored timing of a built body; with `current_only`, None for a body from an older fitting."""
    path, data = files(folder, serve)
    if not (path.exists() and data.exists()):
        return None
    info = json.loads(path.read_text())
    if current_only and (info.get("version") != FIT_VERSION or info.get("model") != _model_name()):
        return None
    return info


def _model_name() -> str | None:
    """The model a body was built with, so bodies rebuild when it changes (or the pose prior is installed)."""
    path = model_path()
    if not path:
        return None
    return path.name + (" + gmm_08.pkl" if pose_prior_path() else "")


def status(key: str, folder: Path, serve: int) -> dict:
    with _lock:
        job = dict(_jobs.get(key, {}))
    if job.get("status") in ("queued", "running", "failed"):
        return job
    info = meta(folder, serve, current_only=True)
    return {"status": "ready", "meta": info} if info else {"status": "missing"}


def tracked_span(frames: list, around: int, fps: float, max_gap_s: float = 0.1) -> tuple[int, int]:
    """The stretch of frames (first, last + 1) around frame `around` with no tracking gap longer than
    `max_gap_s`: a camera cut, or the player leaving the frame, ends it."""
    n = len(frames)
    gap = max(1, round(max_gap_s * fps))
    around = max(0, min(n - 1, around))

    def edge(direction: int) -> int:
        i, last_seen, missing = around, around, 0
        while 0 <= i < n:
            if frames[i] is None:
                missing += 1
                if missing > gap:
                    break
            else:
                last_seen, missing = i, 0
            i += direction
        return last_seen

    return edge(-1), edge(1) + 1


def serve_range(serve: dict, fps: float, n_frames: int, frames: list | None = None) -> tuple[int, int]:
    """The frames a serve's body covers: its phases with a margin, cut where the tracking stops (with `frames`)."""
    phases = serve["phases"]
    first = min(p["frame"] for p in phases)
    last = max(p["frame"] for p in phases)
    margin = round(MARGIN_S * fps)
    lo, hi = max(0, first - margin), min(n_frames, last + margin + 1)
    if frames is not None:
        contact = next((p["frame"] for p in phases if p["key"] == "contact"), (first + last) // 2)
        a, b = tracked_span(frames, contact, fps)
        lo, hi = max(lo, a), min(hi, b)
    return lo, hi


def trim_phases(serve: dict, frames: list, fps: float) -> dict:
    """A copy of `serve` without the phases the clip never reaches: a phase found after a camera cut belongs to
    another shot, and one at the clip's very last tracked frame is only where the clip stops (the serve went on)."""
    phases = serve["phases"]
    contact = next((p["frame"] for p in phases if p["key"] == "contact"), phases[len(phases) // 2]["frame"])
    a, b = tracked_span(frames, contact, fps)
    out = [p for p in phases if p["key"] == "contact" or a < p["frame"] < b - 1]
    return {**serve, "phases": out}


def start(key: str, pose3d_path: Path, serve: dict, folder: Path) -> dict:
    with _lock:
        if _jobs.get(key, {}).get("status") in ("queued", "running"):
            return dict(_jobs[key])
        _jobs[key] = {"status": "queued", "progress": 0.0}
    _executor.submit(_run, key, pose3d_path, serve, folder)
    return {"status": "queued", "progress": 0.0}


def _set(key: str, **values) -> None:
    with _lock:
        _jobs[key] = {**_jobs.get(key, {}), **values}


def foot_lift(pose2d: dict, pose3d: dict, window_s: float = 0.8) -> np.ndarray:
    """How far each ankle (left, right) rises off the ground in the video, per frame, in metres.

    The ground under a foot is the lowest point its ankle reaches in the image nearby in time; pixels become
    metres with the same scale the 3D pose uses (its torso length against the torso's length in the image).
    """
    w, h = pose2d["width"], pose2d["height"]
    n = len(pose2d["frames"])
    ankles = np.full((n, 2), np.nan)
    ratios = []
    for i, (a, b) in enumerate(zip(pose2d["frames"], pose3d["frames"])):
        if not a:
            continue
        a = np.asarray(a, dtype=float)[:, :2] * [w, h]
        ankles[i] = a[[27, 28], 1]
        if b:
            b = np.asarray(b, dtype=float)[:, :3]
            px = np.linalg.norm((a[11] + a[12]) / 2 - (a[23] + a[24]) / 2)
            m = np.linalg.norm((b[11] + b[12]) / 2 - (b[23] + b[24]) / 2)
            if px > 20:
                ratios.append(m / px)
    if not ratios:
        return np.zeros((n, 2))
    scale = float(np.median(ratios))
    radius = max(1, round(window_s * float(pose2d["fps"])))
    lift = np.zeros((n, 2))
    for i in range(n):
        near = ankles[max(0, i - radius): i + radius + 1]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a stretch with no tracked ankle
            ground = np.nanmax(near, axis=0)
        lift[i] = np.nan_to_num((ground - ankles[i]) * scale)
    return np.clip(lift, 0, None)


def image_targets(pose2d: dict, pose3d: dict, window_s: float = 0.25) -> np.ndarray:
    """Every landmark's place in the video, in the 3D pose's own x and y (metres, y down): (N, 33, 2), NaN where
    untracked. Pixels are scaled frame by frame (a camera may zoom), from the body's limbs and torso as the 3D
    pose sees them from the camera (x and y only, so a limb pointing at the camera is short in both) against the
    same in the image, over `window_s` seconds either side; and anchored so the hips land where the 3D pose has
    them.
    """
    w, h = pose2d["width"], pose2d["height"]
    fps = float(pose3d.get("fps") or pose2d.get("fps") or 30.0)
    n = len(pose3d["frames"])
    out = np.full((n, 33, 2), np.nan)
    segments = [(11, 12), (23, 24), (11, 23), (12, 24), (23, 25), (24, 26), (25, 27), (26, 28)]
    ratio = np.full(n, np.nan)
    pairs = []
    for i, (a, b) in enumerate(zip(pose2d["frames"], pose3d["frames"])):
        if not a or not b:
            continue
        a = np.asarray(a, dtype=float)[:, :2] * [w, h]
        b = np.asarray(b, dtype=float)[:, :3]
        px = sum(np.linalg.norm(a[j] - a[k]) for j, k in segments)
        m = sum(np.linalg.norm(b[j, :2] - b[k, :2]) for j, k in segments)
        if px > 40:
            ratio[i] = m / px
        pairs.append((i, a, b))
    if not np.isfinite(ratio).any():
        return out
    radius = max(1, round(window_s * fps))
    overall = float(np.nanmedian(ratio))
    for i, a, b in pairs:
        near = ratio[max(0, i - radius): i + radius + 1]
        scale = float(np.nanmedian(near)) if np.isfinite(near).any() else overall
        hips_px = (a[23] + a[24]) / 2
        hips_m = (b[23, :2] + b[24, :2]) / 2
        out[i] = (a - hips_px) * scale + hips_m
    return out


def start_pose(path: Path, times: np.ndarray) -> np.ndarray | None:
    """Joint rotations read from the video (HMR 2.0, see scripts/hmr_poses.py) at `times` (s), or None.

    The file holds "times" (K,) and "body_pose" (K, 23, 3: axis-angle); between its frames the rotations are
    blended, and outside them they are NaN (unknown).
    """
    if not path.exists():
        return None
    data = np.load(path)
    t, pose = data["times"], data["body_pose"]
    out = np.full((len(times), 23, 3), np.nan)
    if len(t) < 2:
        return out
    inside = (times >= t[0]) & (times <= t[-1])
    k = np.clip(np.searchsorted(t, times[inside]), 1, len(t) - 1)
    a = ((times[inside] - t[k - 1]) / (t[k] - t[k - 1]))[:, None, None]
    out[inside] = pose[k - 1] * (1 - a) + pose[k] * a
    return out


# Left/right landmark groups (MediaPipe left, right) and the matching HMR keypoints (OpenPose BODY_25 left, right).
SIDE_GROUPS = [
    ([(11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22)], [(5, 2), (6, 3), (7, 4)]),
    ([(23, 24), (25, 26), (27, 28), (29, 30), (31, 32)], [(12, 9), (13, 10), (14, 11)]),
]
# How much closer to HMR's joints the exchanged labels must be before a frame is relabelled.
SIDE_MARGIN = 0.7


def fix_sides(path: Path, pose2d: dict, pose3d: dict) -> int:
    """Swap back arms and legs that the 2D tracking labelled with the wrong side, where HMR 2.0 read the frame.

    HMR reads the whole body at once, so it rarely mixes up the player's sides; MediaPipe, landmark by landmark,
    sometimes does in a fast swing. Each frame's arms (and legs) are exchanged, in both poses (in place), when
    exchanged they lie clearly closer to where HMR put them (blended between the frames it read). Returns how many
    groups were exchanged.
    """
    if not path.exists():
        return 0
    data = np.load(path)
    if "keypoints" not in data or len(data["times"]) < 2:
        return 0
    t, kp = data["times"], data["keypoints"]
    w, h, fps = pose2d["width"], pose2d["height"], float(pose2d["fps"])
    frames2d, frames3d = pose2d["frames"], pose3d["frames"]
    swapped = 0
    for i in range(int(np.ceil(t[0] * fps)), min(len(frames2d), int(t[-1] * fps) + 1)):
        if not frames2d[i]:
            continue
        k = int(np.clip(np.searchsorted(t, i / fps), 1, len(t) - 1))
        a = (i / fps - t[k - 1]) / (t[k] - t[k - 1])
        ref = kp[k - 1] * (1 - a) + kp[k] * a
        px = np.asarray(frames2d[i], dtype=float)[:, :2] * [w, h]
        for landmarks, keypoints in SIDE_GROUPS:
            n = len(keypoints)
            keep = sum(np.linalg.norm(px[l] - ref[kl]) + np.linalg.norm(px[r] - ref[kr])
                       for (l, r), (kl, kr) in zip(landmarks[:n], keypoints, strict=True))
            swap = sum(np.linalg.norm(px[r] - ref[kl]) + np.linalg.norm(px[l] - ref[kr])
                       for (l, r), (kl, kr) in zip(landmarks[:n], keypoints, strict=True))
            if swap < SIDE_MARGIN * keep:
                for frames in (frames2d, frames3d):
                    if i < len(frames) and frames[i]:
                        f = frames[i]
                        for l, r in landmarks:
                            f[l], f[r] = f[r], f[l]
                swapped += 1
    return swapped


def build(pose3d_path: Path, serve: dict, folder: Path, progress=None, pose2d_path: Path | None = None) -> dict:
    """Fit and store the body for one serve, here and now. Returns the stored timing.

    The 2D tracking is read from `pose2d_path`, by default the pose.json beside the 3D pose. Joint rotations
    read from the video by a body model (see `start_pose`) are used where they are stored beside the 3D pose.
    """
    from app.body.fit import MAX_FPS, fit

    data = json.loads(pose3d_path.read_text())
    hmr_path = pose3d_path.with_name(f"hmr_serve_{serve['number']}.npz")
    pose2d_path = pose2d_path or pose3d_path.with_name("pose.json")
    pose2d = json.loads(pose2d_path.read_text()) if pose2d_path.exists() else None
    if pose2d is not None and fix_sides(hmr_path, pose2d, data):
        log.info("HMR 2.0 put back mixed-up left/right landmarks for serve %d", serve["number"])
    fps = float(data["fps"])
    lo, hi = serve_range(serve, fps, len(data["frames"]), data["frames"])
    step = max(1, round(fps / MAX_FPS))
    frames = data["frames"][lo:hi:step]
    lift = image = None
    if pose2d is not None:
        lift = foot_lift(pose2d, data)[lo:hi:step]
        image = image_targets(pose2d, data)[lo:hi:step]
    up = (data.get("up") or {}).get(str(serve["number"]))
    if up is not None:
        # Rebuilt from several cameras, the 3D pose already agrees with every camera's 2D tracking; one camera's
        # own tracking, where it loses a blurred hand, would only pull the body off what the others agree on.
        image = None
    times = (lo + np.arange(len(frames)) * step) / fps
    result = fit(_model(), frames, progress=progress, fps=fps / step, floor=-float(data["floor_y"]),
                 foot_lift=lift, image=image, pose_prior=_pose_prior(), up=up,
                 start_pose=start_pose(hmr_path, times))
    write(folder, serve["number"], result["vertices"], first_frame=lo, step=step, fps=fps,
          error_cm=result["error_cm"], hmr=hmr_path.exists())
    log.info("Built body for serve %d (%d frames, median joint error %.1f cm)", serve["number"], len(frames),
             result["error_cm"])
    return meta(folder, serve["number"])


def _run(key: str, pose3d_path: Path, serve: dict, folder: Path) -> None:
    try:
        _set(key, status="running", progress=0.0)
        build(pose3d_path, serve, folder, progress=lambda f: _set(key, progress=round(f, 3)))
        with _lock:
            _jobs.pop(key, None)
    except Exception as e:  # noqa: BLE001 - reported to the user
        log.exception("Building the body failed for %s", key)
        _set(key, status="failed", error=str(e) or e.__class__.__name__)


def write(folder: Path, serve: int, vertices: np.ndarray, *, first_frame: int, step: int, fps: float,
          error_cm: float, hmr: bool = False) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    path, data = files(folder, serve)
    mm = np.clip(np.round(vertices * 1000), -32767, 32767).astype("<i2")
    # Replaced whole, so a body rebuilt while it is being shown is never read half-written.
    tmp = data.with_suffix(".bin.partial")
    tmp.write_bytes(mm.tobytes())
    tmp.replace(data)
    path.write_text(json.dumps({
        "serve": serve,
        "first_frame": first_frame,
        "step": step,
        "fps": fps,
        "n_frames": int(vertices.shape[0]),
        "n_vertices": int(vertices.shape[1]),
        "error_cm": round(error_cm, 1),
        "version": FIT_VERSION,
        "model": _model_name(),
        "hmr": hmr,
    }))
