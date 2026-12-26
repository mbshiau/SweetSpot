"""2D geometry and confidence helpers shared by the analysis modules."""

import numpy as np

from app.pipeline.pose import LM, PoseSequence


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle at b (degrees) formed by a-b-c. Works on single points (2,) or arrays (N, 2)."""
    ba = a - b
    bc = c - b
    dot = np.sum(ba * bc, axis=-1)
    norm = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.clip(dot / norm, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def vector_angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Unsigned angle (degrees) between two vectors."""
    dot = np.sum(u * v, axis=-1)
    norm = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.clip(dot / norm, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def midpoint(px: np.ndarray, a: int, b: int) -> np.ndarray:
    return (px[..., a, :] + px[..., b, :]) / 2


def torso_length(px: np.ndarray) -> np.ndarray:
    """Per-frame distance from hip midpoint to shoulder midpoint, in pixels."""
    shoulders = midpoint(px, LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER)
    hips = midpoint(px, LM.LEFT_HIP, LM.RIGHT_HIP)
    return np.linalg.norm(shoulders - hips, axis=-1)


def body_scale(seq: PoseSequence) -> float:
    """A robust body size (median torso length in pixels) used to normalize speeds and distances."""
    lengths = torso_length(seq.pixels())
    lengths = lengths[np.isfinite(lengths) & (lengths > 1)]
    return float(np.median(lengths)) if len(lengths) else float("nan")


def local_body_scale(seq: PoseSequence, window_s: float = 1.5) -> np.ndarray:
    """Per-frame body size: the median torso length within window_s seconds of each frame.

    Players move toward and away from the camera between serves, so a single size for the whole video makes
    movements far from the camera look smaller and slower than they are.
    """
    lengths = torso_length(seq.pixels())
    lengths[~(np.isfinite(lengths) & (lengths > 1))] = np.nan
    overall = body_scale(seq)
    radius = max(1, int(round(window_s * seq.fps)))
    out = np.full(seq.n, overall)
    for i in range(seq.n):
        window = lengths[max(0, i - radius) : i + radius + 1]
        if np.isfinite(window).sum() >= 3:
            out[i] = np.nanmedian(window)
    return out


def speed(points: np.ndarray, fps: float) -> np.ndarray:
    """Per-frame speed of a (N, 2) trajectory, in input units per second. Index i is the speed into frame i."""
    out = np.full(len(points), np.nan)
    if len(points) > 1:
        out[1:] = np.linalg.norm(np.diff(points, axis=0), axis=-1) * fps
        out[0] = out[1]
    return out


def landmark_confidence(seq: PoseSequence, frame: int, landmarks: list[int], radius: int = 1) -> float:
    """How trustworthy the given landmarks are around a frame: blends their mean and weakest visibility."""
    lo, hi = max(0, frame - radius), min(seq.n, frame + radius + 1)
    vis = seq.visibility[lo:hi][:, landmarks]
    if vis.size == 0:
        return 0.0
    per_landmark = vis.mean(axis=0)
    return float(0.5 * per_landmark.mean() + 0.5 * per_landmark.min())


def confidence_level(score: float) -> str:
    if score >= 0.75:
        return "high"
    if score >= 0.5:
        return "moderate"
    return "low"


def confidence(score: float) -> dict:
    score = float(np.clip(score, 0.0, 1.0))
    return {"score": round(score, 2), "level": confidence_level(score)}
