"""Draws the tracked skeleton onto video frames for the downloadable annotated video."""

import cv2
import numpy as np

from app.pipeline.pose import SKELETON, SKELETON_POINTS, PoseSequence

# BGR colours: confident joints in the accent colour, uncertain ones fade toward amber/red.
HIGH = (120, 230, 60)
MID = (40, 190, 250)
LOW = (70, 70, 235)


def _colour(visibility: float) -> tuple[int, int, int]:
    if visibility >= 0.75:
        return HIGH
    if visibility >= 0.5:
        return MID
    return LOW


def draw(frame: np.ndarray, seq: PoseSequence, index: int, label: str | None = None) -> np.ndarray:
    out = frame.copy()
    if index >= seq.n or not seq.detected[index]:
        return out
    h, w = out.shape[:2]
    pts = seq.xy[index] * np.array([w, h])
    vis = seq.visibility[index]
    thickness = max(2, int(round(min(w, h) / 240)))

    for a, b in SKELETON:
        if not (np.isfinite(pts[a]).all() and np.isfinite(pts[b]).all()):
            continue
        cv2.line(out, _pt(pts[a]), _pt(pts[b]), _colour(min(vis[a], vis[b])), thickness, cv2.LINE_AA)
    for j in SKELETON_POINTS:
        if np.isfinite(pts[j]).all():
            cv2.circle(out, _pt(pts[j]), thickness + 2, _colour(vis[j]), -1, cv2.LINE_AA)
            cv2.circle(out, _pt(pts[j]), thickness + 2, (20, 20, 20), 1, cv2.LINE_AA)

    if label:
        scale = max(0.6, min(w, h) / 900)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.rectangle(out, (16, 16), (16 + tw + 20, 16 + th + 20), (18, 18, 18), -1)
        cv2.putText(out, label, (26, 26 + th), cv2.FONT_HERSHEY_SIMPLEX, scale, HIGH, 2, cv2.LINE_AA)
    return out


def _pt(p: np.ndarray) -> tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))

