"""Recording quality and camera angle assessment.

The goal is not to reject imperfect footage but to work out what it can support, so measurement confidence
and recommendations can be adjusted accordingly.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from app.pipeline.geometry import confidence_level, torso_length
from app.pipeline.pose import LM, SKELETON_POINTS, PoseSequence

# Landmarks that matter most for stroke analysis.
CORE_LANDMARKS = [
    LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_ELBOW, LM.RIGHT_ELBOW, LM.LEFT_WRIST, LM.RIGHT_WRIST,
    LM.LEFT_HIP, LM.RIGHT_HIP, LM.LEFT_KNEE, LM.RIGHT_KNEE, LM.LEFT_ANKLE, LM.RIGHT_ANKLE,
]

VIEW_LABELS = {
    "side": "Side view",
    "front": "Front view",
    "rear": "Rear view",
    "oblique": "Oblique (diagonal) view",
    "unknown": "Unknown",
}


@dataclass
class FrameStats:
    """Image statistics sampled from a subset of frames during the pose pass."""

    brightness: list[float] = field(default_factory=list)
    sharpness: list[float] = field(default_factory=list)

    def add(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        scale = 640 / max(w, h)
        small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.brightness.append(float(gray.mean()))
        self.sharpness.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))


def classify_view(seq: PoseSequence, frames: np.ndarray | None = None) -> dict:
    """Estimate the camera perspective from body proportions in 2D.

    Seen from the side, the shoulders overlap and their projected width is small compared with the torso
    length; seen from the front or back they are roughly 0.7-0.9 torso lengths apart. Whether the face is
    visible separates front from rear. This works best while the player is standing in their stance.
    """
    px = seq.pixels()
    idx = np.arange(seq.n) if frames is None else frames
    idx = idx[seq.detected[idx]] if len(idx) else idx
    if len(idx) == 0:
        return {"label": "unknown", "name": VIEW_LABELS["unknown"], "confidence": 0.0, "shoulder_ratio": None}

    shoulder_vis = seq.visibility[idx][:, [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_HIP, LM.RIGHT_HIP]]
    good = idx[shoulder_vis.min(axis=1) > 0.5]
    if len(good) < 3:
        return {"label": "unknown", "name": VIEW_LABELS["unknown"], "confidence": 0.0, "shoulder_ratio": None}

    width = np.linalg.norm(px[good, LM.LEFT_SHOULDER] - px[good, LM.RIGHT_SHOULDER], axis=-1)
    ratio = float(np.median(width / np.maximum(torso_length(px[good]), 1e-6)))
    face_vis = float(np.median(seq.visibility[good][:, [LM.NOSE, LM.LEFT_EYE, LM.RIGHT_EYE]].mean(axis=1)))

    if ratio < 0.3:
        label, margin = "side", (0.3 - ratio) / 0.15
    elif ratio < 0.55:
        label, margin = "oblique", min(ratio - 0.3, 0.55 - ratio) / 0.12
    else:
        label = "front" if face_vis >= 0.6 else "rear"
        margin = min((ratio - 0.55) / 0.15, abs(face_vis - 0.6) / 0.2)
    return {
        "label": label,
        "name": VIEW_LABELS[label],
        "confidence": round(float(np.clip(0.5 + 0.5 * margin, 0.3, 0.95)), 2),
        "shoulder_ratio": round(ratio, 2),
    }


def assess(seq: PoseSequence, stats: FrameStats, view: dict, frames: np.ndarray | None = None) -> dict:
    """Overall recording quality for the analyzed part of the video."""
    idx = np.arange(seq.n) if frames is None else frames
    recommendations: list[str] = []

    detected = seq.detected[idx] if len(idx) else np.array([], dtype=bool)
    detection_rate = float(detected.mean()) if len(detected) else 0.0
    det_idx = idx[detected] if len(idx) else idx

    core_vis = float(seq.visibility[det_idx][:, CORE_LANDMARKS].mean()) if len(det_idx) else 0.0
    tracking_score = core_vis * detection_rate
    visibility_level = _level(core_vis, 0.8, 0.6)

    # Framing: how much of the frame height the player fills and whether they touch the frame edges.
    framing = {"level": "unknown", "player_height_fraction": None, "cut_off": False}
    if len(det_idx):
        pts = seq.xy[det_idx][:, SKELETON_POINTS]
        heights = np.nanmax(pts[..., 1], axis=1) - np.nanmin(pts[..., 1], axis=1)
        fraction = float(np.nanmedian(heights))
        edge = np.mean((np.nanmin(pts, axis=1) < 0.01) | (np.nanmax(pts, axis=1) > 0.99))
        cut_off = bool(edge > 0.2)
        level = "good" if 0.3 <= fraction <= 0.9 and not cut_off else "fair" if fraction >= 0.15 else "poor"
        framing = {"level": level, "player_height_fraction": round(fraction, 2), "cut_off": cut_off}
        if fraction < 0.3:
            recommendations.append(
                "You appear small in the frame. Move the camera closer so your body fills about half of the frame height."
            )
        if cut_off:
            recommendations.append(
                "Parts of your body leave the frame. Leave space above your head for the toss and contact."
            )

    short_side = min(seq.width, seq.height)
    resolution_level = "good" if short_side >= 720 else "fair" if short_side >= 480 else "poor"
    if resolution_level == "poor":
        recommendations.append("Record in at least 720p for more reliable joint tracking.")

    fps_level = "good" if seq.fps >= 50 else "fair" if seq.fps >= 28 else "poor"
    if seq.fps < 50:
        recommendations.append(
            f"At {seq.fps:.0f} fps the fastest part of the serve is captured in only a few frames. "
            "Recording at 60 fps or higher (slow motion) makes timing and contact measurements more precise."
        )

    brightness = float(np.median(stats.brightness)) if stats.brightness else None
    lighting_level = "unknown"
    if brightness is not None:
        lighting_level = "good" if 60 <= brightness <= 200 else "fair" if 35 <= brightness <= 225 else "poor"
        if brightness < 60:
            recommendations.append("The footage is dark. Better lighting reduces motion blur and tracking errors.")
        elif brightness > 200:
            recommendations.append("The footage looks overexposed. Avoid pointing the camera toward the sun.")

    sharpness = float(np.median(stats.sharpness)) if stats.sharpness else None
    sharpness_level = "unknown"
    if sharpness is not None:
        sharpness_level = "good" if sharpness >= 100 else "fair" if sharpness >= 40 else "poor"
        if sharpness_level == "poor":
            recommendations.append("The image looks blurry. Keep the camera steady, ideally on a tripod or fence mount.")

    if view["label"] in ("front", "rear"):
        recommendations.append(
            "Front and rear views hide elbow and knee bend. A side or side-oblique position gives the most reliable serve measurements."
        )
    elif view["label"] == "unknown":
        recommendations.append(
            "The camera angle could not be determined. Make sure your whole body is visible from a fixed position."
        )

    if visibility_level != "good":
        recommendations.append(
            "Some joints are hard to track. Wear clothing that contrasts with the background and keep your full body in view."
        )

    # Overall suitability: analyse what the footage supports instead of rejecting it outright.
    if detection_rate < 0.3 or core_vis < 0.4:
        suitability = "unsuitable"
        summary = "The player could not be tracked reliably, so measurements from this video should not be trusted."
    elif tracking_score >= 0.7 and view["label"] in ("side", "oblique") and framing["level"] != "poor":
        suitability = "suitable"
        summary = "This recording supports a full serve analysis."
    else:
        suitability = "limited"
        summary = "The analysis ran, but some measurements are less reliable because of the recording conditions."

    return {
        "camera_view": view,
        "detection_rate": round(detection_rate, 2),
        "player_visibility": {"level": visibility_level, "score": round(core_vis, 2)},
        "joint_tracking": {"level": confidence_level(tracking_score), "score": round(tracking_score, 2)},
        "racket_visibility": {"level": "not_assessed", "note": "Racket tracking is not part of this version."},
        "framing": framing,
        "resolution": {"level": resolution_level, "width": seq.width, "height": seq.height},
        "frame_rate": {"level": fps_level, "fps": round(seq.fps, 2)},
        "lighting": {"level": lighting_level, "brightness": None if brightness is None else round(brightness, 1)},
        "sharpness": {"level": sharpness_level, "score": None if sharpness is None else round(sharpness, 1)},
        "suitability": {"level": suitability, "summary": summary},
        "recommendations": list(dict.fromkeys(recommendations)),
    }


def _level(value: float, good: float, fair: float) -> str:
    return "good" if value >= good else "fair" if value >= fair else "poor"
