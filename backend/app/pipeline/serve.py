"""Serve detection, phase segmentation and measurements from a 2D pose sequence.

Everything here is a heuristic on 2D keypoints. Each phase and measurement carries a confidence score built
from landmark visibility, how well the camera angle suits that measurement, and the frame rate, so the UI can
hold back numbers the footage cannot support.
"""

from dataclasses import dataclass

import numpy as np

from app.pipeline.geometry import (
    body_scale,
    confidence,
    joint_angle,
    landmark_confidence,
    midpoint,
    speed,
    vector_angle,
)
from app.pipeline.pose import LM, PoseSequence

PHASES = [
    ("start", "Starting position", "Your stance before the toss begins."),
    ("toss", "Ball toss", "The tossing arm starts lifting the ball."),
    ("trophy", "Trophy position", "Tossing arm at its highest, hitting arm loaded behind you."),
    ("racket_drop", "Racket drop", "The racket hand drops behind your back before swinging up."),
    ("acceleration", "Acceleration", "The hitting arm swings up toward the ball at peak upward speed."),
    ("contact", "Contact", "The hitting hand reaches its highest point, where the ball is struck."),
    ("follow_through", "Follow-through", "The hitting arm comes down across the body after contact."),
    ("recovery", "Recovery", "You regain balance and the body settles."),
]

# How well each camera view supports a measurement (1.0 = ideal). 2D angles foreshorten when the movement
# happens toward or away from the camera.
VIEW_FACTORS: dict[str, dict[str, float]] = {
    "elbow": {"side": 1.0, "oblique": 0.85, "front": 0.6, "rear": 0.6, "unknown": 0.55},
    "knee": {"side": 1.0, "oblique": 0.85, "front": 0.5, "rear": 0.5, "unknown": 0.5},
    "arm_elevation": {"side": 0.75, "oblique": 0.9, "front": 0.95, "rear": 0.95, "unknown": 0.6},
    "trunk_tilt": {"side": 1.0, "oblique": 0.8, "front": 0.7, "rear": 0.7, "unknown": 0.55},
    "shoulder_tilt": {"side": 0.45, "oblique": 0.8, "front": 1.0, "rear": 1.0, "unknown": 0.55},
    "height": {"side": 0.9, "oblique": 0.9, "front": 0.85, "rear": 0.85, "unknown": 0.6},
    "timing": {"side": 1.0, "oblique": 1.0, "front": 1.0, "rear": 1.0, "unknown": 0.9},
}

VIEW_NOTES = {
    "elbow": "Elbow angles are most accurate from the side; front and rear views foreshorten the arm.",
    "knee": "Knee bend is most accurate from the side; front and rear views hide most of it.",
    "arm_elevation": "Arm elevation is easiest to judge from the front, rear or a diagonal view.",
    "trunk_tilt": "Forward and backward lean is easiest to see from the side.",
    "shoulder_tilt": "Shoulder tilt is easiest to see from the front or rear; from the side the shoulders overlap.",
}

# Serve detection thresholds, in torso lengths per second.
MIN_SERVE_WRIST_SPEED = 6.0
STILL_BODY_SPEED = 1.0


@dataclass
class Side:
    shoulder: int
    elbow: int
    wrist: int
    hip: int
    knee: int
    ankle: int


LEFT = Side(LM.LEFT_SHOULDER, LM.LEFT_ELBOW, LM.LEFT_WRIST, LM.LEFT_HIP, LM.LEFT_KNEE, LM.LEFT_ANKLE)
RIGHT = Side(LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW, LM.RIGHT_WRIST, LM.RIGHT_HIP, LM.RIGHT_KNEE, LM.RIGHT_ANKLE)


def analyze_serves(seq: PoseSequence, view: str, segment: tuple[int, int] | None = None) -> dict:
    """Find serves in the sequence (or inside a user-selected frame segment) and analyse each one."""
    warnings: list[str] = []
    scale = body_scale(seq)
    if not np.isfinite(scale) or seq.detected.mean() < 0.2:
        return {
            "handedness": None,
            "serves": [],
            "warnings": ["The player could not be tracked in enough frames to analyse a serve."],
        }

    px = seq.pixels()
    hand = _hitting_side(px, seq, scale, segment)
    hit, toss = (RIGHT, LEFT) if hand["side"] == "right" else (LEFT, RIGHT)

    wrist_speed = _filled(speed(px[:, hit.wrist], seq.fps) / scale)
    peaks = _serve_peaks(px, seq, hit, wrist_speed, segment)
    if not peaks:
        if segment is None:
            warnings.append(
                "No serve was detected automatically. Select the part of the video that contains the serve and re-run the analysis."
            )
            return {"handedness": hand, "serves": [], "warnings": warnings}
        # The user told us where the serve is: analyse the fastest arm movement in that segment.
        lo, hi = segment
        peaks = [lo + int(np.nanargmax(wrist_speed[lo:hi]))]
        warnings.append("No clear serve motion was found in the selected segment; results may be unreliable.")

    serves = [
        _analyze_one(seq, px, scale, view, hit, toss, wrist_speed, peak, number)
        for number, peak in enumerate(peaks, start=1)
    ]
    return {"handedness": hand, "serves": serves, "warnings": warnings}


def _hitting_side(px: np.ndarray, seq: PoseSequence, scale: float, segment) -> dict:
    """The hitting arm is the one whose wrist moves fastest; the tossing arm moves much more slowly."""
    lo, hi = segment or (0, seq.n)
    peaks = {}
    for name, side in (("left", LEFT), ("right", RIGHT)):
        s = _filled(speed(px[lo:hi, side.wrist], seq.fps) / scale)
        s = _median3(s)
        peaks[name] = float(np.nanmax(s)) if np.isfinite(s).any() else 0.0
    side = "right" if peaks["right"] >= peaks["left"] else "left"
    high, low = max(peaks.values()), min(peaks.values())
    certainty = 0.0 if high <= 0 else float(np.clip((high - low) / high * 2, 0.0, 1.0))
    return {"side": side, "confidence": confidence(0.4 + 0.6 * certainty)}


def _serve_peaks(px, seq: PoseSequence, hit: Side, wrist_speed: np.ndarray, segment) -> list[int]:
    """Frames of peak hitting-wrist speed where the wrist is above the head: one per serve."""
    lo, hi = segment or (0, seq.n)
    smoothed = _median3(wrist_speed)
    above_head = px[:, hit.wrist, 1] < px[:, LM.NOSE, 1]
    radius = max(1, int(0.2 * seq.fps))
    min_separation = int(2.5 * seq.fps)

    candidates = []
    for i in range(lo, hi):
        value = smoothed[i]
        if not np.isfinite(value) or value < MIN_SERVE_WRIST_SPEED:
            continue
        window = smoothed[max(lo, i - radius) : min(hi, i + radius + 1)]
        if value < np.nanmax(window):
            continue
        if not above_head[max(0, i - radius) : i + radius + 1].any():
            continue
        candidates.append((value, i))

    chosen: list[int] = []
    for _, i in sorted(candidates, reverse=True):
        if all(abs(i - j) >= min_separation for j in chosen):
            chosen.append(i)
    return sorted(chosen)


def _analyze_one(seq, px, scale, view, hit: Side, toss: Side, wrist_speed, peak: int, number: int) -> dict:
    fps, n = seq.fps, seq.n
    f = lambda seconds: int(round(seconds * fps))  # noqa: E731
    clip = lambda i: int(np.clip(i, 0, n - 1))  # noqa: E731

    y_hit = px[:, hit.wrist, 1]
    y_toss = px[:, toss.wrist, 1]
    body_speed = _body_speed(px, fps, scale)

    # Contact: the hitting wrist's highest point (smallest y) right around peak speed.
    contact = _argmin(y_hit, clip(peak - f(0.2)), clip(peak + f(0.1)) + 1, default=peak)
    # Trophy: the tossing arm at full height before the swing.
    trophy = _argmin(y_toss, clip(contact - f(2.0)), clip(contact - f(0.15)) + 1, default=clip(contact - f(0.6)))
    # Racket drop: hitting wrist at its lowest relative to the elbow between trophy and contact.
    drop_signal = y_hit - px[:, hit.elbow, 1]
    racket_drop = _argmax(drop_signal, trophy, contact + 1, default=(trophy + contact) // 2)
    # Acceleration: fastest upward wrist movement between racket drop and contact.
    upward = -_gradient(y_hit) * fps / scale
    acceleration = _argmax(upward, racket_drop, contact + 1, default=(racket_drop + contact) // 2)
    if acceleration in (racket_drop, contact) and contact - racket_drop >= 2:
        acceleration = (racket_drop + contact) // 2

    # Ball toss: the tossing wrist starts rising from its low point before the trophy position.
    search_start = clip(contact - f(3.0))
    toss_low = _argmax(y_toss, search_start, trophy + 1, default=search_start)
    rise = y_toss[toss_low] - y_toss[trophy]
    toss_start = toss_low
    if np.isfinite(rise) and rise > 0:
        for i in range(toss_low, trophy + 1):
            if y_toss[toss_low] - y_toss[i] >= 0.15 * rise:
                toss_start = i
                break
    # Starting position: the last still moment before the toss begins.
    start = search_start
    for i in range(toss_start, search_start - 1, -1):
        if np.isfinite(body_speed[i]) and body_speed[i] < STILL_BODY_SPEED:
            start = i
            break

    # Follow-through: the hitting hand comes down to its lowest point after contact.
    follow = _argmax(y_hit, contact + 1, clip(contact + f(1.0)) + 1, default=clip(contact + f(0.4)))
    # Recovery: the body settles after the follow-through (at least a short moment after it).
    recovery = clip(follow + f(0.3))
    for i in range(clip(follow + max(1, f(0.15))), clip(contact + f(2.5)) + 1):
        if np.isfinite(body_speed[i]) and body_speed[i] < STILL_BODY_SPEED:
            recovery = i
            break

    frames = {
        "start": start, "toss": toss_start, "trophy": trophy, "racket_drop": racket_drop,
        "acceleration": acceleration, "contact": contact, "follow_through": follow, "recovery": recovery,
    }
    involved = {
        "start": _all(hit) + _all(toss),
        "toss": [toss.shoulder, toss.elbow, toss.wrist],
        "trophy": [hit.shoulder, hit.elbow, hit.wrist, toss.shoulder, toss.elbow, toss.wrist],
        "racket_drop": [hit.shoulder, hit.elbow, hit.wrist],
        "acceleration": [hit.shoulder, hit.elbow, hit.wrist],
        "contact": [hit.shoulder, hit.elbow, hit.wrist],
        "follow_through": [hit.shoulder, hit.elbow, hit.wrist],
        "recovery": _all(hit) + _all(toss),
    }
    fps_factor = 1.0 if fps >= 50 else 0.9 if fps >= 28 else 0.7

    order = [frames[key] for key, _, _ in PHASES]
    ordered = all(a <= b for a, b in zip(order, order[1:], strict=False))

    phases = []
    for key, label, description in PHASES:
        frame = frames[key]
        score = landmark_confidence(seq, frame, involved[key]) * fps_factor * (1.0 if ordered else 0.6)
        phases.append({
            "key": key, "label": label, "description": description,
            "frame": frame, "time": round(float(seq.times[frame]), 3), "confidence": confidence(score),
        })

    metrics = _measurements(seq, px, scale, view, hit, toss, frames, fps_factor)
    lo, hi = clip(start - f(0.5)), clip(recovery + f(0.5))
    series = _series(seq, px, scale, hit, lo, hi)

    overall = float(np.mean([p["confidence"]["score"] for p in phases]))
    return {
        "number": number,
        "start_time": round(float(seq.times[lo]), 3),
        "end_time": round(float(seq.times[hi]), 3),
        "contact_time": round(float(seq.times[contact]), 3),
        "phase_order_consistent": ordered,
        "phases": phases,
        "metrics": metrics,
        "series": series,
        "confidence": confidence(overall),
    }


def _measurements(seq, px, scale, view, hit: Side, toss: Side, frames: dict, fps_factor: float) -> list[dict]:
    metrics: list[dict] = []
    trophy, contact, start = frames["trophy"], frames["contact"], frames["start"]

    def add(key, label, value, unit, frame, phase, kind, landmarks, description, decimals=0):
        if value is None or not np.isfinite(value):
            return
        view_factor = VIEW_FACTORS[kind].get(view, 0.6)
        score = landmark_confidence(seq, frame, landmarks) * view_factor
        if kind == "timing":
            score = min(landmark_confidence(seq, frame, landmarks), 1.0) * fps_factor
        conf = confidence(score)
        note = None
        if view_factor < 0.8 and kind in VIEW_NOTES:
            note = VIEW_NOTES[kind]
        elif conf["level"] == "low":
            note = "Key joints were hard to track at this moment, so treat this value as a rough estimate."
        metrics.append({
            "key": key, "label": label, "value": round(float(value), decimals), "unit": unit,
            "frame": frame, "time": round(float(seq.times[frame]), 3), "phase": phase,
            "confidence": conf, "reliable": conf["level"] != "low",
            "description": description, "note": note,
        })

    arm = [hit.shoulder, hit.elbow, hit.wrist]
    add(
        "trophy_elbow_angle", "Hitting elbow at trophy",
        joint_angle(px[trophy, hit.shoulder], px[trophy, hit.elbow], px[trophy, hit.wrist]), "°",
        trophy, "trophy", "elbow", arm,
        "The bend of your hitting arm in the trophy position (180° would be a straight arm).",
    )

    # Deepest knee bend during the loading phase (toss to racket drop).
    lo, hi = frames["toss"], max(frames["racket_drop"], frames["toss"] + 1)
    best = None
    for side in (LEFT, RIGHT):
        angles = joint_angle(px[lo:hi, side.hip], px[lo:hi, side.knee], px[lo:hi, side.ankle])
        if np.isfinite(angles).any():
            i = int(np.nanargmin(angles))
            if best is None or angles[i] < best[0]:
                best = (float(angles[i]), lo + i, side)
    if best:
        angle, frame, side = best
        add(
            "max_knee_flexion", "Maximum knee bend", 180.0 - angle, "°", frame, "trophy", "knee",
            [side.hip, side.knee, side.ankle],
            "How far your knees bend while loading for the serve (0° would be a straight leg).",
        )

    shoulders = midpoint(px[trophy], LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER)
    hips = midpoint(px[trophy], LM.LEFT_HIP, LM.RIGHT_HIP)
    add(
        "trophy_arm_elevation", "Hitting arm elevation at trophy",
        vector_angle(px[trophy, hit.elbow] - px[trophy, hit.shoulder], shoulders - hips), "°",
        trophy, "trophy", "arm_elevation", [hit.shoulder, hit.elbow, LM.LEFT_HIP, LM.RIGHT_HIP],
        "Angle between your upper arm and your torso at trophy; 90° means the elbow is level with the shoulder.",
    )
    add(
        "trophy_trunk_tilt", "Trunk tilt at trophy",
        vector_angle(shoulders - hips, np.array([0.0, -1.0])), "°",
        trophy, "trophy", "trunk_tilt", [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_HIP, LM.RIGHT_HIP],
        "How far your torso leans away from vertical in the trophy position.",
    )
    # Positive when the tossing shoulder is higher than the hitting shoulder ("shoulder over shoulder").
    tilt = np.degrees(np.arctan2(
        px[trophy, hit.shoulder, 1] - px[trophy, toss.shoulder, 1],
        abs(px[trophy, hit.shoulder, 0] - px[trophy, toss.shoulder, 0]) + 1e-6,
    ))
    add(
        "trophy_shoulder_tilt", "Shoulder tilt at trophy", tilt, "°", trophy, "trophy", "shoulder_tilt",
        [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER],
        "Tilt of the line between your shoulders; positive means the tossing shoulder is higher.",
    )
    add(
        "contact_elbow_angle", "Hitting elbow at contact",
        joint_angle(px[contact, hit.shoulder], px[contact, hit.elbow], px[contact, hit.wrist]), "°",
        contact, "contact", "elbow", arm,
        "How straight your hitting arm is at contact (180° is fully extended).",
    )

    ankles = midpoint(px[start], LM.LEFT_ANKLE, LM.RIGHT_ANKLE)
    head_height = ankles[1] - px[start, LM.NOSE, 1]
    contact_ankles = midpoint(px[contact], LM.LEFT_ANKLE, LM.RIGHT_ANKLE)
    if np.isfinite(head_height) and head_height > 0.5 * scale:
        add(
            "contact_height", "Contact height", (contact_ankles[1] - px[contact, hit.wrist, 1]) / head_height, "×",
            contact, "contact", "height", [hit.wrist, LM.LEFT_ANKLE, LM.RIGHT_ANKLE, LM.NOSE],
            "Height of your hitting hand at contact, as a multiple of your head height in the stance.",
            decimals=2,
        )

    def duration(a, b):
        return float(seq.times[frames[b]] - seq.times[frames[a]])

    timing = [hit.wrist, toss.wrist]
    add("toss_to_contact", "Toss to contact", duration("toss", "contact"), "s", contact, "contact", "timing",
        timing, "Time from the start of the toss to contact.", 2)
    add("trophy_to_contact", "Trophy to contact", duration("trophy", "contact"), "s", contact, "contact", "timing",
        timing, "Time from the trophy position to contact.", 2)
    add("drop_to_contact", "Racket drop to contact", duration("racket_drop", "contact"), "s", contact,
        "acceleration", "timing", arm, "Duration of the upward swing from racket drop to contact.", 2)
    add("serve_duration", "Total serve duration", duration("start", "follow_through"), "s",
        frames["follow_through"], "follow_through", "timing", timing,
        "Time from the starting position to the end of the follow-through.", 2)
    return metrics


def _series(seq, px, scale, hit: Side, lo: int, hi: int, max_points: int = 300) -> dict:
    """Per-frame curves for charts, limited to the serve window."""
    step = max(1, (hi - lo + 1) // max_points)
    idx = np.arange(lo, hi + 1, step)
    elbow = joint_angle(px[idx, hit.shoulder], px[idx, hit.elbow], px[idx, hit.wrist])
    knees = np.stack([
        joint_angle(px[idx, s.hip], px[idx, s.knee], px[idx, s.ankle]) for s in (LEFT, RIGHT)
    ])
    with np.errstate(all="ignore"):
        knee_flexion = 180.0 - np.nanmin(knees, axis=0)
    hips = midpoint(px[idx], LM.LEFT_HIP, LM.RIGHT_HIP)
    wrist_height = (hips[:, 1] - px[idx, hit.wrist, 1]) / scale

    def clean(values, decimals=1):
        return [None if not np.isfinite(v) else round(float(v), decimals) for v in values]

    return {
        "time": [round(float(t), 3) for t in seq.times[idx]],
        "hitting_elbow_angle": clean(elbow),
        "knee_flexion": clean(knee_flexion),
        "hitting_wrist_height": clean(wrist_height, 2),
    }


def _body_speed(px, fps, scale) -> np.ndarray:
    core = [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_HIP, LM.RIGHT_HIP, LM.LEFT_KNEE, LM.RIGHT_KNEE]
    speeds = np.stack([speed(px[:, j], fps) for j in core]) / scale
    with np.errstate(all="ignore"):
        return np.nanmean(speeds, axis=0)


def _all(side: Side) -> list[int]:
    return [side.shoulder, side.elbow, side.wrist, side.hip, side.knee, side.ankle]


def _gradient(values: np.ndarray) -> np.ndarray:
    return np.gradient(values) if len(values) > 1 else np.zeros_like(values)


def _filled(values: np.ndarray) -> np.ndarray:
    out = values.copy()
    out[~np.isfinite(out)] = np.nan
    return out


def _median3(values: np.ndarray) -> np.ndarray:
    """Median filter of width 3 to remove single-frame tracking glitches."""
    if len(values) < 3:
        return values
    stacked = np.stack([np.roll(values, 1), values, np.roll(values, -1)])
    stacked[0, 0], stacked[2, -1] = values[0], values[-1]
    with np.errstate(all="ignore"):
        return np.nanmedian(stacked, axis=0)


def _argmin(values: np.ndarray, lo: int, hi: int, default: int) -> int:
    window = values[lo:hi]
    if hi <= lo or not np.isfinite(window).any():
        return int(default)
    return lo + int(np.nanargmin(window))


def _argmax(values: np.ndarray, lo: int, hi: int, default: int) -> int:
    window = values[lo:hi]
    if hi <= lo or not np.isfinite(window).any():
        return int(default)
    return lo + int(np.nanargmax(window))
