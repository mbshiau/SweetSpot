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
    local_body_scale,
    midpoint,
    speed,
    vector_angle,
)
from app.pipeline.pose import LM, PoseSequence

PHASES = [
    ("start", "Starting position", "Your stance before the toss begins."),
    ("toss", "Ball toss", "The tossing arm starts lifting the ball."),
    ("trophy", "Trophy position", "The bottom of your load: tossing arm up, knees bent, hitting arm loaded behind you."),
    ("racket_drop", "Racket drop", "The racket hand drops behind your back before swinging up."),
    ("acceleration", "Acceleration", "The hitting arm swings up toward the ball at peak upward speed."),
    ("contact", "Contact", "The racket meets the ball, just after the hitting hand reaches its highest point."),
    ("follow_through", "Follow-through", "The hitting arm comes down across the body after contact."),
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
    # Speeds lose the part of the movement toward or away from the camera.
    "speed": {"side": 0.95, "oblique": 0.9, "front": 0.75, "rear": 0.75, "unknown": 0.6},
    "vertical": {"side": 1.0, "oblique": 1.0, "front": 1.0, "rear": 1.0, "unknown": 0.8},
}

VIEW_NOTES = {
    "elbow": "Elbow angles are most accurate from the side; front and rear views foreshorten the arm.",
    "knee": "Knee bend is most accurate from the side; front and rear views hide most of it.",
    "arm_elevation": "Arm elevation is easiest to judge from the front, rear or a diagonal view.",
    "trunk_tilt": "Forward and backward lean is easiest to see from the side.",
    "shoulder_tilt": "Shoulder tilt is easiest to see from the front or rear; from the side the shoulders overlap.",
    "speed": "Front and rear views miss the part of the movement toward or away from the camera, so speeds read low.",
}

# Peak speeds last a frame or two; below this frame rate they are undersampled and read low.
FAST_FPS = 50

# Serve detection thresholds, in torso lengths per second.
MIN_SERVE_WRIST_SPEED = 6.0
STILL_BODY_SPEED = 1.0
STILL_HANDS_SPEED = 1.0
# The racket drop is where the hitting wrist's upward speed is still under this fraction of its peak.
SWING_START_FRACTION = 0.25
MAX_UPSWING_S = 0.5
# The wrist peaks slightly before the ball is struck: the hand is already slowing down while the racket head whips
# up past it. Measured against the video frames and the sound of the hit on 8 serves by one player filmed at 30 fps.
WRIST_PEAK_TO_CONTACT_S = 0.033
# A toss the player catches instead of hitting: after the "contact" the tossing hand stays above the head,
# waiting for the ball, for at least half of this window. After a real serve it is already down by then.
CATCH_WINDOW_S = (0.1, 0.6)
CATCH_HAND_UP_FRACTION = 0.5
# A serve's toss: in the lead-up to the swing (from 1.8 s to 0.15 s before it) the tossing hand is above the head
# for at least this long (s; 0.7-0.85 s on 30 real serves by two players), the player nearly still (hips under this
# speed, torso lengths a second; 0.3-1.4 on those serves). Of 90 overhead swings in groundstroke footage (high
# follow-throughs, a scramble on the run), all but one had the free hand up under 0.2 s or were on the move.
TOSS_WINDOW_S = (1.8, 0.15)
TOSS_UP_S = 0.25
TOSS_STILL_SPEED = 2.0
# Handedness: how many of each wrist's fastest moments are compared (their mean).
HANDEDNESS_PEAKS = 5
# Hips moving faster than this (torso lengths a second) are not the player moving: a camera cut, or the tracker
# switching to someone else.
BODY_JUMP_SPEED = 8.0
# A wrist further than this from its elbow, against the forearm's usual length in the clip, is a tracking glitch.
MAX_FOREARM_STRETCH = 1.6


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

    local_scale = local_body_scale(seq)
    wrist_speed = _filled(speed(px[:, hit.wrist], seq.fps) / local_scale)
    peaks, caught = _serve_peaks(px, seq, hit, toss, wrist_speed, segment)
    for i in caught:
        warnings.append(
            f"Skipped a toss at {_clock(seq.times[i])} that looks caught rather than hit."
        )
    if not peaks:
        if segment is None:
            warnings.append(
                "No serve was detected. Make sure the whole serve, from the toss to the follow-through, is in the video and the player is fully in frame."
            )
        else:
            # Measuring whatever moved fastest would present walking or a ball bounce as a serve, so say so instead.
            lo, hi = segment
            warnings.append(
                f"No serve was found between {_clock(seq.times[lo], precise=True)} and "
                f"{_clock(seq.times[hi - 1], precise=True)}. Make sure the selection covers the whole serve, from "
                "the toss to the follow-through, or analyse the whole video."
            )
        return {"handedness": hand, "serves": [], "warnings": warnings}

    serves = [
        _analyze_one(seq, px, float(local_scale[peak]), view, hit, toss, wrist_speed, peak, number)
        for number, peak in enumerate(peaks, start=1)
    ]
    return {"handedness": hand, "serves": serves, "warnings": warnings}


def _hitting_side(px: np.ndarray, seq: PoseSequence, scale: float, segment) -> dict:
    """The hitting arm is the one whose wrist moves fastest: in every stroke (a serve, a forehand or a backhand) the
    racket hand swings faster than the other one.

    The fastest few moments (a second apart) are averaged; frames where the wrist has jumped away from its elbow (a
    tracking glitch: the two arms swapped for a frame, say, in a dark clip) and moments the whole body jumps (a camera
    cut, or the tracker switching to someone else) are left out, as either can look faster than any real swing. Speeds are in the player's own size at each moment, which
    changes as they move nearer or further, or the camera zooms.
    """
    lo, hi = segment or (0, seq.n)
    local = local_body_scale(seq)[lo:hi]
    hips = (px[lo:hi, LM.LEFT_HIP] + px[lo:hi, LM.RIGHT_HIP]) / 2
    body_speed = _filled(speed(hips, seq.fps) / local)
    radius = max(1, int(0.1 * seq.fps))
    jumped = np.convolve((np.nan_to_num(body_speed, nan=np.inf) > BODY_JUMP_SPEED).astype(float),
                         np.ones(2 * radius + 1), "same") > 0
    gap = max(1, int(seq.fps))
    peaks = {}
    for name, side in (("left", LEFT), ("right", RIGHT)):
        wrist = px[lo:hi, side.wrist].copy()
        forearm = np.linalg.norm(wrist - px[lo:hi, side.elbow], axis=1)
        wrist[forearm > MAX_FOREARM_STRETCH * np.nanmedian(forearm)] = np.nan
        s = _median3(_filled(speed(wrist, seq.fps) / local))
        s = np.where(~jumped & np.isfinite(s), s, 0.0)
        top: list[float] = []
        taken = np.zeros(len(s), bool)
        for i in np.argsort(s)[::-1]:
            if len(top) == HANDEDNESS_PEAKS or s[i] <= 0:
                break
            if not taken[max(0, i - gap) : i + gap + 1].any():
                top.append(float(s[i]))
            taken[i] = True
        peaks[name] = float(np.mean(top)) if top else 0.0
    side = "right" if peaks["right"] >= peaks["left"] else "left"
    high, low = max(peaks.values()), min(peaks.values())
    certainty = 0.0 if high <= 0 else float(np.clip((high - low) / high * 2, 0.0, 1.0))
    return {"side": side, "confidence": confidence(0.4 + 0.6 * certainty)}


def _serve_peaks(px, seq: PoseSequence, hit: Side, toss: Side, wrist_speed: np.ndarray,
                 segment) -> tuple[list[int], list[int]]:
    """Frames of peak hitting-wrist speed where the wrist is above the head: one per serve.

    Returns (serves, caught tosses); a caught toss is a swing-like peak after which the tossing hand stays up.
    """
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

    # Set caught tosses aside before keeping one peak per serve, so a rejected peak (a catch, or a tracking
    # error just before the real swing) cannot suppress a real serve close to it.
    def one_per_serve(peaks: list[tuple[float, int]]) -> list[int]:
        chosen: list[int] = []
        for _, i in sorted(peaks, reverse=True):
            if all(abs(i - j) >= min_separation for j in chosen):
                chosen.append(i)
        return sorted(chosen)

    # A swing overhead without a toss first is not a serve: a smash, a high follow-through, a scramble.
    local = local_body_scale(seq)
    candidates = [c for c in candidates if _tossed_first(px, seq, toss, local, c[1])]
    is_caught = {i: _toss_caught(px, seq, toss, i) for _, i in candidates}
    serves = one_per_serve([c for c in candidates if not is_caught[c[1]]])
    caught = [i for i in one_per_serve([c for c in candidates if is_caught[c[1]]])
              if all(abs(i - j) >= min_separation for j in serves)]
    return serves, caught


def _tossed_first(px, seq: PoseSequence, toss: Side, local: np.ndarray, peak: int) -> bool:
    """Whether a swing was set up as a serve: the tossing hand above the head for a good part of the lead-up, while
    the player stands nearly still (a smash or a scramble on the run can raise the free arm too, but on the move)."""
    a, b = max(0, peak - int(TOSS_WINDOW_S[0] * seq.fps)), max(0, peak - int(TOSS_WINDOW_S[1] * seq.fps))
    if b - a < 3:
        return False
    toss_y, nose_y = px[a:b, toss.wrist, 1], px[a:b, LM.NOSE, 1]
    up_s = np.sum(np.nan_to_num(toss_y, nan=np.inf) < np.nan_to_num(nose_y, nan=-np.inf)) / seq.fps
    hips = (px[a:b, LM.LEFT_HIP] + px[a:b, LM.RIGHT_HIP]) / 2
    moving = np.nanmedian(speed(hips, seq.fps) / local[a:b]) if b - a > 1 else np.nan
    return bool(up_s >= TOSS_UP_S and (not np.isfinite(moving) or moving <= TOSS_STILL_SPEED))


def _toss_caught(px, seq: PoseSequence, toss: Side, peak: int) -> bool:
    a, b = (peak + int(round(t * seq.fps)) for t in CATCH_WINDOW_S)
    if b >= seq.n:
        return False
    toss_y, nose_y = px[a:b, toss.wrist, 1], px[a:b, LM.NOSE, 1]
    valid = np.isfinite(toss_y) & np.isfinite(nose_y)
    if valid.sum() < 3:
        return False
    return float(np.mean(toss_y[valid] < nose_y[valid])) >= CATCH_HAND_UP_FRACTION


def _clock(seconds: float, precise: bool = False) -> str:
    minutes, rest = int(seconds // 60), seconds % 60
    return f"{minutes}:{rest:05.2f}" if precise else f"{minutes}:{int(rest):02d}"


# How close (in torso lengths) to their lowest the hips must be for the trophy position.
TROPHY_HIP_TOLERANCE = 0.05


def _analyze_one(seq, px, scale, view, hit: Side, toss: Side, wrist_speed, peak: int, number: int) -> dict:
    fps, n = seq.fps, seq.n
    f = lambda seconds: int(round(seconds * fps))  # noqa: E731
    clip = lambda i: int(np.clip(i, 0, n - 1))  # noqa: E731

    y_hit = px[:, hit.wrist, 1]
    y_toss = px[:, toss.wrist, 1]
    body_speed = _body_speed(px, fps, scale)

    # The hitting wrist's highest point (smallest y) right around peak speed; contact follows just after it.
    wrist_peak = _argmin(y_hit, clip(peak - f(0.2)), clip(peak + f(0.1)) + 1, default=peak)
    contact = clip(wrist_peak + f(WRIST_PEAK_TO_CONTACT_S))
    # The tossing arm at full height before the swing (the trophy position is found from it, below).
    toss_peak = _argmin(y_toss, clip(wrist_peak - f(2.0)), clip(wrist_peak - f(0.15)) + 1,
                        default=clip(wrist_peak - f(0.6)))
    trophy = toss_peak
    # Acceleration: fastest upward movement of the hitting wrist in the final upswing to its peak (the hand also
    # rises after the trophy position, more slowly, as the arm loads; that is not the swing).
    upward = -_gradient(y_hit) * fps / scale
    swing_from = max(trophy, clip(wrist_peak - f(MAX_UPSWING_S)))
    acceleration = _argmax(upward, swing_from, wrist_peak + 1, default=(swing_from + wrist_peak) // 2)
    # Racket drop: the end of the loading phase, just before the upswing. Walk back from the fastest upward
    # movement until the wrist is barely rising; from the front the racket behind the back is hidden, but this
    # moment (the low point of the loop) is visible from every angle.
    racket_drop = acceleration
    if np.isfinite(upward[acceleration]) and upward[acceleration] > 0:
        limit = SWING_START_FRACTION * upward[acceleration]
        while racket_drop > trophy and not (upward[racket_drop] < limit):
            racket_drop -= 1
    if acceleration in (racket_drop, wrist_peak) and wrist_peak - racket_drop >= 2:
        acceleration = (racket_drop + wrist_peak) // 2
    # Trophy: the bottom of the load, the lowest the hips get while the tossing arm is still up, between the toss
    # arm's peak and the racket drop. Players often reach full height with the tossing arm first and keep loading
    # after it (a pinpoint server brings the back foot up and bends the knees), so the peak itself comes early.
    # The hips' height above the lower foot, in torso lengths: unaffected by a camera that pans or zooms.
    hips_y = (px[:, LM.LEFT_HIP, 1] + px[:, LM.RIGHT_HIP, 1]) / 2
    feet_y = np.fmax(px[:, LM.LEFT_ANKLE, 1], px[:, LM.RIGHT_ANKLE, 1])
    lift = _median3((feet_y - hips_y) / local_body_scale(seq, window_s=0.3))
    arm_up = y_toss < px[:, toss.shoulder, 1]
    window = [i for i in range(toss_peak, racket_drop) if arm_up[i] and np.isfinite(lift[i])]
    if window:
        lowest = min(lift[i] for i in window)
        # The first moment the hips are within a little of their lowest: many players keep sinking slightly
        # right up to the racket drop, and that last bit is not the position.
        trophy = next(i for i in window if lift[i] <= lowest + TROPHY_HIP_TOLERANCE)
    if trophy >= racket_drop:
        trophy = max(toss_peak, racket_drop - 1)

    # Ball toss: the tossing hand usually dips with the racket hand first (the windup), then rises to the
    # trophy position. Walk back from the trophy to the bottom of that dip, then take the moment it starts rising.
    search_start = clip(wrist_peak - f(3.0))
    tolerance = 0.15 * scale
    toss_low = toss_peak
    for i in range(toss_peak - 1, search_start - 1, -1):
        if not np.isfinite(y_toss[i]):
            continue
        if y_toss[i] >= y_toss[toss_low]:
            toss_low = i
        elif y_toss[i] < y_toss[toss_low] - tolerance:
            break
    rise = y_toss[toss_low] - y_toss[toss_peak]
    toss_start = toss_low
    if np.isfinite(rise) and rise > 0:
        for i in range(toss_low, toss_peak + 1):
            if y_toss[toss_low] - y_toss[i] >= 0.15 * rise:
                toss_start = i
                break
    # Starting position: the last moment before the windup when both hands and the body were still.
    motion = _median3(np.fmax(
        body_speed,
        np.fmax(speed(px[:, hit.wrist], fps), speed(px[:, toss.wrist], fps)) / scale,
    ))
    start = toss_low
    for i in range(toss_low, search_start - 1, -1):
        if np.isfinite(motion[i]) and motion[i] < STILL_HANDS_SPEED:
            start = i
            break

    # Follow-through: the hitting hand comes down to its lowest point after contact.
    follow = _argmax(y_hit, contact + 1, clip(contact + f(1.0)) + 1, default=clip(contact + f(0.4)))
    frames = {
        "start": start, "toss": toss_start, "trophy": trophy, "racket_drop": racket_drop,
        "acceleration": acceleration, "contact": contact, "follow_through": follow,
    }
    involved = {
        "start": _all(hit) + _all(toss),
        "toss": [toss.shoulder, toss.elbow, toss.wrist],
        "trophy": [hit.shoulder, hit.elbow, hit.wrist, toss.shoulder, toss.elbow, toss.wrist],
        "racket_drop": [hit.shoulder, hit.elbow, hit.wrist],
        "acceleration": [hit.shoulder, hit.elbow, hit.wrist],
        "contact": [hit.shoulder, hit.elbow, hit.wrist],
        "follow_through": [hit.shoulder, hit.elbow, hit.wrist],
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
    lo, hi = clip(start - f(0.5)), clip(follow + f(0.8))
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

    def add(key, label, value, unit, frame, phase, kind, landmarks, description, decimals=0, geometry=None):
        if value is None or not np.isfinite(value):
            return
        view_factor = VIEW_FACTORS[kind].get(view, 0.6)
        score = landmark_confidence(seq, frame, landmarks) * view_factor
        if kind == "timing":
            score = min(landmark_confidence(seq, frame, landmarks), 1.0) * fps_factor
        elif kind == "speed" and seq.fps < FAST_FPS:
            score *= 0.75
        conf = confidence(score)
        note = None
        notes = []
        if view_factor < 0.8 and kind in VIEW_NOTES:
            notes.append(VIEW_NOTES[kind])
        if kind == "speed" and seq.fps < FAST_FPS:
            notes.append(f"At {seq.fps:.0f} fps the fastest moment falls between frames, so this reads low and "
                         "varies between serves. Record at 60 fps or more for reliable speeds.")
        if notes:
            note = " ".join(notes)
        elif conf["level"] == "low":
            note = "Key joints were hard to track at this moment, so treat this value as a rough estimate."
        metrics.append({
            "key": key, "label": label, "value": round(float(value), decimals), "unit": unit,
            "frame": frame, "time": round(float(seq.times[frame]), 3), "phase": phase,
            "confidence": conf, "reliable": conf["level"] != "low",
            "description": description, "note": note,
            # How the value was computed, so the UI can draw it on the frame. Points are lists of landmark
            # indices; a point with two indices is their midpoint.
            "landmarks": [int(j) for j in landmarks],
            "geometry": geometry,
        })

    arm = [hit.shoulder, hit.elbow, hit.wrist]
    add(
        "trophy_elbow_angle", "Hitting elbow at trophy",
        joint_angle(px[trophy, hit.shoulder], px[trophy, hit.elbow], px[trophy, hit.wrist]), "°",
        trophy, "trophy", "elbow", arm,
        "The bend of your hitting arm in the trophy position (180° would be a straight arm).",
        geometry=_angle(hit.shoulder, hit.elbow, hit.wrist),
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
            geometry=_angle(side.hip, side.knee, side.ankle),
        )

    shoulders = midpoint(px[trophy], LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER)
    hips = midpoint(px[trophy], LM.LEFT_HIP, LM.RIGHT_HIP)
    add(
        "trophy_arm_elevation", "Hitting arm elevation at trophy",
        # Measured from the torso pointing down (shoulders to hips), the usual shoulder-abduction convention:
        # 0° is the arm hanging by the side, 90° level with the shoulder, 180° straight overhead.
        vector_angle(px[trophy, hit.elbow] - px[trophy, hit.shoulder], hips - shoulders), "°",
        trophy, "trophy", "arm_elevation", [hit.shoulder, hit.elbow, LM.LEFT_HIP, LM.RIGHT_HIP],
        "Angle between your upper arm and your torso at trophy: 0° is hanging down, 90° level with the shoulder.",
        geometry={"kind": "two_lines", "lines": [[[hit.shoulder], [hit.elbow]],
                                                  [[LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER], [LM.LEFT_HIP, LM.RIGHT_HIP]]]},
    )
    add(
        "trophy_trunk_tilt", "Trunk tilt at trophy",
        vector_angle(shoulders - hips, np.array([0.0, -1.0])), "°",
        trophy, "trophy", "trunk_tilt", [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_HIP, LM.RIGHT_HIP],
        "How far your torso leans away from vertical in the trophy position.",
        geometry={"kind": "line_vs_reference", "reference": "vertical",
                  "line": [[LM.LEFT_HIP, LM.RIGHT_HIP], [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER]]},
    )
    # The shoulders' true width is their widest apparent separation during the serve (when they face the camera).
    # Their height difference survives the body turning, their horizontal gap does not, so the tilt is read from
    # the height difference against that width rather than from the on-screen line.
    window = slice(frames["start"], frames["follow_through"] + 1)
    widths = np.linalg.norm(px[window, LM.LEFT_SHOULDER] - px[window, LM.RIGHT_SHOULDER], axis=-1)
    shoulder_width = float(np.nanpercentile(widths, 95)) if np.isfinite(widths).any() else np.nan

    def shoulder_tilt(frame):
        # Positive when the tossing shoulder is higher than the hitting shoulder ("shoulder over shoulder").
        rise = px[frame, hit.shoulder, 1] - px[frame, toss.shoulder, 1]
        return np.degrees(np.arcsin(np.clip(rise / shoulder_width, -1.0, 1.0)))

    tilt_geometry = {"kind": "line_vs_reference", "reference": "horizontal", "line": [[hit.shoulder], [toss.shoulder]]}
    add(
        "trophy_shoulder_tilt", "Shoulder tilt at trophy", shoulder_tilt(trophy), "°", trophy, "trophy",
        "shoulder_tilt", [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER],
        "Tilt of the line between your shoulders; positive means the tossing shoulder is higher.",
        geometry=tilt_geometry,
    )
    add(
        "contact_elbow_angle", "Hitting elbow at contact",
        joint_angle(px[contact, hit.shoulder], px[contact, hit.elbow], px[contact, hit.wrist]), "°",
        contact, "contact", "elbow", arm,
        "How straight your hitting arm is at contact (180° is fully extended).",
        geometry=_angle(hit.shoulder, hit.elbow, hit.wrist),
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
            geometry={"kind": "height", "base": [LM.LEFT_ANKLE, LM.RIGHT_ANKLE], "top": [hit.wrist],
                      "reference_frame": int(start), "reference_top": [LM.NOSE]},
        )

    add(
        "contact_shoulder_tilt", "Shoulder tilt at contact", -shoulder_tilt(contact), "°", contact, "contact",
        "shoulder_tilt", [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER],
        "Tilt of the shoulder line at contact; positive means your hitting shoulder has driven up above the "
        "tossing shoulder, the reverse of the trophy position.",
        geometry=tilt_geometry,
    )

    # Tossing hand at its highest (the trophy frame), as a multiple of head height in the stance.
    trophy_ankles = midpoint(px[trophy], LM.LEFT_ANKLE, LM.RIGHT_ANKLE)
    if np.isfinite(head_height) and head_height > 0.5 * scale:
        add(
            "toss_arm_height", "Toss arm height", (trophy_ankles[1] - px[trophy, toss.wrist, 1]) / head_height, "×",
            trophy, "trophy", "height", [toss.wrist, LM.LEFT_ANKLE, LM.RIGHT_ANKLE, LM.NOSE],
            "How high your tossing hand reaches, as a multiple of your head height in the stance. Releasing the "
            "ball high with a straight arm makes the toss more repeatable.",
            decimals=2,
            geometry={"kind": "height", "base": [LM.LEFT_ANKLE, LM.RIGHT_ANKLE], "top": [toss.wrist],
                      "reference_frame": int(start), "reference_top": [LM.NOSE]},
        )

    # Speeds, in torso lengths per second so they do not depend on how far the player is from the camera.
    fps = seq.fps
    swing = slice(frames["racket_drop"], min(contact + 2, seq.n))

    def peak_speed(points):
        values = speed(points, fps) / scale
        window = values[swing]
        if not np.isfinite(window).any():
            return None, contact
        i = int(np.nanargmax(window))
        return float(window[i]), swing.start + i

    def path(joint, a, b, peak):
        return {"kind": "path", "point": joint, "from_frame": int(a), "to_frame": int(b), "peak_frame": int(peak)}

    hand, hand_frame = peak_speed(px[:, hit.wrist])
    add("hand_speed", "Hand speed", hand, "TL/s", hand_frame, "acceleration", "speed", [hit.wrist],
        "Peak speed of your hitting hand in the swing, in torso lengths per second.", 1,
        geometry=path([hit.wrist], swing.start, swing.stop - 1, hand_frame))
    elbow_speed, elbow_frame = peak_speed(px[:, hit.elbow])
    add("arm_speed", "Arm speed", elbow_speed, "TL/s", elbow_frame, "acceleration", "speed", [hit.elbow],
        "Peak speed of your hitting elbow in the swing, which shows how fast the upper arm and shoulder turn.", 1,
        geometry=path([hit.elbow], swing.start, swing.stop - 1, elbow_frame))

    # Legs: the hips sink while loading, then drive up into the ball.
    hips_y = (px[:, LM.LEFT_HIP, 1] + px[:, LM.RIGHT_HIP, 1]) / 2
    lowest = _argmax(hips_y, frames["toss"], contact + 1, default=trophy)
    after = slice(lowest, min(contact + int(round(0.3 * fps)) + 1, seq.n))
    rise_speed = -_gradient(hips_y) * fps / scale
    window = rise_speed[lowest:contact + 1]
    if np.isfinite(window).any() and contact > lowest:
        i = lowest + int(np.nanargmax(window))
        add("knee_drive", "Knee drive", rise_speed[i], "TL/s", i, "racket_drop", "vertical",
            [LM.LEFT_HIP, LM.RIGHT_HIP, LM.LEFT_KNEE, LM.RIGHT_KNEE],
            "Fastest upward speed of your hips as the legs push up from the deepest point toward contact.", 1,
            geometry=path([LM.LEFT_HIP, LM.RIGHT_HIP], lowest, contact, i))
    top = after.start + int(np.nanargmin(hips_y[after])) if np.isfinite(hips_y[after]).any() else None
    if top is not None and top > lowest:
        add("upward_drive", "Upward drive", (hips_y[lowest] - hips_y[top]) / scale, "TL", top, "contact",
            "vertical", [LM.LEFT_HIP, LM.RIGHT_HIP],
            "How far your hips rise from their lowest point to their highest around contact, in torso lengths. "
            "It grows when you jump up into the ball.", 2,
            geometry=path([LM.LEFT_HIP, LM.RIGHT_HIP], lowest, top, top))

    def duration(a, b):
        return float(seq.times[frames[b]] - seq.times[frames[a]])

    timing = [hit.wrist, toss.wrist]

    def span(a, b):
        return {"kind": "duration", "from_frame": int(frames[a]), "to_frame": int(frames[b]),
                "from_phase": a, "to_phase": b}

    add("toss_to_contact", "Toss to contact", duration("toss", "contact"), "s", contact, "contact", "timing",
        timing, "Time from the start of the toss to contact.", 2, geometry=span("toss", "contact"))
    add("trophy_to_contact", "Trophy to contact", duration("trophy", "contact"), "s", contact, "contact", "timing",
        timing, "Time from the trophy position to contact.", 2, geometry=span("trophy", "contact"))
    add("drop_to_contact", "Racket drop to contact", duration("racket_drop", "contact"), "s", contact,
        "acceleration", "timing", arm, "Duration of the upward swing from racket drop to contact.", 2,
        geometry=span("racket_drop", "contact"))
    add("serve_duration", "Total serve duration", duration("start", "follow_through"), "s",
        frames["follow_through"], "follow_through", "timing", timing,
        "Time from the starting position to the end of the follow-through.", 2,
        geometry=span("start", "follow_through"))
    return metrics


def _angle(a: int, vertex: int, b: int) -> dict:
    return {"kind": "angle", "points": [[int(a)], [int(vertex)], [int(b)]]}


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
