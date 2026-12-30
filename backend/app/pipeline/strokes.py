"""Forehands and backhands: finding each groundstroke in a clip, telling forehand from backhand, and measuring it.

Everything is read from the 2D pose, in the player's own size (torso lengths), so it does not depend on how far
they are from the camera. Groundstrokes are not scored yet: there are no professional references for them, so they
are measured and shown as they are.

Not separated here: volleys, and whether a backhand is one- or two-handed (the free hand is lost in the swing's
blur). The player says which backhand they hit (app.player), and removes any stroke that is not a groundstroke.
"""

import numpy as np

from app.pipeline.geometry import confidence, joint_angle, landmark_confidence, local_body_scale, speed
from app.pipeline.pose import LM, PoseSequence
from app.pipeline.serve import LEFT, RIGHT, MAX_FOREARM_STRETCH, Side, _filled, _median3

# A stroke: the hitting hand at least this fast (torso lengths a second), the fastest moment within GAP_S either
# side. The recovery after a stroke is the next fastest moment, under a second later, so it is not a stroke itself.
MIN_SPEED = 10.0
GAP_S = 0.8
# The hips moving faster than this around the swing (their median from BODY_WINDOW_S before the fastest moment to
# after it, torso lengths a second) is a shot on the run or a scramble, not a set groundstroke (at most 3.4 on 80
# Alcaraz groundstrokes, 6.9 on a scramble); faster still, over 0.2 s, is a camera cut.
MAX_BODY_SPEED = 4.0
BODY_WINDOW_S = (0.6, 0.3)
BODY_JUMP_SPEED = 8.0
# Forehand or backhand: where the hitting hand is in the backswing, against the hips, along the shoulder line at
# contact (from the other shoulder to the hitting one; by contact the shoulders have opened up again, while in the
# backswing they can be side-on to the camera, and their line meaningless), in torso lengths. Positive is the
# hitting side (a forehand), negative the other (a backhand); nearer zero than MIN_SIDE is unclear. The backswing
# is the last part before the fastest moment; at 30 fps that moment can land in the follow-through, so an unclear
# stroke is looked at again over a longer stretch. Still unclear, it is left out. (Agrees with frame-by-frame
# labels on 70 of 72 clear Alcaraz strokes, and on all of a club player's.)
SIDE_WINDOW_S = (0.35, 0.05)
SIDE_WINDOW_LONG_S = (0.6, 0.15)
MIN_SIDE = 0.25
# The stroke shown: from this long before the fastest moment to this long after.
BEFORE_S, AFTER_S = 1.0, 0.8
# Measured: the backswing over this long before contact, the follow-through over this long after.
BACKSWING_S, FOLLOW_S = 0.6, 0.5
# A follow-through shorter than this (torso lengths) is not a stroke: a racket waggle, a tap, a step (1.5 and
# more on 95% of Alcaraz groundstrokes; even a volley's is 1.6).
MIN_FOLLOW = 1.2
# Knee bend over the swing: this percentile of the more bent leg's bend.
KNEE_PERCENTILE = 75

KINDS = {"forehand": "Forehand", "backhand": "Backhand"}


def find_groundstrokes(seq: PoseSequence, side: str, serves: list[dict],
                       segment: tuple[int, int] | None = None) -> list[dict]:
    """Every clear forehand and backhand in the clip (or its segment), in order, numbered from 1."""
    if seq.n < 3:
        return []
    hit, other = (RIGHT, LEFT) if side == "right" else (LEFT, RIGHT)
    px = seq.pixels()
    fps = seq.fps
    local = local_body_scale(seq)

    wrist = px[:, hit.wrist].copy()
    forearm = np.linalg.norm(wrist - px[:, hit.elbow], axis=1)
    wrist[forearm > MAX_FOREARM_STRETCH * np.nanmedian(forearm)] = np.nan
    hand = _median3(_filled(speed(wrist, fps) / local))

    hips = (px[:, LM.LEFT_HIP] + px[:, LM.RIGHT_HIP]) / 2
    body = _filled(speed(hips, fps) / local)
    radius = max(1, int(0.1 * fps))
    jumped = np.convolve((np.nan_to_num(body, nan=np.inf) > BODY_JUMP_SPEED).astype(float),
                         np.ones(2 * radius + 1), "same") > 0

    allowed = np.zeros(seq.n, bool)
    lo, hi = segment or (0, seq.n)
    allowed[max(lo, int(BACKSWING_S * fps)) : min(hi, seq.n - int(FOLLOW_S * fps))] = True
    for s in serves:
        allowed[(seq.times >= s["start_time"]) & (seq.times <= s["end_time"])] = False

    s = np.where(allowed & ~jumped & np.isfinite(hand), hand, 0.0)
    gap = max(1, int(GAP_S * fps))
    taken = np.zeros(seq.n, bool)
    peaks = []
    for i in np.argsort(s)[::-1]:
        if s[i] < MIN_SPEED:
            break
        if not taken[max(0, i - gap) : i + gap + 1].any():
            peaks.append(int(i))
        taken[i] = True

    strokes = []
    for i in sorted(peaks):
        around = body[max(0, i - int(BODY_WINDOW_S[0] * fps)) : i + int(BODY_WINDOW_S[1] * fps) + 1]
        if np.isfinite(around).any() and np.nanmedian(around) > MAX_BODY_SPEED:
            continue
        where = _hand_side(px, hips, local, hit, other, i, fps)
        if not np.isfinite(where) or abs(where) < MIN_SIDE:
            continue
        kind = "forehand" if where > 0 else "backhand"
        stroke = _stroke(seq, px, local, hit, other, i, kind, where, float(hand[i]))
        follow = next((m["value"] for m in stroke["metrics"] if m["key"] == "follow_through"), None)
        if follow is None or follow < MIN_FOLLOW:
            continue
        strokes.append(stroke)
    for n, stroke in enumerate(strokes, start=1):
        stroke["number"] = n
    return strokes


def _hand_side(px, hips, local, hit: Side, other: Side, peak: int, fps: float) -> float:
    across = px[peak, hit.shoulder] - px[peak, other.shoulder]
    norm = np.linalg.norm(across)
    if not np.isfinite(norm) or norm == 0:
        return np.nan
    across = across / norm
    where = np.nan
    for window in (SIDE_WINDOW_S, SIDE_WINDOW_LONG_S):
        a, b = max(0, peak - int(window[0] * fps)), max(1, peak - int(window[1] * fps))
        values = (px[a:b, hit.wrist] - hips[a:b]) @ across / local[a:b]
        if np.isfinite(values).any():
            where = float(np.nanmean(values))
            if abs(where) >= MIN_SIDE:
                break
    return where


def _stroke(seq, px, local, hit: Side, other: Side, contact: int, kind: str, where: float, hand: float) -> dict:
    fps = seq.fps
    n = seq.n
    clip = lambda i: int(min(max(i, 0), n - 1))  # noqa: E731
    start, end = clip(contact - int(BEFORE_S * fps)), clip(contact + int(AFTER_S * fps))
    back, follow = clip(contact - int(BACKSWING_S * fps)), clip(contact + int(FOLLOW_S * fps))
    scale = local[contact]
    metrics: list[dict] = []

    def add(key, label, value, unit, frame, landmarks, description, decimals=1, backhand=None):
        if value is None or not np.isfinite(value):
            return
        conf = confidence(landmark_confidence(seq, frame, landmarks))
        metrics.append({
            "key": key, "label": label, "value": round(float(value), decimals), "unit": unit,
            "frame": int(frame), "time": round(float(seq.times[frame]), 3), "confidence": conf,
            "description": description, "landmarks": [int(j) for j in landmarks],
            # Measured for only this kind of backhand ("one" or "two"); None for every stroke.
            "backhand": backhand,
        })

    def path(a, b):
        steps = np.linalg.norm(np.diff(px[a : b + 1, hit.wrist], axis=0), axis=1)
        return float(np.nansum(steps) / scale) if np.isfinite(steps).any() else np.nan

    add("hand_speed", "Hand speed", hand, "TL/s", contact, [hit.wrist],
        "Peak speed of your hitting hand, at about contact, in torso lengths per second.")
    add("backswing", "Backswing", path(back, contact), "TL", back, [hit.wrist],
        "How far your hitting hand travels in the last 0.6 s before contact, in torso lengths: a longer path gives "
        "the racket more room to build speed.")
    add("follow_through", "Follow-through", path(contact, follow), "TL", follow, [hit.wrist],
        "How far your hitting hand keeps travelling in the 0.5 s after contact, in torso lengths.")
    hips_y = (px[contact, LM.LEFT_HIP, 1] + px[contact, LM.RIGHT_HIP, 1]) / 2
    add("contact_height", "Contact height", (hips_y - px[contact, hit.wrist, 1]) / scale, "TL", contact,
        [hit.wrist, LM.LEFT_HIP, LM.RIGHT_HIP],
        "How high your hitting hand is at contact, above your hips, in torso lengths (below zero is under the hips).",
        decimals=2)

    # The knee bend: at each moment the more bent leg, and over the swing a high but not the highest value, as a
    # single frame with the legs crossed (seen side-on) can read as an impossibly deep bend.
    bends = np.stack([180.0 - joint_angle(px[back : contact + 1, side.hip], px[back : contact + 1, side.knee],
                                          px[back : contact + 1, side.ankle]) for side in (LEFT, RIGHT)])
    deeper = np.nanmax(np.where(np.isfinite(bends), bends, -np.inf), axis=0)
    deeper = deeper[np.isfinite(deeper)]
    if deeper.size:
        value = float(np.percentile(deeper, KNEE_PERCENTILE))
        frame = back + int(np.argmin(np.abs(np.nanmax(np.nan_to_num(bends, nan=-np.inf), axis=0) - value)))
        add("knee_bend", "Knee bend", value, "°", frame,
            [LM.LEFT_HIP, LM.LEFT_KNEE, LM.LEFT_ANKLE, LM.RIGHT_HIP, LM.RIGHT_KNEE, LM.RIGHT_ANKLE],
            "How much your knees bend while setting up and swinging (0° would be straight legs).", decimals=0)

    if kind == "backhand":
        add("arm_extension", "Hitting arm at contact",
            float(joint_angle(px[contact, hit.shoulder], px[contact, hit.elbow], px[contact, hit.wrist])), "°",
            contact, [hit.shoulder, hit.elbow, hit.wrist],
            "How straight your hitting arm is at contact (180° would be fully straight). A one-handed backhand is "
            "usually hit with a nearly straight arm.", decimals=0, backhand="one")

    certainty = float(np.clip(abs(where) / (2 * MIN_SIDE), 0.0, 1.0))
    tracked = float(np.mean([m["confidence"]["score"] for m in metrics])) if metrics else 0.0
    return {
        "number": 0,
        "kind": kind,
        "label": KINDS[kind],
        "start_time": round(float(seq.times[start]), 3),
        "contact_time": round(float(seq.times[contact]), 3),
        "end_time": round(float(seq.times[end]), 3),
        "confidence": confidence(tracked * (0.6 + 0.4 * certainty)),
        "metrics": metrics,
    }
