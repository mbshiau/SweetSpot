"""Technique scores: six parts of a serve, each scored 0-100 against Carlos Alcaraz.

The parts are measured in 3D (app.coaching.technique), so they read the same whatever angle the video was filmed
from. Each is compared with the middle (median) of all of Alcaraz's serves in the library, measured the same way:
on the fitted bodies when both sides have one, else on the 3D poses.

Where more is better (the ranges of movement, the shoulder tilt, the drive up, a high contact), the score is the
share of Alcaraz's that you reach: straightening the elbow 45° to his 74° scores 61, and going past him scores 100.
Where neither way is better (where the hand meets the ball, forward and sideways), points go by distance from him:
one unit away scores 75, two units 31, three 7. A unit is a judgement of what a coach would call a real
difference, informed by how much players differ in studies of the serve.

Research behind the units: Kinematics characteristics of key point of interest during tennis serve
among tennis players: a systematic review and meta-analysis (Frontiers in Sports and Active Living, 2024).
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app import pro_library
from app.coaching import technique

REFERENCE_PLAYER = "Carlos Alcaraz"

# Scores at one, two and three units from the pro: 75, 31, 7.
FALLOFF = -math.log(0.75)


@dataclass(frozen=True)
class Measure:
    category: str
    label: str
    unit_name: str  # "°" or "TL" (torso lengths)
    better: str  # "more", "less" or "match"
    unit: float  # for "match": what counts as one real difference, in the measure's own unit


MEASURES: dict[str, Measure] = {
    "shoulder_tilt_contact": Measure("shoulder_tilt", "Shoulder line at contact, hitting shoulder up", "°", "more", 8),
    "elbow_extension_range": Measure("elbow", "Elbow straightening, most bent to contact", "°", "more", 15),
    "contact_forward": Measure("contact", "Hand in front of the hips", "TL", "match", 0.3),
    "contact_side": Measure("contact", "Hand out to the hitting side", "TL", "match", 0.3),
    "contact_height": Measure("contact", "Hand above the shoulders", "TL", "more", 0.1),
    "body_turn_range": Measure("turn", "Shoulders turning, furthest away to contact", "°", "more", 15),
    "upward_drive": Measure("drive", "Hips rising into contact", "TL", "more", 0.15),
    "bend_and_snap_range": Measure("legs", "Knee straightening, deepest bend to straightest", "°", "more", 10),
}

@dataclass(frozen=True)
class Category:
    key: str
    label: str
    how: str  # how it is measured, for the player
    improve: tuple[str, ...]  # how to get better at it: cues and drills


CATEGORIES = [
    Category(
        "shoulder_tilt", "Shoulder tilt at contact",
        "How steeply your shoulder line rises at contact, hitting shoulder up.",
        (
            "Start tilted the other way at the trophy position (tossing shoulder up), then cartwheel over.",
            "Pull the tossing arm down into your chest as you swing up.",
        ),
    ),
    Category(
        "elbow", "Elbow extension range",
        "How much your elbow straightens from its most bent (racket drop) to contact.",
        (
            "Keep a loose grip so the racket drops deep behind your back.",
            "Throw the racket edge up at the ball and reach full length at contact.",
        ),
    ),
    Category(
        "contact", "Contact positioning",
        "Where your hitting hand is at contact: forward, sideways and up from your hips.",
        (
            "Toss a foot into the court, in line with your front foot.",
            "Keep your head up on the contact point until after you hit.",
        ),
    ),
    Category(
        "turn", "Body turn range",
        "How far your shoulders turn, seen from above, from furthest away to contact.",
        (
            "Turn your shoulders past your hips during the toss, back starting to face the net.",
            "Hold the coil until your legs push, then unwind to face the net at contact.",
        ),
    ),
    Category(
        "drive", "Upward drive",
        "How far your hips rise from their lowest point to contact, jump included.",
        (
            "Push up through the ball, not forward: \"jump up to the ball\".",
            "Land inside the court on your front foot.",
        ),
    ),
    Category(
        "legs", "Bend and snap range",
        "How much your knee straightens from its deepest bend to just after contact.",
        (
            "Bend both knees as the tossing arm goes up.",
            "Explode up as the racket drops: legs first, then hips, trunk and arm.",
        ),
    ),
]


def score_measure(value: float, ref: float, m: Measure) -> int:
    if m.better == "more" and ref > 0:
        return round(100 * min(1.0, max(0.0, value / ref)))
    if m.better == "more":
        gap = max(0.0, ref - value)
    elif m.better == "less":
        gap = max(0.0, value - ref)
    else:
        gap = abs(value - ref)
    return round(100 * math.exp(-FALLOFF * (gap / m.unit) ** 2))


def _joints(body_folder: Path, pose3d: Path, serve: dict, source: str) -> technique.Joints | None:
    if source == "body":
        return technique.from_body(body_folder, serve["number"])
    return technique.from_pose3d(pose3d, serve["number"], serve["start_time"], serve["end_time"])


def _phases(serve: dict) -> dict[str, float]:
    return {p["key"]: p["time"] for p in serve["phases"]}


def _pro_serves() -> list[tuple[dict, Path, dict]]:
    """Every serve of the reference player: (pro, its folder, serve)."""
    out = []
    for pro in pro_library.all_pros():
        folder = pro_library.folder(pro["id"])
        if pro["name"].startswith(REFERENCE_PLAYER) and folder:
            out += [(pro, folder, s) for s in pro["result"]["serves"]]
    return out


def reference(source: str) -> dict[str, float]:
    """The reference player's middle value of each measure over all his serves, measured from `source`."""
    values: dict[str, list[float]] = {}
    for pro, folder, serve in _pro_serves():
        joints = _joints(folder / "body", folder / "pose3d.json", serve, source)
        if joints is None:
            continue
        for key, m in technique.measure(joints, _phases(serve), pro.get("handedness", "right")).items():
            values.setdefault(key, []).append(m["value"])
        if source == "pose":  # the 3D pose is centred on the hips: the rise comes from the video instead
            values.setdefault("upward_drive", []).extend(
                m["value"] for m in serve["metrics"] if m["key"] == "upward_drive")
    return {k: float(np.median(v)) for k, v in values.items() if v}


# What the two ends of a range are, for the player (angles at a joint: 180° is straight).
RANGE_ENDS = {
    "elbow_extension_range": ("most bent", "at contact"),
    "bend_and_snap_range": ("deepest bend", "straightest"),
}


def _detail(key: str, measured: dict) -> str | None:
    if "from" not in measured or key not in RANGE_ENDS:
        return None
    start, end = RANGE_ENDS[key]
    return f"{start} {measured['from']:.0f}°, {end} {measured['to']:.0f}° (180° is straight)"


def score_serve(serve: dict, result: dict, body_folder: Path, pose3d: Path, body_meta: dict | None) -> dict | None:
    """Score one serve of an analysis. `result` is the analysis result (for handedness); `body_meta` is the serve's
    fitted body's stored meta, when it has one.

    Scores come from the fitted body. While it is being built (it is, as soon as the analysis is opened), the answer
    is {"pending": True}: the quick 3D pose from one camera guesses depth too loosely to score from, so it is used
    only where bodies cannot be built at all.
    """
    from app.body import service

    if body_meta is None and service.available():
        return {"pending": True}
    hitting = (result.get("handedness") or {}).get("side", "right")
    source, own = "body", None
    if body_meta is not None:
        own = _joints(body_folder, pose3d, serve, "body")
    if own is None:
        source, own = "pose", _joints(body_folder, pose3d, serve, "pose")
    if own is None:
        return None
    measured = technique.measure(own, _phases(serve), hitting)
    if source == "pose":
        rise = next((m for m in serve["metrics"] if m["key"] == "upward_drive"), None)
        if rise is not None:
            measured["upward_drive"] = {"value": rise["value"], "time": rise["time"]}
    ref = reference(source)
    if not ref:
        return None

    confidence = "high" if source == "body" and body_meta and body_meta.get("hmr") else "moderate"
    categories = []
    for cat in CATEGORIES:
        key, label = cat.key, cat.label
        about = {"how": cat.how, "improve": list(cat.improve)}
        items = []
        for mkey, m in MEASURES.items():
            if m.category != key or mkey not in measured or mkey not in ref:
                continue
            own_m = measured[mkey]
            items.append({
                "key": mkey, "label": m.label, "unit": m.unit_name, "value": round(own_m["value"], 3),
                "ref_value": round(ref[mkey], 3), "better": m.better, "time": own_m["time"],
                "score": score_measure(own_m["value"], ref[mkey], m),
                "detail": _detail(mkey, own_m),
            })
        if not items:
            categories.append({"key": key, "label": label, "score": None, "confidence": None, "items": [],
                               "focus": None, **about, "note": "Could not be measured on this serve."})
            continue
        worst = min(items, key=lambda i: i["score"])
        categories.append({"key": key, "label": label, "score": round(sum(i["score"] for i in items) / len(items)),
                           "confidence": confidence, "items": items,
                           "focus": worst["key"] if worst["score"] < 75 else None, **about,
                           "note": None})

    scored = [c["score"] for c in categories if c["score"] is not None]
    return {
        "reference": {"name": REFERENCE_PLAYER, "serves": len(_pro_serves())},
        "source": source,
        "overall": round(sum(scored) / len(scored)) if scored else None,
        "categories": categories,
    }
