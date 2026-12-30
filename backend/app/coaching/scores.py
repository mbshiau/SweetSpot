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
from functools import lru_cache
from pathlib import Path

import numpy as np

from app import pro_library
from app.coaching import racket as racket_mod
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


# Power: how fast each link of the speed chain moves at its quickest (app.coaching.technique.measure_power). All are
# more-is-better, scored as the share of Alcaraz's. Only on the fitted body.
POWER_MEASURES: dict[str, Measure] = {
    "knee_drive": Measure("knee_drive", "Hips rising, at the quickest", "TL/s", "more", 0),
    "bend_and_snap_speed": Measure("bend_and_snap_speed", "Knee straightening, at the quickest", "°/s", "more", 0),
    "body_twist_speed": Measure("body_twist_speed", "Shoulders turning, at the quickest", "°/s", "more", 0),
    "arm_speed": Measure("arm_speed", "Hitting elbow moving, at the quickest", "TL/s", "more", 0),
    "elbow_extension_speed": Measure("elbow_extension_speed", "Elbow straightening, at the quickest", "°/s",
                                     "more", 0),
    "hand_speed": Measure("hand_speed", "Hitting hand, at the quickest", "TL/s", "more", 0),
}

# The speed chain, from the ground up; hand speed is what it adds up to.
CHAIN = [
    Category(
        "knee_drive", "Knee drive",
        "How fast your hips rise as your legs push you up toward the ball.",
        ("Load the legs in the toss, then push up hard as the racket drops.", "Drill: squat jumps and box jumps."),
    ),
    Category(
        "bend_and_snap_speed", "Bend and snap speed",
        "How fast your knee straightens out of the bend.",
        ("Bend deeper, then straighten explosively: the stretch adds speed.",
         "Drill: hold a bent-knee trophy position, then jump into a shadow swing."),
    ),
    Category(
        "body_twist_speed", "Body twist speed",
        "How fast your shoulders turn toward the net, seen from above.",
        ("Coil the shoulders past the hips in the toss; uncoil only after the legs push.",
         "Drill: side-on medicine ball throws against a wall."),
    ),
    Category(
        "arm_speed", "Arm speed",
        "How fast your hitting elbow moves through the swing.",
        ("Keep the arm loose so it whips rather than pushes.", "Drill: overhand throws for distance."),
    ),
    Category(
        "elbow_extension_speed", "Elbow extension speed",
        "How fast your elbow straightens on the way up to the ball.",
        ("Let the racket drop deep, then throw its edge up at the ball.",
         "Drill: swing a towel overhead and make it snap at the top."),
    ),
]
RACKET_WHIP = Category(
    "racket_whip", "Racket whip",
    "How many times faster the racket tip moves than your hand: your wrist and forearm turning the racket over.",
    ("Hold the racket loosely so it can snap over at the top.",
     "Let the forearm turn over (pronate) through contact, edge-on into the ball and face-on at impact."),
)
RACKET_SPEED = Category(
    "racket_speed", "Racket speed",
    "Your racket whip times your hand's speed in 3D: how fast the racket tip moves at its quickest, around contact.",
    ("Racket speed adds up the whole chain: work on its weakest link first.",
     "A relaxed grip and arm let the racket whip through faster than a tight one."),
)
# Racket measures are scored against research on elite serves, not Alcaraz: only his analysed poses are kept, not
# his video, so his racket cannot be found. Racket speed: elite men's flat serves reach about 43 m/s (Reid et al.,
# as cited in Frontiers in Sports and Active Living, 2024), 155 km/h. Whip: an estimate (the tip sits about twice
# as far from the shoulder as the hand at contact, and the wrist adds to that); no study found gives it directly.
RACKET_REFERENCE = {"racket_speed": 155.0, "racket_whip": 3.0}
RACKET_MEASURES: dict[str, Measure] = {
    "racket_whip": Measure("racket_whip", "Racket tip over hand, at their quickest", "×", "more", 0),
    "racket_speed": Measure("racket_speed", "Racket tip, at its quickest", "km/h", "more", 0),
}
RACKET_ROUGH = {
    "racket_speed": "Rough estimate, likely reading low. At {fps:.0f} fps the racket moves about a metre between "
                    "frames, so its quickest moment is missed, and the 3D body smooths the hand's speed too. Good "
                    "for comparing your own serves; record in slow motion (60 fps or more) for a true figure.",
    "racket_whip": "Rough estimate. At {fps:.0f} fps the racket's quickest moment falls between frames. Record in "
                   "slow motion (60 fps or more) for a true figure.",
}
RACKET_NOTES = {
    "slow_video": "This clip is {fps:.0f} fps: record at 30 fps or more (slow motion is best) to measure this.",
    "pending": "Finding the racket in the video…",
    "failed": "The racket couldn't be followed through contact in this clip.",
    "unavailable": "Racket tracking isn't set up on this server.",
}

HAND = Category(
    "hand_speed", "Hand speed",
    "How fast your hitting hand moves at its quickest, around contact.",
    ("Hand speed is built by the chain: work on its weakest link first.",
     "Keep a relaxed grip through the swing; a tight grip slows the hand."),
)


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
    """The reference player's middle value of each measure (technique and power) over all his serves, measured from
    `source`. Kept until one of his clips or bodies changes."""
    stamps = tuple(
        f.stat().st_mtime for _, folder, _ in _pro_serves()
        for f in (folder / "reference.json", folder / "pose3d.json", *sorted((folder / "body").glob("*.bin")))
        if f.exists()
    )
    return dict(_reference(source, stamps))


@lru_cache(maxsize=4)
def _reference(source: str, _stamps: tuple) -> tuple[tuple[str, float], ...]:
    values: dict[str, list[float]] = {}
    for pro, folder, serve in _pro_serves():
        joints = _joints(folder / "body", folder / "pose3d.json", serve, source)
        if joints is None:
            continue
        hitting = pro.get("handedness", "right")
        measured = {**technique.measure(joints, _phases(serve), hitting),
                    **technique.measure_power(joints, _phases(serve), hitting)}
        for key, m in measured.items():
            values.setdefault(key, []).append(m["value"])
        if source == "pose":  # the 3D pose is centred on the hips: the rise comes from the video instead
            values.setdefault("upward_drive", []).extend(
                m["value"] for m in serve["metrics"] if m["key"] == "upward_drive")
    return tuple((k, float(np.median(v))) for k, v in values.items() if v)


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


def score_serve(serve: dict, result: dict, body_folder: Path, pose3d: Path, body_meta: dict | None,
                racket: dict | None = None) -> dict | None:
    """Score one serve of an analysis. `result` is the analysis result (for handedness); `body_meta` is the serve's
    fitted body's stored meta, when it has one; `racket` is {"status", "fps", "values"} from app.coaching.racket
    (values: its measure() result, when the racket was found).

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
    confidence_reason = None if confidence == "high" else (
        "Measured from the quick 3D body: the detailed one (HMR) isn't ready or isn't set up, so values may be "
        "a little off." if source == "body" else
        "Measured from the 3D pose of one camera, which guesses depth loosely: values may be well off.")

    def category(cat: Category, measures: dict[str, Measure], values: dict[str, dict],
                 against: dict[str, float] = ref, ref_name: str | None = None, missing: str | None = None) -> dict:
        about = {"key": cat.key, "label": cat.label, "how": cat.how, "improve": list(cat.improve)}
        items = []
        for mkey, m in measures.items():
            if m.category != cat.key or mkey not in values or mkey not in against:
                continue
            own_m = values[mkey]
            items.append({
                "key": mkey, "label": m.label, "unit": m.unit_name, "value": round(own_m["value"], 3),
                "ref_value": round(against[mkey], 3), "ref_name": ref_name, "better": m.better,
                "time": own_m["time"], "score": score_measure(own_m["value"], against[mkey], m),
                "detail": own_m.get("detail") or _detail(mkey, own_m),
            })
        if not items:
            return {**about, "score": None, "confidence": None, "confidence_reason": None, "items": [], "focus": None,
                    "note": missing or "Could not be measured on this serve."}
        worst = min(items, key=lambda i: i["score"])
        return {**about, "score": round(sum(i["score"] for i in items) / len(items)), "confidence": confidence,
                "confidence_reason": confidence_reason,
                "items": items, "focus": worst["key"] if worst["score"] < 75 else None, "note": None}

    categories = [category(cat, MEASURES, measured) for cat in CATEGORIES]
    power = None
    if source == "body":
        speeds = technique.measure_power(own, _phases(serve), hitting)
        racket = racket or {"status": "unavailable"}
        fps = float(racket.get("fps") or 0)
        found = racket.get("values") or {}
        values = {}
        if "racket_whip" in found:
            whip, hand_mps = found["racket_whip"], speeds.get("hand_speed_mps")
            values["racket_whip"] = whip
            if hand_mps:
                rough = f" · rough at {fps:.0f} fps" if fps < racket_mod.ROUGH_BELOW_FPS else ""
                values["racket_speed"] = {"value": whip["value"] * hand_mps["value"] * 3.6, "time": whip["time"],
                                          "detail": f"Whip {whip['value']:.1f}× × hand {hand_mps['value'] * 3.6:.0f} "
                                                    f"km/h in 3D{rough}"}
        state = racket["status"]
        if state == "ready" and not values:
            state = "failed"
        missing = RACKET_NOTES.get(state, RACKET_NOTES["failed"]).format(fps=fps)
        racket_rows = {cat.key: category(cat, RACKET_MEASURES, values, RACKET_REFERENCE, "Elite", missing)
                       for cat in (RACKET_WHIP, RACKET_SPEED)}
        if fps < racket_mod.ROUGH_BELOW_FPS:
            for row in racket_rows.values():
                if row["score"] is not None:
                    row["confidence"] = "low"
                    row["confidence_reason"] = RACKET_ROUGH[row["key"]].format(fps=fps)
        links = [category(cat, POWER_MEASURES, speeds) for cat in CHAIN] + [racket_rows["racket_whip"]]
        hand = category(HAND, POWER_MEASURES, speeds)
        chain_scores = [c["score"] for c in links if c["score"] is not None]
        chain = {"key": "chain", "label": "Kinetic chain power",
                 "score": round(sum(chain_scores) / len(chain_scores)) if chain_scores else None,
                 "children": links}
        weakest = min((c for c in links if c["score"] is not None), key=lambda c: c["score"], default=None)
        power = {"overall": _mean([chain["score"], hand["score"], racket_rows["racket_speed"]["score"]]),
                 "chain": chain, "hand": hand, "racket": racket_rows["racket_speed"], "racket_status": state,
                 "weakest": weakest["key"] if weakest else None}

    scored = [c["score"] for c in categories if c["score"] is not None]
    return {
        "reference": {"name": REFERENCE_PLAYER, "serves": len(_pro_serves())},
        "source": source,
        "overall": round(sum(scored) / len(scored)) if scored else None,
        "categories": categories,
        "power": power,
    }


def _mean(scores: list[int | None]) -> int | None:
    known = [x for x in scores if x is not None]
    return round(sum(known) / len(known)) if known else None
