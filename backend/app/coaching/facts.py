"""Turns an analysis result into the facts the coaching model is allowed to use.

Everything that needs judgement about the numbers happens here, deterministically: summaries across serves,
how consistent each measurement is, which serves stand out, whether a research reference range applies from this
camera view, and which measurements must not be coached on at all. The language model only explains these facts;
it never sees raw landmarks and never decides on its own whether a number is trustworthy.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

FACTS_VERSION = "1"


@dataclass(frozen=True)
class Reference:
    low: float
    high: float
    # What the research measured, so the comparison is stated honestly.
    note: str


# Ranges reported for competitive players in published serve biomechanics (3D motion capture). They are
# illustrative, not targets every player must hit.
REFERENCES: dict[str, Reference] = {
    "trophy_elbow_angle": Reference(75, 95, "elbow bend in the loaded trophy position, measured in 3D"),
    "max_knee_flexion": Reference(55, 75, "front-knee bend at the deepest point of the loading phase, measured in 3D"),
    "trophy_arm_elevation": Reference(67, 88, "upper arm against the torso in the loaded trophy position"),
    "trophy_trunk_tilt": Reference(15, 35, "forward or backward lean seen from the side"),
    "contact_elbow_angle": Reference(135, 175, "hitting arm close to fully extended at contact"),
}

# Spread across serves (max - min) below which a measurement counts as consistent / still acceptable.
CONSISTENCY_LIMITS = {"°": (8.0, 16.0), "×": (0.06, 0.12)}


def _comparability(key: str, view: str) -> tuple[bool, bool, str | None]:
    """(usable, comparable_to_reference, reason) for a metric from this camera view."""
    side_like = view in ("side", "oblique")
    if key == "max_knee_flexion" and not side_like:
        return False, False, (
            "From a front or rear view most of the knee bend points toward or away from the camera, so this "
            "reads far lower than the real bend. Do not coach on it; it needs a recording from behind or the side."
        )
    if key == "trophy_trunk_tilt":
        if side_like:
            return True, True, None
        return True, False, (
            "From the front or rear this measures sideways lean, not the forward lean in the research. A value "
            "near 0 only means the player is not leaning sideways."
        )
    if key == "trophy_shoulder_tilt" and view == "side":
        return False, False, "From the side the shoulders overlap, so their tilt cannot be measured."
    if key in ("trophy_elbow_angle", "trophy_arm_elevation"):
        return True, False, (
            "SweetSpot's trophy moment is when the tossing hand is highest. The racket arm is often not loaded "
            "yet at that moment, while the research measures the fully loaded position, so the ranges do not "
            "apply. Use it only to compare the player's own serves."
        )
    if key == "contact_height":
        return True, False, (
            "This measures the hitting hand, not the ball or racket, relative to head height in the stance, and "
            "the player has usually left the ground at contact. Use it only to compare the player's own serves."
        )
    if key in REFERENCES:
        return True, True, None
    return True, False, None


def _consistency(unit: str, spread: float, median: float, fps: float) -> str:
    if unit == "s":
        frame = 1.0 / fps
        good, fair = max(2 * frame, 0.08 * median), max(4 * frame, 0.16 * median)
    else:
        good, fair = CONSISTENCY_LIMITS.get(unit, (8.0, 16.0))
    if spread <= good:
        return "consistent"
    return "fairly consistent" if spread <= fair else "variable"


def _outlier_threshold(unit: str, median: float, fps: float) -> float:
    if unit == "s":
        return max(3.0 / fps, 0.15 * median)
    return {"°": 10.0, "×": 0.08}.get(unit, 10.0)


def build_facts(result: dict) -> dict:
    """The complete, validated input for the coaching model."""
    quality = result.get("quality") or {}
    view_info = quality.get("camera_view") or {}
    view = view_info.get("label", "unknown")
    fps = float((result.get("video") or {}).get("fps") or 30.0)
    serves = result.get("serves") or []

    by_key: dict[str, list[tuple[dict, dict]]] = {}
    order: list[str] = []
    for serve in serves:
        for m in serve["metrics"]:
            if m["key"] not in by_key:
                by_key[m["key"]] = []
                order.append(m["key"])
            by_key[m["key"]].append((serve, m))

    metrics = []
    for key in order:
        rows = by_key[key]
        first = rows[0][1]
        unit = first["unit"]
        usable, comparable, reason = _comparability(key, view)
        reliable = [(s, m) for s, m in rows if m["reliable"]]
        if not reliable:
            usable = False
            reason = (reason + " " if reason else "") + "Every reading of it was low confidence."
        values = [m["value"] for _, m in (reliable or rows)]
        median = statistics.median(values)
        spread = max(values) - min(values)
        decimals = 2 if unit in ("s", "×") else 0
        r = lambda v: round(float(v), decimals)  # noqa: E731

        entry = {
            "key": key,
            "label": first["label"],
            "unit": unit,
            "what_it_measures": first["description"],
            "phase": first["phase"],
            "usable_for_coaching": usable,
            "median": r(median),
            "min": r(min(values)),
            "max": r(max(values)),
            "spread": r(spread),
            "serves_measured": len(rows),
            "serves_reliable": len(reliable),
            "consistency": _consistency(unit, spread, median, fps) if len(values) > 1 else "single serve",
            "per_serve": [
                {"serve": s["number"], "value": m["value"], "confidence": m["confidence"]["level"]} for s, m in rows
            ],
        }
        if unit == "s":
            entry["precision"] = f"about ±{1.0 / fps:.2f} s (one video frame)"
        ref = REFERENCES.get(key)
        if ref and comparable and usable:
            position = "within" if ref.low <= median <= ref.high else ("below" if median < ref.low else "above")
            entry["reference"] = {"low": ref.low, "high": ref.high, "describes": ref.note,
                                  "player_median_is": position + " the range"}
        if reason:
            entry["limitation"] = reason

        threshold = _outlier_threshold(unit, median, fps)
        outliers = [
            {"serve": s["number"], "value": m["value"], "difference_from_median": r(m["value"] - median)}
            for s, m in reliable if abs(m["value"] - median) >= threshold
        ]
        if outliers and len(reliable) >= 3:
            entry["stand_out_serves"] = outliers
        metrics.append(entry)

    issues = [
        {"check": name.replace("_", " "), "level": item["level"]}
        for name, item in quality.items()
        if isinstance(item, dict) and item.get("level") in ("fair", "poor", "low")
    ]
    suitability = quality.get("suitability") or {}
    return {
        "facts_version": FACTS_VERSION,
        "stroke": result.get("stroke_type", "serve"),
        "serves_analysed": len(serves),
        "handedness": (result.get("handedness") or {}).get("side"),
        "camera_view": {"label": view, "name": view_info.get("name"), "confidence": view_info.get("confidence")},
        "frame_rate_fps": round(fps),
        "recording_suitability": suitability.get("summary"),
        "recording_issues": issues,
        "recording_recommendations": quality.get("recommendations") or [],
        "metrics": metrics,
    }


def allowed_numbers(facts: dict) -> list[float]:
    """Every number the coaching text may quote."""
    numbers: list[float] = [facts["serves_analysed"], facts["frame_rate_fps"]]
    for m in facts["metrics"]:
        numbers += [m["median"], m["min"], m["max"], m["spread"], m["serves_measured"], m["serves_reliable"]]
        numbers += [row["value"] for row in m["per_serve"]] + [row["serve"] for row in m["per_serve"]]
        numbers += [abs(o["difference_from_median"]) for o in m.get("stand_out_serves", [])]
        if ref := m.get("reference"):
            numbers += [ref["low"], ref["high"], abs(m["median"] - ref["low"]), abs(m["median"] - ref["high"])]
    return numbers
