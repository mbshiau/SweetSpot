"""Serve technique measured in 3D: six measures that do not depend on where the camera stood.

The joints come from the serve's fitted body (SMPL, improved with HMR 2.0 where it ran) when there is one, else from
the 3D pose (MediaPipe's world landmarks, or a pro's pose rebuilt from several cameras). Angles measured on the
joints in 3D read the same from the front as from the side, which angles on the flat video do not.

    shoulder_tilt_contact   the shoulder line against the horizontal at contact, hitting shoulder up (°)
    elbow_extension_range   the elbow straightening from its most bent (around the racket drop) to contact (°)
    contact_forward/side/height
                            the hitting hand at contact from the middle of the hips: forward, out to the hitting
                            side and up (in torso lengths, so the player's size drops out)
    body_turn_range         the shoulder line turning, seen from above, from its furthest away to contact (°)
    upward_drive            the hips rising from their lowest to their highest around contact (torso lengths);
                            only on a fitted body, which keeps the jump (the 3D pose is centred on the hips)
    bend_and_snap_range     a knee straightening from its deepest bend to its straightest by just after contact (°)

Contact is taken at the hitting hand's highest point near the detected contact: the arm straightens by some 50° in
a few hundredths of a second there, so a frame early or late changes the elbow a lot.

"Forward" is the way the hips travel along the ground from the start of the serve to just after contact (a server
moves into the court); on the 3D pose, which is centred on the hips, it is the way the hitting hand travels after
contact instead.
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

# Joints by name: SMPL joint ids, and MediaPipe landmark ids.
SMPL_JOINTS = {"ls": 16, "rs": 17, "le": 18, "re": 19, "lw": 20, "rw": 21, "lh": 1, "rh": 2, "lk": 4, "rk": 5,
               "la": 7, "ra": 8}
MEDIAPIPE_JOINTS = {"ls": 11, "rs": 12, "le": 13, "re": 14, "lw": 15, "rw": 16, "lh": 23, "rh": 24, "lk": 25,
                    "rk": 26, "la": 27, "ra": 28}

# Before the trophy position, how far back to look for the most turned-away shoulders and the deepest knees.
LOAD_BEFORE_TROPHY_S = 0.5
# After contact: how far to look for the knees' straightest and the hips' highest, and the hand's path forward.
AFTER_CONTACT_S = 0.15
# How far from the detected contact the hand's highest point may be.
CONTACT_SEARCH_S = 0.08


@dataclass
class Joints:
    times: np.ndarray  # (N,) seconds
    at: dict[str, np.ndarray]  # name -> (N, 3) metres
    up: np.ndarray  # unit vector
    source: str  # "body" or "pose"


def from_body(folder: Path, serve: int) -> Joints | None:
    """The joints of a fitted body (y is up), or None without one."""
    from app.body import service

    if not service.available():
        return None
    meta_path, bin_path = service.files(folder, serve)
    if not (meta_path.exists() and bin_path.exists()):
        return None
    return _body_joints(str(meta_path), str(bin_path), meta_path.stat().st_mtime, bin_path.stat().st_mtime)


@lru_cache(maxsize=32)
def _body_joints(meta_path: str, bin_path: str, *_mtimes: float) -> Joints:
    from app.body import service

    meta = json.loads(Path(meta_path).read_text())
    vertices = np.frombuffer(Path(bin_path).read_bytes(), "<i2").reshape(meta["n_frames"], -1, 3) / 1000
    regressor = service._model().j_regressor.numpy()
    joints = np.einsum("jv,fvc->fjc", regressor, vertices)
    times = (meta["first_frame"] + np.arange(meta["n_frames"]) * meta["step"]) / meta["fps"]
    return Joints(times, {k: joints[:, j] for k, j in SMPL_JOINTS.items()}, np.array([0.0, 1.0, 0.0]), "body")


def from_pose3d(path: Path, serve: int, start: float, end: float) -> Joints | None:
    """The 3D pose's joints between two times, skipping frames without a pose."""
    if not path.exists():
        return None
    data = _read_json(str(path), path.stat().st_mtime)
    fps = float(data["fps"])
    up = (data.get("up") or {}).get(str(serve))
    # MediaPipe's world landmarks have y pointing down.
    up = np.array(up, float) if up else np.array([0.0, -1.0, 0.0])
    lo, hi = max(0, int(start * fps)), min(len(data["frames"]), int(end * fps) + 2)
    rows = [(i / fps, f) for i, f in enumerate(data["frames"][lo:hi], start=lo) if f]
    if len(rows) < 5:
        return None
    times = np.array([t for t, _ in rows])
    pts = np.array([[p[:3] for p in f] for _, f in rows], float)
    return Joints(times, {k: pts[:, j] for k, j in MEDIAPIPE_JOINTS.items()}, up / np.linalg.norm(up), "pose")


@lru_cache(maxsize=16)
def _read_json(path: str, _mtime: float) -> dict:
    return json.loads(Path(path).read_text())


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """The angle at b, in degrees, per frame (180 is straight)."""
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _flat(v: np.ndarray, up: np.ndarray) -> np.ndarray:
    """v along the ground (its vertical part removed)."""
    return v - (v @ up)[..., None] * up


def _index(times: np.ndarray, t: float) -> int:
    return int(np.argmin(np.abs(times - t)))


def measure(j: Joints, phases: dict[str, float], hitting: str) -> dict[str, dict]:
    """The six measures (see the module docstring), each {"value", "time"}; a measure the joints cannot give is left
    out. `hitting` is "right" or "left"."""
    contact = phases.get("contact")
    if contact is None or not (j.times[0] <= contact <= j.times[-1] + 0.05):
        return {}
    h, o = ("r", "l") if hitting == "right" else ("l", "r")
    at, up, t = j.at, j.up, j.times
    near = np.flatnonzero(np.abs(t - contact) <= CONTACT_SEARCH_S)
    ic = int(near[np.argmax(at[h + "w"][near] @ up)]) if len(near) else _index(t, contact)
    contact = float(t[ic])
    trophy = phases.get("trophy", contact - 0.5)
    i_load = _index(t, trophy - LOAD_BEFORE_TROPHY_S)
    i_after = _index(t, contact + AFTER_CONTACT_S)
    pre = slice(i_load, ic + 1)

    hips = (at["lh"] + at["rh"]) / 2
    shoulders = (at["ls"] + at["rs"]) / 2
    torso = float(np.median(np.linalg.norm(shoulders - hips, axis=-1)))
    out: dict[str, dict] = {}

    line = at[h + "s"] - at[o + "s"]
    tilt = np.degrees(np.arcsin(np.clip((line @ up) / np.linalg.norm(line, axis=-1), -1, 1)))
    out["shoulder_tilt_contact"] = {"value": float(tilt[ic]), "time": float(t[ic])}

    elbow = _angle(at[h + "s"], at[h + "e"], at[h + "w"])
    i_bent = i_load + int(np.argmin(elbow[pre]))
    out["elbow_extension_range"] = {"value": float(elbow[ic] - elbow[i_bent]), "time": float(t[i_bent]),
                                    "from": float(elbow[i_bent]), "to": float(elbow[ic])}

    if j.source == "body":
        forward = _flat(hips[i_after] - hips[0], up)
    else:
        forward = _flat(at[h + "w"][i_after] - at[h + "w"][ic], up)
    if i_after > ic:
        if np.linalg.norm(forward) > 1e-3:
            forward /= np.linalg.norm(forward)
            side = np.cross(up, forward)  # to the left of forward
            if hitting == "right":
                side = -side
            hand = at[h + "w"][ic] - hips[ic]
            out["contact_forward"] = {"value": float(hand @ forward / torso), "time": float(t[ic])}
            out["contact_side"] = {"value": float(hand @ side / torso), "time": float(t[ic])}
    out["contact_height"] = {"value": float((at[h + "w"][ic] - shoulders[ic]) @ up / torso), "time": float(t[ic])}

    flat = _flat(line, up)
    ref = flat[ic] / np.linalg.norm(flat[ic])
    cross = np.cross(ref, flat) @ up
    turn = np.degrees(np.abs(np.arctan2(cross, flat @ ref)))
    i_away = i_load + int(np.argmax(turn[pre]))
    out["body_turn_range"] = {"value": float(turn[i_away]), "time": float(t[i_away])}

    if j.source == "body":
        height = hips @ up
        lowest = i_load + int(np.argmin(height[pre]))
        top = slice(_index(t, contact - AFTER_CONTACT_S), i_after + 1)
        out["upward_drive"] = {"value": float((height[top].max() - height[lowest]) / torso), "time": float(t[ic])}

    best = None
    for leg in "lr":
        knee = _angle(at[leg + "h"], at[leg + "k"], at[leg + "a"])
        i_deep = i_load + int(np.argmin(knee[pre]))
        straightest = float(knee[i_deep:i_after + 1].max())
        rng = straightest - float(knee[i_deep])
        if best is None or rng > best["value"]:
            best = {"value": rng, "time": float(t[i_deep]), "from": float(knee[i_deep]), "to": straightest}
    out["bend_and_snap_range"] = best
    return out


def measure_power(j: Joints, phases: dict[str, float], hitting: str) -> dict[str, dict]:
    """How fast each link of the serve's speed chain moves, at its quickest, each {"value", "time"}:

        knee_drive              the hips rising (torso lengths a second), from the deepest load to contact
        bend_and_snap_speed     a knee straightening (° a second), for whichever leg is quicker
        body_twist_speed        the shoulder line turning, seen from above (° a second)
        arm_speed               the hitting elbow moving through the swing (torso lengths a second)
        elbow_extension_speed   the hitting elbow straightening on the way up to the ball (° a second)
        hand_speed              the hitting hand around contact (torso lengths a second)
        hand_speed_mps          the same in metres a second, by the fitted body's size (only for racket speed)

    Speeds come from frame-to-frame differences, so they depend on the frame rate: the bodies are all built at the
    same rate (30 a second), which keeps a player and a pro comparable, though true peaks between frames are missed.
    Only on a fitted body: the 3D pose is centred on the hips and too jittery to differentiate.
    """
    contact = phases.get("contact")
    if j.source != "body" or contact is None or not (j.times[0] <= contact <= j.times[-1] + 0.05) or len(j.times) < 5:
        return {}
    h, o = ("r", "l") if hitting == "right" else ("l", "r")
    at, up, t = j.at, j.up, j.times
    near = np.flatnonzero(np.abs(t - contact) <= CONTACT_SEARCH_S)
    ic = int(near[np.argmax(at[h + "w"][near] @ up)]) if len(near) else _index(t, contact)
    contact = float(t[ic])
    trophy = phases.get("trophy", contact - 0.5)
    i_load = _index(t, trophy - LOAD_BEFORE_TROPHY_S)
    i_end = _index(t, contact + 0.05)
    hips = (at["lh"] + at["rh"]) / 2
    shoulders = (at["ls"] + at["rs"]) / 2
    torso = float(np.median(np.linalg.norm(shoulders - hips, axis=-1)))

    def rate(x: np.ndarray) -> np.ndarray:
        return np.gradient(x, t, axis=0)

    def peak(values: np.ndarray, lo: int, hi: int) -> dict:
        i = lo + int(np.argmax(values[lo:hi + 1]))
        return {"value": float(values[i]), "time": float(t[i])}

    out: dict[str, dict] = {}
    height = hips @ up
    lowest = i_load + int(np.argmin(height[i_load:ic + 1]))
    out["knee_drive"] = peak(rate(height) / torso, lowest, i_end)

    best = None
    for leg in "lr":
        knee = _angle(at[leg + "h"], at[leg + "k"], at[leg + "a"])
        i_deep = i_load + int(np.argmin(knee[i_load:ic + 1]))
        p = peak(rate(knee), i_deep, _index(t, contact + AFTER_CONTACT_S))
        if best is None or p["value"] > best["value"]:
            best = p
    out["bend_and_snap_speed"] = best

    flat = _flat(at[h + "s"] - at[o + "s"], up)
    ref = flat[ic] / np.linalg.norm(flat[ic])
    yaw = np.unwrap(np.arctan2(np.cross(ref, flat) @ up, flat @ ref))
    out["body_twist_speed"] = peak(np.abs(np.degrees(rate(yaw))), i_load, i_end)

    out["arm_speed"] = peak(np.linalg.norm(rate(at[h + "e"]), axis=-1) / torso, i_load, i_end)
    elbow = _angle(at[h + "s"], at[h + "e"], at[h + "w"])
    i_bent = i_load + int(np.argmin(elbow[i_load:ic + 1]))
    out["elbow_extension_speed"] = peak(rate(elbow), i_bent, i_end)
    hand = np.linalg.norm(rate(at[h + "w"]), axis=-1)
    out["hand_speed"] = peak(hand / torso, _index(t, contact - 0.2), i_end)
    # In metres a second, by the body's own size (not scored: it sets racket speed, with the racket's whip).
    out["hand_speed_mps"] = peak(hand, _index(t, contact - 0.2), i_end)
    return out
