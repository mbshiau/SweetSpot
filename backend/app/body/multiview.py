"""One 3D serve from several camera angles.

A single camera sees left/right and up/down well, but has to guess depth (toward or away from it). A pro filmed
from several angles serves almost the same way every time, so his other serves, filmed from other sides, can
supply the depth one camera misses: each shot is lined up in time (by phase, then by the motion itself) and
turned to face the same way, and every point is averaged with each camera trusted only in the directions it
can see.
"""

from __future__ import annotations

import numpy as np

# How much a camera's depth counts, relative to the directions it sees.
DEPTH_TRUST = 0.1
# How far (seconds) a shot's timing may be shifted from its contact to match the motion.
MAX_SHIFT_S = 0.15
# Joints used to compare motion between shots: wrists, elbows, knees, ankles (left then right).
FEATURE_JOINTS = [15, 16, 13, 14, 25, 26, 27, 28]
# MediaPipe's left/right pairs, to undo a camera that swapped them.
PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
         (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
SWAP = np.arange(33)
for _a, _b in PAIRS:
    SWAP[_a], SWAP[_b] = _b, _a


def arrays(frames: list) -> tuple[np.ndarray, np.ndarray]:
    """pose3d frames to positions (N, 33, 3), hips at the origin, and visibility (N, 33); NaN where missing."""
    pos = np.full((len(frames), 33, 3), np.nan)
    vis = np.zeros((len(frames), 33))
    for i, f in enumerate(frames):
        if f is not None:
            f = np.asarray(f, dtype=float)
            pos[i] = f[:, :3] - (f[23, :3] + f[24, :3]) / 2
            vis[i] = np.clip(f[:, 3], 0.0, 1.0)
    return pos, vis


def sample(pos: np.ndarray, vis: np.ndarray, fps: float, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions and visibility at `times` (seconds), linearly between frames; NaN outside or across a gap."""
    x = times * fps
    i0 = np.floor(x).astype(int)
    a = (x - i0)[:, None, None]
    ok = (i0 >= 0) & (i0 + 1 < len(pos))
    i0c, i1c = np.clip(i0, 0, len(pos) - 1), np.clip(i0 + 1, 0, len(pos) - 1)
    p = pos[i0c] * (1 - a) + pos[i1c] * a
    v = np.minimum(vis[i0c], vis[i1c])
    p[~ok] = np.nan
    v[~ok] = 0
    v[np.isnan(p).any(-1)] = 0
    return p, v


def upright(pos: np.ndarray) -> np.ndarray:
    """The rotation that stands the player up (shoulders straight above ankles, y down) over the first frames."""
    s = pos[~np.isnan(pos).any((1, 2))][:12]
    if len(s) == 0:
        return np.eye(3)
    up = ((s[:, 11] + s[:, 12]) / 2 - (s[:, 27] + s[:, 28]) / 2).mean(0)
    up /= np.linalg.norm(up) + 1e-9
    target = np.array([0.0, -1.0, 0.0])
    axis = np.cross(up, target)
    sin, cos = np.linalg.norm(axis), float(up @ target)
    if sin < 1e-6:
        return np.eye(3)
    axis /= sin
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + sin * k + (1 - cos) * (k @ k)


def yaw(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def best_yaw(q: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    """The turn about the vertical that best moves points q onto p (both (..., 3)), weighted by w."""
    ok = (w > 0) & ~np.isnan(q).any(-1) & ~np.isnan(p).any(-1)
    q, p, w = q[ok], p[ok], w[ok]
    # Minimise sum w |R q - p|^2 over x and z: R = yaw(theta) maps (x, z) to (c x + s z, -s x + c z).
    num = (w * (q[:, 2] * p[:, 0] - q[:, 0] * p[:, 2])).sum()
    den = (w * (q[:, 0] * p[:, 0] + q[:, 2] * p[:, 2])).sum()
    return float(np.arctan2(num, den))


def features(pos: np.ndarray) -> np.ndarray:
    """Per-frame motion that does not depend on which way the camera faces: heights of hands, elbows, knees and
    ankles above the hips, and their distance out from the body's vertical line, in torso lengths."""
    torso = np.linalg.norm((pos[:, 11] + pos[:, 12]) / 2, axis=-1, keepdims=True)
    j = pos[:, FEATURE_JOINTS]
    height = -j[..., 1]
    out = np.linalg.norm(j[..., [0, 2]], axis=-1)
    return np.concatenate([height, out], axis=1) / torso


def time_shift(ref: np.ndarray, ref_times: np.ndarray, pos: np.ndarray, vis: np.ndarray, fps: float,
               times: np.ndarray) -> tuple[float, float, bool]:
    """The shift (seconds) of `times` that best matches the shot's motion to `ref` (features), its mismatch, and
    whether the shot's left and right are swapped."""
    best = (0.0, np.inf, False)
    for swapped in (False, True):
        p = pos[:, SWAP] if swapped else pos
        for shift in np.arange(-MAX_SHIFT_S, MAX_SHIFT_S + 1e-9, 1 / 120):
            q, _ = sample(p, vis, fps, times + shift)
            d = (features(q) - ref) ** 2
            ok = ~np.isnan(d).any(1)
            if ok.mean() < 0.4:
                continue
            err = float(np.sqrt(d[ok].mean()))
            if err < best[1]:
                best = (float(shift), err, swapped)
    return best


def fuse(target: tuple[np.ndarray, np.ndarray, float, float], others: list[tuple[np.ndarray, np.ndarray, float, float]],
         t0: float, t1: float, same_shot_error: float = 0.02) -> tuple:
    """Fuse the target shot's serve between t0 and t1 (seconds in the target) with the other shots.

    Each shot is (positions, visibility, fps, contact time) as from `arrays`. Returns positions (N, 33, 3) and
    visibility (N, 33) on the target's frames t0..t1, in the target's levelled axes (y down, hips at the
    origin), a report per other shot, the cameras (for `triangulate`) and the levelling: `fused @ level` is in
    the target camera's own axes.
    """
    pos_t, vis_t, fps, contact_t = target
    frames_idx = np.arange(int(round(t0 * fps)), int(round(t1 * fps)) + 1)
    frames_idx = frames_idx[(frames_idx >= 0) & (frames_idx < len(pos_t))]
    times = frames_idx / fps
    level_t = upright(pos_t[frames_idx])
    ref_pos = pos_t[frames_idx] @ level_t.T
    ref_vis = vis_t[frames_idx]
    ref_feat = features(ref_pos)

    shots = []
    report = []
    for k, (pos, vis, sfps, contact) in enumerate(others):
        shot_times = times - contact_t + contact
        shift, err, swapped = time_shift(ref_feat, times, pos, vis, sfps, shot_times)
        entry = {"shot": k, "shift_s": round(shift, 3), "motion_mismatch": round(err, 3), "swapped": swapped}
        report.append(entry)
        if not np.isfinite(err):
            entry["used"] = False
            entry["why"] = "too little overlap"
            continue
        if err < same_shot_error:
            entry["used"] = False
            entry["why"] = "the same footage as the target"
            continue
        p = pos[:, SWAP] if swapped else pos
        q, v = sample(p, vis, sfps, shot_times + shift)
        level = upright(q)
        q = q @ level.T
        shots.append({"q": q, "v": v, "level": level, "entry": entry, "theta": 0.0, "k": k,
                      "times": shot_times + shift, "swapped": swapped})

    def combine():
        # Each camera's depth direction, in the target's levelled axes.
        a_sum = np.zeros((len(times), 33, 3, 3))
        b_sum = np.zeros((len(times), 33, 3))
        eye = np.eye(3)
        cams = [(ref_pos, ref_vis, level_t @ np.array([0.0, 0.0, 1.0]))]
        for s in shots:
            r = yaw(s["theta"])
            cams.append((s["q"] @ r.T, s["v"], r @ s["level"] @ np.array([0.0, 0.0, 1.0])))
        vis_out = np.zeros((len(times), 33))
        for q, v, d in cams:
            d = d / np.linalg.norm(d)
            a = eye - (1 - DEPTH_TRUST) * np.outer(d, d)
            w = np.where(np.isnan(q).any(-1), 0.0, v)
            a_sum += w[..., None, None] * a
            b_sum += w[..., None] * (np.nan_to_num(q) @ a.T)
            vis_out = np.maximum(vis_out, w)
        a_sum += 1e-6 * eye
        return np.linalg.solve(a_sum, b_sum[..., None])[..., 0], vis_out

    fused = ref_pos
    for _ in range(4):
        for s in shots:
            s["theta"] = best_yaw(s["q"], fused[:, :, :], s["v"] * ref_vis.clip(0.2))
        fused, vis_out = combine()
    for s in shots:
        r = yaw(s["theta"])
        d = np.linalg.norm((s["q"] @ r.T - fused)[..., [0, 2]], axis=-1)
        s["entry"].update(used=True, turned_deg=round(float(np.degrees(s["theta"])), 1),
                          mismatch_cm=round(float(np.nanmedian(d)) * 100, 1))
    if not shots:
        fused, vis_out = ref_pos, ref_vis
    # For `triangulate`: every camera, the target first, with its rotation from the fused motion's axes (the
    # target's, levelled) into its own, the times to sample its 2D tracking at, and its own 3D estimate.
    views = [{"k": None, "times": times, "swapped": False, "rot": level_t.T, "raw": pos_t[frames_idx],
              "vis": ref_vis}]
    for s in shots:
        r = yaw(s["theta"])
        views.append({"k": s["k"], "times": s["times"], "swapped": s["swapped"], "rot": s["level"].T @ r.T,
                      "raw": s["q"] @ s["level"], "vis": s["v"]})
    return fused, vis_out, report, views, level_t


# The multi-camera fit: weights of its terms (the 2D tracking, in torso lengths, counts 1).
PRIOR_3D = 0.05
BONE_WEIGHT = 2.0
SMOOTH_3D = 0.5
# Joints the multi-camera fit solves for: all but the face (which only follows the head).
BODY = [0, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
BONES = [(11, 12), (23, 24), (11, 23), (12, 24), (11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27),
         (24, 26), (26, 28), (27, 29), (28, 30), (27, 31), (28, 32), (29, 31), (30, 32), (15, 17), (15, 19),
         (16, 18), (16, 20), (15, 21), (16, 22), (0, 7), (0, 8), (7, 8)]


def image_arrays(pose2d: dict) -> tuple[np.ndarray, np.ndarray]:
    """2D tracking to pixel positions (N, 33, 2) and visibility (N, 33); NaN where missing."""
    w, h = pose2d["width"], pose2d["height"]
    frames = pose2d["frames"]
    px = np.full((len(frames), 33, 2), np.nan)
    vis = np.zeros((len(frames), 33))
    for i, f in enumerate(frames):
        if f is not None:
            f = np.asarray(f, dtype=float)
            px[i] = f[:, :2] * [w, h]
            vis[i] = np.clip(f[:, 2], 0.0, 1.0)
    return px, vis


def camera(turn, tilt):
    """A level camera (no roll), turned `turn` about the vertical and tilted `tilt` down: the rotation (torch,
    3 x 3) from the motion's axes (y down) into the camera's."""
    import torch

    c, s = torch.cos(turn), torch.sin(turn)
    zero, one = torch.zeros_like(turn), torch.ones_like(turn)
    r_turn = torch.stack([c, zero, -s, zero, one, zero, s, zero, c]).reshape(3, 3)
    c, s = torch.cos(tilt), torch.sin(tilt)
    r_tilt = torch.stack([one, zero, zero, zero, c, -s, zero, s, c]).reshape(3, 3)
    return r_tilt @ r_turn


def _turn_and_tilt(rot: np.ndarray) -> tuple[float, float]:
    """The level camera closest to `rot`: from where it looks."""
    forward = rot.T @ [0.0, 0.0, 1.0]  # the camera's viewing direction, in the motion's axes
    return float(np.arctan2(forward[0], forward[2])), float(np.arcsin(np.clip(forward[1], -1, 1)))


def triangulate(start: np.ndarray, views: list[dict], iterations: int = 600) -> tuple[np.ndarray, list[dict]]:
    """Solve for one 3D motion (N, 33, 3; y down, hips at the origin) that every camera's 2D tracking agrees with.

    `start` is the first guess (from `fuse`). Each view is {"px": (N, 33, 2) pixels on the same timeline, "vis",
    "rot": a first guess at its rotation (3, 3) from the motion's axes into the camera's, "raw": that camera's own
    3D estimate in its own axes, or None}. The first view is the target: its turn is held fixed (its axes are
    the motion's, else the motion and every camera could turn together without changing any picture), but not
    its tilt. Cameras are level (they turn and tilt, never roll), and distant (no perspective); how big the
    player is in each frame and where, it works out itself, so a panning or zooming camera is fine. A camera's
    own 3D estimate counts a little, its depth less. Level cameras filming from several sides also fix which way
    is up: the motion's y axis is true vertical. Returns the motion and, per view, its rotation and how far
    (torso lengths) the 2D tracking is from the motion's projection.
    """
    import torch

    x0 = torch.tensor(np.nan_to_num(start), dtype=torch.float32)
    x = x0.clone().requires_grad_(True)
    angles = torch.tensor([_turn_and_tilt(v["rot"]) for v in views], dtype=torch.float32)
    angles[0, 0] = 0.0
    turns = angles[:, 0].clone().requires_grad_(True)
    tilts = angles[:, 1].clone().requires_grad_(True)
    free = torch.ones(len(views))
    free[0] = 0.0
    body = torch.tensor(BODY)
    depth_w = torch.tensor([1.0, 1.0, DEPTH_TRUST])
    data = []
    for v in views:
        px = v["px"]
        torso = np.nanmedian(np.linalg.norm((px[:, 11] + px[:, 12]) / 2 - (px[:, 23] + px[:, 24]) / 2, axis=-1))
        vis = np.where(np.isnan(px).any(-1), 0.0, v["vis"])
        raw = v.get("raw")
        data.append({
            "u": torch.tensor(np.nan_to_num(px) / torso, dtype=torch.float32),
            "w": torch.tensor(vis, dtype=torch.float32),
            "raw": None if raw is None else torch.tensor(np.nan_to_num(raw), dtype=torch.float32),
            "raw_w": None if raw is None else torch.tensor(
                (~np.isnan(raw).any(-1)).astype(float) * v["vis"], dtype=torch.float32),
        })
    bones = torch.tensor(BONES)
    length0 = (x0[:, bones[:, 0]] - x0[:, bones[:, 1]]).norm(dim=-1).median(dim=0).values
    log_len = torch.log(length0.clamp(min=0.02)).clone().requires_grad_(True)
    opt = torch.optim.Adam([x, turns, tilts, log_len], lr=0.01)

    def rotation(k):
        return camera(turns[k] * free[k], tilts[k])

    def project(d, k):
        seen = x @ rotation(k).T  # (N, 33, 3) in the camera's axes
        p = seen[..., :2]
        w = d["w"]
        # Best scale and offset per frame (weighted least squares), so only the shape has to match.
        wb = w[:, body]
        pb, ub = p[:, body], d["u"][:, body]
        sw = wb.sum(1, keepdim=True).clamp(min=1e-6)
        pm = (wb[..., None] * pb).sum(1) / sw
        um = (wb[..., None] * ub).sum(1) / sw
        dp, du = pb - pm[:, None], ub - um[:, None]
        s = (wb * (dp * du).sum(-1)).sum(1) / (wb * (dp * dp).sum(-1)).sum(1).clamp(min=1e-6)
        s = s.clamp(min=1e-3)
        # In torso lengths of the picture, then as metres for a 0.5 m torso: dividing by the scale instead
        # would let the motion shrink to make its misses look smaller.
        res = (s[:, None, None] * dp - du) * 0.5
        return res, wb, seen

    for _ in range(iterations):
        opt.zero_grad()
        loss = 0.0
        for k, d in enumerate(data):
            res, wb, seen = project(d, k)
            dist = res.norm(dim=-1)
            huber = torch.where(dist < 0.05, 0.5 * dist**2, 0.05 * (dist - 0.025))
            loss = loss + (wb * huber).sum() / wb.sum().clamp(min=1)
            if d["raw"] is not None:
                diff = ((seen - d["raw"]) * depth_w)[:, body]
                rw = d["raw_w"][:, body, None]
                loss = loss + PRIOR_3D * (rw * diff**2).sum() / d["raw_w"].sum().clamp(min=1)
        length = (x[:, bones[:, 0]] - x[:, bones[:, 1]]).norm(dim=-1)
        loss = loss + BONE_WEIGHT * ((length - log_len.exp()) ** 2).mean()
        if len(x) > 2:
            acc = x[2:] - 2 * x[1:-1] + x[:-2]
            loss = loss + SMOOTH_3D * (acc[:, body] ** 2).sum(-1).mean()
        # Keep the hips at the origin.
        loss = loss + ((x[:, 23] + x[:, 24]) / 2).pow(2).sum(-1).mean()
        loss.backward()
        opt.step()

    report = []
    with torch.no_grad():
        for k, d in enumerate(data):
            res, wb, _ = project(d, k)
            dist = res.norm(dim=-1)
            err = float((wb * dist).sum() / wb.sum().clamp(min=1)) / 0.5  # torso ~ 0.5 m
            report.append({"rot": rotation(k).numpy(), "error_torso": round(err, 3)})
    return x.detach().numpy(), report


# A shot whose 2D tracking matches the target's this closely (torso lengths) is the same footage.
SAME_FOOTAGE = 0.05
# A shot whose 2D tracking still misses the combined motion by more than this (torso lengths) was not lined up
# (a clip that starts too late for its phases to be found, say) and is left out.
MAX_MISS = 0.2


def _shape(px: np.ndarray) -> np.ndarray:
    """2D positions with the hips at the origin, in torso lengths."""
    hips = (px[:, 23] + px[:, 24]) / 2
    torso = np.linalg.norm((px[:, 11] + px[:, 12]) / 2 - hips, axis=-1)
    return (px - hips[:, None]) / torso[:, None, None]


def combine(target: dict, others: list[dict], lo: int, hi: int) -> tuple[list, list[dict], list[float]]:
    """The target's serve, frames lo..hi of its pose3d, rebuilt from every camera angle.

    Each shot is {"pose3d": its pose3d.json, "pose2d": its pose.json, "contact": its serve's contact time (s)}.
    Returns pose3d frames for lo..hi (33 x [x, y, z, visibility], in the target camera's axes like MediaPipe's),
    a report per other shot, and which way is up in those axes (a unit vector; y points down).
    """
    def unpack(shot):
        pos, vis = arrays(shot["pose3d"]["frames"])
        px, pv = image_arrays(shot["pose2d"])
        return pos, vis, float(shot["pose3d"]["fps"]), shot["contact"], px, pv

    tp, tv, fps, contact, tpx, tpv = unpack(target)
    shots = [unpack(s) for s in others]
    fused, _, report, views, level = fuse((tp, tv, fps, contact), [s[:4] for s in shots], lo / fps, (hi - 1) / fps)
    n = len(views[0]["times"])

    def image(v):
        px, pv, sfps = (tpx, tpv, fps) if v["k"] is None else (shots[v["k"]][4], shots[v["k"]][5], shots[v["k"]][2])
        if v["swapped"]:
            px, pv = px[:, SWAP], pv[:, SWAP]
        p, vis = sample(np.concatenate([px, np.zeros(px.shape[:2] + (1,))], -1), pv, sfps, v["times"])
        return p[..., :2], vis

    cams = []
    target_shape = None
    for v in views:
        px, vis = image(v)
        if v["k"] is None:
            target_shape = _shape(px)
        else:
            same = np.nanmedian(np.linalg.norm(_shape(px) - target_shape, axis=-1)[:, BODY])
            if same < SAME_FOOTAGE:
                report[v["k"]].update(used=False, why="the same footage as the target")
                continue
        cams.append({"k": v["k"], "px": px, "vis": vis, "rot": v["rot"], "raw": v["raw"]})
    motion, fits = triangulate(fused, cams)
    kept = [c for c, f in zip(cams, fits) if c["k"] is None or f["error_torso"] <= MAX_MISS]
    for c, f in zip(cams, fits):
        if c["k"] is not None and f["error_torso"] > MAX_MISS:
            report[c["k"]].update(used=False, why=f"its 2D tracking does not line up ({f['error_torso']:.2f})")
    if len(kept) < len(cams):
        motion, fits = triangulate(fused, kept)
    for c, f in zip(kept, fits):
        if c["k"] is not None:
            fwd = f["rot"].T @ [0.0, 0.0, 1.0]
            report[c["k"]].update(used=True, miss_torso=f["error_torso"],
                                  camera_deg=round(float(np.degrees(np.arctan2(fwd[0], fwd[2]))), 0))
    seen = np.zeros((n, 33))
    for c in kept:
        seen = np.maximum(seen, c["vis"])
    # Into the target camera's own axes, as it ended up (level, tilted).
    raw = motion @ fits[0]["rot"].T
    frames = [[[*map(float, raw[i, j].round(4)), round(float(seen[i, j]), 3)] for j in range(33)]
              for i in range(n)]
    up = fits[0]["rot"] @ np.array([0.0, -1.0, 0.0])
    return frames[: hi - lo], report, [round(float(u), 5) for u in up]


# How far from the detected contact (s) the moment of contact may move, and the joints of each hitting arm.
CONTACT_SEARCH_S = 0.15
HITTING_ARM = {"right": (12, 16), "left": (11, 15)}  # (shoulder, wrist)


def arm_straight_up(frames: list, up: list[float], fps: float, contact_s: float, hand: str = "right") -> float:
    """When the hitting arm points closest to straight up, near `contact_s`: the moment of contact.

    The contact found from the 2D tracking (the hitting wrist's highest point in the picture, plus a little)
    comes late on a fast serve: the tracked wrist lags the blurred hand, and a camera from behind sees the hand
    keep rising in the picture as the arm swings away from it. With several cameras the true vertical is known,
    so the arm itself says when it is straight up. `frames` are pose3d frames, `up` which way is up in their axes.
    """
    shoulder, wrist = HITTING_ARM.get(hand, HITTING_ARM["right"])
    up_v = np.asarray(up, dtype=float)
    lo = max(0, int(round((contact_s - CONTACT_SEARCH_S) * fps)))
    hi = min(len(frames), int(round((contact_s + CONTACT_SEARCH_S) * fps)) + 1)
    best, best_cos = None, -2.0
    for i in range(lo, hi):
        if not frames[i]:
            continue
        p = np.asarray(frames[i], dtype=float)[:, :3]
        arm = p[wrist] - p[shoulder]
        cos = float(arm @ up_v / (np.linalg.norm(arm) + 1e-9))
        if cos > best_cos:
            best, best_cos = i, cos
    return contact_s if best is None else best / fps
