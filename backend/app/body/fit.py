"""Fitting the SMPL body to the tracked 3D pose (pose3d.json) of one serve.

The targets are MediaPipe's 3D landmarks in the app's scene coordinates (metres, y up, z toward the camera):
the body joints match SMPL joints, and the face, hands and feet match points on the SMPL surface. All frames
are fitted together, with one body shape, so the motion stays smooth and the body keeps its size.
"""

from collections.abc import Callable

import numpy as np
import torch

from app.body.smpl import SMPL, matrix_to_axis_angle

# MediaPipe landmark -> (SMPL joint, weight).
# MediaPipe's shoulder points sit on top of the shoulder, not at the joint inside it, so they are matched to a
# point on the surface (see _shoulder_tops); matching them to the joints pulls the shoulders into a shrug.
SHOULDERS = {11: 16, 12: 17}
SHOULDER_WEIGHT = 1.0
JOINT_TARGETS = {
    13: (18, 1.0), 14: (19, 1.0),  # elbows
    15: (20, 1.0), 16: (21, 1.0),  # wrists
    23: (1, 0.5), 24: (2, 0.5),  # hips: MediaPipe's sit wider than SMPL's joints, so they count less
    25: (4, 1.0), 26: (5, 1.0),  # knees
    27: (7, 1.0), 28: (8, 1.0),  # ankles
}
# MediaPipe landmark -> (SMPL vertex, weight).
VERTEX_TARGETS = {
    0: (332, 0.5),  # nose
    7: (583, 0.5), 8: (4071, 0.5),  # ears
    19: (2319, 0.5), 20: (5782, 0.5),  # index fingers
    29: (3387, 0.7), 30: (6787, 0.7),  # heels
    31: (3216, 0.7), 32: (6617, 0.7),  # toes
}
MAX_FPS = 30
# Points on the soles: (heel, toe) for each foot, as SMPL vertices and as MediaPipe landmarks.
SOLES = {"left": ((3387, 3216), (29, 31)), "right": ((6787, 6617), (30, 32))}
# A tracked foot this close to the floor is planted.
PLANTED_M = 0.04
# The first part of a serve range is the player standing still: used to find the vertical and the floor.
STANDING_S = 0.35
# How strongly each SMPL joint's acceleration is held back: the trunk and legs move smoothly, while the arms
# (the hitting arm especially) must stay free to move fast.
SMOOTH_WEIGHT = np.ones(24) * 6.0
SMOOTH_WEIGHT[[0, 1, 2, 3]] = 15.0  # pelvis and lower spine: the body's centre moves steadily
# The legs are smoothed lightly here: heavy smoothing of the feet during the fit straightens the knees. The
# feet are steadied after the fit instead (FOOT_JOINTS).
FOOT_JOINTS = [7, 8, 10, 11]  # ankles and feet
# How quickly the feet's extra smoothing lets go as they speed up (the one-euro filter's beta, per m/s).
FOOT_SMOOTH_BETA = 2.0
# Knee bend is matched as an angle as well as by the joint positions: positions alone let the fit straighten a
# deep knee bend (the hip, knee and ankle points of MediaPipe and SMPL do not sit at quite the same places).
KNEES = [((23, 25, 27), (1, 4, 7)), ((24, 26, 28), (2, 5, 8))]  # (MediaPipe hip, knee, ankle), (SMPL ...)
KNEE_ANGLE_WEIGHT = 1.0
# The arms are matched by the direction of each bone as well: MediaPipe's shoulder point sits a few centimetres
# off SMPL's shoulder joint, and in a fast swing, with the elbow behind the head, points alone let the forearm end
# up pointing the wrong way. (MediaPipe from, to), (SMPL from, to) per bone.
ARM_BONES = [((11, 13), (16, 18)), ((13, 15), (18, 20)), ((12, 14), (17, 19)), ((14, 16), (19, 21))]
ARM_DIRECTION_WEIGHT = 1.0
# The arm joints (SMPL 16-23), left free of smoothing when the fit starts from rotations read from the video
# (`start_pose`): a serve's arm turns a long way between frames, and smoothing holds it back, while with rotations
# to start from the arm needs no help to stay on the right side of its twist.
ARM_JOINTS = [16, 17, 18, 19, 20, 21, 22, 23]
# What each joint can do, as ranges (degrees) of its rotation about SMPL's local x, y and z axes: a knee or elbow
# only folds one way, and an ankle cannot twist far. Without these the fit bends joints in impossible ways to
# reach noisy points (MediaPipe's foot points especially). Joints not listed are free.
JOINT_LIMITS = {
    4: ((-5, 155), (-8, 8), (-8, 8)), 5: ((-5, 155), (-8, 8), (-8, 8)),  # knees: fold about x
    # ankles: +x points the toes (about 50° at most), -x lifts them (about 25°)
    7: ((-25, 50), (-20, 20), (-20, 20)), 8: ((-25, 50), (-20, 20), (-20, 20)),
    10: ((-35, 35), (-5, 5), (-5, 5)), 11: ((-35, 35), (-5, 5), (-5, 5)),  # toes
    18: ((-90, 90), (-155, 5), (-15, 15)), 19: ((-90, 90), (-5, 155), (-15, 15)),  # elbows: fold about y; x twists
    20: ((-60, 60), (-30, 30), (-70, 70)), 21: ((-60, 60), (-30, 30), (-70, 70)),  # wrists
    3: ((-30, 40), (-30, 30), (-30, 30)), 6: ((-25, 30), (-25, 25), (-25, 25)), 9: ((-25, 30), (-25, 25), (-25, 25)),
    12: ((-40, 40), (-40, 40), (-30, 30)), 15: ((-40, 40), (-40, 40), (-30, 30)),  # neck, head
    13: ((-25, 25), (-30, 30), (-30, 30)), 14: ((-25, 25), (-30, 30), (-30, 30)),  # collarbones
}
LIMIT_WEIGHT = 10.0
# How strongly each joint's rotation is held from jumping between frames (SMPL joints 1-23).
POSE_STEP_WEIGHT = np.ones(23) * 0.05
# A learned score of how natural a pose is (SMPLify's mixture of Gaussians), if its file is installed.
POSE_PRIOR_WEIGHT = 0.001

# How much more the body's outline in the video counts than the 3D estimate.
IMAGE_WEIGHT = 5.0
SMOOTH_WEIGHT[[4, 5, 7, 8, 10, 11]] = 2.0  # knees, ankles, feet
SMOOTH_WEIGHT[[16, 17]] = 3.0
SMOOTH_WEIGHT[[18, 19, 20, 21, 22, 23]] = 0.5
# How strongly each body joint (SMPL joints 1-23) is held near its natural rest angle. The face and ear points
# that steer the neck and head are the noisiest, so those are held most; the hands and feet have no targets of
# their own and stay near rest.
PRIOR_WEIGHT = np.ones(23) * 0.002
PRIOR_WEIGHT[[11, 14]] = 0.05  # neck (12), head (15)
PRIOR_WEIGHT[[2, 5, 8]] = 0.01  # spine (3, 6, 9)
PRIOR_WEIGHT[[9, 10, 21, 22]] = 0.02  # toes (10, 11), hands (22, 23)
PRIOR_WEIGHT[[12, 13]] = 0.03  # collarbones (13, 14): no targets of their own, so they would shrug freely
# Body shape: the overall size is fitted, the build is fixed. SMPL shape value 1 sets girth (higher is slimmer);
# fitting it to MediaPipe's joints tends to give a heavy build, so it is fixed at a slim, athletic value.
SLIM_BUILD = 1.8
# A foot whose ankle rises this much in the video has left the ground.
LIFTED_M = 0.03


def to_scene(p: np.ndarray) -> np.ndarray:
    return np.stack([p[..., 0], -p[..., 1], -p[..., 2]], axis=-1)


def _targets(frames: list) -> tuple[np.ndarray, np.ndarray]:
    """Positions (N, 33, 3) in scene coordinates and confidences (N, 33); missing frames copy a neighbour."""
    n = len(frames)
    valid = [i for i, f in enumerate(frames) if f is not None]
    if not valid:
        raise ValueError("No tracked frames in this serve.")
    pos = np.zeros((n, 33, 3))
    conf = np.zeros((n, 33))
    for i in range(n):
        nearest = min(valid, key=lambda v: abs(v - i))
        f = np.asarray(frames[nearest], dtype=float)
        pos[i] = to_scene(f[:, :3])
        conf[i] = np.clip(f[:, 3], 0.05, 1.0) * (1.0 if nearest == i else 0.2)
    return pos, conf


def _gaussian_smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth along the first axis (frames), keeping the ends in place."""
    if sigma <= 0 or len(x) < 3:
        return x
    radius = max(1, int(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    k /= k.sum()
    padded = np.concatenate([np.repeat(x[:1], radius, 0), x, np.repeat(x[-1:], radius, 0)])
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode="valid"), 0, padded)


def _one_euro(x: np.ndarray, fps: float, min_cutoff: float = 1.0, beta: float = 0.6,
              d_cutoff: float = 2.0) -> np.ndarray:
    """A speed-adaptive low-pass filter along frames (the "one euro" filter), for (N, ...) arrays in metres.

    Slow movement is smoothed strongly (removing tremble), fast movement hardly at all (so the swing keeps its
    speed). Run forwards then backwards, so the result does not lag behind the video.
    """
    def alpha(cutoff):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau * fps)

    def one_pass(seq):
        out = np.empty_like(seq)
        out[0] = seq[0]
        d_prev = np.zeros(seq.shape[1:-1] + (1,))
        a_d = alpha(d_cutoff)
        for i in range(1, len(seq)):
            speed = np.linalg.norm(seq[i] - out[i - 1], axis=-1, keepdims=True) * fps
            d = a_d * speed + (1 - a_d) * d_prev
            a = alpha(min_cutoff + beta * d)
            out[i] = a * seq[i] + (1 - a) * out[i - 1]
            d_prev = d
        return out

    if len(x) < 3:
        return x
    return one_pass(one_pass(x)[::-1])[::-1]


def _level(pos: np.ndarray, standing: int) -> np.ndarray:
    return _levelling(pos, standing)[0]


def _levelling(pos: np.ndarray, standing: int,
               known_up: list[float] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate so the standing player (ankles to shoulders, at the start) is upright; also returns the rotation and
    the point it turns about, (levelled, r, centre) with levelled = (pos - centre) @ r.T + centre.

    A camera filmed from the stands or held at an angle tilts the whole 3D pose; standing before the toss, a
    player is close to vertical, so that is taken as the true vertical, unless `known_up` (in the pose's own
    axes, y down) says which way is up.
    """
    s = pos[:standing]
    if known_up is not None:
        up = to_scene(np.asarray(known_up, dtype=float))
    else:
        up = ((s[:, 11] + s[:, 12]) / 2 - (s[:, 27] + s[:, 28]) / 2).mean(0)
    up /= np.linalg.norm(up) + 1e-9
    axis = np.cross(up, [0.0, 1.0, 0.0])
    sin, cos = np.linalg.norm(axis), up[1]
    if sin < 1e-6:
        return pos, np.eye(3), np.zeros(3)
    axis /= sin
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    r = np.eye(3) + sin * k + (1 - cos) * (k @ k)
    centre = ((s[:, 23] + s[:, 24]) / 2).mean(0)
    return (pos - centre) @ r.T + centre, r, centre


def _initial_orientation(pos: np.ndarray) -> np.ndarray:
    """Global orientation per frame from the torso: SMPL's rest pose faces +z with its left side toward +x."""
    out = np.zeros((len(pos), 3))
    for i, p in enumerate(pos):
        up = (p[11] + p[12]) / 2 - (p[23] + p[24]) / 2
        up /= np.linalg.norm(up) + 1e-9
        left = (p[11] - p[12]) + (p[23] - p[24])
        left -= up * left.dot(up)
        left /= np.linalg.norm(left) + 1e-9
        forward = np.cross(left, up)
        out[i] = matrix_to_axis_angle(np.stack([left, up, forward], axis=1))
    return out


def _shoulder_tops(model: SMPL) -> list[int]:
    """The surface vertex on top of each shoulder (above the shoulder joint in the rest pose), left then right."""
    v, j = model.joints_rest(torch.zeros(model.n_betas))
    v, j = v.numpy(), j.numpy()
    return [int(np.argmin(np.linalg.norm(v - (j[joint] + [0.0, 0.06, 0.0]), axis=1))) for joint in SHOULDERS.values()]


def _limit_tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(low, high, mask) over the 23 body joints × 3 axes, in radians."""
    low = torch.zeros(23, 3)
    high = torch.zeros(23, 3)
    mask = torch.zeros(23, 3)
    for joint, ranges in JOINT_LIMITS.items():
        for axis, (a, b) in enumerate(ranges):
            low[joint - 1, axis], high[joint - 1, axis] = np.radians(a), np.radians(b)
            mask[joint - 1, axis] = 1.0
    return low, high, mask


def fit(model: SMPL, frames: list, iterations: int = 300,
        progress: Callable[[float], None] | None = None, fps: float = 30.0, floor: float | None = None,
        foot_lift: np.ndarray | None = None, image: np.ndarray | None = None, pose_prior=None,
        up: list[float] | None = None, start_pose: np.ndarray | None = None) -> dict:
    """Fit the body to `frames` (pose3d frames: 33 x [x, y, z, visibility] or None), sampled at `fps`.

    The serve is levelled, and the body stands on a floor found from the standing feet; `floor` (scene y) is
    where that floor is drawn, and the result is moved onto it. `foot_lift` (N, 2: left, right) is how far each
    ankle rises off the ground in the video, in metres: the 3D estimate underestimates jumps, so a foot that rises
    in the video is treated as off the ground and lifted at least that much. `image` (N, 33, 2) is where each
    landmark is in the video, in the 3D pose's own x and y (metres, y down); NaN where unknown. MediaPipe's
    tracking in the image is far more accurate than its 3D estimate, so the body is fitted to line up with the
    video, and the 3D estimate mostly supplies depth. `up` is which way is up in the 3D pose's axes (y down),
    where it is known (from several cameras); otherwise the player is taken to stand upright at the start.
    `start_pose` (N, 23, 3: axis-angle, NaN where unknown) is where each frame's joint rotations start from, such
    as a model that reads them from the video: the fit starts from rest otherwise, and in a fast swing it can end
    up twisting an arm the wrong way round to reach the same points.
    Returns {"vertices": (N, V, 3) float32 in scene coordinates, "betas", "error_cm"}.
    """
    pos, conf = _targets(frames)
    n = len(pos)
    standing = max(2, min(n, round(STANDING_S * fps)))
    pos, level_r, level_c = _levelling(pos, standing, up)
    # Light smoothing of the tracked points: more for the trunk and legs than for the arms.
    arms = [13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
    rest = [i for i in range(33) if i not in arms]
    sigma = 0.04 * fps  # 40 ms
    pos[:, rest] = _gaussian_smooth(pos[:, rest], sigma)
    pos[:, arms] = _gaussian_smooth(pos[:, arms], sigma / 3)

    # The floor: where the lowest point of the feet is while standing.
    sole_lms = [lm for _, lms in SOLES.values() for lm in lms]
    floor_here = float(np.median(pos[:standing, sole_lms, 1].min(axis=1)))
    # A foot is planted when its tracked sole is near the floor.
    # How planted each foot is, from 0 (in the air) to 1, changing smoothly: a foot that switched straight
    # between pinned to the floor and free would snap.
    lift = np.zeros((n, 2)) if foot_lift is None else np.nan_to_num(np.asarray(foot_lift, dtype=float)[:n])
    lift = _gaussian_smooth(lift, 0.05 * fps)
    sole_height = np.stack([pos[:, list(lms), 1].min(axis=1) - floor_here for _, lms in SOLES.values()], axis=1)
    # The 3D pose keeps the hips at one height, so a jump shows only as feet that must be off the ground. The whole
    # body rises until its lower foot is as high as the lower foot is in the video: a jump, rather than legs folded
    # up to reach. Lower foot against lower foot: in a serve the back leg kicks up behind (its foot is high in the
    # 3D pose and the video alike), and the height of the body is set by the front foot, which leaves the ground
    # last and lands first.
    rise = np.clip(np.maximum(lift, 0).min(axis=1) - sole_height.min(axis=1), 0, None)
    rise = _gaussian_smooth(rise[:, None], 0.05 * fps)[:, 0]
    pos[:, :, 1] += rise[:, None]
    sole_height = sole_height + rise[:, None]
    sigmoid = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    planted = sigmoid((PLANTED_M - sole_height) / 0.01) * sigmoid((LIFTED_M - lift) / 0.01)
    planted = _gaussian_smooth(planted, 0.05 * fps)
    lift_t = torch.tensor(np.repeat(lift * (1 - planted), 2, axis=1), dtype=torch.float32)
    sole_vertices = torch.tensor([v for vs, _ in SOLES.values() for v in vs])  # L heel, L toe, R heel, R toe
    planted_t = torch.tensor(np.repeat(planted, 2, axis=1), dtype=torch.float32)
    smooth_np, step_np = SMOOTH_WEIGHT.copy(), POSE_STEP_WEIGHT.copy()
    if start_pose is not None:
        smooth_np[ARM_JOINTS] = 0.0
        step_np[[j - 1 for j in ARM_JOINTS]] = 0.0
    smooth_w = torch.tensor(smooth_np, dtype=torch.float32)
    prior_w = torch.tensor(PRIOR_WEIGHT, dtype=torch.float32)
    j_ids = list(JOINT_TARGETS)
    v_ids = list(VERTEX_TARGETS)
    j_target = torch.tensor(pos[:, j_ids], dtype=torch.float32)
    v_target = torch.tensor(pos[:, v_ids], dtype=torch.float32)
    j_weight = torch.tensor(conf[:, j_ids] * [w for _, w in JOINT_TARGETS.values()], dtype=torch.float32)
    v_weight = torch.tensor(conf[:, v_ids] * [w for _, w in VERTEX_TARGETS.values()], dtype=torch.float32)
    smpl_joints = [j for j, _ in JOINT_TARGETS.values()]

    def _cos(a, b, c):
        u, w = a - b, c - b
        return (u * w).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(w, axis=-1) + 1e-9)

    # Where the body must appear in the video: the image plane before levelling, x right and y down.
    use_image = image is not None
    if use_image:
        img = np.asarray(image, dtype=float)[:n]
        img_ok = np.isfinite(img).all(-1)
        img = np.nan_to_num(img)
        # The image targets sit around the 3D pose's hips: raise them with the body (scene up, seen in the image).
        img = img + rise[:, None, None] * np.array([level_r[1, 0], -level_r[1, 1]])
        img[:, rest] = _gaussian_smooth(img[:, rest], sigma)
        img[:, arms] = _gaussian_smooth(img[:, arms], sigma / 3)
        img_conf = conf * img_ok
        img_j = [lm for lm in JOINT_TARGETS if lm not in (23, 24)]  # MediaPipe's hips sit wider than SMPL's
        img_j_t = torch.tensor(img[:, img_j], dtype=torch.float32)
        img_j_w = torch.tensor(img_conf[:, img_j], dtype=torch.float32)
        img_j_smpl = [JOINT_TARGETS[lm][0] for lm in img_j]
        sole_lms = [lm for _, lms in SOLES.values() for lm in lms]
        img_v_lms = list(VERTEX_TARGETS) + list(SHOULDERS) + sole_lms  # the order of the fitted vertices
        img_v_t = torch.tensor(img[:, img_v_lms], dtype=torch.float32)
        img_v_w = torch.tensor(img_conf[:, img_v_lms], dtype=torch.float32)
        r_t = torch.tensor(level_r, dtype=torch.float32)
        c_t = torch.tensor(level_c, dtype=torch.float32)

    def in_image(x: torch.Tensor) -> torch.Tensor:
        """Scene points (levelled) to the video's image plane: undo the levelling, then x and -y."""
        x = (x - c_t) @ r_t + c_t
        return torch.stack([x[..., 0], -x[..., 1]], dim=-1)

    lim_low, lim_high, lim_mask = _limit_tensors()
    pose_step_w = torch.tensor(step_np, dtype=torch.float32)[None, :, None]

    knee_cos = torch.tensor(np.stack([_cos(pos[:, h], pos[:, k], pos[:, a]) for (h, k, a), _ in KNEES], 1),
                            dtype=torch.float32)
    knee_w = torch.tensor(np.stack([conf[:, list(lms)].min(1) for lms, _ in KNEES], 1), dtype=torch.float32)
    arm_dir = np.stack([pos[:, b] - pos[:, a] for (a, b), _ in ARM_BONES], 1)
    arm_dir_t = torch.tensor(arm_dir / (np.linalg.norm(arm_dir, axis=-1, keepdims=True) + 1e-9), dtype=torch.float32)
    arm_w = torch.tensor(np.stack([conf[:, [a, b]].min(1) for (a, b), _ in ARM_BONES], 1), dtype=torch.float32)
    shoulder_tops = _shoulder_tops(model)
    v_ids = v_ids + list(SHOULDERS)
    v_target = torch.tensor(pos[:, v_ids], dtype=torch.float32)
    v_weight = torch.tensor(conf[:, v_ids] * ([w for _, w in VERTEX_TARGETS.values()] + [SHOULDER_WEIGHT] * len(SHOULDERS)),
                            dtype=torch.float32)
    smpl_vertices = torch.tensor([v for v, _ in VERTEX_TARGETS.values()] + shoulder_tops + sole_vertices.tolist())
    n_targets = len(v_ids)

    size = torch.zeros(1, requires_grad=True)
    build = torch.zeros(model.n_betas - 1)
    build[0] = SLIM_BUILD
    orient = torch.tensor(_initial_orientation(pos), dtype=torch.float32, requires_grad=True)
    body0 = np.zeros((n, 23, 3)) if start_pose is None else np.nan_to_num(np.asarray(start_pose, dtype=float)[:n])
    body = torch.tensor(body0, dtype=torch.float32, requires_grad=True)
    hips = (pos[:, 23] + pos[:, 24]) / 2
    transl = torch.tensor(hips, dtype=torch.float32, requires_grad=True)

    def shape():
        return torch.cat([size, build])

    def losses():
        betas = shape()
        pose = torch.cat([orient[:, None], body], dim=1)
        joints, verts = model.forward(betas, pose, transl, smpl_vertices)
        soles = verts[:, n_targets:]
        verts = verts[:, :n_targets]
        data = (j_weight * ((joints[:, smpl_joints] - j_target) ** 2).sum(-1)).sum() \
            + (v_weight * ((verts - v_target) ** 2).sum(-1)).sum()
        data = data / n
        prior = (prior_w[None, :, None] * body ** 2).sum() / n + 0.01 * (size ** 2).sum()
        outside = torch.relu(body - lim_high) + torch.relu(lim_low - body)
        prior = prior + LIMIT_WEIGHT * (lim_mask * outside ** 2).sum() / n
        if pose_prior is not None:
            prior = prior + POSE_PRIOR_WEIGHT * pose_prior(body.reshape(n, 69)).sum() / n
        # Ground contact: nothing below the floor; a planted foot rests on it and does not slide.
        height = soles[:, :, 1] - floor_here
        ground = 20.0 * (torch.relu(-height) ** 2).sum() / n + 5.0 * (planted_t * height ** 2).sum() / n \
            + 60.0 * (torch.relu(lift_t - height) ** 2).sum() / n
        if n > 1:
            slide = soles[1:, :, [0, 2]] - soles[:-1, :, [0, 2]]
            both = planted_t[1:] * planted_t[:-1]
            ground = ground + 20.0 * (both[..., None] * slide ** 2).sum() / n
        bend = 0.0
        for side, (_, (h, k, a)) in enumerate(KNEES):
            u, w = joints[:, h] - joints[:, k], joints[:, a] - joints[:, k]
            c = (u * w).sum(-1) / (u.norm(dim=-1) * w.norm(dim=-1) + 1e-9)
            bend = bend + (knee_w[:, side] * (c - knee_cos[:, side]) ** 2).sum()
        data = data + KNEE_ANGLE_WEIGHT * bend / n
        bones = torch.stack([joints[:, b] - joints[:, a] for _, (a, b) in ARM_BONES], 1)
        cos = (bones * arm_dir_t).sum(-1) / (bones.norm(dim=-1) + 1e-9)
        data = data + ARM_DIRECTION_WEIGHT * (arm_w * (1 - cos)).sum() / n
        if use_image:
            seen = IMAGE_WEIGHT * (img_j_w * ((in_image(joints[:, img_j_smpl]) - img_j_t) ** 2).sum(-1)).sum() \
                + IMAGE_WEIGHT * (img_v_w * ((in_image(torch.cat([verts, soles], 1)) - img_v_t) ** 2).sum(-1)).sum()
            data = data + seen / n
        smooth = 0.0
        if n > 2:
            accel = joints[2:] - 2 * joints[1:-1] + joints[:-2]
            smooth = 2.0 * (smooth_w[None, :, None] * accel ** 2).sum() / n \
                + (pose_step_w * (body[1:] - body[:-1]) ** 2).sum() / n
        return data, prior + smooth + ground

    # Stage 1: place and turn the body and fit its size; stage 2: everything.
    stages = [([orient, transl, size], iterations // 3), ([orient, transl, size, body], iterations)]
    done, total = 0, sum(s for _, s in stages)
    for params, steps in stages:
        opt = torch.optim.Adam(params, lr=0.03)
        for _ in range(steps):
            opt.zero_grad()
            data, reg = losses()
            (data + reg).backward()
            opt.step()
            done += 1
            if progress and done % 20 == 0:
                progress(done / total)

    with torch.no_grad():
        betas = shape()
        pose = torch.cat([orient[:, None], body], dim=1)
        joints, _ = model.forward(betas, pose, transl, smpl_vertices)
        err = torch.linalg.norm(joints[:, smpl_joints] - j_target, dim=-1)
        vertices = []
        for start in range(0, n, 16):
            _, v = model.forward(betas, pose[start:start + 16], transl[start:start + 16])
            vertices.append(v)
        vertices = torch.cat(vertices).numpy().astype(np.float32)
    vertices = _one_euro(vertices, fps)
    # The feet more strongly while they are slow, so they plant and lift without snapping; blended by how much each
    # vertex moves with the feet, so there is no seam at the ankle. A fast foot (a leg kicking back after contact)
    # is hardly smoothed: held back, it would trail the leg and drag the lower shin into a curve.
    foot = model.weights[:, FOOT_JOINTS].sum(dim=1).numpy()[None, :, None]
    vertices = (vertices * (1 - foot) + _one_euro(vertices, fps, min_cutoff=0.5, beta=FOOT_SMOOTH_BETA) * foot
                ).astype(np.float32)
    if floor is not None:
        vertices[:, :, 1] += floor - floor_here
    return {"vertices": vertices, "betas": betas.numpy(), "error_cm": float(err.median() * 100),
            "transl": transl.detach().numpy(), "floor_here": floor_here, "level": (level_r, level_c),
            "pose": pose.numpy(), "joints": joints.numpy(), "targets": j_target.numpy(), "target_ids": j_ids}
