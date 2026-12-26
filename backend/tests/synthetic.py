"""A synthetic right-handed serve filmed from the side, for testing the analysis without real footage."""

import numpy as np

from app.pipeline.pose import LM, NUM_LANDMARKS, PoseSequence

W, H = 720, 1280

# Keyframes (time in seconds -> pixel offset from the shoulder) for elbow and wrist of each arm.
HIT_ELBOW = [(0.0, (10, 115)), (0.8, (10, 115)), (1.1, (-90, -20)), (1.38, (-30, -110)), (1.48, (15, -120)),
             (1.8, (60, 40)), (2.3, (10, 115))]
HIT_WRIST = [(0.0, (30, 220)), (0.8, (30, 220)), (1.1, (-60, -120)), (1.38, (-70, -20)), (1.48, (30, -230)),
             (1.8, (40, 180)), (2.3, (30, 220))]
TOSS_ELBOW = [(0.0, (20, 110)), (0.8, (20, 115)), (1.1, (40, -110)), (1.4, (30, -40)), (1.8, (20, 110))]
TOSS_WRIST = [(0.0, (50, 200)), (0.8, (40, 215)), (1.1, (60, -230)), (1.4, (40, 20)), (1.8, (30, 190))]
KNEE_FORWARD = [(0.0, 0), (0.85, 0), (1.15, 45), (1.45, 0)]
HIP_DROP = [(0.0, 0), (0.85, 0), (1.15, 35), (1.45, 0)]

# The wrist peaks at 1.48 s; the ball is struck about 33 ms later (serve.WRIST_PEAK_TO_CONTACT_S).
TRUE_TIMES = {"trophy": 1.1, "racket_drop": 1.38, "contact": 1.513}


def _interp(keys, t):
    times = [k[0] for k in keys]
    values = np.array([k[1] for k in keys], dtype=float)
    if values.ndim == 1:
        return np.interp(t, times, values)
    return np.array([np.interp(t, times, values[:, d]) for d in range(values.shape[1])])


def pose_at(t: float) -> np.ndarray:
    pts = np.zeros((NUM_LANDMARKS, 2))
    drop = _interp(HIP_DROP, t)
    knee_fwd = _interp(KNEE_FORWARD, t)
    r_sh, l_sh = np.array([367.0, 410 + drop]), np.array([353.0, 410 + drop])
    pts[LM.NOSE] = (380, 320 + drop)
    for j in (LM.LEFT_EYE_INNER, LM.LEFT_EYE, LM.LEFT_EYE_OUTER, LM.RIGHT_EYE_INNER, LM.RIGHT_EYE,
              LM.RIGHT_EYE_OUTER):
        pts[j] = (375, 305 + drop)
    pts[LM.LEFT_EAR] = pts[LM.RIGHT_EAR] = (360, 310 + drop)
    pts[LM.MOUTH_LEFT] = pts[LM.MOUTH_RIGHT] = (378, 335 + drop)
    pts[LM.RIGHT_SHOULDER], pts[LM.LEFT_SHOULDER] = r_sh, l_sh
    pts[LM.RIGHT_ELBOW] = r_sh + _interp(HIT_ELBOW, t)
    pts[LM.RIGHT_WRIST] = r_sh + _interp(HIT_WRIST, t)
    pts[LM.LEFT_ELBOW] = l_sh + _interp(TOSS_ELBOW, t)
    pts[LM.LEFT_WRIST] = l_sh + _interp(TOSS_WRIST, t)
    for hand, wrist in ((LM.RIGHT_PINKY, LM.RIGHT_WRIST), (LM.RIGHT_INDEX, LM.RIGHT_WRIST),
                        (LM.RIGHT_THUMB, LM.RIGHT_WRIST), (LM.LEFT_PINKY, LM.LEFT_WRIST),
                        (LM.LEFT_INDEX, LM.LEFT_WRIST), (LM.LEFT_THUMB, LM.LEFT_WRIST)):
        pts[hand] = pts[wrist] + (5, 10)
    pts[LM.RIGHT_HIP], pts[LM.LEFT_HIP] = (365, 640 + drop), (355, 640 + drop)
    pts[LM.RIGHT_KNEE], pts[LM.LEFT_KNEE] = (370 + knee_fwd, 840), (350 + knee_fwd, 840)
    pts[LM.RIGHT_ANKLE], pts[LM.LEFT_ANKLE] = (365, 1040), (345, 1040)
    pts[LM.RIGHT_HEEL], pts[LM.LEFT_HEEL] = (350, 1050), (330, 1050)
    pts[LM.RIGHT_FOOT_INDEX], pts[LM.LEFT_FOOT_INDEX] = (400, 1055), (380, 1055)
    return pts


def make_sequence(fps: float = 60.0, duration: float = 3.5, noise_px: float = 1.0, seed: int = 0,
                  n: int | None = None) -> PoseSequence:
    rng = np.random.default_rng(seed)
    count = n if n is not None else int(round(duration * fps))
    times = np.arange(count) / fps
    xy = np.stack([pose_at(t) for t in times]) + rng.normal(0, noise_px, (count, NUM_LANDMARKS, 2))
    xy /= np.array([W, H])
    visibility = np.full((count, NUM_LANDMARKS), 0.95)
    return PoseSequence(fps=fps, width=W, height=H, times=times, xy=xy, visibility=visibility)


class FakeEstimator:
    """Stands in for MediaPipe: consumes the real frames but returns the synthetic serve."""

    def estimate(self, frames, fps, width, height, frame_count, on_frame=None):
        count = 0
        for index, _, frame in frames:
            if on_frame:
                on_frame(index, frame)
            count += 1
        seq = make_sequence(fps=fps, n=count)
        seq.width, seq.height = width, height
        return seq
