"""Finding forehands and backhands (app.pipeline.strokes) in a synthetic rally filmed from the front."""

import numpy as np

from app.pipeline import strokes
from app.pipeline.pose import LM, NUM_LANDMARKS, PoseSequence, smooth

W, H = 1280, 720
HIT_SHOULDER, OTHER_SHOULDER = (700.0, 250.0), (580.0, 250.0)  # right-handed, facing the camera
REACH = 170.0  # how far out to the side the hand goes, in pixels (the torso is about 150)


def _ease(u):
    u = np.clip(u, 0.0, 1.0)
    return (1 - np.cos(np.pi * u)) / 2


def _wrist(t: float, swings: list[tuple[float, int]]) -> np.ndarray:
    """The hitting hand: out to one side before each swing, across the body to the other side through it, and up
    over the shoulder to finish."""
    centre = (HIT_SHOULDER[0] + OTHER_SHOULDER[0]) / 2
    x, y = centre + REACH, 380.0
    for peak, direction in swings:  # direction +1: a forehand (from the hitting side across), -1: a backhand
        if t < peak - 0.9:
            break
        start, end = centre + direction * REACH, centre - direction * REACH * 1.6
        # Back into the backswing (slowly), then the swing, then up to finish.
        back = _ease((t - (peak - 0.9)) / 0.5)
        x, y = x + (start - x) * back, y + (380.0 - y) * back
        x = x + (end - x) * _ease((t - (peak - 0.12)) / 0.24)
        y = y - 150.0 * _ease((t - (peak + 0.1)) / 0.3)
    return np.array([x, y])


def rally(swings: list[tuple[float, int]], fps: float = 60.0, duration: float = 6.0) -> PoseSequence:
    times = np.arange(int(duration * fps)) / fps
    xy = np.zeros((len(times), NUM_LANDMARKS, 2))
    for i, t in enumerate(times):
        p = xy[i]
        p[:] = (640.0, 400.0)
        p[LM.NOSE] = (640, 180)
        p[LM.RIGHT_SHOULDER], p[LM.LEFT_SHOULDER] = HIT_SHOULDER, OTHER_SHOULDER
        p[LM.RIGHT_HIP], p[LM.LEFT_HIP] = (680, 400), (600, 400)
        p[LM.RIGHT_KNEE], p[LM.LEFT_KNEE] = (690, 500), (590, 500)
        p[LM.RIGHT_ANKLE], p[LM.LEFT_ANKLE] = (690, 600), (590, 600)
        p[LM.LEFT_ELBOW], p[LM.LEFT_WRIST] = (560, 320), (590, 380)
        wrist = _wrist(t, swings)
        p[LM.RIGHT_WRIST] = wrist
        p[LM.RIGHT_ELBOW] = (np.array(HIT_SHOULDER) + wrist) / 2
    rng = np.random.default_rng(0)
    xy = (xy + rng.normal(0, 0.5, xy.shape)) / np.array([W, H])
    return smooth(PoseSequence(fps=fps, width=W, height=H, times=times, xy=xy,
                               visibility=np.full((len(times), NUM_LANDMARKS), 0.95)))


def test_forehands_and_backhands_are_found_and_told_apart():
    found = strokes.find_groundstrokes(rally([(1.5, 1), (3.0, -1), (4.5, 1)]), "right", [])
    assert [s["kind"] for s in found] == ["forehand", "backhand", "forehand"]
    assert [s["number"] for s in found] == [1, 2, 3]
    for stroke, peak in zip(found, (1.5, 3.0, 4.5), strict=True):
        assert abs(stroke["contact_time"] - peak) < 0.05
        keys = {m["key"] for m in stroke["metrics"]}
        assert {"hand_speed", "backswing", "follow_through", "contact_height", "knee_bend"} <= keys
        # Arm extension is measured for one-handed backhands only.
        assert ("arm_extension" in keys) == (stroke["kind"] == "backhand")
    backhand = found[1]
    assert next(m for m in backhand["metrics"] if m["key"] == "arm_extension")["backhand"] == "one"


def test_a_serve_or_a_shot_on_the_run_is_not_a_groundstroke():
    seq = rally([(1.5, 1), (3.0, -1)])
    serve = {"start_time": 2.5, "end_time": 3.4}
    assert [s["kind"] for s in strokes.find_groundstrokes(seq, "right", [serve])] == ["forehand"]

    # Running across the court through the backhand: the whole body moves fast.
    run = seq.xy.copy()
    moving = (seq.times > 2.3) & (seq.times < 3.4)
    run[moving, :, 0] += (seq.times[moving, None] - 2.3) * 0.7
    seq.xy = run
    assert [s["kind"] for s in strokes.find_groundstrokes(seq, "right", [])] == ["forehand"]


def test_a_small_racket_movement_is_not_a_stroke():
    seq = rally([(1.5, 1)])
    # The hand flicks quickly but only a little way, and stops (a waggle, a tap of the strings).
    x = seq.xy[:, LM.RIGHT_WRIST, 0].copy()
    flick = (seq.times > 3.0) & (seq.times < 3.1)
    x[flick] -= 0.06 * np.sin(np.pi * (seq.times[flick] - 3.0) / 0.1)
    seq.xy[:, LM.RIGHT_WRIST, 0] = x
    assert len(strokes.find_groundstrokes(seq, "right", [])) == 1
