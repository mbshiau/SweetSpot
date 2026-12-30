import numpy as np
import pytest

from app.pipeline import quality, serve
from app.pipeline.geometry import joint_angle
from app.pipeline.pose import LM, SWAP_GROUPS, fix_side_swaps, flag_collapsed_elbows, remove_glitches, smooth

from tests.synthetic import TRUE_TIMES, make_sequence


def test_joint_angle():
    assert joint_angle(np.array([1.0, 0]), np.array([0.0, 0]), np.array([0.0, 1])) == pytest.approx(90)
    assert joint_angle(np.array([-1.0, 0]), np.array([0.0, 0]), np.array([1.0, 0])) == pytest.approx(180)


def test_smoothing_fills_short_gaps_and_keeps_peaks():
    seq = make_sequence(noise_px=0)
    seq.xy[100:103] = np.nan
    smoothed = smooth(seq)
    assert smoothed.detected[100:103].all()
    assert smoothed.visibility[101, 0] < seq.visibility[99, 0]
    # The contact peak (highest wrist point) should survive smoothing. The synthetic peak is a sharp corner,
    # the worst case for any filter, so allow ~6% of a torso length (230 px).
    raw_peak = np.nanmin(seq.pixels()[:, 16, 1])
    assert np.nanmin(smoothed.pixels()[:, 16, 1]) == pytest.approx(raw_peak, abs=15)


def test_side_view_is_detected():
    view = quality.classify_view(make_sequence())
    assert view["label"] == "side"


@pytest.mark.parametrize("fps", [30.0, 60.0, 120.0])
def test_serve_phases_and_measurements(fps):
    seq = smooth(make_sequence(fps=fps))
    result = serve.analyze_serves(seq, "side")

    assert result["handedness"]["side"] == "right"
    assert len(result["serves"]) == 1
    s = result["serves"][0]
    assert s["phase_order_consistent"]
    assert [p["key"] for p in s["phases"]] == [p[0] for p in serve.PHASES]

    times = {p["key"]: p["time"] for p in s["phases"]}
    tolerance = max(0.05, 2.5 / fps)
    for key, expected in TRUE_TIMES.items():
        assert times[key] == pytest.approx(expected, abs=tolerance), key

    metrics = {m["key"]: m for m in s["metrics"]}
    assert 60 < metrics["trophy_elbow_angle"]["value"] < 120
    assert metrics["contact_elbow_angle"]["value"] > 150
    assert metrics["max_knee_flexion"]["value"] > 15
    assert metrics["contact_height"]["value"] > 1.0
    assert all(m["confidence"]["level"] in ("high", "moderate", "low") for m in metrics.values())
    assert metrics["contact_elbow_angle"]["confidence"]["level"] == "high"


@pytest.mark.parametrize("fps, frames_after_peak", [(30.0, 1), (60.0, 2), (120.0, 4)])
def test_contact_is_just_after_the_wrist_peak(fps, frames_after_peak):
    seq = smooth(make_sequence(fps=fps, noise_px=0))
    contact = next(p for p in serve.analyze_serves(seq, "side")["serves"][0]["phases"] if p["key"] == "contact")
    wrist_peak = int(np.argmin(seq.pixels()[:, LM.RIGHT_WRIST, 1]))
    assert contact["frame"] - wrist_peak == frames_after_peak


def test_front_view_lowers_confidence_of_knee_bend():
    seq = smooth(make_sequence())
    side = {m["key"]: m for m in serve.analyze_serves(seq, "side")["serves"][0]["metrics"]}
    front = {m["key"]: m for m in serve.analyze_serves(seq, "front")["serves"][0]["metrics"]}
    assert front["max_knee_flexion"]["confidence"]["score"] < side["max_knee_flexion"]["confidence"]["score"]
    assert front["max_knee_flexion"]["note"]


def test_occluded_hitting_arm_is_low_confidence():
    seq = make_sequence()
    seq.visibility[:, [14, 16]] = 0.2  # right elbow and wrist barely visible
    s = serve.analyze_serves(smooth(seq), "side")["serves"][0]
    contact = next(m for m in s["metrics"] if m["key"] == "contact_elbow_angle")
    assert contact["confidence"]["level"] == "low"
    assert contact["reliable"] is False


def test_no_serve_in_still_footage():
    seq = make_sequence()
    seq.xy[:] = seq.xy[0]
    result = serve.analyze_serves(smooth(seq), "side")
    assert result["serves"] == []
    assert result["warnings"]


def test_no_player_detected():
    seq = make_sequence()
    seq.xy[:] = np.nan
    seq.visibility[:] = 0
    result = serve.analyze_serves(seq, "unknown")
    assert result["serves"] == []


def test_caught_toss_is_not_counted_as_a_serve():
    seq = make_sequence()
    # After the swing, keep the tossing hand above the head, as when the player catches the ball.
    # Blend gradually from the real path to the raised position so the hand never jumps.
    blend = np.clip((seq.times - TRUE_TIMES["trophy"]) / 0.4, 0, 1)[:, None]
    raised = seq.xy[:, LM.NOSE] - np.array([0.0, 0.08])
    seq.xy[:, LM.LEFT_WRIST] = (1 - blend) * seq.xy[:, LM.LEFT_WRIST] + blend * raised
    result = serve.analyze_serves(smooth(seq), "side")
    assert result["serves"] == []
    assert any("caught" in w for w in result["warnings"])


def test_an_overhead_swing_without_a_toss_is_not_a_serve():
    seq = make_sequence()
    # The free hand stays down by the hip (a smash set up on the run, a high follow-through): no toss.
    seq.xy[:, LM.LEFT_WRIST] = seq.xy[:, LM.LEFT_HIP] + np.array([0.0, 0.02])
    seq.xy[:, LM.LEFT_ELBOW] = (seq.xy[:, LM.LEFT_SHOULDER] + seq.xy[:, LM.LEFT_HIP]) / 2
    result = serve.analyze_serves(smooth(seq), "side")
    assert result["serves"] == []


def test_a_tracking_glitch_on_the_tossing_arm_does_not_flip_handedness():
    seq = make_sequence(duration=5.0)
    # After the serve, the tossing wrist jumps across the picture and back in one frame (low down, as when the
    # model briefly loses the arm in a dark clip): far faster than any swing.
    i = int(4.5 * seq.fps)
    seq.xy[i, LM.LEFT_WRIST] = seq.xy[i, LM.LEFT_WRIST] + np.array([0.4, 0.0])
    result = serve.analyze_serves(seq, "side")
    assert result["handedness"]["side"] == "right"
    assert len(result["serves"]) == 1


def test_speeds_do_not_depend_on_distance_from_camera():
    near = make_sequence()
    far = make_sequence()
    # Shrink the player to 70% around their own position, as if standing further back.
    centre = np.nanmean(far.xy[:, :], axis=1, keepdims=True)
    far.xy = centre + 0.7 * (far.xy - centre)
    a = serve.analyze_serves(smooth(near), "side")["serves"]
    b = serve.analyze_serves(smooth(far), "side")["serves"]
    assert len(a) == len(b) == 1
    assert a[0]["contact_time"] == pytest.approx(b[0]["contact_time"], abs=0.05)


def test_left_right_swaps_from_the_pose_model_are_undone():
    clean = make_sequence()
    swapped = make_sequence()
    pairs = SWAP_GROUPS[1]  # shoulders, arms and hands
    left = [a for a, _ in pairs]
    right = [b for _, b in pairs]
    # The model swaps the arms for a single frame at the racket drop and for three frames after contact.
    for frame in [int(1.3 * 60), *range(int(1.6 * 60), int(1.6 * 60) + 3)]:
        swapped.xy[frame, left + right] = swapped.xy[frame, right + left]
    fixed = fix_side_swaps(swapped)
    np.testing.assert_allclose(fixed.xy[:, left + right], clean.xy[:, left + right])


def test_single_frame_joint_glitches_are_removed_without_touching_real_movement():
    clean = make_sequence(noise_px=0.0)
    glitched = make_sequence(noise_px=0.0)
    glitch = int(1.3 * 60)  # the racket drop
    # The model snaps the hitting elbow onto another body part (the far hip) for one frame.
    glitched.xy[glitch, LM.RIGHT_ELBOW] = glitched.xy[glitch, LM.LEFT_HIP]
    fixed = remove_glitches(glitched)
    assert np.linalg.norm((fixed.xy[glitch, LM.RIGHT_ELBOW] - clean.xy[glitch, LM.RIGHT_ELBOW]) * [720, 1280]) < 10
    assert fixed.visibility[glitch, LM.RIGHT_ELBOW] < clean.visibility[glitch, LM.RIGHT_ELBOW]
    # The fast swing itself (including contact) is left alone.
    untouched = np.ones(clean.n, dtype=bool)
    untouched[glitch] = False
    np.testing.assert_allclose(fixed.xy[untouched], clean.xy[untouched])


def test_elbow_collapsed_onto_the_shoulder_is_flagged_as_low_visibility():
    seq = make_sequence(noise_px=0.0)
    frame = int(1.3 * 60)
    seq.xy[frame, LM.RIGHT_ELBOW] = seq.xy[frame, LM.RIGHT_SHOULDER]
    flagged = flag_collapsed_elbows(seq)
    assert flagged.visibility[frame, LM.RIGHT_ELBOW] <= 0.3
    assert flagged.visibility[frame, LM.LEFT_ELBOW] == seq.visibility[frame, LM.LEFT_ELBOW]
    assert (flagged.visibility[: frame - 5, LM.RIGHT_ELBOW] == seq.visibility[: frame - 5, LM.RIGHT_ELBOW]).all()


def test_phases_are_distinct_and_in_order():
    result = serve.analyze_serves(smooth(make_sequence()), "side")
    times = [p["time"] for p in result["serves"][0]["phases"]]
    assert all(a < b for a, b in zip(times, times[1:])), times
    start, toss = times[0], times[1]
    assert start <= 0.82 and 0.8 < toss < 1.0  # still until the toss begins at 0.8 s, then the arm rises


def test_selected_segment_without_a_serve_reports_none_instead_of_guessing():
    seq = smooth(make_sequence(duration=4.5))
    # 2.6-3.4 s is after the serve has finished: the player is settling, nothing serve-like happens.
    lo, hi = int(2.6 * 60), int(3.4 * 60)
    result = serve.analyze_serves(seq, "side", (lo, hi))
    assert result["serves"] == []
    assert "No serve was found between 0:02.60 and 0:03.38" in result["warnings"][0]


def test_every_metric_says_how_it_was_measured():
    metrics = serve.analyze_serves(smooth(make_sequence()), "side")["serves"][0]["metrics"]
    for m in metrics:
        g = m["geometry"]
        assert g is not None, m["key"]
        if g["kind"] == "duration":
            assert g["from_frame"] < g["to_frame"]
        else:
            assert m["landmarks"], m["key"]


def test_arm_elevation_is_zero_hanging_and_ninety_level():
    # In the synthetic trophy position the hitting elbow is just above shoulder height.
    metrics = serve.analyze_serves(smooth(make_sequence()), "side")["serves"][0]["metrics"]
    elevation = next(m for m in metrics if m["key"] == "trophy_arm_elevation")["value"]
    assert 90 <= elevation <= 115


def test_power_and_contact_measurements():
    metrics = {m["key"]: m for m in serve.analyze_serves(smooth(make_sequence()), "side")["serves"][0]["metrics"]}
    for key in ("hand_speed", "arm_speed", "toss_arm_height", "contact_shoulder_tilt"):
        assert key in metrics, key
    # The hand moves faster than the elbow in the swing.
    assert metrics["hand_speed"]["value"] > metrics["arm_speed"]["value"] > 0
    assert metrics["hand_speed"]["geometry"]["kind"] == "path"
    assert metrics["hand_speed"]["note"] is None
    # At 30 fps speeds say they read low.
    slow = serve.analyze_serves(smooth(make_sequence(fps=30.0)), "side")["serves"][0]["metrics"]
    assert "30 fps" in next(m for m in slow if m["key"] == "hand_speed")["note"]


def test_shoulder_tilt_survives_the_body_turning():
    # Turn the shoulders end-on to the camera at contact while keeping their height difference: the tilt read
    # against the true shoulder width must not jump toward 90°.
    seq = smooth(make_sequence())
    result = serve.analyze_serves(seq, "front")["serves"][0]
    contact = next(p["frame"] for p in result["phases"] if p["key"] == "contact")
    before = next(m for m in result["metrics"] if m["key"] == "contact_shoulder_tilt")["value"]
    mid = seq.xy[contact, [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER], 0].mean()
    seq.xy[contact, [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER], 0] = mid + np.array([0.003, -0.003])
    after = serve.analyze_serves(seq, "front")["serves"][0]
    tilt = next(m for m in after["metrics"] if m["key"] == "contact_shoulder_tilt")["value"]
    assert abs(tilt - before) < 3


def test_pose3d_keeps_bone_lengths_and_adds_body_movement(tmp_path):
    import json

    from app.pipeline.pose import PoseSequence
    from app.pipeline.runner import _write_pose3d

    seq = make_sequence()
    rng = np.random.default_rng(1)
    # A fake 3D estimate: the 2D pose in metres, centred on the hips, with noisy depth.
    hips = (seq.xy[:, [LM.LEFT_HIP]] + seq.xy[:, [LM.RIGHT_HIP]]) / 2
    world = np.concatenate([(seq.xy - hips) * 2.0, rng.normal(0, 0.05, (*seq.xy.shape[:2], 1))], axis=-1)
    seq = smooth(PoseSequence(seq.fps, seq.width, seq.height, seq.times, seq.xy, seq.visibility, world))
    path = tmp_path / "pose3d.json"
    _write_pose3d(seq, path)
    data = json.loads(path.read_text())
    frames = np.array([f for f in data["frames"] if f])
    upper_arm = np.linalg.norm(frames[:, LM.RIGHT_ELBOW, :3] - frames[:, LM.RIGHT_SHOULDER, :3], axis=-1)
    assert upper_arm.std() < 0.002
    assert np.isfinite(data["floor_y"])
