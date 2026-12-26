import numpy as np
import pytest

from app.pipeline import quality, serve
from app.pipeline.geometry import joint_angle
from app.pipeline.pose import smooth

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
