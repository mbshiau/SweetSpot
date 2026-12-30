import numpy as np
import pytest

from app import pro_library
from app.body import service
from app.coaching import racket, scores, technique

needs_body_model = pytest.mark.skipif(not service.available(), reason="the SMPL body model is not installed")


def test_more_is_better_measures_score_the_share_of_the_pros_value():
    m = scores.Measure("elbow", "", "°", "more", 15)
    assert scores.score_measure(45, 74, m) == 61
    assert scores.score_measure(90, 74, m) == 100
    assert scores.score_measure(-5, 74, m) == 0


def test_position_measures_score_by_distance_from_the_pro_in_units():
    m = scores.Measure("contact", "", "TL", "match", 0.3)
    assert scores.score_measure(0.2, 0.2, m) == 100
    assert scores.score_measure(0.5, 0.2, m) == 75
    assert scores.score_measure(-0.1, 0.2, m) == 75
    assert scores.score_measure(0.8, 0.2, m) == 32


def _synthetic_serve() -> technique.Joints:
    """A right-handed server facing +z, y up: the shoulders turn 90° from side-on to square, the hitting shoulder
    rises 40°, the elbow opens from 80° to 170° and the front knee from 110° to 175°, all by contact at t = 1."""
    t = np.linspace(0, 1.3, 40)
    k = np.clip(t / 1.0, 0, 1)
    n = len(t)
    hips = np.zeros((n, 3))
    yaw = np.radians(90 * (1 - k))  # 90° turned away, to square at contact
    tilt = np.radians(40 * k)
    half = 0.2
    across = np.stack([np.cos(yaw) * np.cos(tilt), np.sin(tilt), np.sin(yaw) * np.cos(tilt)], -1)
    mid = np.array([0, 0.5, 0])
    rs, ls = mid + half * across, mid - half * across
    up = np.array([0, 1.0, 0])
    elbow_angle = np.radians(80 + 90 * k)
    re = rs + 0.3 * up
    # The forearm turns from bent to straight in the plane of the upper arm and forward (+z).
    rw = re + 0.3 * np.stack([np.zeros(n), -np.cos(elbow_angle), np.sin(elbow_angle)], -1)
    # After contact the hand travels forward (+z), and the hips move forward through the serve.
    rw[t > 1.0] += np.outer(t[t > 1.0] - 1.0, [0, 0, 2.0])
    knee_angle = np.radians(110 + 65 * np.clip((t - 0.3) / 0.7, 0, 1))
    lh, rh = hips + [-0.1, 0, 0], hips + [0.1, 0, 0]
    lk = lh + [0, -0.45, 0]
    la = lk + 0.45 * np.stack([np.zeros(n), np.cos(knee_angle), np.sin(knee_angle)], -1) * [1, 1, 1]
    rk, ra = rh + [0, -0.45, 0], rh + [0, -0.9, 0]
    at = {"rs": rs, "ls": ls, "re": re, "rw": rw, "le": ls + [0, -0.3, 0], "lw": ls + [0, -0.6, 0],
          "lh": lh, "rh": rh, "lk": lk, "la": la, "rk": rk, "ra": ra}
    return technique.Joints(t, at, up, "pose")


def test_the_six_measures_read_the_movement_they_describe():
    m = technique.measure(_synthetic_serve(), {"trophy": 0.5, "contact": 1.0}, "right")
    assert m["shoulder_tilt_contact"]["value"] == pytest.approx(40, abs=2)
    assert m["elbow_extension_range"]["value"] == pytest.approx(90, abs=3)
    assert m["body_turn_range"]["value"] == pytest.approx(90, abs=3)
    assert m["bend_and_snap_range"]["value"] == pytest.approx(65, abs=3)
    assert m["contact_forward"]["value"] > 0
    assert "upward_drive" not in m  # the 3D pose is centred on the hips


@needs_body_model
def test_scores_wait_for_the_fitted_body(tmp_path):
    pro, folder, serve = scores._pro_serves()[0]
    assert scores.score_serve(serve, pro["result"], tmp_path, folder / "pose3d.json", None) == {"pending": True}


@needs_body_model
def test_the_pros_own_serves_score_close_to_full_marks():
    for pro, folder, serve in scores._pro_serves():
        result = scores.score_serve(serve, pro["result"], folder / "body", folder / "pose3d.json",
                                    service.meta(folder / "body", serve["number"]))
        assert result["source"] == "body"
        assert [c["key"] for c in result["categories"]] == [c.key for c in scores.CATEGORIES]
        assert all(c["score"] is not None and c["how"] and c["improve"] for c in result["categories"])
        assert result["overall"] >= 75, (pro["name"], serve["number"], result["overall"])
        power = result["power"]
        assert [c["key"] for c in power["chain"]["children"]] == [c.key for c in scores.CHAIN] + ["racket_whip"]
        # No racket information given: the racket rows say why instead of scoring.
        assert power["racket"]["score"] is None and power["racket"]["note"]
        assert power["overall"] >= 75, (pro["name"], serve["number"], power["overall"])


def test_the_reference_player_has_clips_in_the_library():
    assert any(p["name"] == scores.REFERENCE_PLAYER for p in pro_library.all_pros())


def test_power_reads_how_fast_each_link_moves_at_its_quickest():
    serve = _synthetic_serve()
    body = technique.Joints(serve.times, serve.at, serve.up, "body")
    p = technique.measure_power(body, {"trophy": 0.5, "contact": 1.0}, "right")
    # The elbow opens 90° over the first second and the shoulders turn 90° over it: about 90° a second each.
    assert p["elbow_extension_speed"]["value"] == pytest.approx(90, abs=8)
    assert p["body_twist_speed"]["value"] == pytest.approx(90, abs=8)
    # The front knee opens 65° over 0.7 s.
    assert p["bend_and_snap_speed"]["value"] == pytest.approx(65 / 0.7, abs=8)
    assert set(p) == {"knee_drive", "bend_and_snap_speed", "body_twist_speed", "arm_speed",
                      "elbow_extension_speed", "hand_speed", "hand_speed_mps"}


def test_power_needs_the_fitted_body():
    assert technique.measure_power(_synthetic_serve(), {"trophy": 0.5, "contact": 1.0}, "right") == {}


def _track(fps=120.0, contact=1.0):
    """A racket swinging about the hand: the hand at (500, 500) px moving up at 1000 px/s, the racket (200 px long
    across the picture) turning about it, its tip moving 3000 px/s at its quickest, at contact."""
    t = np.arange(0.4, 1.1, 1 / fps)
    hand = np.stack([np.full_like(t, 500), 500 - 1000 * (t - 0.4)], -1)
    angle = np.pi + 15 * (t - contact) ** 2 * np.sign(t - contact) + 15 * (t - contact)  # rad
    tip = hand + 200 * np.stack([np.cos(angle), np.sin(angle)], -1)
    frames, pose = [], []
    for ti, h, p in zip(t, hand, tip):
        box = [min(h[0], p[0]), min(h[1], p[1]), max(h[0], p[0]), max(h[1], p[1])]
        frames.append({"time": float(ti), "box": [float(v) for v in box], "score": 0.9})
    width = height = 1000
    landmarks = {int(round(ti * fps)): h for ti, h in zip(t, hand)}
    n = max(landmarks) + 1
    pose = [[[0.5, 0.5, 1.0]] * 33 if i in landmarks else None for i in range(n)]
    for i, h in landmarks.items():
        pose[i] = [[0.5, 0.5, 1.0]] * 16 + [[h[0] / width, h[1] / height, 1.0]] + [[0.5, 0.5, 1.0]] * 16
    return {"fps": fps, "hand": "right", "frames": frames}, {"fps": fps, "width": width, "height": height,
                                                             "frames": pose}


def test_racket_speed_and_whip_come_from_the_tip_against_the_hand():
    track, pose = _track()
    m = racket.measure(track, pose, 1.0)
    # 3000 px/s against the hand's 1000 px/s near contact (the tip turning at 15 rad/s at 200 px, plus the hand).
    assert m["racket_whip"]["value"] == pytest.approx(4.0, rel=0.15)
    # 200 px is a 68.5 cm racket lying across the picture.
    metres_per_px = racket.RACKET_M / 200
    assert m["racket_speed_2d"]["value"] == pytest.approx(4000 * metres_per_px, rel=0.2)


def test_the_racket_must_be_found_through_contact():
    track, pose = _track()
    for f in track["frames"]:
        if abs(f["time"] - 1.0) < 0.15:
            f["box"] = None
    assert racket.measure(track, pose, 1.0) is None


def test_racket_is_measured_from_ordinary_video_but_not_very_slow_video(tmp_path):
    assert racket.status("k", tmp_path / "pose.json", 1, 15) == "slow_video"
    assert racket.status("k", tmp_path / "pose.json", 1, 29.97) != "slow_video"


@needs_body_model
def test_racket_speed_is_whip_times_hand_speed_in_3d_and_rough_at_30_fps():
    pro, folder, serve = scores._pro_serves()[0]
    whip = {"value": 3.0, "time": serve["contact_time"]}
    result = scores.score_serve(serve, pro["result"], folder / "body", folder / "pose3d.json",
                                service.meta(folder / "body", serve["number"]),
                                {"status": "ready", "fps": 30.0, "values": {"racket_whip": whip}})
    power = result["power"]
    item = power["racket"]["items"][0]
    hand_kmh = float(item["detail"].split("hand ")[1].split(" km/h")[0])
    assert item["value"] == pytest.approx(3.0 * hand_kmh, rel=0.01)
    assert power["racket"]["confidence"] == "low" and "rough" in item["detail"]
    assert power["chain"]["children"][-1]["score"] == 100
