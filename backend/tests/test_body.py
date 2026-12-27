"""The body fitting, tested on a small made-up stand-in for the SMPL model (the real one is not in the repo)."""

import pickle

import numpy as np
import pytest
import scipy.sparse
import torch

from app.body import fit as body_fit
from app.body import service
from app.body.smpl import SMPL

REST_JOINTS = np.array([
    [0, 0, 0], [0.06, -0.09, 0], [-0.06, -0.09, 0], [0, 0.11, 0], [0.1, -0.47, 0], [-0.1, -0.47, 0],
    [0, 0.24, 0], [0.08, -0.87, -0.04], [-0.08, -0.87, -0.04], [0, 0.3, 0], [0.12, -0.93, 0.08],
    [-0.12, -0.93, 0.08], [0, 0.51, 0], [0.08, 0.42, 0], [-0.08, 0.42, 0], [0, 0.6, 0.05], [0.18, 0.44, 0],
    [-0.18, 0.44, 0], [0.44, 0.42, 0], [-0.44, 0.42, 0], [0.69, 0.43, 0], [-0.69, 0.43, 0], [0.77, 0.43, 0],
    [-0.77, 0.43, 0],
])
# Surface points the fit uses, with the joint each moves with.
SURFACE = {332: ([0, 0.6, 0.12], 15), 583: ([0.07, 0.6, 0], 15), 4071: ([-0.07, 0.6, 0], 15),
           2319: ([0.8, 0.43, 0.02], 20), 5782: ([-0.8, 0.43, 0.02], 21), 3387: ([0.08, -0.92, -0.08], 7),
           6787: ([-0.08, -0.92, -0.08], 8), 3216: ([0.12, -0.93, 0.15], 10), 6617: ([-0.12, -0.93, 0.15], 11)}


@pytest.fixture
def model(tmp_path) -> SMPL:
    return make_model(tmp_path)


def make_model(tmp_path) -> SMPL:
    rng = np.random.default_rng(0)
    n = 6890
    nearest = rng.integers(0, 24, n)
    v = REST_JOINTS[nearest] + rng.normal(0, 0.03, (n, 3))
    v[:24] = REST_JOINTS
    nearest[:24] = np.arange(24)
    for vid, (p, j) in SURFACE.items():
        v[vid], nearest[vid] = p, j
    weights = np.eye(24)[nearest]
    regressor = scipy.sparse.csc_matrix((np.ones(24), (np.arange(24), np.arange(24))), shape=(24, n))
    data = {"v_template": v, "shapedirs": rng.normal(0, 0.001, (n, 3, 10)), "posedirs": np.zeros((n, 3, 207)),
            "J_regressor": regressor, "weights": weights, "f": rng.integers(0, n, (100, 3))}
    path = tmp_path / "SMPL_NEUTRAL.pkl"
    path.write_bytes(pickle.dumps(data))
    return SMPL(path)


def _frames(model: SMPL, n: int = 8) -> list:
    """pose3d-style frames of the model in known poses, turned to face the camera, moving forward."""
    torch.manual_seed(1)
    pose = torch.zeros(n, 24, 3)
    pose[:, 0] = torch.tensor([0.0, 2.6, 0.0])
    pose[:, 1:] = torch.randn(23, 3) * 0.25 + torch.linspace(0, 0.3, n)[:, None, None]
    transl = torch.stack([torch.linspace(0, 0.3, n), torch.full((n,), 0.1), torch.zeros(n)], dim=1)
    with torch.no_grad():
        joints, verts = model.forward(torch.zeros(10), pose, transl, torch.tensor(list(SURFACE)))
    frames = []
    for i in range(n):
        lm = np.zeros((33, 4))
        lm[:, 3] = 0.0
        for mp, (j, _) in body_fit.JOINT_TARGETS.items():
            lm[mp, :3], lm[mp, 3] = joints[i, j].numpy(), 1.0
        for mp, (vid, _) in body_fit.VERTEX_TARGETS.items():
            lm[mp, :3], lm[mp, 3] = verts[i, list(SURFACE).index(vid)].numpy(), 1.0
        lm[:, 1:3] *= -1  # scene coordinates back to MediaPipe's (y down, z away)
        frames.append(lm.tolist())
    frames[3] = None  # an untracked frame in the middle
    return frames


def test_fit_recovers_the_pose(model):
    result = body_fit.fit(model, _frames(model), iterations=400)
    assert result["vertices"].shape == (8, 6890, 3)
    assert result["error_cm"] < 4.0


def test_level_makes_the_standing_player_upright():
    rng = np.random.default_rng(3)
    pos = rng.normal(0, 0.05, (10, 33, 3))
    pos[:, [27, 28]] = [0.0, -0.9, 0.0]
    pos[:, [11, 12]] = [0.0, 0.5, 0.0]
    tilt = np.radians(15)
    r = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    levelled = body_fit._level(pos @ r.T, standing=5)
    up = levelled[0, 11] - levelled[0, 27]
    assert np.degrees(np.arccos(up[1] / np.linalg.norm(up))) < 0.5


def test_body_files_round_trip(tmp_path):
    vertices = np.random.default_rng(2).normal(0, 1, (3, 5, 3)).astype(np.float32)
    service.write(tmp_path, 2, vertices, first_frame=10, step=2, fps=60, error_cm=1.23)
    info = service.meta(tmp_path, 2)
    assert {k: info[k] for k in ("serve", "first_frame", "step", "fps", "n_frames", "n_vertices", "error_cm")} == {
        "serve": 2, "first_frame": 10, "step": 2, "fps": 60, "n_frames": 3, "n_vertices": 5, "error_cm": 1.2}
    assert info["version"] == service.FIT_VERSION
    back = np.frombuffer(service.files(tmp_path, 2)[1].read_bytes(), dtype="<i2").reshape(3, 5, 3) / 1000
    assert np.abs(back - vertices).max() <= 0.0005 + 1e-6
    assert service.meta(tmp_path, 1) is None


def test_build_body_through_the_api(tmp_path, monkeypatch):
    import json
    import time

    from fastapi.testclient import TestClient

    from app import storage
    from app.config import get_settings
    from app.db import SessionLocal
    from app.main import app
    from app.models import Analysis, Video

    model = make_model(tmp_path)
    monkeypatch.setattr(get_settings(), "smpl_model_path", tmp_path / "SMPL_NEUTRAL.pkl")
    frames = _frames(model, 8)
    phases = [{"key": "start", "frame": 2, "time": 2 / 30}, {"key": "recovery", "frame": 5, "time": 5 / 30}]
    serve = {"number": 1, "phases": phases, "metrics": []}

    with TestClient(app) as client:
        with SessionLocal() as session:
            video = Video(original_filename="a.mp4", duration_s=1, fps=30, width=640, height=360, size_bytes=1)
            analysis = Analysis(video=video, status="completed", stage="completed", progress=1.0,
                                result={"serves": [serve]})
            session.add_all([video, analysis])
            session.commit()
            analysis_id = analysis.id
        storage.pose3d_path(analysis_id).write_text(json.dumps({"fps": 30, "frames": frames, "floor_y": 0.9}))

        assert client.get("/api/body").json() == {"available": True}
        url = f"/api/analyses/{analysis_id}/serves/1/body"
        assert client.get(url).json()["status"] == "missing"
        assert client.post(url).status_code == 202
        for _ in range(100):
            status = client.get(url).json()
            if status["status"] in ("ready", "failed"):
                break
            time.sleep(0.1)
        assert status["status"] == "ready", status
        # Phases cover frames 2-5; the margin (0.25 s) widens that to the whole 8-frame clip.
        assert status["meta"]["first_frame"] == 0 and status["meta"]["n_frames"] == 8
        data = client.get(url + ".bin").content
        assert len(data) == 8 * 6890 * 3 * 2
        assert len(client.get("/api/body/faces").content) == 100 * 3 * 2
        assert client.get(f"/api/analyses/{analysis_id}/serves/2/body").status_code == 404


def test_pose_prior_prefers_its_means(tmp_path):
    import pickle

    from app.body.smpl import PosePrior

    rng = np.random.default_rng(0)
    means = rng.normal(0, 0.2, (8, 69))
    covars = np.stack([np.eye(69) * 0.05] * 8)
    path = tmp_path / "gmm.pkl"
    path.write_bytes(pickle.dumps({"means": means, "covars": covars, "weights": np.full(8, 1 / 8)}))
    prior = PosePrior(path)
    at_mean = prior(torch.tensor(means[:1], dtype=torch.float32))
    far = prior(torch.tensor(means[:1] + 1.0, dtype=torch.float32))
    assert torch.isfinite(at_mean).all() and float(at_mean) < float(far)


def test_serve_stops_at_a_camera_cut():
    frames = [[[0.0] * 4] * 33] * 40 + [None] * 30 + [[[0.0] * 4] * 33] * 40
    serve = {"phases": [{"key": "start", "frame": 10, "time": 1 / 3}, {"key": "contact", "frame": 30, "time": 1.0},
                        {"key": "recovery", "frame": 72, "time": 2.4}]}
    assert service.tracked_span(frames, 30, fps=30) == (0, 40)
    assert service.serve_range(serve, 30, len(frames), frames)[1] == 40
    trimmed = service.trim_phases(serve, frames, 30)
    assert [p["key"] for p in trimmed["phases"]] == ["start", "contact"]


def test_several_cameras_fix_the_depth_one_camera_gets_wrong():
    """A camera from behind cannot see how far apart things are front to back; cameras from other sides can, even
    when their directions are only roughly known and their own 3D guesses are noisy in depth."""
    from app.body import multiview as mv

    rng = np.random.default_rng(0)
    n = 20
    base = rng.normal(0, 0.3, (33, 3))
    base[11:13, 1] -= 0.5  # shoulders above the hips (y down), so the torso has a length
    t = np.linspace(0, 1, n)[:, None, None]
    truth = base + 0.1 * np.sin(2 * np.pi * t + rng.uniform(0, 6, (1, 33, 3)))
    truth -= ((truth[:, 23] + truth[:, 24]) / 2)[:, None]
    guess = truth.copy()
    guess[..., 2] = 0.0  # the behind camera's guess: no depth at all
    views = []
    for i, angle in enumerate([0.0, np.pi / 2, -np.pi / 4]):
        rot = mv.yaw(angle)
        seen = truth @ rot.T
        own_guess = seen.copy()
        own_guess[..., 2] += rng.normal(0, 0.15, seen.shape[:2])
        views.append({"px": seen[..., :2] * 400 + 300, "vis": np.ones((n, 33)),
                      "rot": mv.yaw(angle + (0 if i == 0 else np.radians(6))), "raw": own_guess})
    motion, report = mv.triangulate(guess, views, iterations=300)
    body = mv.BODY
    before = np.abs(guess[:, body, 2] - truth[:, body, 2]).mean()
    after = np.abs(motion[:, body, 2] - truth[:, body, 2]).mean()
    assert after < before / 3
    assert all(r["error_torso"] < 0.15 for r in report)


def test_contact_is_where_the_hitting_arm_points_straight_up():
    import numpy as np

    from app.body import multiview

    fps, frames = 60.0, []
    for i in range(60):
        p = np.zeros((33, 4))
        p[:, 3] = 1.0
        angle = np.radians(90 - 6 * (i - 35))  # sweeps from horizontal through vertical (frame 35) and on
        p[12, :3] = [0.2, -0.5, 0.0]
        p[16, :3] = p[12, :3] + 0.6 * np.array([np.cos(angle), -np.sin(angle), 0.0])  # y points down
        frames.append(p.tolist())
    t = multiview.arm_straight_up(frames, [0.0, -1.0, 0.0], fps, contact_s=40 / fps)
    assert round(t * fps) == 35


def test_start_pose_blends_between_the_frames_read_from_the_video(tmp_path):
    import numpy as np

    from app.body import service

    path = tmp_path / "hmr_serve_1.npz"
    pose = np.zeros((2, 23, 3))
    pose[1, 18] = [0.0, 1.0, 0.0]
    np.savez(path, times=np.array([1.0, 2.0]), body_pose=pose)
    out = service.start_pose(path, np.array([0.5, 1.5, 2.5]))
    assert np.isnan(out[0]).all() and np.isnan(out[2]).all()  # outside the frames read: unknown
    assert np.allclose(out[1, 18], [0.0, 0.5, 0.0])
    assert service.start_pose(tmp_path / "missing.npz", np.array([1.0])) is None


def test_fix_sides_swaps_back_an_arm_labelled_on_the_wrong_side(tmp_path):
    import numpy as np

    from app.body import service

    # A player facing the camera: their left arm on the image's right. HMR (BODY_25 keypoints) agrees with that.
    left_arm, right_arm = [(0.6, 0.3), (0.65, 0.4), (0.7, 0.5)], [(0.4, 0.3), (0.35, 0.4), (0.3, 0.5)]
    kp = np.zeros((2, 25, 2))
    for (l, r), a, b in zip([(5, 2), (6, 3), (7, 4)], left_arm, right_arm, strict=True):
        kp[:, l], kp[:, r] = np.multiply(a, 100), np.multiply(b, 100)
    for (l, r), a, b in zip([(12, 9), (13, 10), (14, 11)], [(0.55, 0.6), (0.55, 0.75), (0.55, 0.9)],
                            [(0.45, 0.6), (0.45, 0.75), (0.45, 0.9)], strict=True):
        kp[:, l], kp[:, r] = np.multiply(a, 100), np.multiply(b, 100)
    path = tmp_path / "hmr_serve_1.npz"
    np.savez(path, times=np.array([0.0, 1.0]), body_pose=np.zeros((2, 23, 3)), keypoints=kp)

    def frame(swap_arms):
        f = [[0.5, 0.5, 0.0, 1.0] for _ in range(33)]
        for (l, r), a, b in zip([(11, 12), (13, 14), (15, 16)], left_arm, right_arm, strict=True):
            f[l], f[r] = ([*b, 0.0, 1.0], [*a, 0.0, 1.0]) if swap_arms else ([*a, 0.0, 1.0], [*b, 0.0, 1.0])
        for (l, r), a, b in zip([(23, 24), (25, 26), (27, 28)], [(0.55, 0.6), (0.55, 0.75), (0.55, 0.9)],
                                [(0.45, 0.6), (0.45, 0.75), (0.45, 0.9)], strict=True):
            f[l], f[r] = [*a, 0.0, 1.0], [*b, 0.0, 1.0]
        return f

    pose2d = {"width": 100, "height": 100, "fps": 2, "frames": [frame(False), frame(True), frame(False)]}
    pose3d = {"frames": [frame(False), frame(True), frame(False)]}
    assert service.fix_sides(path, pose2d, pose3d) == 1  # only the middle frame's arms
    assert pose2d["frames"][1] == frame(False) and pose3d["frames"][1] == frame(False)


def test_hmr_reads_from_before_the_trophy_position_to_after_contact():
    from app.body import hmr

    serve = {"contact_time": 3.0, "phases": [{"key": "trophy", "time": 2.4}, {"key": "contact", "time": 3.0}]}
    assert hmr.window(serve) == pytest.approx((2.25, 3.35))
