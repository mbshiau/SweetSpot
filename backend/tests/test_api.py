import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import worker
from app.main import app

from tests.synthetic import FakeEstimator


@pytest.fixture(scope="module")
def client():
    worker.set_estimator_factory(FakeEstimator)
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def sample_video(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("videos") / "serve.mov"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=360x640:rate=30:duration=3.5",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    return path


def wait_for(client, analysis_id, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/analyses/{analysis_id}").json()
        if body["status"] in ("completed", "failed"):
            return body
        time.sleep(0.2)
    raise AssertionError("analysis did not finish")


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_rejects_unsupported_extension(client):
    response = client.post("/api/videos", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 400
    assert "MP4 or MOV" in response.json()["detail"]


def test_rejects_corrupted_video(client):
    response = client.post("/api/videos", files={"file": ("broken.mp4", b"not a video at all", "video/mp4")})
    assert response.status_code == 400
    assert "could not be read" in response.json()["detail"]


def test_upload_analyze_and_reanalyze(client, sample_video):
    with sample_video.open("rb") as f:
        response = client.post("/api/videos", files={"file": ("serve.mov", f, "video/quicktime")})
    assert response.status_code == 201, response.text
    created = response.json()
    assert created["video"]["width"] == 360 and created["video"]["height"] == 640

    done = wait_for(client, created["id"])
    assert done["status"] == "completed", done["error"]
    result = done["result"]
    assert result["quality"]["camera_view"]["label"] == "side"
    assert len(result["serves"]) == 1
    assert done["serve_count"] == 1

    for path in ("video", "overlay", "pose"):
        r = client.get(f"/api/analyses/{created['id']}/{path}")
        assert r.status_code == 200, path
    pose = client.get(f"/api/analyses/{created['id']}/pose").json()
    assert len(pose["frames"]) == result["video"]["frame_count"]

    # Range requests let the browser seek in the video.
    r = client.get(f"/api/analyses/{created['id']}/video", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206

    listed = client.get("/api/analyses").json()
    assert any(a["id"] == created["id"] for a in listed)

    r = client.post(f"/api/analyses/{created['id']}/reanalyze", json={"start_s": 0.5, "end_s": 2.5})
    assert r.status_code == 201
    redo = wait_for(client, r.json()["id"])
    assert redo["status"] == "completed"
    assert redo["segment"] == [0.5, 2.5]

    # With no segment, the whole video is analysed again.
    r = client.post(f"/api/analyses/{created['id']}/reanalyze", json={})
    assert r.status_code == 201
    whole = wait_for(client, r.json()["id"])
    assert whole["status"] == "completed" and whole["segment"] is None
    assert len(whole["result"]["serves"]) == 1
    assert client.post(f"/api/analyses/{created['id']}/reanalyze", json={"start_s": 1.0}).status_code == 422

    assert client.delete(f"/api/analyses/{redo['id']}").status_code == 204
    assert client.get(f"/api/analyses/{redo['id']}").status_code == 404
    assert client.get(f"/api/analyses/{created['id']}").status_code == 200
