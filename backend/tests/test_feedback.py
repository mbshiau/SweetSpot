import json
import time

import pytest
from fastapi.testclient import TestClient

from app.coaching import service
from app.coaching.facts import build_facts
from app.coaching.feedback import FeedbackError, generate_feedback
from app import storage
from app.db import SessionLocal
from app.main import app
from app.models import Analysis, Video

METRICS = {
    # key: (label, unit, phase, values for serves 1-4)
    "max_knee_flexion": ("Maximum knee bend", "°", "trophy", [12, 30, 18, 25]),
    "trophy_trunk_tilt": ("Trunk tilt at trophy", "°", "trophy", [1, 2, 0, 3]),
    "contact_elbow_angle": ("Hitting elbow at contact", "°", "contact", [166, 174, 170, 172]),
    "serve_duration": ("Total serve duration", "s", "follow_through", [1.9, 1.93, 2.47, 1.95]),
}


def make_result(view="front", serves=4):
    out = []
    for n in range(1, serves + 1):
        metrics = []
        for key, (label, unit, phase, values) in METRICS.items():
            metrics.append({
                "key": key, "label": label, "value": values[n - 1], "unit": unit, "frame": 30 * n,
                "time": 10.0 * n + 0.5, "phase": phase, "confidence": {"score": 0.8, "level": "high"},
                "reliable": True, "description": f"{label}.", "note": None,
            })
        out.append({"number": n, "start_time": 10.0 * n, "end_time": 10.0 * n + 2, "contact_time": 10.0 * n + 1,
                    "metrics": metrics, "phases": [], "confidence": {"score": 0.8, "level": "high"}})
    return {
        "stroke_type": "serve", "video": {"fps": 30.0}, "handedness": {"side": "right"}, "serves": out,
        "quality": {"camera_view": {"label": view, "name": f"{view} view", "confidence": 0.8},
                    "frame_rate": {"level": "fair", "fps": 30.0},
                    "suitability": {"level": "limited", "summary": "Some measurements are less reliable."},
                    "recommendations": ["Record at 60 fps."]},
    }


def observation(**overrides):
    item = {
        "type": "strength", "title": "Full extension at contact",
        "observation": "Your hitting arm is close to straight at contact, about 171° on a typical serve.",
        "why_it_matters": "A long arm at contact lets you hit the ball higher.", "suggestion": "Keep reaching up.",
        "drill": "", "certainty": "measured", "metric_keys": ["contact_elbow_angle"], "serve_numbers": [2],
    }
    item.update(overrides)
    return item


def fake(reply):
    return lambda system, user, schema: (json.dumps(reply), "claude-test")


def test_facts_respect_the_camera_view():
    facts = {m["key"]: m for m in build_facts(make_result("front"))["metrics"]}
    assert not facts["max_knee_flexion"]["usable_for_coaching"]
    assert "reference" not in facts["trophy_trunk_tilt"] and "sideways" in facts["trophy_trunk_tilt"]["limitation"]
    assert facts["contact_elbow_angle"]["reference"]["player_median_is"] == "within the range"
    assert [o["serve"] for o in facts["serve_duration"]["stand_out_serves"]] == [3]

    side = {m["key"]: m for m in build_facts(make_result("side"))["metrics"]}
    assert side["max_knee_flexion"]["usable_for_coaching"] and "reference" in side["max_knee_flexion"]


def test_feedback_keeps_only_supported_observations():
    reply = {
        "summary": "A consistent serve with a long arm at contact.",
        "observations": [
            observation(),
            observation(title="Bend your knees more", type="improvement", metric_keys=["max_knee_flexion"]),
            observation(title="Made-up number", observation="Your elbow reaches 150° at contact."),
            observation(title="Slow serve", type="consistency", metric_keys=["serve_duration"], serve_numbers=[3],
                        observation="Serve 3 took 2.47 s, about 0.52 s longer than your typical serve."),
            observation(title="Film from behind", type="recording", metric_keys=[], serve_numbers=[],
                        observation="Knee bend cannot be measured from the front."),
        ],
        "limitations": ["Measured in 2D from one camera."],
    }
    content = generate_feedback(make_result(), fake(reply))
    titles = [o["title"] for o in content["observations"]]
    assert titles == ["Full extension at contact", "Slow serve", "Film from behind"]
    assert content["dropped"] == 2
    evidence = content["observations"][1]["evidence"]
    assert evidence == [{"serve": 3, "metric_key": "serve_duration", "label": "Total serve duration", "value": 2.47,
                         "unit": "s", "time": 30.5, "confidence": "high"}]


def test_feedback_fails_when_nothing_passes():
    reply = {"summary": "", "observations": [observation(metric_keys=["max_knee_flexion"])], "limitations": []}
    with pytest.raises(FeedbackError):
        generate_feedback(make_result(), fake(reply))


def test_feedback_endpoints():
    service.set_generator_factory(lambda: fake({"summary": "Good.", "observations": [observation()],
                                                "limitations": []}))
    with TestClient(app) as client:
        with SessionLocal() as session:
            video = Video(original_filename="serve.mov", duration_s=10, fps=30, width=1280, height=720,
                          size_bytes=1)
            analysis = Analysis(video=video, status="completed", stage="completed", progress=1.0,
                                result=make_result())
            session.add_all([video, analysis])
            session.commit()
            analysis_id = analysis.id

        assert client.get(f"/api/analyses/{analysis_id}/feedback").status_code == 404
        assert client.post(f"/api/analyses/{analysis_id}/feedback").status_code == 202
        for _ in range(50):
            body = client.get(f"/api/analyses/{analysis_id}/feedback").json()
            if body["status"] != "generating":
                break
            time.sleep(0.1)
        assert body["status"] == "completed", body
        assert body["content"]["observations"][0]["evidence"][0]["serve"] == 2

        # Regenerating replaces the old feedback; deleting the analysis removes it.
        assert client.post(f"/api/analyses/{analysis_id}/feedback").status_code == 202
        assert client.delete(f"/api/analyses/{analysis_id}").status_code == 204
        assert client.get(f"/api/analyses/{analysis_id}/feedback").status_code == 404


def test_builtin_pros(tmp_path, monkeypatch):
    import json

    from app import pro_library

    folder = tmp_path / "test-pro"
    folder.mkdir()
    (folder / "pose3d.json").write_text(json.dumps({"fps": 30, "frames": [], "floor_y": 0.9}))
    result = make_result("rear")
    (folder / "reference.json").write_text(json.dumps({
        "name": "Test Pro", "source": "test", "fps": 30, "handedness": "right", "camera_view": "rear",
        "result": {"serves": result["serves"], "handedness": result["handedness"], "quality": result["quality"]},
    }))
    monkeypatch.setattr(pro_library, "PROS_DIR", tmp_path)

    with TestClient(app) as client:
        pros = [r for r in client.get("/api/references").json() if r["builtin"]]
        assert [(p["id"], p["name"], p["serve_count"]) for p in pros] == [("pro-test-pro", "Test Pro", 4)]
        detail = client.get("/api/references/pro-test-pro").json()
        assert len(detail["result"]["serves"]) == 4 and detail["analysis_id"] is None
        assert client.get("/api/references/pro-test-pro/pose3d").json()["floor_y"] == 0.9
        assert client.get("/api/references/pro-nobody").status_code == 404


def test_serves_can_be_analysed_in_detail_one_by_one(monkeypatch):
    from app.body import hmr
    from app.coaching import racket

    with TestClient(app) as client:
        with SessionLocal() as session:
            video = Video(original_filename="s.mp4", duration_s=10, fps=30, width=1280, height=720, size_bytes=1)
            analysis = Analysis(video=video, status="completed", stage="completed", progress=1.0,
                                result=make_result("side"))
            session.add_all([video, analysis])
            session.commit()
            analysis_id = analysis.id

        monkeypatch.setattr(hmr, "available", lambda: False)
        detail = client.get(f"/api/analyses/{analysis_id}/serves/detail").json()
        assert {s["state"] for s in detail["serves"]} == {"unavailable"} and len(detail["serves"]) == 4
        assert client.post(f"/api/analyses/{analysis_id}/serves/1/analyze").status_code == 409

        queued = []
        monkeypatch.setattr(hmr, "available", lambda: True)
        # Queues what the real one would: serves not done, failed or under way.
        monkeypatch.setattr(hmr, "enqueue", lambda key, video, pose2d, pose3d, serve, folder: (
            hmr.needed(pose3d, serve["number"]) and queued.append(("hmr", key))))
        monkeypatch.setattr(racket, "enqueue", lambda key, *a: queued.append(("racket", key)))
        pose3d = storage.pose3d_path(analysis_id)
        pose3d.parent.mkdir(parents=True, exist_ok=True)
        pose3d.write_text("{}")
        pose3d.with_name("hmr_serve_2.failed").write_text("out of memory")
        assert client.get(f"/api/analyses/{analysis_id}/serves/detail").json()["serves"][1] == {
            "number": 2, "state": "failed", "step": None, "error": "out of memory"}
        # Opening the analysis puts back serves still to do (after a server restart, say): not the failed one.
        assert ("hmr", f"{analysis_id}:1") in queued and ("hmr", f"{analysis_id}:2") not in queued
        queued.clear()
        # Analysing a serve that failed tries it again.
        assert client.post(f"/api/analyses/{analysis_id}/serves/2/analyze").json()["state"] == "idle"
        assert not pose3d.with_name("hmr_serve_2.failed").exists()
        assert queued == [("hmr", f"{analysis_id}:2"), ("racket", f"{analysis_id}:2")]
        assert client.post(f"/api/analyses/{analysis_id}/serves/9/analyze").status_code == 404


def test_backhand_setting_starts_unset_and_is_remembered():
    with TestClient(app) as client:
        assert client.get("/api/player").json() == {"backhand": None}
        assert client.put("/api/player", json={"backhand": "sideways"}).status_code == 422
        assert client.put("/api/player", json={"backhand": "one"}).json() == {"backhand": "one"}
        assert client.get("/api/player").json() == {"backhand": "one"}
        assert client.put("/api/player", json={"backhand": "two"}).json() == {"backhand": "two"}


def test_a_groundstroke_can_be_removed_and_brought_back():
    with TestClient(app) as client:
        with SessionLocal() as session:
            video = Video(original_filename="g.mp4", duration_s=10, fps=30, width=1280, height=720, size_bytes=1)
            result = {**make_result("front", serves=0), "groundstrokes": [
                {"number": 1, "kind": "backhand"}, {"number": 2, "kind": "forehand"}]}
            analysis = Analysis(video=video, status="completed", stage="completed", progress=1.0, result=result)
            session.add_all([video, analysis])
            session.commit()
            analysis_id = analysis.id

        url = f"/api/analyses/{analysis_id}/strokes"
        assert client.get(f"{url}/removed").json() == []
        assert client.put(f"{url}/2/removed", json={"removed": True}).json() == [2]
        assert client.get(f"{url}/removed").json() == [2]
        assert client.put(f"{url}/2/removed", json={"removed": False}).json() == []
        assert client.put(f"{url}/3/removed", json={"removed": True}).status_code == 404
