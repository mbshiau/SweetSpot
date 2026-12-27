"""Professional serves that ship with the app, so everyone can compare against them without uploading anything.

Each pro is a folder in `pros/` holding `reference.json` (name, handedness, camera view and the analysed serves:
phases and measurements) and `pose3d.json` (the 3D pose). Only analysed data is stored, never the video.
Add one from a finished analysis with:

    python -m app.pro_library add <analysis_id> --name "Player name" [--source "where the clip came from"]
"""

import json
import re
import shutil
from functools import lru_cache
from pathlib import Path

PROS_DIR = Path(__file__).parent / "pros"
PREFIX = "pro-"


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "pro"


@lru_cache
def _load(folder: Path, mtime: float) -> dict:
    return json.loads((folder / "reference.json").read_text())


def all_pros() -> list[dict]:
    """Every built-in pro, as stored in its reference.json, sorted by name."""
    pros = []
    for folder in sorted(PROS_DIR.glob("*/")):
        meta = folder / "reference.json"
        if meta.exists() and (folder / "pose3d.json").exists():
            pros.append({**_load(folder, meta.stat().st_mtime), "id": PREFIX + folder.name})
    return sorted(pros, key=lambda p: p["name"].lower())


def get(ref_id: str) -> dict | None:
    return next((p for p in all_pros() if p["id"] == ref_id), None)


def folder(ref_id: str) -> Path | None:
    if not ref_id.startswith(PREFIX):
        return None
    path = PROS_DIR / ref_id[len(PREFIX):]
    return path if path.is_dir() else None


def pose3d_path(ref_id: str) -> Path | None:
    if not ref_id.startswith(PREFIX):
        return None
    path = PROS_DIR / ref_id[len(PREFIX):] / "pose3d.json"
    return path if path.exists() else None


def add(analysis_id: str, name: str, source: str | None = None, angles: list[str] | None = None,
        default_serve: int | None = None) -> Path:
    """Copy a finished analysis into the library (replacing a pro of the same name).

    `angles` are other analyses of the same player serving, filmed from other sides: his 3D serve is then rebuilt
    from all of them (see app.body.multiview), since one camera can only guess depth. `default_serve` is the
    serve to compare with first (numbered from 1), for a pro with several.
    """
    from app import storage
    from app.db import SessionLocal
    from app.models import Analysis

    with SessionLocal() as session:
        analysis = session.get(Analysis, analysis_id)
        if analysis is None or analysis.status != "completed":
            raise SystemExit(f"No completed analysis {analysis_id}.")
        result = analysis.result or {}
        if not result.get("serves"):
            raise SystemExit("That analysis has no detected serves.")
        pose3d = storage.pose3d_path(analysis_id)
        if not pose3d.exists():
            raise SystemExit("That analysis has no 3D pose. Analyse the video again first.")
        fps = analysis.video.fps

    folder = PROS_DIR / slugify(name)
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pose3d, folder / "pose3d.json")
    # Realistic bodies already built for its serves come along too.
    body = storage.body_dir(analysis_id)
    if body.is_dir():
        shutil.copytree(body, folder / "body", dirs_exist_ok=True)
    from app.body import service as body_service

    data3d = json.loads(pose3d.read_text())
    frames3d, pose_fps = data3d["frames"], float(data3d["fps"])
    quality = result.get("quality") or {}
    meta = {
        "name": name,
        "source": source,
        "fps": fps,
        "handedness": (result.get("handedness") or {}).get("side"),
        "camera_view": ((quality.get("camera_view") or {}).get("label")),
        "result": {
            # Phases found after a camera cut belong to another shot.
            "serves": [body_service.trim_phases(sv, frames3d, pose_fps) for sv in result["serves"]],
            "handedness": result.get("handedness"),
            "quality": quality,
        },
    }
    if default_serve:
        meta["default_serve"] = default_serve
    if angles:
        meta["angles"] = _combine_angles(analysis_id, angles, folder, meta["result"]["serves"],
                                         hand=meta["handedness"] or "right")
    (folder / "reference.json").write_text(json.dumps(meta, separators=(",", ":")))
    return folder


def _move_contact(serve: dict, time: float, fps: float) -> None:
    """Put a serve's contact at `time` (s), kept after its other phases (in place)."""
    phases = serve["phases"]
    contact = next((p for p in phases if p["key"] == "contact"), None)
    if contact is None:
        return
    before = [p["frame"] for p in phases if p is not contact and p["frame"] < contact["frame"]]
    frame = max(int(round(time * fps)), max(before, default=-1) + 1)
    contact.update(frame=frame, time=round(frame / fps, 3))
    serve["contact_time"] = contact["time"]


def _combine_angles(analysis_id: str, angles: list[str], folder: Path, serves: list[dict],
                    hand: str = "right") -> int:
    """Rebuild each serve's 3D pose from every angle, store it and fit the bodies again. Returns how many
    camera angles were used (the target's own included), at most, over the serves. Each serve's contact is
    moved (in place) to where the rebuilt 3D has the hitting arm straight up."""
    import logging

    from app import storage
    from app.body import multiview
    from app.body import service as body_service
    from app.db import SessionLocal
    from app.models import Analysis

    log = logging.getLogger(__name__)

    def shot(aid: str, number: int = 1) -> dict:
        with SessionLocal() as session:
            a = session.get(Analysis, aid)
            if a is None or a.status != "completed" or not (a.result or {}).get("serves"):
                raise SystemExit(f"No completed analysis with a serve: {aid}.")
            sv = a.result["serves"][number - 1]
        return {"pose3d": json.loads(storage.pose3d_path(aid).read_text()),
                "pose2d": json.loads(storage.pose3d_path(aid).with_name("pose.json").read_text()),
                "contact": sv["contact_time"]}

    others = [shot(aid) for aid in angles]
    data = json.loads((folder / "pose3d.json").read_text())
    fps = float(data["fps"])
    most = 1
    for sv in serves:
        target = shot(analysis_id, sv["number"])
        lo, hi = body_service.serve_range(sv, fps, len(data["frames"]), data["frames"])
        frames, report, up = multiview.combine(target, others, lo, hi)
        data["frames"][lo:hi] = frames
        # The cameras together know which way is up, so the body fit need not guess it.
        data.setdefault("up", {})[str(sv["number"])] = up
        _move_contact(sv, multiview.arm_straight_up(data["frames"], up, fps, sv["contact_time"], hand), fps)
        used = [r for r in report if r.get("used")]
        most = max(most, 1 + len(used))
        for aid, r in zip(angles, report):
            log.info("Serve %d, %s: %s", sv["number"], aid, r)
    (folder / "pose3d.json").write_text(json.dumps(data, separators=(",", ":")))
    pose2d = storage.pose3d_path(analysis_id).with_name("pose.json")
    for sv in serves:
        body_service.build(folder / "pose3d.json", sv, folder / "body", pose2d_path=pose2d)
    return most
