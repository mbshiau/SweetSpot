"""Runs the full analysis pipeline for one video.

Video → normalization → pose estimation → smoothing → recording quality → serve analysis → overlay video.
"""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.pipeline import overlay, quality, serve, strokes, video
from app.pipeline.pose import LM, NUM_LANDMARKS, PoseEstimator, PoseSequence, smooth

log = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float], None]

PIPELINE_VERSION = "0.5.0"


@dataclass
class PipelineInputs:
    original: Path
    normalized: Path
    pose_out: Path
    overlay_out: Path
    stroke_type: str = "serve"
    segment_s: tuple[float, float] | None = None
    max_dimension: int = 1280
    max_fps: int = 60


def run(inputs: PipelineInputs, estimator: PoseEstimator, progress: ProgressCallback) -> dict:
    progress("preparing", 0.02)
    if not inputs.normalized.exists():
        video.normalize(inputs.original, inputs.normalized, inputs.max_dimension, inputs.max_fps)
    info = video.probe(inputs.normalized)

    stats = quality.FrameStats()
    progress("tracking", 0.05)
    track = lambda fraction: progress("tracking", 0.05 + 0.7 * fraction)  # noqa: E731
    if hasattr(estimator, "estimate_file"):
        # Image statistics come from a sample of frames; the pose pass itself runs in parallel chunks.
        for frame in video.sample_frames(inputs.normalized, 60):
            stats.add(frame)
        raw = estimator.estimate_file(inputs.normalized, info.fps, info.width, info.height, info.frame_count, track)
    else:
        sample_every = max(1, info.frame_count // 60)
        total = max(1, info.frame_count)

        def on_frame(index: int, frame: np.ndarray) -> None:
            if index % sample_every == 0:
                stats.add(frame)
            if index % 10 == 0:
                track(min(1.0, index / total))

        raw = estimator.estimate(
            video.read_frames(inputs.normalized), info.fps, info.width, info.height, info.frame_count, on_frame
        )
    if raw.n == 0:
        raise video.VideoError("No frames could be read from this video.")
    seq = smooth(raw)

    progress("analyzing", 0.78)
    segment = None
    if inputs.segment_s:
        start, end = inputs.segment_s
        lo = int(np.searchsorted(seq.times, start))
        hi = int(np.searchsorted(seq.times, end, side="right"))
        if hi - lo >= 3:
            segment = (lo, hi)
    frames = np.arange(*segment) if segment else np.arange(seq.n)

    view = quality.classify_view(seq, frames)
    report = quality.assess(seq, stats, view, frames)
    analysis = serve.analyze_serves(seq, view["label"], segment)
    hand = (analysis.get("handedness") or {}).get("side")
    groundstrokes = strokes.find_groundstrokes(seq, hand, analysis["serves"], segment) if hand else []
    if groundstrokes and not analysis["serves"]:
        # A clip of groundstrokes: not finding a serve in it is expected, not a problem.
        analysis["warnings"] = [w for w in analysis["warnings"] if not w.startswith("No serve")]
    if analysis["serves"]:
        # Re-assess quality on the serve itself, which is what the measurements depend on.
        first = analysis["serves"][0]
        lo = int(np.searchsorted(seq.times, first["start_time"]))
        hi = int(np.searchsorted(seq.times, first["end_time"], side="right"))
        if hi - lo >= 3:
            report = quality.assess(seq, stats, view, np.arange(lo, hi))

    progress("rendering", 0.85)
    _write_pose(seq, inputs.pose_out)
    _write_pose3d(seq, inputs.pose_out.with_name("pose3d.json"))
    _render_overlay(inputs.normalized, inputs.overlay_out, seq, analysis, info, progress)
    _build_bodies(inputs.pose_out.with_name("pose3d.json"), analysis["serves"], progress)

    progress("saving", 0.99)
    return {
        "pipeline_version": PIPELINE_VERSION,
        "stroke_type": inputs.stroke_type,
        "video": {
            "fps": round(info.fps, 3),
            "width": info.width,
            "height": info.height,
            "duration": round(info.duration_s, 3),
            "frame_count": seq.n,
        },
        "segment": list(inputs.segment_s) if inputs.segment_s else None,
        "detection_rate": round(float(seq.detected.mean()), 3),
        "quality": report,
        **analysis,
        "groundstrokes": groundstrokes,
    }


def _write_pose(seq: PoseSequence, path: Path) -> None:
    """Compact per-frame keypoints ([x, y, visibility] per landmark, or null) for the frontend overlay."""
    frames = []
    for i in range(seq.n):
        if not seq.detected[i]:
            frames.append(None)
            continue
        frames.append([
            [round(float(seq.xy[i, j, 0]), 4), round(float(seq.xy[i, j, 1]), 4), round(float(seq.visibility[i, j]), 2)]
            for j in range(NUM_LANDMARKS)
        ])
    payload = {
        "fps": seq.fps,
        "width": seq.width,
        "height": seq.height,
        "times": [round(float(t), 4) for t in seq.times],
        "frames": frames,
    }
    path.write_text(json.dumps(payload, separators=(",", ":")))


def _build_bodies(pose3d: Path, serves: list[dict], progress: ProgressCallback) -> None:
    """Build the realistic body for every serve (a few seconds each) when the body model is installed.

    A failure here never fails the analysis: the 3D view falls back to the simple figure.
    """
    from app.body import service as body

    if not serves or not body.available():
        return
    for i, serve in enumerate(serves):
        progress("body", 0.93 + 0.06 * i / len(serves))
        try:
            body.build(pose3d, serve, pose3d.parent / "body")
        except Exception:  # noqa: BLE001
            log.exception("Could not build the body for serve %d", serve["number"])


def _write_pose3d(seq: PoseSequence, path: Path) -> None:
    """3D joints per frame for the 3D viewer, in metres, with the body's movement across the court added back.

    MediaPipe centres its 3D estimate between the hips in every frame, so on its own a jump or a step forward
    disappears. The hips' 2D track, scaled from pixels to metres with the torso length, puts that back (in the
    image plane only: movement toward the camera cannot be recovered from one view).
    """
    if seq.world is None or not np.isfinite(seq.world).any():
        return
    px = seq.pixels()
    hips_px = (px[:, LM.LEFT_HIP] + px[:, LM.RIGHT_HIP]) / 2
    torso_px = np.linalg.norm((px[:, LM.LEFT_SHOULDER] + px[:, LM.RIGHT_SHOULDER]) / 2 - hips_px, axis=-1)
    w = seq.world
    torso_m = np.linalg.norm((w[:, LM.LEFT_SHOULDER] + w[:, LM.RIGHT_SHOULDER]) / 2
                             - (w[:, LM.LEFT_HIP] + w[:, LM.RIGHT_HIP]) / 2, axis=-1)
    ok = np.isfinite(torso_px) & np.isfinite(torso_m) & (torso_px > 1)
    if not ok.any():
        return
    metres_per_px = float(np.median(torso_m[ok] / torso_px[ok]))
    centre = np.nanmedian(hips_px, axis=0)
    root = (hips_px - centre) * metres_per_px

    w = _fixed_bone_lengths(w)
    frames = []
    for i in range(seq.n):
        if not np.isfinite(w[i, 0, 0]) or not np.isfinite(root[i]).all():
            frames.append(None)
            continue
        joints = w[i].copy()
        joints[:, 0] += root[i, 0]
        joints[:, 1] += root[i, 1]
        frames.append([[round(float(v), 3) for v in joint] + [round(float(seq.visibility[i, j]), 2)]
                       for j, joint in enumerate(joints)])
    feet = [LM.LEFT_HEEL, LM.RIGHT_HEEL, LM.LEFT_FOOT_INDEX, LM.RIGHT_FOOT_INDEX]
    feet_y = w[:, feet, 1] + root[:, None, 1]
    payload = {
        "fps": seq.fps,
        "times": [round(float(t), 4) for t in seq.times],
        # Ground level (y points down): where the feet usually are.
        "floor_y": round(float(np.nanpercentile(feet_y, 90)), 3),
        "frames": frames,
    }
    path.write_text(json.dumps(payload, separators=(",", ":")))


# Limb chains, parent before child. Torso and head points are kept as estimated.
_BONES = [
    (LM.LEFT_SHOULDER, LM.LEFT_ELBOW), (LM.LEFT_ELBOW, LM.LEFT_WRIST),
    (LM.LEFT_WRIST, LM.LEFT_PINKY), (LM.LEFT_WRIST, LM.LEFT_INDEX), (LM.LEFT_WRIST, LM.LEFT_THUMB),
    (LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW), (LM.RIGHT_ELBOW, LM.RIGHT_WRIST),
    (LM.RIGHT_WRIST, LM.RIGHT_PINKY), (LM.RIGHT_WRIST, LM.RIGHT_INDEX), (LM.RIGHT_WRIST, LM.RIGHT_THUMB),
    (LM.LEFT_HIP, LM.LEFT_KNEE), (LM.LEFT_KNEE, LM.LEFT_ANKLE),
    (LM.LEFT_ANKLE, LM.LEFT_HEEL), (LM.LEFT_ANKLE, LM.LEFT_FOOT_INDEX),
    (LM.RIGHT_HIP, LM.RIGHT_KNEE), (LM.RIGHT_KNEE, LM.RIGHT_ANKLE),
    (LM.RIGHT_ANKLE, LM.RIGHT_HEEL), (LM.RIGHT_ANKLE, LM.RIGHT_FOOT_INDEX),
]


def _fixed_bone_lengths(world: np.ndarray) -> np.ndarray:
    """Give every limb bone its median length, keeping its estimated direction.

    Depth errors make bones stretch and shrink from frame to frame; real bones do not. Left and right share a
    length (averaged) so the figure stays symmetrical.
    """
    out = world.copy()
    lengths = {}
    for a, b in _BONES:
        lengths[(a, b)] = float(np.nanmedian(np.linalg.norm(world[:, b] - world[:, a], axis=-1)))
    for (a, b), length in list(lengths.items()):
        mirror = (a + 1, b + 1) if a % 2 == 1 else (a - 1, b - 1)
        if mirror in lengths:
            lengths[(a, b)] = (length + lengths[mirror]) / 2 if np.isfinite(lengths[mirror]) else length
    for a, b in _BONES:
        direction = world[:, b] - world[:, a]
        norm = np.linalg.norm(direction, axis=-1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, b] = out[:, a] + direction / norm * lengths[(a, b)]
    return out


def _render_overlay(src: Path, dst: Path, seq: PoseSequence, analysis: dict, info, progress) -> None:
    # Label each frame with the serve phase it belongs to.
    labels: dict[int, str] = {}
    for s in analysis["serves"]:
        phases = s["phases"]
        for current, nxt in zip(phases, phases[1:] + [None], strict=False):
            end = nxt["frame"] if nxt else current["frame"] + int(0.3 * seq.fps)
            for i in range(current["frame"], max(current["frame"] + 1, end)):
                labels[i] = current["label"]

    writer = None
    total = max(1, seq.n)
    try:
        for index, _, frame in video.read_frames(src):
            if writer is None:
                h, w = frame.shape[:2]
                writer = video.VideoWriter(dst, w, h, info.fps)
            writer.write(overlay.draw(frame, seq, index, labels.get(index)))
            if index % 20 == 0:
                progress("rendering", 0.85 + 0.08 * min(1.0, index / total))
    finally:
        if writer is not None:
            writer.close()
