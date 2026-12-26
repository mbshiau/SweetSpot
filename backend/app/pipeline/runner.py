"""Runs the full analysis pipeline for one video.

Video → normalization → pose estimation → smoothing → recording quality → serve analysis → overlay video.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.pipeline import overlay, quality, serve, video
from app.pipeline.pose import NUM_LANDMARKS, PoseEstimator, PoseSequence, smooth

ProgressCallback = Callable[[str, float], None]

PIPELINE_VERSION = "0.3.1"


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
    if analysis["serves"]:
        # Re-assess quality on the serve itself, which is what the measurements depend on.
        first = analysis["serves"][0]
        lo = int(np.searchsorted(seq.times, first["start_time"]))
        hi = int(np.searchsorted(seq.times, first["end_time"], side="right"))
        if hi - lo >= 3:
            report = quality.assess(seq, stats, view, np.arange(lo, hi))

    progress("rendering", 0.85)
    _write_pose(seq, inputs.pose_out)
    _render_overlay(inputs.normalized, inputs.overlay_out, seq, analysis, info, progress)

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
                progress("rendering", 0.85 + 0.13 * min(1.0, index / total))
    finally:
        if writer is not None:
            writer.close()
