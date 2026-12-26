"""Video probing, normalization, frame reading and writing (FFmpeg + OpenCV)."""

import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np


class VideoError(Exception):
    """A problem with the video file itself, with a message that is safe to show the user."""


@dataclass
class VideoInfo:
    duration_s: float
    fps: float
    width: int  # display width, after rotation metadata is applied
    height: int
    codec: str
    rotation: int
    frame_count: int


def probe(path: Path) -> VideoInfo:
    """Read stream metadata with ffprobe. Raises VideoError for files that are not usable video."""
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries",
                "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration"
                ":stream_side_data=rotation:stream_tags=rotate:format=duration",
                "-of", "json", str(path),
            ],
            capture_output=True, text=True, timeout=60, check=False,
        )
    except FileNotFoundError as exc:  # pragma: no cover - environment problem
        raise RuntimeError("ffprobe is not installed. Install FFmpeg to process videos.") from exc

    if proc.returncode != 0:
        raise VideoError("This file could not be read as a video. It may be corrupted or in an unsupported format.")

    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise VideoError("No video track was found in this file.")
    stream = streams[0]

    fps = _parse_rate(stream.get("avg_frame_rate")) or _parse_rate(stream.get("r_frame_rate"))
    if not fps or fps <= 0 or fps > 1000:
        raise VideoError("The video's frame rate could not be determined.")

    duration = _to_float(stream.get("duration")) or _to_float((data.get("format") or {}).get("duration"))
    if not duration or duration <= 0:
        raise VideoError("The video's duration could not be determined.")

    rotation = 0
    for side in stream.get("side_data_list") or []:
        if "rotation" in side:
            rotation = int(round(float(side["rotation"])))
    if not rotation and (stream.get("tags") or {}).get("rotate"):
        rotation = int((stream.get("tags") or {})["rotate"])
    rotation %= 360

    width, height = int(stream.get("width") or 0), int(stream.get("height") or 0)
    if width <= 0 or height <= 0:
        raise VideoError("The video's resolution could not be determined.")
    if rotation in (90, 270):
        width, height = height, width

    frame_count = int(stream.get("nb_frames") or 0) or int(round(duration * fps))
    return VideoInfo(
        duration_s=duration, fps=fps, width=width, height=height,
        codec=stream.get("codec_name") or "unknown", rotation=rotation, frame_count=frame_count,
    )


def normalize(src: Path, dst: Path, max_dimension: int, max_fps: int) -> None:
    """Re-encode to upright H.264/MP4: plays in every browser and gives the pipeline consistent frames.

    FFmpeg applies rotation metadata automatically, so phone videos come out the right way up.
    """
    scale = (
        f"scale='if(gte(iw,ih),min({max_dimension},iw),-2)':'if(gte(iw,ih),-2,min({max_dimension},ih))'"
    )
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", str(src),
        "-vf", f"{scale},format=yuv420p",
        "-fpsmax", str(max_fps),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-an", "-movflags", "+faststart", str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, check=False)
    if proc.returncode != 0 or not dst.exists():
        raise VideoError("The video could not be decoded. Try exporting it again as MP4 (H.264).")


def read_frames(path: Path) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (index, timestamp_s, BGR frame) for every frame of a normalized video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError("The processed video could not be opened.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield index, index / fps, frame
            index += 1
    finally:
        cap.release()


def sample_frames(path: Path, count: int) -> Iterator[np.ndarray]:
    """About `count` frames spread evenly through the video (for image statistics such as brightness)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError("The processed video could not be opened.")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for index in np.linspace(0, max(0, total - 1), min(count, max(1, total))).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if ok:
                yield frame
    finally:
        cap.release()


class VideoWriter:
    """Writes BGR frames to a browser-playable H.264 MP4 by piping raw frames into FFmpeg."""

    def __init__(self, path: Path, width: int, height: int, fps: float):
        self.path = path
        self._proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.6f}",
                "-i", "-",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(path),
            ],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.close()
        stderr = self._proc.stderr.read().decode() if self._proc.stderr else ""
        if self._proc.wait() != 0:
            raise RuntimeError(f"Writing the overlay video failed: {stderr.strip()}")


def _parse_rate(value: str | None) -> float | None:
    if not value or value in ("0/0", "0"):
        return None
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return None


def _to_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
