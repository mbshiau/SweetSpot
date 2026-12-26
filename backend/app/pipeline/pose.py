"""2D human pose estimation with a pretrained model, plus smoothing of noisy keypoints."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Protocol

import numpy as np


class LM(IntEnum):
    """The 33 MediaPipe pose landmarks (BlazePose topology)."""

    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32


NUM_LANDMARKS = 33

# Skeleton drawn in overlays: face reduced to the nose, hands reduced to the wrist.
SKELETON: list[tuple[int, int]] = [
    (LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER),
    (LM.LEFT_SHOULDER, LM.LEFT_ELBOW), (LM.LEFT_ELBOW, LM.LEFT_WRIST),
    (LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW), (LM.RIGHT_ELBOW, LM.RIGHT_WRIST),
    (LM.LEFT_SHOULDER, LM.LEFT_HIP), (LM.RIGHT_SHOULDER, LM.RIGHT_HIP),
    (LM.LEFT_HIP, LM.RIGHT_HIP),
    (LM.LEFT_HIP, LM.LEFT_KNEE), (LM.LEFT_KNEE, LM.LEFT_ANKLE),
    (LM.RIGHT_HIP, LM.RIGHT_KNEE), (LM.RIGHT_KNEE, LM.RIGHT_ANKLE),
    (LM.LEFT_ANKLE, LM.LEFT_HEEL), (LM.LEFT_HEEL, LM.LEFT_FOOT_INDEX), (LM.LEFT_ANKLE, LM.LEFT_FOOT_INDEX),
    (LM.RIGHT_ANKLE, LM.RIGHT_HEEL), (LM.RIGHT_HEEL, LM.RIGHT_FOOT_INDEX), (LM.RIGHT_ANKLE, LM.RIGHT_FOOT_INDEX),
]
SKELETON_POINTS = sorted({i for pair in SKELETON for i in pair} | {LM.NOSE})


@dataclass
class PoseSequence:
    """Per-frame keypoints for one player.

    xy is normalized to [0, 1] image coordinates (y points down) and is NaN for frames without a detection.
    visibility is the model's 0-1 estimate that the landmark is visible and not occluded.
    """

    fps: float
    width: int
    height: int
    times: np.ndarray  # (N,)
    xy: np.ndarray  # (N, 33, 2)
    visibility: np.ndarray  # (N, 33)

    @property
    def n(self) -> int:
        return len(self.times)

    @property
    def detected(self) -> np.ndarray:
        return ~np.isnan(self.xy[:, 0, 0])

    def pixels(self) -> np.ndarray:
        """Keypoints in pixel units, so angles and distances are not distorted by the aspect ratio."""
        return self.xy * np.array([self.width, self.height], dtype=float)

    def slice(self, start: int, end: int) -> "PoseSequence":
        return PoseSequence(
            self.fps, self.width, self.height,
            self.times[start:end], self.xy[start:end], self.visibility[start:end],
        )


class PoseEstimator(Protocol):
    def estimate(
        self,
        frames: Iterable[tuple[int, float, np.ndarray]],
        fps: float,
        width: int,
        height: int,
        frame_count: int,
        on_frame: Callable[[int, np.ndarray], None] | None = None,
    ) -> PoseSequence: ...


class MediaPipePoseEstimator:
    """Pretrained MediaPipe Pose Landmarker running in video mode (tracks the player across frames)."""

    def __init__(self, model_path: Path):
        if not model_path.exists():
            raise RuntimeError(
                f"Pose model not found at {model_path}. Run backend/scripts/download_models.sh first."
            )
        self.model_path = model_path

    def estimate(self, frames, fps, width, height, frame_count, on_frame=None) -> PoseSequence:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        times: list[float] = []
        xys: list[np.ndarray] = []
        vis: list[np.ndarray] = []
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            for index, t, frame in frames:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(image, int(round(t * 1000)))
                xy = np.full((NUM_LANDMARKS, 2), np.nan)
                v = np.zeros(NUM_LANDMARKS)
                if result.pose_landmarks:
                    for j, lm in enumerate(result.pose_landmarks[0][:NUM_LANDMARKS]):
                        xy[j] = (lm.x, lm.y)
                        v[j] = lm.visibility if lm.visibility is not None else 0.0
                times.append(t)
                xys.append(xy)
                vis.append(v)
                if on_frame:
                    on_frame(index, frame)

        return PoseSequence(
            fps=fps, width=width, height=height,
            times=np.asarray(times, dtype=float),
            xy=np.asarray(xys, dtype=float).reshape(-1, NUM_LANDMARKS, 2),
            visibility=np.asarray(vis, dtype=float).reshape(-1, NUM_LANDMARKS),
        )


def smooth(seq: PoseSequence, max_gap_s: float = 0.1, window_s: float = 0.1) -> PoseSequence:
    """Reduce keypoint jitter without flattening fast movements.

    Short detection gaps (up to max_gap_s) are filled by linear interpolation and marked with reduced
    visibility. A Savitzky-Golay filter (quadratic fit) is then applied to each continuous run; unlike a
    moving average it preserves peaks such as the moment of contact.
    """
    xy = seq.xy.copy()
    visibility = seq.visibility.copy()
    n = seq.n
    if n == 0:
        return seq

    detected = ~np.isnan(xy[:, 0, 0])
    max_gap = max(1, int(round(max_gap_s * seq.fps)))

    # Fill short gaps.
    idx = np.flatnonzero(detected)
    for a, b in zip(idx[:-1], idx[1:], strict=False):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            for k in range(1, gap + 1):
                w = k / (gap + 1)
                xy[a + k] = (1 - w) * xy[a] + w * xy[b]
                visibility[a + k] = 0.5 * np.minimum(visibility[a], visibility[b])
    detected = ~np.isnan(xy[:, 0, 0])

    half = max(1, int(round(window_s * seq.fps / 2)))
    coeffs = _savgol_coefficients(half)
    for start, end in _runs(detected):
        if end - start < 2 * half + 1:
            continue
        segment = xy[start:end]
        padded = np.concatenate(
            [np.repeat(segment[:1], half, axis=0), segment, np.repeat(segment[-1:], half, axis=0)]
        )
        out = np.zeros_like(segment)
        for k, c in enumerate(coeffs):
            out += c * padded[k : k + len(segment)]
        xy[start:end] = out

    return PoseSequence(seq.fps, seq.width, seq.height, seq.times, xy, visibility)


def _savgol_coefficients(half: int, order: int = 2) -> np.ndarray:
    x = np.arange(-half, half + 1, dtype=float)
    design = np.vander(x, order + 1, increasing=True)
    return np.linalg.pinv(design)[0]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start = None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs
