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
    # MediaPipe's 3D estimate in metres, centred between the hips (x right, y down, z away from the camera).
    # Optional: estimators that only produce 2D leave it out.
    world: np.ndarray | None = None  # (N, 33, 3)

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
            None if self.world is None else self.world[start:end],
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
    """Pretrained MediaPipe Pose Landmarker running in video mode (tracks the player across frames).

    Video mode tracks the player from frame to frame, so frames cannot be processed in any order. For speed,
    estimate_file splits the video into chunks and runs one landmarker per chunk in separate processes; each
    chunk starts WARMUP_S early so tracking has settled by the time its own frames begin. On a 98 s clip this
    is about 2.7x faster with four workers, with results within a fraction of a pixel of a single pass.
    """

    WARMUP_S = 0.5
    MIN_CHUNK_S = 4.0

    def __init__(self, model_path: Path, workers: int = 1):
        if not model_path.exists():
            raise RuntimeError(
                f"Pose model not found at {model_path}. Run backend/scripts/download_models.sh first."
            )
        self.model_path = model_path
        self.workers = max(1, workers)

    def estimate(self, frames, fps, width, height, frame_count, on_frame=None) -> PoseSequence:
        """Single pass over an iterator of (index, time, BGR frame)."""
        with _landmarker(self.model_path) as landmarker:
            times, xys, vis, worlds = [], [], [], []
            for index, t, frame in frames:
                xy, v, w = _detect(landmarker, frame, t)
                times.append(t)
                xys.append(xy)
                vis.append(v)
                worlds.append(w)
                if on_frame:
                    on_frame(index, frame)
        return _sequence(fps, width, height, times, xys, vis, worlds)

    def estimate_file(self, path: Path, fps, width, height, frame_count,
                      progress: Callable[[float], None] | None = None) -> PoseSequence:
        """Estimate poses for every frame of a video file, in parallel chunks when it is long enough."""
        chunks = int(min(self.workers, max(1, frame_count // max(1, round(self.MIN_CHUNK_S * fps)))))
        bounds = np.linspace(0, frame_count, chunks + 1).astype(int)
        warmup = int(round(self.WARMUP_S * fps))
        jobs = [(str(self.model_path), str(path), int(lo), int(hi), warmup) for lo, hi in zip(bounds, bounds[1:])]

        if chunks == 1:
            counter = _Counter(progress, frame_count)
            parts = [_estimate_chunk(*jobs[0], counter)]
        else:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor

            # "spawn" starts clean interpreters: forking a process that already runs threads (the server) is unsafe.
            ctx = multiprocessing.get_context("spawn")
            with ctx.Manager() as manager, ProcessPoolExecutor(chunks, mp_context=ctx) as pool:
                queue = manager.Queue()
                futures = [pool.submit(_estimate_chunk, *job, queue) for job in jobs]
                done = 0
                while not all(f.done() for f in futures):
                    done += _drain(queue)
                    if progress:
                        progress(min(1.0, done / max(1, frame_count)))
                    import time

                    time.sleep(0.25)
                parts = [f.result() for f in futures]

        times = [t for part in parts for t in part[0]]
        xys = [x for part in parts for x in part[1]]
        vis = [v for part in parts for v in part[2]]
        worlds = [w for part in parts for w in part[3]]
        return _sequence(fps, width, height, times, xys, vis, worlds)


def _landmarker(model_path):
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def _detect(landmarker, frame: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import cv2
    import mediapipe as mp

    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    result = landmarker.detect_for_video(image, int(round(t * 1000)))
    xy = np.full((NUM_LANDMARKS, 2), np.nan)
    v = np.zeros(NUM_LANDMARKS)
    world = np.full((NUM_LANDMARKS, 3), np.nan)
    if result.pose_landmarks:
        for j, lm in enumerate(result.pose_landmarks[0][:NUM_LANDMARKS]):
            xy[j] = (lm.x, lm.y)
            v[j] = lm.visibility if lm.visibility is not None else 0.0
        if result.pose_world_landmarks:
            for j, lm in enumerate(result.pose_world_landmarks[0][:NUM_LANDMARKS]):
                world[j] = (lm.x, lm.y, lm.z)
    return xy, v, world


def _estimate_chunk(model_path: str, video_path: str, start: int, end: int, warmup: int, report) -> tuple:
    """Frames [start, end) of the video; the landmarker also sees `warmup` frames before start to lock on."""
    import cv2

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    first = max(0, start - warmup)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    times, xys, vis, worlds = [], [], [], []
    try:
        with _landmarker(model_path) as landmarker:
            for index in range(first, end):
                ok, frame = cap.read()
                if not ok:
                    break
                xy, v, w = _detect(landmarker, frame, index / fps)
                if index >= start:
                    times.append(index / fps)
                    xys.append(xy)
                    vis.append(v)
                    worlds.append(w)
                    if index % 10 == 0:
                        report.put(10)
    finally:
        cap.release()
    return times, xys, vis, worlds


class _Counter:
    """Queue-like progress sink for the in-process (single chunk) path."""

    def __init__(self, progress, total):
        self.progress, self.total, self.done = progress, max(1, total), 0

    def put(self, n):
        self.done += n
        if self.progress:
            self.progress(min(1.0, self.done / self.total))


def _drain(queue) -> int:
    import queue as queue_module

    total = 0
    while True:
        try:
            total += queue.get_nowait()
        except queue_module.Empty:
            return total


def _sequence(fps, width, height, times, xys, vis, worlds=None) -> PoseSequence:
    return PoseSequence(
        fps=fps, width=width, height=height,
        times=np.asarray(times, dtype=float),
        xy=np.asarray(xys, dtype=float).reshape(-1, NUM_LANDMARKS, 2),
        visibility=np.asarray(vis, dtype=float).reshape(-1, NUM_LANDMARKS),
        world=None if worlds is None else np.asarray(worlds, dtype=float).reshape(-1, NUM_LANDMARKS, 3),
    )


# Left/right landmark pairs, grouped by body part. MediaPipe sometimes swaps a whole group for a frame or two
# when the player turns side-on (for example at the racket drop, where the shoulders line up).
SWAP_GROUPS: list[list[tuple[int, int]]] = [
    [(LM.LEFT_EYE_INNER, LM.RIGHT_EYE_INNER), (LM.LEFT_EYE, LM.RIGHT_EYE), (LM.LEFT_EYE_OUTER, LM.RIGHT_EYE_OUTER),
     (LM.LEFT_EAR, LM.RIGHT_EAR), (LM.MOUTH_LEFT, LM.MOUTH_RIGHT)],
    [(LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER), (LM.LEFT_ELBOW, LM.RIGHT_ELBOW), (LM.LEFT_WRIST, LM.RIGHT_WRIST),
     (LM.LEFT_PINKY, LM.RIGHT_PINKY), (LM.LEFT_INDEX, LM.RIGHT_INDEX), (LM.LEFT_THUMB, LM.RIGHT_THUMB)],
    [(LM.LEFT_HIP, LM.RIGHT_HIP), (LM.LEFT_KNEE, LM.RIGHT_KNEE), (LM.LEFT_ANKLE, LM.RIGHT_ANKLE),
     (LM.LEFT_HEEL, LM.RIGHT_HEEL), (LM.LEFT_FOOT_INDEX, LM.RIGHT_FOOT_INDEX)],
]
# Cost, in torso lengths per frame, of overriding the model's labels. Keeps corrections to clear-cut swaps.
SWAP_PRIOR = 0.5


def fix_side_swaps(seq: PoseSequence, max_gap_s: float = 0.2) -> PoseSequence:
    """Undo frames where the pose model has mixed up the player's left and right side.

    Real movement is continuous, while a label swap makes both sides jump onto each other's positions. For each
    group of left/right landmarks this picks, over every continuous run of frames, the labelling (as given or
    exchanged) whose motion is smoothest overall, paying a small cost for each frame it overrides the model.
    Choosing over the whole run (Viterbi) rather than frame by frame means a single missed switch-back during a
    fast swing cannot leave the labels inverted for the rest of the clip.
    """
    xy = seq.xy.copy()
    visibility = seq.visibility.copy()
    world = None if seq.world is None else seq.world.copy()
    px = seq.xy * np.array([seq.width, seq.height], dtype=float)
    detected = ~np.isnan(px[:, 0, 0])
    torso = np.linalg.norm(
        (px[:, LM.LEFT_SHOULDER] + px[:, LM.RIGHT_SHOULDER]) / 2 - (px[:, LM.LEFT_HIP] + px[:, LM.RIGHT_HIP]) / 2,
        axis=-1,
    )
    if not np.isfinite(torso).any():
        return seq
    prior = SWAP_PRIOR * float(np.nanmedian(torso))
    max_gap = max(1, int(round(max_gap_s * seq.fps)))

    # Runs of detected frames, allowing gaps up to max_gap.
    idx = np.flatnonzero(detected)
    runs: list[list[int]] = []
    for i in idx:
        if runs and i - runs[-1][-1] <= max_gap:
            runs[-1].append(int(i))
        else:
            runs.append([int(i)])

    for group in SWAP_GROUPS:
        left = [a for a, _ in group]
        right = [b for _, b in group]
        both, flipped = left + right, right + left
        for frames in runs:
            if len(frames) < 2:
                continue
            # options[k][s]: the group's points in frame k under state s (0 = as given, 1 = exchanged).
            options = [(px[i, both], px[i, flipped]) for i in frames]
            cost = np.array([0.0, prior])
            back = np.zeros((len(frames), 2), dtype=int)
            for k in range(1, len(frames)):
                new = np.empty(2)
                for s in (0, 1):
                    steps = [cost[r] + _distance(options[k][s], options[k - 1][r]) for r in (0, 1)]
                    back[k, s] = int(np.argmin(steps))
                    new[s] = min(steps) + (prior if s else 0.0)
                cost = new
            state = int(np.argmin(cost))
            for k in range(len(frames) - 1, -1, -1):
                if state:
                    i = frames[k]
                    xy[i, both] = seq.xy[i, flipped]
                    visibility[i, both] = seq.visibility[i, flipped]
                    if world is not None:
                        world[i, both] = seq.world[i, flipped]
                state = back[k, state]
    return PoseSequence(seq.fps, seq.width, seq.height, seq.times, xy, visibility, world)


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.nansum(np.linalg.norm(a - b, axis=-1)))


# A joint that jumps away for one or two frames and straight back is a model glitch, not movement: real joints,
# however fast, keep going in roughly the same direction between frames. A frame is a glitch when the joint is
# at least GLITCH_MIN_TORSO torso lengths from the straight line between its neighbours and GLITCH_RATIO times
# further from that line than the neighbours are from each other (per frame).
GLITCH_MIN_TORSO = 0.35
GLITCH_RATIO = 2.0
GLITCH_JOINTS = [LM.NOSE, *range(LM.LEFT_SHOULDER, LM.RIGHT_FOOT_INDEX + 1)]


def remove_glitches(seq: PoseSequence) -> PoseSequence:
    """Replace one- and two-frame jumps of single joints with interpolation between their neighbours.

    MediaPipe occasionally snaps a joint onto the wrong body part for a frame (for example the elbow onto the
    face at the racket drop) while still reporting high visibility. Smoothing would spread such a frame over
    its neighbours, so it is removed first. Replaced points get half their visibility.
    """
    px = seq.pixels()
    torso = np.linalg.norm(
        (px[:, LM.LEFT_SHOULDER] + px[:, LM.RIGHT_SHOULDER]) / 2 - (px[:, LM.LEFT_HIP] + px[:, LM.RIGHT_HIP]) / 2,
        axis=-1,
    )
    if not np.isfinite(torso).any():
        return seq
    min_jump = GLITCH_MIN_TORSO * float(np.nanmedian(torso))
    xy = seq.xy.copy()
    visibility = seq.visibility.copy()
    world = None if seq.world is None else seq.world.copy()
    to_px = np.array([seq.width, seq.height], dtype=float)
    for j in GLITCH_JOINTS:
        for width in (1, 2):
            pts = xy[:, j] * to_px
            for i in range(1, seq.n - width):
                before, after = pts[i - 1], pts[i + width]
                if not (np.isfinite(before).all() and np.isfinite(after).all()):
                    continue
                step = np.linalg.norm(after - before) / (width + 1)
                frames = range(i, i + width)
                expected = [before + (after - before) * (k - i + 1) / (width + 1) for k in frames]
                deviation = [np.linalg.norm(pts[k] - e) for k, e in zip(frames, expected, strict=True)]
                if all(np.isfinite(d) and d >= min_jump and d >= GLITCH_RATIO * step for d in deviation):
                    for k, e in zip(frames, expected, strict=True):
                        xy[k, j] = e / to_px
                        pts[k] = e
                        visibility[k, j] *= 0.5
                        if world is not None:
                            w = (k - i + 1) / (width + 1)
                            world[k, j] = (1 - w) * world[i - 1, j] + w * world[i + width, j]
    return PoseSequence(seq.fps, seq.width, seq.height, seq.times, xy, visibility, world)


# The upper arm is normally about half a torso length in 2D and very rarely under 0.3 (it only looks shorter
# when pointing straight at the camera). Under this fraction the elbow has almost certainly been placed on the
# shoulder or face, which MediaPipe does for several frames at a time when the arm is folded at the racket drop.
MIN_UPPER_ARM_TORSO = 0.25
COLLAPSED_ELBOW_VISIBILITY = 0.3


def flag_collapsed_elbows(seq: PoseSequence) -> PoseSequence:
    """Lower the visibility of elbows whose upper arm has collapsed onto the shoulder.

    The true elbow position cannot be recovered from neighbouring frames (they are often wrong too, and the
    elbow moves on a curve), so these frames are marked rather than guessed: elbow measurements taken on them
    get low confidence and the overlay draws the elbow as uncertain.
    """
    px = seq.pixels()
    torso = np.linalg.norm(
        (px[:, LM.LEFT_SHOULDER] + px[:, LM.RIGHT_SHOULDER]) / 2 - (px[:, LM.LEFT_HIP] + px[:, LM.RIGHT_HIP]) / 2,
        axis=-1,
    )
    if not np.isfinite(torso).any():
        return seq
    limit = MIN_UPPER_ARM_TORSO * float(np.nanmedian(torso))
    visibility = seq.visibility.copy()
    for shoulder, elbow in ((LM.LEFT_SHOULDER, LM.LEFT_ELBOW), (LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW)):
        upper = np.linalg.norm(px[:, elbow] - px[:, shoulder], axis=-1)
        collapsed = np.isfinite(upper) & (upper < limit)
        visibility[collapsed, elbow] = np.minimum(visibility[collapsed, elbow], COLLAPSED_ELBOW_VISIBILITY)
    return PoseSequence(seq.fps, seq.width, seq.height, seq.times, seq.xy.copy(), visibility, seq.world)


def smooth(seq: PoseSequence, max_gap_s: float = 0.1, window_s: float = 0.1) -> PoseSequence:
    """Reduce keypoint jitter without flattening fast movements.

    Short detection gaps (up to max_gap_s) are filled by linear interpolation and marked with reduced
    visibility. A Savitzky-Golay filter (quadratic fit) is then applied to each continuous run; unlike a
    moving average it preserves peaks such as the moment of contact.
    """
    if seq.n == 0:
        return seq
    seq = flag_collapsed_elbows(remove_glitches(fix_side_swaps(seq)))
    xy = seq.xy.copy()
    visibility = seq.visibility.copy()
    world = None if seq.world is None else seq.world.copy()
    n = seq.n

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
                if world is not None:
                    world[a + k] = (1 - w) * world[a] + w * world[b]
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
    if world is not None:
        # Depth is the noisiest part of the 3D estimate, so it gets a wider window.
        world = _savgol_runs(world, detected, max(half, int(round(0.15 * seq.fps / 2))))

    return PoseSequence(seq.fps, seq.width, seq.height, seq.times, xy, visibility, world)


def _savgol_runs(values: np.ndarray, detected: np.ndarray, half: int) -> np.ndarray:
    out_all = values.copy()
    coeffs = _savgol_coefficients(half)
    for start, end in _runs(detected):
        if end - start < 2 * half + 1:
            continue
        segment = values[start:end]
        padded = np.concatenate(
            [np.repeat(segment[:1], half, axis=0), segment, np.repeat(segment[-1:], half, axis=0)]
        )
        out = np.zeros_like(segment)
        for k, c in enumerate(coeffs):
            out += c * padded[k : k + len(segment)]
        out_all[start:end] = out
    return out_all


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
