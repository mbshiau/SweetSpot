"""A serve's detailed analysis, after the quick one: the HMR 2.0 body (app.body.hmr), then racket tracking
(app.coaching.racket). Both run in the background on one queue, one job at a time; each serve's racket is queued
straight after its body, so serves finish one by one.

The queue lives in the server's memory, so a restart loses what was waiting: opening the analysis queues its
unfinished serves again (serves done, under way or marked failed are left alone).
"""

import logging

from app import storage
from app.body import hmr
from app.coaching import racket

log = logging.getLogger(__name__)


def queue(analysis_id: str, video_id: str, result: dict, fps: float, numbers: set[int] | None = None) -> None:
    """Queue the detailed analysis of the analysis's serves (or only those numbered), skipping what is done."""
    hand = (result.get("handedness") or {}).get("side", "right")
    video, pose2d, pose3d = (storage.normalized_path(video_id), storage.pose_path(analysis_id),
                             storage.pose3d_path(analysis_id))
    for serve in result.get("serves") or []:
        if numbers is not None and serve["number"] not in numbers:
            continue
        key = f"{analysis_id}:{serve['number']}"
        try:
            hmr.enqueue(key, video, pose2d, pose3d, serve, storage.body_dir(analysis_id))
            racket.enqueue(key, video, pose2d, serve, hand, fps)
        except Exception:  # noqa: BLE001 - the quick analysis stands either way
            log.exception("Could not queue the detailed analysis of %s", key)
