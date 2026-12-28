"""Find the racket in each frame of a stretch of a serve video, with a COCO object detector (torchvision's Faster
R-CNN v2, whose classes include "tennis racket").

Runs with the Python of the HMR environment (see app/coaching/racket.py), which has torchvision; the detector's
weights are in its home folder's torch cache.

    python racket_track.py VIDEO POSE2D T0 T1 OUT --hand right

POSE2D is the analysis's pose.json: each frame is searched only in a box around the player (the racket reaches at
most about half the player's height beyond them), enlarged so the racket is big enough to find, and of the rackets
found the one nearest the hitting hand is kept. OUT (JSON) gets, per frame from T0 to T1 (s): the time, the
racket's box in video pixels [x1, y1, x2, y2] (null where none was found) and the detector's confidence.
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

RACKET = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1.meta["categories"].index("tennis racket")
MIN_SCORE = 0.3
# MediaPipe landmarks: wrists.
WRIST = {"left": 15, "right": 16}
# The search box: the player's box grown by this share of their height on every side.
MARGIN = 0.6
# The search box is scaled so its longer side is this many pixels.
SEARCH_SIZE = 960


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("pose2d")
    ap.add_argument("t0", type=float)
    ap.add_argument("t1", type=float)
    ap.add_argument("out")
    ap.add_argument("--hand", default="right", choices=["left", "right"])
    args = ap.parse_args()

    pose = json.loads(Path(args.pose2d).read_text())
    width, height, fps = pose["width"], pose["height"], float(pose["fps"])
    model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1, box_score_thresh=MIN_SCORE)
    model.eval()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))

    cap = cv2.VideoCapture(args.video)
    first, last = max(0, int(round(args.t0 * fps))), min(len(pose["frames"]) - 1, int(round(args.t1 * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    out = {"fps": fps, "hand": args.hand, "frames": []}
    for index in range(first, last + 1):
        ok, image = cap.read()
        if not ok:
            break
        landmarks = pose["frames"][index]
        record = {"time": index / fps, "box": None, "score": None}
        if landmarks:
            pts = np.array([[p[0] * width, p[1] * height] for p in landmarks if p[2] > 0.3])
            wrist = landmarks[WRIST[args.hand]]
            if len(pts) >= 5:
                record.update(find(model, image, pts, np.array([wrist[0] * width, wrist[1] * height])))
        out["frames"].append(record)

    tmp = Path(args.out).with_suffix(".partial.json")
    tmp.write_text(json.dumps(out))
    tmp.replace(args.out)


@torch.no_grad()
def find(model, image: np.ndarray, pts: np.ndarray, wrist: np.ndarray) -> dict:
    """The racket nearest the hitting wrist, searched around the player."""
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    grow = MARGIN * (y1 - y0)
    h, w = image.shape[:2]
    cx0, cy0 = int(max(0, x0 - grow)), int(max(0, y0 - grow))
    cx1, cy1 = int(min(w, x1 + grow)), int(min(h, y1 + grow))
    crop = image[cy0:cy1, cx0:cx1]
    scale = SEARCH_SIZE / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
    result = model([tensor])[0]
    best, best_cost = None, None
    for box, label, score in zip(result["boxes"].numpy(), result["labels"].numpy(), result["scores"].numpy()):
        if label != RACKET:
            continue
        box = box / scale + [cx0, cy0, cx0, cy0]
        # Distance from the wrist to the box (0 inside it), in player heights, traded against confidence.
        gap = np.hypot(max(box[0] - wrist[0], 0, wrist[0] - box[2]), max(box[1] - wrist[1], 0, wrist[1] - box[3]))
        cost = gap / (y1 - y0) - 0.5 * float(score)
        if gap / (y1 - y0) < 0.25 and (best_cost is None or cost < best_cost):
            best, best_cost = {"box": [round(float(v), 1) for v in box], "score": round(float(score), 3)}, cost
    return best or {}


if __name__ == "__main__":
    main()
