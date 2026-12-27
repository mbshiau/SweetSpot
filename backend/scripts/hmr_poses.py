"""Read a player's joint rotations from the video with HMR 2.0, for the body fit to start from.

The body fit (app.body.fit) starts each frame from rest. In a fast serve the hitting arm turns a long way between
frames and the fit can end up with the arm twisted the wrong way round, reaching the same points with an elbow
that bends backwards. HMR 2.0 (4D-Humans, https://github.com/shubham-goel/4D-Humans) reads the whole body's
rotations from the pixels, so the fit starts on the right side of the twist.

HMR 2.0 is not one of the app's dependencies (it is large, and its weights are for non-commercial use): run this
with Python from an environment where it is installed (app.body.hmr runs it for uploads when that environment is
set up; for a pro, run it by hand once per serve). It writes `hmr_serve_<n>.npz` beside the 3D pose, which
app.body.service.build reads: times, body_pose (axis-angle, 23 x 3) and keypoints (where HMR puts the body's joints
in the picture, in pixels, OpenPose BODY_25 order: used to tell the player's left side from the right).

usage: python scripts/hmr_poses.py VIDEO POSE_JSON T0 T1 OUT.npz [--step 4]

VIDEO and POSE_JSON are the analysed video and its pose.json (MediaPipe's 2D tracking, which places the crop
around the player, so no person detector is needed); T0..T1 (s) is the stretch to read, such as the trophy
position to just after contact. --step reads every n-th tracked frame (the fit blends between them).
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

# pyrender (imported by hmr2) defaults to EGL, which macOS lacks.
os.environ.setdefault("PYOPENGL_PLATFORM", "darwin")

from hmr2.configs import get_config  # noqa: E402
from hmr2.datasets.vitdet_dataset import ViTDetDataset  # noqa: E402
from hmr2.models import DEFAULT_CHECKPOINT, HMR2  # noqa: E402
from hmr2.utils import recursive_to  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402


class _HalfBackbone(torch.nn.Module):
    """The image backbone in half precision: it is most of the model's memory."""

    def __init__(self, m):
        super().__init__()
        self.m = m.half()

    def forward(self, x):
        return self.m(x.half()).float()


def load_model(device: torch.device):
    ckpt = Path(DEFAULT_CHECKPOINT)
    cfg = get_config(str(ckpt.parent.parent / "model_config.yaml"), update_cachedir=True)
    cfg.defrost()
    cfg.MODEL.BBOX_SHAPE = [192, 256]
    cfg.freeze()
    model = HMR2(cfg, init_renderer=False)  # its training renderer needs EGL, which macOS lacks
    # The released checkpoint pickles its training config, which recent PyTorch refuses to load safely: load it
    # once with `torch.load(..., weights_only=False)` and save its "state_dict" as state_dict.pt beside it.
    weights = ckpt.parent / "state_dict.pt"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=False)
    model = model.to(device).eval()
    if device.type == "mps":
        model.backbone = _HalfBackbone(model.backbone)
    return model, cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("pose_json")
    ap.add_argument("t0", type=float)
    ap.add_argument("t1", type=float)
    ap.add_argument("out")
    ap.add_argument("--step", type=int, default=4)
    args = ap.parse_args()

    pose = json.loads(Path(args.pose_json).read_text())
    w, h, fps = pose["width"], pose["height"], float(pose["fps"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, cfg = load_model(device)
    cap = cv2.VideoCapture(args.video)
    times, body, keypoints = [], [], []
    first, last = int(round(args.t0 * fps)), min(len(pose["frames"]), int(round(args.t1 * fps)))
    for i in range(first, last, args.step):
        landmarks = pose["frames"][i]
        if not landmarks:
            continue
        cap.set(cv2.CAP_PROP_POS_MSEC, i / fps * 1000)
        ok, img = cap.read()
        if not ok:
            continue
        p = np.asarray(landmarks, dtype=float)[:, :2] * [w, h]
        (x0, y0), (x1, y1) = p.min(0), p.max(0)
        cx, cy, size = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.25  # the landmarks stop short
        box = np.array([[cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2]], dtype=np.float32)
        batch = torch.utils.data.default_collate([ViTDetDataset(cfg, img, box)[0]])
        batch = {k: v.float() if torch.is_tensor(v) and v.dtype == torch.float64 else v for k, v in batch.items()}
        with torch.no_grad():
            out = model(recursive_to(batch, device))
        rotations = out["pred_smpl_params"]["body_pose"][0].cpu().numpy()  # (23, 3, 3)
        # Keypoints come in the crop's coordinates (-0.5..0.5 of the box): back to the video's pixels.
        kp = out["pred_keypoints_2d"][0, :25].cpu().numpy() * float(batch["box_size"][0]) + batch["box_center"][0].numpy()
        times.append(i / fps)
        body.append(Rotation.from_matrix(rotations).as_rotvec())
        keypoints.append(kp)
        print(f"{i / fps:.2f}s", flush=True)
    tmp = Path(args.out).with_suffix(".partial.npz")
    np.savez_compressed(tmp, times=np.asarray(times), body_pose=np.asarray(body), keypoints=np.asarray(keypoints))
    tmp.replace(args.out)  # only a finished file appears under the real name
    print(f"Saved {len(times)} frames to {args.out}")


if __name__ == "__main__":
    main()
