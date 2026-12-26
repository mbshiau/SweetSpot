#!/usr/bin/env bash
# Downloads the pretrained MediaPipe pose model used by the analysis pipeline.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
URL="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
if [ -f models/pose_landmarker_full.task ]; then
  echo "models/pose_landmarker_full.task already exists"
else
  curl -fL -o models/pose_landmarker_full.task "$URL"
  echo "Downloaded models/pose_landmarker_full.task"
fi
