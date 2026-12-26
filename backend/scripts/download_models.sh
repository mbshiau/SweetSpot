#!/usr/bin/env bash
# Downloads the pretrained MediaPipe pose models used by the analysis pipeline.
# "heavy" (the default, ~30 MB) is the most accurate on hard poses such as the racket drop; "full" (~9 MB) is about
# three times faster. Pick one with SWEETSPOT_POSE_MODEL_PATH; see .env.example.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
for variant in heavy full; do
  file="models/pose_landmarker_${variant}.task"
  url="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_${variant}/float16/latest/pose_landmarker_${variant}.task"
  if [ -f "$file" ]; then
    echo "$file already exists"
  else
    curl -fL -o "$file" "$url"
    echo "Downloaded $file"
  fi
done
