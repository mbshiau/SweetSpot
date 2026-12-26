# Serve

AI-powered tennis technique analysis. Upload an ordinary phone recording of your serve and get a visual, clearly calibrated breakdown of your technique.

> **Status:** Early development. Phase 1 (video processing and pose estimation) is up next.

## What it does

Serve uses computer vision to track your body through a tennis video, find the phases of your stroke, measure key joint angles and turn those measurements into feedback you can understand.

Phone footage varies a lot in camera angle, distance and lighting, so Serve checks recording quality first. It runs only the analysis the footage can support and **reports how confident it is in each result** rather than presenting unreliable numbers as facts.

### Core features

- **Video upload and processing:** MP4 and MOV uploads, frame extraction and progress tracking.
- **Recording quality assessment:** classifies the camera angle (side, front, rear, oblique), checks player visibility and landmark confidence, and suggests how to record better footage.
- **Pose estimation:** a pretrained 2D pose model tracks body landmarks and draws a skeletal overlay on the video.
- **Serve analysis (MVP):** detects eight serve phases (stance, toss, trophy, racket drop, acceleration, contact, follow-through, recovery) and measures elbow angle, knee flexion, arm elevation and timing. Each measurement has a confidence level.
- **AI feedback:** an LLM turns the validated measurements into a few actionable observations, each tied to a video timestamp. The LLM never estimates biomechanics from raw video.
- **Professional comparison:** your serve is aligned with reference footage of pro players using Dynamic Time Warping. The comparison is illustrative, not a coaching standard.
- **Progress tracking:** compares measurements across sessions and shows which changes may come from different recording conditions.

## Tech stack

| Layer | Technologies |
| --- | --- |
| Frontend | React, TypeScript, Tailwind CSS, Recharts |
| Backend | Python, FastAPI, PostgreSQL, SQLAlchemy, Pydantic |
| Computer vision / ML | OpenCV, FFmpeg, MediaPipe or RTMPose, PyTorch, YOLO (optional), Dynamic Time Warping |
| AI | An LLM API, which turns structured analysis results into feedback |
| Infrastructure | Docker, background workers, object storage |

## Architecture

```
Video Upload
  → FastAPI
  → Video Processing Pipeline (async worker)
      → Frame Extraction
      → Player Detection
      → Pose Estimation
      → Stroke Phase Detection
      → Biomechanical Feature Extraction
      → Confidence Evaluation
      → AI Feedback Generation
  → PostgreSQL / Object Storage
  → React Dashboard
```

Videos are processed asynchronously, so no HTTP request stays open while a video is analyzed.

## Roadmap

- [ ] **Phase 1: Video processing and pose estimation.** Upload a serve and get back a video with tracked body landmarks.
- [ ] **Phase 2: Serve analysis.** Phase detection, joint angles, confidence scoring and a structured report.
- [ ] **Phase 3: Recording quality assessment.** Camera angle classification and recording recommendations.
- [ ] **Phase 4: AI feedback.** Natural-language observations with timestamps.
- [ ] **Phase 5: Professional comparison.** A reference library, DTW alignment and side-by-side views.
- [ ] **Phase 6: Progress tracking and more strokes.** Session history, then forehand and backhand analysis.

### Out of scope for the MVP

These are excluded: real-time match coaching, full-match analysis, full 3D reconstruction, accurate racket and ball tracking, injury prediction, universal technique scores, and training a custom pose model.

## Getting started

Setup instructions will be added once the frontend and backend scaffolding exists.

## A note on reference footage

Only process professional footage you have permission to use. Do not redistribute copyrighted match recordings.
