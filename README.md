# SweetSpot

AI-powered tennis technique analysis. Upload an ordinary phone recording of your serve and get a visual, clearly calibrated breakdown of your technique.

> **Status:** Early development. Phases 1 and 2 (video processing, pose estimation and serve analysis) are built, along with a first version of the recording quality check from Phase 3.

## What it does

SweetSpot uses computer vision to track your body through a tennis video, find the phases of your stroke, measure key joint angles and turn those measurements into feedback you can understand.

Phone footage varies a lot in camera angle, distance and lighting, so SweetSpot checks recording quality first. It runs only the analysis the footage can support and **reports how confident it is in each result** rather than presenting unreliable numbers as facts.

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

- [x] **Phase 1: Video processing and pose estimation.** Upload a serve and get back a video with tracked body landmarks.
- [x] **Phase 2: Serve analysis.** Phase detection, joint angles, confidence scoring and a structured report.
- [ ] **Phase 3: Recording quality assessment.** Camera angle classification and recording recommendations. *(A heuristic first version is in place; it needs tuning on real footage.)*
- [ ] **Phase 4: AI feedback.** Natural-language observations with timestamps.
- [ ] **Phase 5: Professional comparison.** A reference library, DTW alignment and side-by-side views.
- [ ] **Phase 6: Progress tracking and more strokes.** Session history, then forehand and backhand analysis.

### Out of scope for the MVP

These are excluded: real-time match coaching, full-match analysis, full 3D reconstruction, accurate racket and ball tracking, injury prediction, universal technique scores, and training a custom pose model.

## Getting started

### Requirements

- Python 3.11 or newer
- Node.js 20 or newer
- FFmpeg (`brew install ffmpeg` on macOS)

### Backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
./scripts/download_models.sh        # downloads the pretrained MediaPipe pose models (~40 MB)
uvicorn app.main:app --reload
```

The API runs at http://localhost:8000 (interactive docs at `/docs`). By default it stores data in
`backend/data/` with a SQLite database. To use PostgreSQL, set `SWEETSPOT_DATABASE_URL`; see `backend/.env.example`.

Run the tests with `pytest` from `backend/`. They use a synthetic serve, so no real footage or pose model is needed.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The dev server forwards `/api` requests to the backend on port 8000.

### Docker (API and PostgreSQL)

```bash
docker compose up --build
```

This starts the API on port 8000 with PostgreSQL. Run the frontend with `npm run dev` as above.

## Project structure

```
backend/
  app/
    main.py            FastAPI app
    api/routes.py      Upload, analysis, video and pose endpoints
    worker.py          Background analysis jobs
    pipeline/
      video.py         FFmpeg probing, normalization, frame reading and writing
      pose.py          MediaPipe pose estimation and keypoint smoothing
      quality.py       Camera angle and recording quality assessment
      serve.py         Serve detection, phases and measurements with confidence
      overlay.py       Skeleton drawing for the annotated video
      runner.py        Runs the whole pipeline for one video
  tests/               Unit and API tests with a synthetic serve
frontend/
  src/pages/           Landing, Dashboard, Upload and Analysis pages
  src/components/      Video player with skeleton overlay, analysis panels
```

## A note on reference footage

Only process professional footage you have permission to use. Do not redistribute copyrighted match recordings.
