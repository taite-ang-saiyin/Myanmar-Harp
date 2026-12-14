# Myanmar Harp String & Note Detection

An end-to-end computer vision and audio analysis system for transforming **Myanmar saung-gauk harp performances** into traceable string-touch events, strike decisions, annotated video, and note-oriented review data.

![System architecture](myanma-saung-main/public/system-architecture-transparent.png)

## Why This Project Stands Out

Traditional harp performance analysis is difficult because visual contact, string vibration, and audible onset do not always happen at exactly the same frame. This project approaches the problem as a full analysis pipeline rather than a single-model prediction:

- **Frontend review workspace** for upload, processing status, annotated playback, event timelines, and generated note slots.
- **FastAPI inference backend** for video upload, job tracking, cached responses, and generated artifacts.
- **Computer vision pipeline** using YOLO-style harp/string detection, OpenCV video processing, and MediaPipe hand landmarks.
- **Audio-informed decision layer** using onset and pitch evidence to support visual strike decisions.
- **Traceable outputs** including touch-event JSON, strike-event JSON, AV fusion results, debug reports, annotated video, and beat-aligned slot summaries.

## Architecture

The system is split into clear layers:

| Layer | Responsibility |
| --- | --- |
| React + Vite frontend | Upload videos, show progress, review annotated output, inspect event timelines |
| FastAPI backend | Accept uploads, manage jobs, serve predictions and generated files |
| Video touch extraction | Detect harp geometry, track hands, map fingertips to strings |
| Strike inference | Estimate whether visual contact caused string vibration |
| Audio inference | Align onset and pitch evidence with touch events |
| AV fusion | Merge visual and audio signals into final decisions |
| Data stores | Keep uploaded videos, annotated videos, JSON artifacts, and debug reports |

## Repository Layout

```text
.
|-- backend/                         # FastAPI app, prediction endpoints, post-processing
|-- configs/                         # Pipeline configuration
|-- hand-detection/                  # MediaPipe / RTMPose hand detection experiments
|-- harp_pose_v11m_prepped/          # Model package location; weights are ignored
|-- myanma-saung-main/               # React + Vite + Tailwind frontend
|-- saung_strike_video_farneback_rules/
|   |-- src/                         # Optical-flow vibration and rule engine modules
|   `-- tests/                       # Rule-engine tests
|-- scripts/                         # Offline analysis and visualization helpers
|-- src/                             # Shared audio, video, fusion, pipeline, and IO modules
|-- docker-compose.yml               # Backend/frontend local orchestration
`-- PIPELINE_DOCUMENTATION.md        # Deeper pipeline notes
```

## Features

- Upload MP4/MOV/WEBM performance clips.
- Run the full high-accuracy analysis profile on every upload.
- Detect string geometry and fingertip touch candidates.
- Infer struck strings using video motion and rule-based filtering.
- Fuse visual evidence with audio onset/pitch evidence.
- Generate annotated playback for review.
- Persist JSON artifacts for reproducibility and debugging.
- Display beat-aligned on/off slot summaries for note review.
- Keep expensive runs cacheable for repeat experiments.

## Tech Stack

| Area | Tools |
| --- | --- |
| Frontend | React, TypeScript, Vite, Tailwind CSS, lucide-react |
| API | FastAPI, Uvicorn, python-multipart |
| Vision | OpenCV, Ultralytics, MediaPipe |
| Audio | librosa, soundfile |
| Data | JSON/JSONL artifacts, cached prediction payloads |
| DevOps | Docker Compose, npm, Python requirements |

## Quick Start

### 1. Install dependencies

```bash
# Python backend dependencies
pip install -r requirements.txt
pip install -r backend/requirements.txt

# Frontend dependencies
cd myanma-saung-main
npm install
```

### 2. Restore model weights

Model weights are intentionally excluded from Git. Place the trained detector at:

```text
harp_pose_v11m_prepped/weights/best.pt
```

### 3. Start the backend

```bash
cd backend
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

### 4. Start the frontend

```bash
cd myanma-saung-main
npm run dev
```

Open:

```text
http://localhost:8080
```

## Audio attack timeline and tuning

The analyzer starts with the audio track and checks the nearby video and pitch for each detected attack. Attacks with an assigned string are included in the strike timeline, highlights, and note grid. Attacks without a reliable assignment appear as **String unknown** in the timeline and can still be reviewed at their audio timestamp.

The bundled tuning table is provisional. To use measured tuning, record one clean pluck per string, enter its measured frequency in the same format as `configs/saung_tuning.json`, and set `meta.calibrated` to `true` in your tuning file. Point `audio.tuning_table_path` in `configs/config.yaml` to that file. Calibrated pitch can identify a string when the hand is outside the frame. If the file includes note names, the analyzer also displays them.

## Run YOLO on a DGX Spark with Docker

The Spark runs the harp pose model on its GPU and returns bounding boxes and keypoints. Windows copies the compressed video track into one upload without re-encoding it. The Spark decodes the video for YOLO, and Windows verifies frame numbers, dimensions, rotation, and timestamps before applying the results. The frontend, hand tracking, vibration analysis, audio processing, and video rendering run on Windows. The original upload, audio, and annotated output are stored locally.

Use a trusted private network. Both machines need the same strong random token. The Spark endpoint uses HTTP, so use a protected network or encrypted tunnel when sending performance footage.

### On the DGX Spark

1. Copy this checkout and the trained harp weights to the Spark. Put the weights at `harp_pose_v11m_prepped/weights/best.pt` or set `SPARK_YOLO_WEIGHTS` to their location.
2. Copy `.env.yolo.example` to `.env.yolo.local`. Generate a token with `openssl rand -hex 32` and set `SPARK_YOLO_TOKEN` to that value. Set `SPARK_YOLO_BIND_HOST` to the Spark's private IP. If the network is shared, restrict worker access to the Windows computer.
3. With Docker Compose 2.30 or later and GPU container access enabled, run from the checkout.

```bash
docker compose --env-file .env.yolo.local -f docker-compose.spark.yml up --build -d --wait
docker compose --env-file .env.yolo.local -f docker-compose.spark.yml ps
```

The health check runs after the CUDA model loads. See [NVIDIA’s DGX Spark container instructions](https://build.nvidia.com/spark/multi-modal-inference/instructions) for the base image and GPU prerequisites.

### On the Windows computer

1. Start Docker Desktop in Linux container mode.
2. Copy `.env.yolo.example` to `.env.yolo.local`. Set `SPARK_YOLO_URL` to the Spark address, such as `http://192.168.1.50:8010`, and enter the same `SPARK_YOLO_TOKEN`.
3. From the checkout, start the local backend and frontend.

```powershell
docker compose --env-file .env.yolo.local up --build -d
```

Open the [local analyzer](http://localhost:5173) and upload a video. The job reports `yolo_runtime.transport = "video"` for the compressed path, along with bytes uploaded, frame alignment, and time spent copying the video track, waiting for the Spark, decoding on the Spark, and running YOLO. Use a fresh upload or check `cache_hit` when measuring timings.

`SPARK_YOLO_TRANSPORT=auto` uses compressed video with an updated worker and PNG batches with an older worker. Use `video` to require a compressed upload, or `frames` for a clip that cannot be copied or aligned across the two decoders. Rebuild the Spark container after updating its worker code.

To use the local CPU for YOLO, leave `SPARK_YOLO_URL` unset and use the weights in the checkout.

```bash
docker compose up --build
```

## Vercel Deployment

This repository includes a root `vercel.json` so Vercel can deploy the frontend from the `myanma-saung-main` subfolder while keeping the monorepo layout intact.

Recommended Vercel project settings:

| Setting | Value |
| --- | --- |
| Framework preset | Vite |
| Install command | `cd myanma-saung-main && npm ci` |
| Build command | `cd myanma-saung-main && npm run build` |
| Output directory | `myanma-saung-main/dist` |

Add this environment variable in Vercel if the analyzer should call a deployed backend:

```text
VITE_API_BASE_URL=https://your-fastapi-backend.example.com
```

The Vercel deployment is for the React frontend. The FastAPI inference backend uses OpenCV, MediaPipe, Ultralytics, model weights, and generated video artifacts, so it should be deployed separately on a Python-friendly host such as Render, Railway, Fly.io, a VPS, or a GPU/CPU server. Point `VITE_API_BASE_URL` to that backend URL.

If you choose `myanma-saung-main` as the Vercel Root Directory instead of the repository root, the frontend folder also contains its own `vercel.json` with equivalent Vite SPA settings.

## Important Git Notes

The repository intentionally ignores:

- `node_modules/`
- frontend `dist/`
- uploaded videos
- generated annotated videos
- backend caches and debug reports
- model weights such as `.pt`, `.pth`, `.onnx`
- experiment output folders

This keeps the repository lightweight, reviewable, and safe for GitHub.

## Verification Commands

```bash
# Frontend production build
cd myanma-saung-main
npm run build

# Backend health
curl http://127.0.0.1:8000/health

# Rule-engine tests, when dependencies are installed
pytest saung_strike_video_farneback_rules/tests
```

## Project Status

The current implementation supports local research workflows, visual/audio fusion experiments, annotated video review, and JSON artifact generation. The next natural improvements are model-weight release packaging, batch-evaluation dashboards, and a calibrated benchmark dataset for string-level accuracy reporting.

## Credits

Built as a Data Analysis and Management project focused on Myanmar harp string detection, audio-visual strike inference, and explainable note review.
