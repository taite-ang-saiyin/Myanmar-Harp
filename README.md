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
|-- saung-showcase/                  # Independent two-faculty exhibition website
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

### Standalone Saung Showcase

The [Saung Showcase](http://127.0.0.1:8081/) presents both faculty projects on its own website. Run `./launch-local.ps1 -Showcase -Open` from PowerShell to start both websites and the analyzer backend. The Computer Science section includes a frame comparison, a walkthrough of the interface, team credits and a link to [the Myanmar Harp homepage](http://127.0.0.1:8080/). The other faculty’s website field remains blank.

To run only the showcase, use `npm start --prefix saung-showcase`. It has its own assets, requires no build and can be hosted separately. See the [showcase guide](saung-showcase/README.md) for both destination settings.

### Windows local analyzer

From the repository root, start or relaunch the configured app in PowerShell with `.\launch-local.ps1 -Open`. This opens [the analyzer](http://127.0.0.1:8080/analyzer) and starts any missing services on the local machine. Running services are reused. The launcher gives the backend access to the sibling `..\Dataset` folder if present. Startup logs are in `.run-logs\`.

The launcher uses the repository's `.venv` if Uvicorn is installed there, then checks for the existing `harp_yolo` environment under `$HOME\anaconda3\envs`. The Dataset tab lists the readable recordings in the folder. Select a recording, drag the start time for a five-second test, or choose Full recording. Click Analyze video. The backend prepares a temporary copy at up to 1280 × 720 and 60 fps, and keeps the original untouched. Results are cached locally. Use Upload video for other files at their original resolution.

On a fresh checkout, install Python 3.11 and Node.js, then put the trained model at `harp_pose_v11m_prepped\weights\best.pt`. For an NVIDIA GPU with a CUDA 12.8 compatible driver, run these commands once in PowerShell before launching.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
npm ci --prefix myanma-saung-main
```

For CPU-only installation, replace `cu128` with `cpu`. To reuse another prepared environment, run `.\launch-local.ps1 -Python 'C:\path to environment\python.exe' -Open`.

### Manual setup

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

The Windows analyzer uses local CPU MediaPipe by default. To try Spark hand tracking, rebuild both containers and set `SPARK_HAND_TRACKING=1` in the Windows environment file. The Spark image includes the MediaPipe hand model and sends frame-aligned landmarks in the same compressed video request as YOLO. The local tracker uses separate harp crops on frames where Spark cannot distinguish both hands. Older workers and frame uploads use local hand tracking. The prediction result shows the hand tracking device and the Spark hand inference time when applicable.

`SPARK_YOLO_TRANSPORT=auto` uses compressed video with an updated worker and PNG batches with an older worker. Use `video` to require a compressed upload, or `frames` for a clip that cannot be copied or aligned across the two decoders. Rebuild the Spark container after updating its worker code.

To use the local CPU for YOLO, leave `SPARK_YOLO_URL` unset and use the weights in the checkout.

```bash
docker compose up --build
```

## Compare thin-string motion on the CPU

Upload a video through the local UI with strike analysis enabled. The backend writes the right-hand decisions and per-frame string geometry to `backend/touch_events/best/`. Pass those exports and the original video to the offline comparison. The four `--body-roi` values are the source-pixel x, y, width and height of a textured part of the harp body that stays clear of the player's hands.

```powershell
$id = "YOUR_UPLOAD_ID"
$rootPath = (Resolve-Path -LiteralPath ".").Path
docker run --rm -v "${rootPath}:/work" -w /work --entrypoint python myanmar-harp-backend:latest scripts/compare_string_motion.py "backend/uploads/$id.mp4" "backend/touch_events/best/${id}_right_decision_events.json" "backend/touch_events/best/${id}_strings_by_frame.jsonl" --body-roi 280 409 320 46
```

The example rectangle is for `saung_video_part005.mp4`. The script writes `comparison.png` and `comparison.json` to `outputs/string-motion/`. The plots show the Farnebäck vibration score and the centerline's signed displacement in pixels. Missing centerline readings indicate insufficient evidence in that frame. The saved Farnebäck labels are used for agreement counts. Use `--labels` with a CSV of manually verified `event_index,plucked_string` pairs to score accuracy. Use string ID `0` for a verified touch without a pluck and omit ambiguous events.

Add `--include-phase --output outputs/string-motion/phase` to compare local phase and centerline on the same stabilized sections and contact windows. Render their selected strings in cyan and magenta with the comparison JSON.

```powershell
docker run --rm -v "${rootPath}:/work" -w /work --entrypoint python myanmar-harp-backend:latest scripts/annotate_string_motion_comparison.py "backend/uploads/$id.mp4" outputs/string-motion/phase/comparison.json "backend/touch_events/best/${id}_right_decision_events.json" "backend/touch_events/best/${id}_strings_by_frame.jsonl" outputs/string-motion/phase/centerline_vs_phase.mp4 --with-phase
```

For 1D template matching, use `--include-template` for the comparison and `--with-template` for the side-by-side video. Both trackers use the same stabilized samples and motion decision rules. To benchmark against known simulated plucks, stationary strings and held deflections, run `python scripts/benchmark_string_profiles.py outputs/string-motion/synthetic_benchmark.json` in the same backend environment.

Use `--include-steger` and `--with-steger` to compare Steger ridge localization along the known string normal. Use `--challenger steger` with the synthetic benchmark. For footage with a moving camera, `--local-geometry` anchors both trackers to the registered string endpoints just before each touch, and `--body-roi-from FRAME X Y W H` changes the stabilization region from the specified frame onward.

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
