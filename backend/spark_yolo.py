"""Container entry point for YOLO pose inference on the DGX Spark."""

from contextlib import asynccontextmanager
import hashlib
import os
from pathlib import Path
import secrets
import struct
from tempfile import TemporaryDirectory
from threading import Lock
import time
from typing import Annotated

import anyio
import cv2
from fastapi import FastAPI, HTTPException, Query, Request
import numpy as np
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
import torch
import ultralytics
from ultralytics import YOLO

from backend.remote_yolo import (
    MAX_BATCH_SIZE,
    MAX_FRAME_BYTES,
    MAX_FRAME_PIXELS,
    MAX_VIDEO_BYTES,
    POSE_ENDPOINT,
    PROTOCOL_VERSION,
    VIDEO_CONTAINERS,
    VIDEO_ENDPOINT,
)

DEVICE = "cuda:0"


def _load_worker():
    model_path = Path(os.getenv("SPARK_YOLO_MODEL_PATH", "/models/best.pt"))
    if not model_path.is_file():
        raise RuntimeError(f"Mount the harp pose weights at {model_path}.")
    if not torch.cuda.is_available():
        raise RuntimeError("Spark YOLO requires CUDA. Check Docker GPU access on the DGX Spark.")
    with model_path.open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    runtime = f"{PROTOCOL_VERSION}:{digest}:{ultralytics.__version__}:{torch.__version__}"
    model_id = hashlib.sha256(runtime.encode()).hexdigest()
    model = YOLO(str(model_path), task="pose").to(DEVICE)
    return model, model_id, torch.cuda.get_device_name(0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    token = os.getenv("SPARK_YOLO_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Set SPARK_YOLO_TOKEN before starting the worker.")
    app.state.authorization = f"Bearer {token}".encode()
    app.state.model, app.state.model_id, app.state.gpu_name = _load_worker()
    app.state.inference_lock = Lock()
    yield


app = FastAPI(title="Harp YOLO GPU Worker", lifespan=lifespan)


def _require_token(request: Request) -> None:
    supplied = request.headers.get("Authorization", "").encode()
    if not secrets.compare_digest(supplied, request.app.state.authorization):
        raise HTTPException(status_code=401, detail="Invalid Spark YOLO token.")


@app.get("/health")
def health(request: Request):
    _require_token(request)
    return {
        "status": "ready",
        "protocol_version": PROTOCOL_VERSION,
        "model_id": request.app.state.model_id,
        "device": DEVICE,
        "gpu_name": request.app.state.gpu_name,
        "max_batch_size": MAX_BATCH_SIZE,
        "video_upload": True,
    }


def _predict_frames(state, frames, imgsz: int, conf: float):
    with state.inference_lock:
        start = time.perf_counter()
        results = state.model.predict(
            source=frames, task="pose", imgsz=imgsz, conf=conf, device=DEVICE, half=False, verbose=False
        )
        predictions = [
            {
                "boxes": [] if result.boxes is None else result.boxes.data.cpu().tolist(),
                "keypoints": [] if result.keypoints is None else result.keypoints.data.cpu().tolist(),
            }
            for result in results
        ]
        inference_sec = time.perf_counter() - start
    if len(predictions) != len(frames):
        raise RuntimeError("YOLO did not return a pose result for every input frame.")
    return predictions, inference_sec


def _infer(state, images: list[bytes], imgsz: int, conf: float) -> dict:
    frames = []
    for image in images:
        if len(image) < 24 or image[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
            raise HTTPException(status_code=422, detail="A frame is not a valid PNG.")
        width, height = struct.unpack(">II", image[16:24])
        if not width or not height or width * height > MAX_FRAME_PIXELS:
            raise HTTPException(status_code=413, detail="A frame exceeds the Spark YOLO pixel limit.")
        frame = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=422, detail="Could not decode a frame.")
        frames.append(frame)

    predictions, inference_sec = _predict_frames(state, frames, imgsz, conf)
    return {"model_id": state.model_id, "predictions": predictions, "inference_sec": inference_sec}


@app.post(POSE_ENDPOINT)
async def predict(
    request: Request, imgsz: Annotated[int, Query(ge=32, le=1920)], conf: Annotated[float, Query(ge=0, le=1)]
):
    _require_token(request)
    async with request.form(max_files=MAX_BATCH_SIZE, max_fields=0) as form:
        images = []
        for name, file in form.multi_items():
            if name != "frames" or not isinstance(file, UploadFile):
                raise HTTPException(status_code=422, detail="Upload PNG files in the frames field.")
            if file.size is not None and file.size > MAX_FRAME_BYTES:
                raise HTTPException(status_code=413, detail="A PNG exceeds the Spark YOLO upload limit.")
            images.append(await file.read(MAX_FRAME_BYTES + 1))
        if not images:
            raise HTTPException(status_code=422, detail="At least one frame is required.")
    return await run_in_threadpool(_infer, request.app.state, images, imgsz, conf)


def _infer_video(state, video_path: Path, imgsz: int, conf: float, batch_size: int, stride: int) -> dict:
    capture = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise HTTPException(status_code=422, detail="Spark could not open the compressed video.")
        orientation = capture.get(cv2.CAP_PROP_ORIENTATION_META)
        decoded = []
        frames = []
        indices = []
        inference_sec = 0.0
        decode_sec = 0.0

        def flush():
            poses, elapsed = _predict_frames(state, frames, imgsz, conf)
            for index, pose in zip(indices, poses, strict=True):
                decoded[index]["pose"] = pose
            frames.clear()
            indices.clear()
            return elapsed

        while True:
            read_start = time.perf_counter()
            ok, frame = capture.read()
            timestamp_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
            decode_sec += time.perf_counter() - read_start
            if not ok:
                break
            height, width = frame.shape[:2]
            if width * height > MAX_FRAME_PIXELS:
                raise HTTPException(status_code=413, detail="A frame exceeds the Spark YOLO pixel limit.")
            index = len(decoded)
            decoded.append({"frame_index": index, "timestamp_ms": timestamp_ms, "size": [width, height], "pose": None})
            if index % stride == 0:
                frames.append(frame)
                indices.append(index)
                if len(frames) == batch_size:
                    inference_sec += flush()
        if frames:
            inference_sec += flush()
        if not decoded:
            raise HTTPException(status_code=422, detail="Spark could not decode any video frames.")
        return {
            "model_id": state.model_id,
            "predictions": decoded,
            "orientation_degrees": orientation,
            "decode_sec": decode_sec,
            "inference_sec": inference_sec,
        }
    finally:
        capture.release()


@app.post(VIDEO_ENDPOINT)
async def predict_video(
    request: Request,
    container: str,
    imgsz: Annotated[int, Query(ge=32, le=1920)],
    conf: Annotated[float, Query(ge=0, le=1)],
    batch_size: Annotated[int, Query(ge=1, le=MAX_BATCH_SIZE)],
    stride: Annotated[int, Query(ge=1)] = 1,
):
    _require_token(request)
    suffix = f".{container}"
    if suffix not in VIDEO_CONTAINERS:
        raise HTTPException(status_code=422, detail="Spark does not support this video container.")
    with TemporaryDirectory(prefix="harp-spark-") as directory:
        video = Path(directory) / f"frames{suffix}"
        size = 0
        async with await anyio.open_file(video, "wb") as output:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    raise HTTPException(status_code=413, detail="The Spark video upload exceeds 512 MiB.")
                await output.write(chunk)
        if size == 0:
            raise HTTPException(status_code=422, detail="The Spark video upload is empty.")
        return await run_in_threadpool(_infer_video, request.app.state, video, imgsz, conf, batch_size, stride)
