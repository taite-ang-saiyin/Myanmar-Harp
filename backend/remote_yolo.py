"""Client for the optional DGX Spark YOLO pose service."""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING

import requests

if TYPE_CHECKING:
    from ultralytics.engine.results import Results

PROTOCOL_VERSION = 1
POSE_ENDPOINT = "/v1/yolo/pose"
MAX_BATCH_SIZE = 8
MAX_FRAME_BYTES = 32 * 1024 * 1024
MAX_FRAME_PIXELS = 12_000_000


class RemoteYoloError(RuntimeError):
    pass


def remote_yolo_enabled() -> bool:
    return bool(os.getenv("SPARK_YOLO_URL", "").strip())


def _request(method: str, path: str, **kwargs) -> dict:
    base_url = os.getenv("SPARK_YOLO_URL", "").strip().rstrip("/")
    token = os.getenv("SPARK_YOLO_TOKEN", "").strip()
    if not token:
        raise RemoteYoloError("Set SPARK_YOLO_TOKEN on the local backend and DGX Spark.")
    try:
        response = requests.request(
            method,
            f"{base_url}{path}",
            headers={"Authorization": f"Bearer {token}"},
            timeout=(3, 10 if method == "GET" else 120),
            allow_redirects=False,
            **kwargs,
        )
    except requests.RequestException as exc:
        raise RemoteYoloError(f"Could not reach the Spark YOLO service at {base_url}.") from exc

    if response.status_code != 200:
        message = f"Spark YOLO returned HTTP {response.status_code}."
        if response.status_code == 401:
            message += " Check that SPARK_YOLO_TOKEN matches on both machines."
        raise RemoteYoloError(message)
    try:
        data = response.json()
    except ValueError as exc:
        raise RemoteYoloError("Spark YOLO returned invalid JSON.") from exc
    if not isinstance(data, dict):
        raise RemoteYoloError("Spark YOLO returned an unexpected response.")
    return data


def read_remote_yolo_health() -> dict:
    health = _request("GET", "/health")
    if (
        health.get("protocol_version") != PROTOCOL_VERSION
        or health.get("status") != "ready"
        or health.get("device") != "cuda:0"
        or not isinstance(health.get("model_id"), str)
        or not health["model_id"]
        or health.get("max_batch_size") != MAX_BATCH_SIZE
    ):
        raise RemoteYoloError("Spark YOLO is not ready on CUDA or uses a different protocol version.")
    return health


class RemoteYolo:
    def __init__(self, batch_size: int):
        health = read_remote_yolo_health()
        self.runtime = {
            "provider": "remote",
            "requested_device": "spark",
            "device": health["device"],
            "cuda_available": True,
            "gpu_name": health.get("gpu_name"),
            "model_id": health["model_id"],
            "half": False,
            "batch_size": min(batch_size, MAX_BATCH_SIZE),
            "remote_requests": 0,
            "remote_upload_bytes": 0,
            "remote_encode_sec": 0.0,
            "remote_request_sec": 0.0,
            "remote_inference_sec": 0.0,
        }

    def predict(self, *, source, imgsz: int, conf: float, **_kwargs) -> list[Results]:
        import cv2
        import numpy as np
        import torch
        from ultralytics.engine.results import Results

        frames = source if isinstance(source, list) else [source]
        encode_start = time.perf_counter()
        files = []
        for index, frame in enumerate(frames):
            ok, png = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok or png.nbytes > MAX_FRAME_BYTES:
                raise RemoteYoloError("Could not encode a frame within the Spark YOLO upload limit.")
            files.append(("frames", (f"{index}.png", png.tobytes(), "image/png")))
        self.runtime["remote_encode_sec"] += time.perf_counter() - encode_start

        request_start = time.perf_counter()
        data = _request("POST", POSE_ENDPOINT, files=files, params={"imgsz": imgsz, "conf": conf})
        self.runtime["remote_request_sec"] += time.perf_counter() - request_start
        self.runtime["remote_requests"] += 1
        self.runtime["remote_upload_bytes"] += sum(len(file[1][1]) for file in files)
        if data.get("model_id") != self.runtime["model_id"]:
            raise RemoteYoloError("Spark YOLO changed models during processing. Retry this upload.")

        predictions = data.get("predictions")
        if not isinstance(predictions, list) or len(predictions) != len(frames):
            raise RemoteYoloError("Spark YOLO returned a different number of predictions than frames.")
        try:
            self.runtime["remote_inference_sec"] += float(data["inference_sec"])
            results = []
            for frame, prediction in zip(frames, predictions, strict=True):
                boxes = np.asarray(prediction["boxes"], dtype=np.float32).reshape(-1, 6)
                raw_keypoints = prediction["keypoints"]
                keypoints = None
                if len(boxes):
                    keypoints = np.asarray(raw_keypoints, dtype=np.float32)
                    if (
                        keypoints.ndim != 3
                        or keypoints.shape[0] != len(boxes)
                        or keypoints.shape[2] not in (2, 3)
                        or not np.isfinite(keypoints).all()
                        or not np.isfinite(boxes).all()
                    ):
                        raise ValueError("Invalid pose dimensions or coordinates")
                    keypoints = torch.from_numpy(keypoints)
                results.append(
                    Results(frame, path="", names={0: "harp"}, boxes=torch.from_numpy(boxes), keypoints=keypoints)
                )
            return results
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise RemoteYoloError("Spark YOLO returned invalid pose data.") from exc
