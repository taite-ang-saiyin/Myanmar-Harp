"""Client for the optional DGX Spark YOLO pose service."""

from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING

import requests

if TYPE_CHECKING:
    from ultralytics.engine.results import Results

PROTOCOL_VERSION = 1
POSE_ENDPOINT = "/v1/yolo/pose"
VIDEO_ENDPOINT = "/v1/yolo/video"
MAX_BATCH_SIZE = 8
MAX_FRAME_BYTES = 32 * 1024 * 1024
MAX_FRAME_PIXELS = 12_000_000
MAX_VIDEO_BYTES = 512 * 1024 * 1024
VIDEO_CONTAINERS = {".mov", ".mp4", ".avi", ".mkv", ".webm"}
FRAME_TIME_TOLERANCE_MS = 3.0


class RemoteYoloError(RuntimeError):
    pass


def remote_yolo_enabled() -> bool:
    return bool(os.getenv("SPARK_YOLO_URL", "").strip())


def spark_hand_tracking_enabled() -> bool:
    return os.getenv("SPARK_HAND_TRACKING", "0").strip().lower() in {"1", "true", "yes", "on"}


def _request(method: str, path: str, *, read_timeout: int = 120, headers: dict | None = None, **kwargs) -> dict:
    base_url = os.getenv("SPARK_YOLO_URL", "").strip().rstrip("/")
    token = os.getenv("SPARK_YOLO_TOKEN", "").strip()
    if not token:
        raise RemoteYoloError("Set SPARK_YOLO_TOKEN on the local backend and DGX Spark.")
    try:
        response = requests.request(
            method,
            f"{base_url}{path}",
            headers={**(headers or {}), "Authorization": f"Bearer {token}"},
            timeout=(3, read_timeout),
            allow_redirects=False,
            **kwargs,
        )
    except requests.RequestException as exc:
        raise RemoteYoloError(f"Could not reach the Spark YOLO service at {base_url}.") from exc

    if response.status_code != 200:
        message = f"Spark YOLO returned HTTP {response.status_code}."
        if response.status_code == 401:
            message += " Check that SPARK_YOLO_TOKEN matches on both machines."
        elif path == VIDEO_ENDPOINT and response.status_code in (413, 422):
            try:
                detail = response.json().get("detail")
            except (AttributeError, ValueError):
                detail = None
            if isinstance(detail, str):
                message += f" {detail}"
        raise RemoteYoloError(message)
    try:
        data = response.json()
    except ValueError as exc:
        raise RemoteYoloError("Spark YOLO returned invalid JSON.") from exc
    if not isinstance(data, dict):
        raise RemoteYoloError("Spark YOLO returned an unexpected response.")
    return data


def read_remote_yolo_health() -> dict:
    health = _request("GET", "/health", read_timeout=10)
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


def remote_yolo_transport(health: dict) -> str:
    transport = os.getenv("SPARK_YOLO_TRANSPORT", "auto").strip().lower() or "auto"
    if transport not in {"auto", "video", "frames"}:
        raise RemoteYoloError("Set SPARK_YOLO_TRANSPORT to auto, video, or frames.")
    supports_video = health.get("video_upload") is True
    if transport == "video" and not supports_video:
        raise RemoteYoloError("Update the Spark YOLO container to enable compressed video uploads.")
    if transport == "auto":
        return "video" if supports_video else "frames"
    return transport


def remote_hand_model_id(health: dict, transport: str) -> str | None:
    model_id = health.get("hand_model_id")
    return model_id if transport == "video" and isinstance(model_id, str) and model_id else None


def _read_hand_landmarks(hands: object) -> list[dict]:
    if not isinstance(hands, list) or len(hands) > 2:
        raise RemoteYoloError("Spark returned an invalid list of hands for a video frame.")
    for hand in hands:
        if not isinstance(hand, dict) or hand.get("label") not in ("left", "right", "unknown"):
            raise RemoteYoloError("Spark returned invalid handedness data.")
        score = hand.get("score")
        points = hand.get("landmarks")
        if not isinstance(score, (int, float)) or not 0 <= score <= 1:
            raise RemoteYoloError("Spark returned an invalid hand confidence.")
        if not isinstance(points, list) or len(points) != 21 or any(
            not isinstance(point, list) or len(point) != 2
            or any(not isinstance(value, (int, float)) or not -math.inf < value < math.inf for value in point)
            for point in points
        ):
            raise RemoteYoloError("Spark returned invalid hand landmarks.")
    return hands


def _pose_result(frame, prediction: dict) -> Results:
    import numpy as np
    import torch
    from ultralytics.engine.results import Results

    try:
        boxes = np.asarray(prediction["boxes"], dtype=np.float32).reshape(-1, 6)
        keypoints = None
        if len(boxes):
            points = np.asarray(prediction["keypoints"], dtype=np.float32)
            if (
                points.ndim != 3
                or points.shape[0] != len(boxes)
                or points.shape[2] not in (2, 3)
                or not np.isfinite(points).all()
                or not np.isfinite(boxes).all()
            ):
                raise ValueError("Invalid pose dimensions or coordinates")
            keypoints = torch.from_numpy(points)
        return Results(frame, path="", names={0: "harp"}, boxes=torch.from_numpy(boxes), keypoints=keypoints)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise RemoteYoloError("Spark YOLO returned invalid pose data.") from exc


class RemoteYolo:
    def __init__(self, batch_size: int):
        health = read_remote_yolo_health()
        transport = remote_yolo_transport(health)
        self.hand_model_id = remote_hand_model_id(health, transport)
        self.runtime = {
            "provider": "remote",
            "requested_device": "spark",
            "device": health["device"],
            "cuda_available": True,
            "gpu_name": health.get("gpu_name"),
            "model_id": health["model_id"],
            "transport": transport,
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
        predictions = self._read_predictions(data)
        if len(predictions) != len(frames):
            raise RemoteYoloError("Spark YOLO returned a different number of predictions than frames.")
        return [_pose_result(frame, pose) for frame, pose in zip(frames, predictions, strict=True)]

    def _read_predictions(self, data: dict) -> list:
        if data.get("model_id") != self.runtime["model_id"]:
            raise RemoteYoloError("Spark YOLO changed models during processing. Retry this upload.")
        predictions = data.get("predictions")
        inference_sec = data.get("inference_sec")
        if not isinstance(predictions, list) or not isinstance(inference_sec, (int, float)):
            raise RemoteYoloError("Spark YOLO returned invalid predictions or timings.")
        self.runtime["remote_inference_sec"] += inference_sec
        return predictions

    def video_results(self, source: Path, capture, *, imgsz: int, conf: float, stride: int, hands: bool = False):
        import cv2

        request_start = time.perf_counter()
        file_size = source.stat().st_size
        if file_size > MAX_VIDEO_BYTES:
            raise RemoteYoloError("The compressed video exceeds 512 MiB. Use the Spark frames transport for this clip.")
        params = {
            "container": source.suffix.lower().lstrip("."),
            "imgsz": imgsz,
            "conf": conf,
            "batch_size": self.runtime["batch_size"],
            "stride": stride,
        }
        if hands:
            if self.hand_model_id is None:
                raise RemoteYoloError("Spark GPU hand tracking is unavailable.")
            params["hands"] = "true"
        with source.open("rb") as body:
            data = _request(
                "POST",
                VIDEO_ENDPOINT,
                data=body,
                headers={"Content-Type": "application/octet-stream"},
                params=params,
                read_timeout=600,
            )
        self.runtime["remote_request_sec"] += time.perf_counter() - request_start
        self.runtime["remote_requests"] += 1
        self.runtime["remote_upload_bytes"] += file_size
        poses = self._read_predictions(data)
        if hands:
            if data.get("hand_model_id") != self.hand_model_id:
                raise RemoteYoloError("Spark changed hand models during processing. Retry this upload.")
            hand_time = data.get("hand_inference_sec")
            if not isinstance(hand_time, (int, float)) or not 0 <= hand_time < math.inf:
                raise RemoteYoloError("Spark returned an invalid hand inference time.")
            self.runtime["hand_model_id"] = self.hand_model_id
            self.runtime["hand_inference_sec"] = hand_time
        orientation = capture.get(cv2.CAP_PROP_ORIENTATION_META)
        if data.get("orientation_degrees") != orientation:
            raise RemoteYoloError("The Spark and Windows video rotations differ. Use the Spark frames transport for this clip.")
        self.runtime["remote_decode_sec"] = data.get("decode_sec")
        self.runtime["video_frames_aligned"] = 0
        self.runtime["video_max_timestamp_error_ms"] = 0.0

        local_start = 0.0
        remote_start = 0.0
        last_local_time = 0.0
        for index, item in enumerate(poses):
            ok, frame = capture.read()
            if not ok:
                raise RemoteYoloError(f"Spark returned more frames than Windows could decode (first extra frame {index}).")
            if not isinstance(item, dict):
                raise RemoteYoloError("Spark YOLO returned invalid frame metadata.")
            height, width = frame.shape[:2]
            local_time = capture.get(cv2.CAP_PROP_POS_MSEC)
            remote_time = item.get("timestamp_ms")
            if (
                item.get("frame_index") != index
                or item.get("size") != [width, height]
                or not isinstance(remote_time, (int, float))
                or not math.isfinite(remote_time)
                or not math.isfinite(local_time)
            ):
                raise RemoteYoloError(f"Spark and Windows frame metadata differ at frame {index}. Use the Spark frames transport for this clip.")
            if index == 0:
                local_start, remote_start = local_time, remote_time
            error_ms = abs((local_time - local_start) - (remote_time - remote_start))
            if error_ms > FRAME_TIME_TOLERANCE_MS:
                raise RemoteYoloError(
                    f"Spark and Windows frame timestamps differ by {error_ms:.2f} ms at frame {index}. "
                    "Use the Spark frames transport for this clip."
                )
            last_local_time = local_time
            self.runtime["video_frames_aligned"] += 1
            self.runtime["video_max_timestamp_error_ms"] = max(self.runtime["video_max_timestamp_error_ms"], error_ms)
            pose = item.get("pose")
            if (pose is None) != (index % stride != 0):
                raise RemoteYoloError(f"Spark YOLO did not return the expected pose result for frame {index}.")
            result = None if pose is None else _pose_result(frame, pose)
            if hands:
                yield frame, result, _read_hand_landmarks(item.get("hands"))
            else:
                yield frame, result
        if capture.read()[0]:
            raise RemoteYoloError("Spark returned fewer frames than Windows decoded. Use the Spark frames transport for this clip.")
        if len(poses) > 1 and last_local_time <= local_start:
            raise RemoteYoloError("Windows could not verify frame timestamps. Use the Spark frames transport for this clip.")
