from pathlib import Path

import numpy as np
import pytest
import requests

from backend.remote_yolo import MAX_BATCH_SIZE, RemoteYolo, RemoteYoloError


@pytest.fixture
def spark(monkeypatch):
    import torch
    from fastapi.testclient import TestClient
    from ultralytics.engine.results import Results

    from backend import spark_yolo

    class PoseModel:
        def predict(self, *, source, **kwargs):
            assert kwargs["device"] == "cuda:0"
            assert kwargs["half"] is False
            results = []
            for frame in source:
                x = int(frame[0, 0, 0])
                if x:
                    boxes = torch.tensor([[x, 1, x + 2, 12, 0.9, 0]])
                    keypoints = torch.tensor([[[x, 3, 0.8]]])
                else:
                    boxes, keypoints = None, None
                results.append(Results(frame, path="", names={0: "harp"}, boxes=boxes, keypoints=keypoints))
            return results

    monkeypatch.setenv("SPARK_YOLO_URL", "http://spark.test")
    monkeypatch.setenv("SPARK_YOLO_TOKEN", "test-token")
    monkeypatch.setenv("SPARK_YOLO_TRANSPORT", "auto")
    monkeypatch.setattr(spark_yolo, "_load_worker", lambda: (PoseModel(), "test-model", "Test GPU"))
    with TestClient(spark_yolo.app) as worker:
        def send(method, url, *, timeout, allow_redirects, **kwargs):
            if hasattr(kwargs.get("data"), "read"):
                kwargs["content"] = kwargs.pop("data").read()
            return worker.request(method, url, follow_redirects=allow_redirects, **kwargs)

        monkeypatch.setattr(requests, "request", send)
        yield worker


def test_remote_inference_preserves_frame_order_and_pixel_coordinates(spark):
    detector = RemoteYolo(batch_size=MAX_BATCH_SIZE + 1)
    frames = [np.full((19, 23, 3), value, dtype=np.uint8) for value in (9, 0, 4)]
    first, empty, last = detector.predict(source=frames, imgsz=960, conf=0.25)

    assert first.orig_img is frames[0]
    assert first.boxes.xyxy.tolist() == [[9, 1, 11, 12]]
    assert first.keypoints.xy.tolist() == [[[9, 3]]]
    assert first.keypoints.conf.item() == pytest.approx(0.8)
    assert len(empty.boxes) == 0 and empty.keypoints is None
    assert last.keypoints.xy.tolist() == [[[4, 3]]]
    assert detector.runtime["batch_size"] == MAX_BATCH_SIZE
    assert detector.runtime["remote_requests"] == 1
    assert detector.runtime["remote_upload_bytes"] > 0


def test_remote_worker_rejects_bad_token_and_payload(spark, monkeypatch):
    bad_frame = {"frames": ("0.png", b"invalid", "image/png")}
    url = "/v1/yolo/pose?imgsz=960&conf=0.25"
    assert spark.post(url, files=bad_frame).status_code == 401
    assert spark.post(url, files=bad_frame, headers={"Authorization": "Bearer test-token"}).status_code == 422

    monkeypatch.setenv("SPARK_YOLO_TOKEN", "different-token")
    with pytest.raises(RemoteYoloError, match="HTTP 401"):
        RemoteYolo(batch_size=4)


def test_worker_requires_cuda(monkeypatch):
    from backend import spark_yolo

    monkeypatch.setenv("SPARK_YOLO_MODEL_PATH", str(Path(__file__).resolve()))
    monkeypatch.setattr(spark_yolo.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        spark_yolo._load_worker()


@pytest.fixture
def video_clip(tmp_path):
    import cv2

    clip = tmp_path / "poses.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 25, (32, 24))
    if not writer.isOpened():
        pytest.skip("OpenCV could not open an MJPG video writer")
    try:
        for value in (10, 20, 30, 40, 50):
            writer.write(np.full((24, 32, 3), value, dtype=np.uint8))
    finally:
        writer.release()
    return clip


def test_compressed_upload_returns_aligned_poses_in_one_request(spark, video_clip):
    import cv2

    detector = RemoteYolo(batch_size=2)
    capture = cv2.VideoCapture(str(video_clip))
    try:
        frames = list(detector.video_results(video_clip, capture, imgsz=960, conf=0.25, stride=2))
    finally:
        capture.release()
    assert len(frames) == 5
    for index, (frame, pose) in enumerate(frames):
        if index % 2:
            assert pose is None
        else:
            assert pose.orig_img is frame
            assert pose.keypoints.xy.tolist() == [[[int(frame[0, 0, 0]), 3]]]
    assert detector.runtime["transport"] == "video"
    assert detector.runtime["remote_requests"] == 1
    assert detector.runtime["remote_upload_bytes"] == video_clip.stat().st_size
    assert detector.runtime["video_frames_aligned"] == 5
    assert detector.runtime["video_max_timestamp_error_ms"] == 0


def test_compressed_upload_rejects_mismatched_timestamps(spark, video_clip, monkeypatch):
    import cv2

    from backend import spark_yolo

    original = spark_yolo._infer_video

    def shifted(*args):
        result = original(*args)
        result["predictions"][2]["timestamp_ms"] += 15
        return result

    monkeypatch.setattr(spark_yolo, "_infer_video", shifted)
    capture = cv2.VideoCapture(str(video_clip))
    try:
        with pytest.raises(RemoteYoloError, match="timestamps differ by 15.00 ms at frame 2"):
            list(RemoteYolo(batch_size=4).video_results(video_clip, capture, imgsz=960, conf=0.25, stride=1))
    finally:
        capture.release()


def test_compressed_upload_enforces_authentication_and_size(spark, monkeypatch):
    from backend import spark_yolo

    monkeypatch.setattr(spark_yolo, "MAX_VIDEO_BYTES", 4)
    url = "/v1/yolo/video?container=mov&imgsz=960&conf=0.25&batch_size=4"
    assert spark.post(url, content=b"12345").status_code == 401
    auth = {"Authorization": "Bearer test-token"}
    assert spark.post(url, content=b"12345", headers=auth).status_code == 413
    assert spark.post(url, content=b"", headers=auth).status_code == 422
