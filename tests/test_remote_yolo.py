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
    monkeypatch.setattr(spark_yolo, "_load_worker", lambda: (PoseModel(), "test-model", "Test GPU"))
    with TestClient(spark_yolo.app) as worker:
        def send(method, url, *, timeout, allow_redirects, **kwargs):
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
