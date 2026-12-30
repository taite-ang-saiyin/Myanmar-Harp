import time

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend import app as analyzer


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("SPARK_YOLO_URL", raising=False)
    model = tmp_path / "best.pt"
    model.touch()
    monkeypatch.setattr(analyzer, "BEST_MODEL_PATH", model)
    monkeypatch.setattr(analyzer, "PREDICTION_JOBS", {})
    monkeypatch.setattr(analyzer, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(analyzer, "CACHE_DIR", tmp_path / "cache")
    with TestClient(analyzer.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as api:
        yield api


@pytest.fixture
def recording(tmp_path, monkeypatch):
    folder = tmp_path / "Dataset"
    folder.mkdir()
    monkeypatch.setenv("HARP_DATASET_DIR", str(folder))
    video = folder / "Performance.MP4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 36))
    if not writer.isOpened():
        pytest.skip("OpenCV could not open an MP4 video writer")
    try:
        for value in [20] * 10 + [200] * 10:
            writer.write(np.full((36, 64, 3), value, dtype=np.uint8))
    finally:
        writer.release()
    return video


def test_dataset_is_opt_in(client, monkeypatch):
    monkeypatch.delenv("HARP_DATASET_DIR", raising=False)
    assert client.get("/api/dataset").json()["videos"] == []


def test_dataset_lists_readable_videos_and_previews_only(client, recording):
    (recording.parent / "unreadable.mov").write_bytes(b"not a video")
    (recording.parent / "notes.txt").write_text("private")
    data = client.get("/api/dataset").json()
    assert data["model_ready"]
    (video,) = data["videos"]
    assert video["name"] == recording.name
    assert video["duration"] == pytest.approx(2)
    assert video["bytes"] == recording.stat().st_size
    preview = client.get(f"/api/dataset/{video['id']}/thumbnail")
    assert preview.headers["content-type"] == "image/jpeg"
    assert cv2.imdecode(np.frombuffer(preview.content, np.uint8), cv2.IMREAD_COLOR) is not None


def test_dataset_rejects_external_origins_paths_and_invalid_ranges(client, recording):
    video_id = client.get("/api/dataset").json()["videos"][0]["id"]
    external = {"Origin": "https://example.org"}
    assert client.get("/api/dataset", headers=external).status_code == 403
    assert client.get(f"/api/dataset/{video_id}/thumbnail", headers=external).status_code == 403
    url = "/api/jobs/predict-video"
    assert client.post(url, params={"dataset_id": video_id}, headers=external).status_code == 403
    for invalid_id in (str(recording), "../outside.mp4"):
        assert client.post(url, params={"dataset_id": invalid_id}).status_code == 404
    for start, duration in ((-1, 1), (3, 1), (1, 2), (0, 0)):
        params = {"dataset_id": video_id, "start_sec": start, "clip_seconds": duration}
        assert client.post(url, params=params).status_code == 400


def test_dataset_job_analyzes_requested_copy_and_keeps_original(client, recording, monkeypatch):
    original = recording.read_bytes()

    def inspect_clip(*, upload_path, **kwargs):
        assert upload_path != recording
        capture = cv2.VideoCapture(str(upload_path))
        try:
            ok, frame = capture.read()
            assert ok
            return {"frames_processed": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), "brightness": float(frame.mean())}
        finally:
            capture.release()

    monkeypatch.setattr(analyzer, "_run_prediction_from_saved_video", inspect_clip)
    video_id = client.get("/api/dataset").json()["videos"][0]["id"]
    params = {"dataset_id": video_id, "start_sec": 1, "clip_seconds": 1}
    response = client.post("/api/jobs/predict-video", params=params)
    assert response.status_code == 200, response.text
    job = response.json()
    deadline = time.monotonic() + 15
    while job["status"] not in ("complete", "failed") and time.monotonic() < deadline:
        time.sleep(0.05)
        job = client.get(f"/api/jobs/{job['job_id']}").json()
    assert job["status"] == "complete", job.get("error")
    assert job["result"]["frames_processed"] == 10
    assert job["result"]["brightness"] > 150
    assert recording.read_bytes() == original
