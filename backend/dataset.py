"""Read-only access to an explicitly configured folder on the local machine."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import subprocess
from typing import Iterator
from urllib.parse import urlsplit

from fastapi import HTTPException, Request

from src.audio.extract import find_ffmpeg_executable


@dataclass(frozen=True)
class Recording:
    path: Path
    id: str
    size: int


def _recordings(request: Request) -> Iterator[Recording]:
    location = os.environ.get("HARP_DATASET_DIR")
    if not location:
        return

    local = {"127.0.0.1", "::1", "localhost"}
    origin = request.headers.get("origin")
    try:
        allowed = (
            request.client and request.client.host in local
            and request.url.hostname in local
            and (not origin or urlsplit(origin).hostname in local)
            and request.headers.get("sec-fetch-site") != "cross-site"
        )
    except ValueError:
        allowed = False
    if not allowed:
        raise HTTPException(403, "Dataset access is limited to this computer.")

    root = Path(location).resolve()
    if not root.is_dir():
        return
    for path in sorted(root.iterdir()):
        if path.suffix.lower() not in {".mp4", ".mov", ".webm", ".avi", ".mkv"}:
            continue
        if path.is_symlink() or not path.is_file() or path.resolve().parent != root:
            continue
        stat = path.stat()
        # A new recording with the same name must get a fresh preview and job cache.
        identity = f"{path}:{stat.st_size}:{stat.st_mtime_ns}"
        yield Recording(path, hashlib.sha256(identity.encode()).hexdigest(), stat.st_size)


@lru_cache(maxsize=128)
def _inspect(recording: Recording) -> tuple[float, bytes]:
    import cv2

    capture = cv2.VideoCapture(str(recording.path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        ok, frame = capture.read()
        if not ok or fps <= 0 or frames <= 0 or not math.isfinite(frames / fps):
            raise ValueError("Unreadable recording")
        height, width = frame.shape[:2]
        thumbnail = cv2.resize(frame, (320, max(1, round(320 * height / width))), interpolation=cv2.INTER_AREA)
        return frames / fps, cv2.imencode(".jpg", thumbnail)[1].tobytes()
    except cv2.error as exc:
        raise ValueError("Unreadable recording") from exc
    finally:
        capture.release()


def list_videos(request: Request) -> list[dict]:
    videos = []
    for recording in _recordings(request):
        try:
            duration, _ = _inspect(recording)
        except ValueError:
            continue
        videos.append({"id": recording.id, "name": recording.path.name, "duration": duration, "bytes": recording.size})
    return videos


def lookup(request: Request, video_id: str) -> Recording:
    # Never accept a path from the browser, even relative to the dataset folder.
    for recording in _recordings(request):
        if recording.id == video_id:
            return recording
    raise HTTPException(404, "Recording not found. Refresh the dataset and try again.")


def thumbnail(request: Request, video_id: str) -> bytes:
    try:
        return _inspect(lookup(request, video_id))[1]
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def select_clip(request: Request, video_id: str, start: float, seconds: float | None) -> Recording:
    recording = lookup(request, video_id)
    try:
        duration, _ = _inspect(recording)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not 0 <= start < duration or (seconds is not None and not 0 < seconds <= duration - start + 0.001):
        raise HTTPException(400, "Choose a time range inside the recording.")
    return recording


def prepare_clip(recording: Recording, destination: Path, start: float, seconds: float | None) -> None:
    ffmpeg = find_ffmpeg_executable()
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required to prepare a recording.")
    args = [ffmpeg, "-nostdin", "-loglevel", "error", "-ss", str(start), "-i", str(recording.path)]
    if seconds is not None:
        args.extend(["-t", str(seconds)])
    args.extend([
        "-map", "0:v:0", "-map", "0:a:0?",
        "-vf", "fps='min(source_fps,60)',scale='min(iw,1280)':'min(ih,720)':force_original_aspect_ratio=decrease:force_divisible_by=2",
        "-map_metadata", "-1", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "16", "-c:a", "aac", "-movflags", "+faststart", str(destination),
    ])
    try:
        subprocess.run(args, check=True, stderr=subprocess.PIPE, timeout=3600)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Could not prepare clip. {exc.stderr.decode(errors='replace')[-500:]}") from exc
