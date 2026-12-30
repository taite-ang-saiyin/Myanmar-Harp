"""Render two fingertip trails and replay a selected interval at quarter speed."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.audio.extract import find_ffmpeg_executable


FINGERS = {"thumb": (75, 193, 255), "index": (254, 224, 80)}
BACKGROUND = (29, 25, 23)
WHITE = (246, 244, 239)
MUTED = (181, 176, 166)
FONT = cv2.FONT_HERSHEY_SIMPLEX
HEADER = 74
DECISION_FOOTER = 103
DECISION_HOLD_SEC = 0.30
DECISION_RING_SEC = 0.10
SLOW_REPEAT = 4
ACCEPTED_COLOR = (151, 227, 117)
REJECTED_COLOR = (148, 152, 255)
DECISION_CAPTIONS = {
    "rest-stroke motion": "Stroke direction, follow-through and settling",
    "direction inconsistent with rest stroke": "Direction did not match the expected stroke",
    "reversed before settling": "Reversed before settling",
    "did not settle for two frames": "Did not settle for two frames",
    "follow-through unavailable": "Follow-through unavailable",
}


@dataclass(frozen=True)
class GestureDecision:
    frame: int
    time_sec: float
    accepted: bool
    caption: str


def read_tracks(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return {
            int(row["frame"]): {
                name: np.array([float(row[f"{name}_x_px"]), float(row[f"{name}_y_px"])])
                for name in FINGERS if row[f"{name}_x_px"] and row[f"{name}_y_px"]
            }
            for row in csv.DictReader(stream) if row["pass"] == "hand_crop"
        }


def read_decisions(path, fps, frame_count):
    by_frame = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            time_sec = float(row["motion_sec"])
            finger, reason = row["finger"], row["decision"]
            if not isfinite(time_sec) or finger not in FINGERS or reason not in DECISION_CAPTIONS:
                raise ValueError("Invalid finger-gesture decision")
            frame = round(time_sec * fps)
            if 0 <= frame < frame_count:
                decisions = by_frame.setdefault(frame, {})
                if finger in decisions:
                    raise ValueError(f"Duplicate {finger} decision at frame {frame}")
                decisions[finger] = GestureDecision(
                    frame, time_sec, reason == "rest-stroke motion", DECISION_CAPTIONS[reason],
                )
    return by_frame


def closeup_bounds(tracks, slow_start, slow_end, width, height):
    points = np.array([value for i in range(slow_start, slow_end) for value in tracks.get(i, {}).values()])
    if not len(points):
        raise ValueError("The slow interval needs valid landmarks for the close-up")
    center = (points.min(axis=0) + points.max(axis=0)) / 2 + [-35, 16]
    w = min(width, max(round(width * 0.40), round(np.ptp(points[:, 0])) + 175))
    h = round(w * height / width)
    x, y = np.clip(np.round(center - [w / 2, h / 2]).astype(int), (0, 0), (width - w, height - h))
    return x, y, x + w, y + h


def draw_frame(frame, tracks, index, fps, crop, decisions=None):
    height, width = frame.shape[:2]
    footer = DECISION_FOOTER if decisions is not None else 0
    canvas = np.full((height + HEADER + footer, width, 3), BACKGROUND, dtype=np.uint8)
    body = canvas[HEADER:HEADER + height]
    if crop is None:
        body[:] = frame
        xy_offset, xy_scale = (0, 0), (1, 1)
    else:
        x0, y0, x1, y1 = crop
        body[:] = cv2.resize(frame[y0:y1, x0:x1], (width, height), interpolation=cv2.INTER_CUBIC)
        xy_offset, xy_scale = (x0, y0), (width / (x1 - x0), height / (y1 - y0))

    label(canvas, "Right-hand fingertip motion", (23, 30), WHITE, 0.79, 2)
    label(canvas, f"Source {index / fps:06.3f} s   |   Frame {index:03d}", (24, 56), MUTED, 0.53)
    speed = "0.25x   HAND CLOSE-UP" if crop is not None else "1x   FULL FRAME"
    text_width = cv2.getTextSize(speed, FONT, 0.6, 1)[0][0]
    label(canvas, speed, (width - 24 - text_width, 45), WHITE, 0.6)

    for legend_x, (finger, color) in zip((width // 2 - 100, width // 2 + 52), FINGERS.items(), strict=True):
        cv2.circle(canvas, (legend_x, 39), 5, color, -1, cv2.LINE_AA)
        label(canvas, finger.capitalize(), (legend_x + 13, 45), color, 0.61, 1)
        past = []
        for i in range(max(0, index - 5), index + 1):
            xy = tracks.get(i, {}).get(finger)
            past.append(tuple(np.rint((xy - xy_offset) * xy_scale).astype(int)) if xy is not None else None)
        for age, (previous, current) in enumerate(zip(past, past[1:]), 1):
            if previous is None or current is None:
                continue
            tone = tuple(round(channel * (0.48 + 0.52 * age / (len(past) - 1))) for channel in color)
            cv2.line(body, previous, current, BACKGROUND, 6, cv2.LINE_AA)
            cv2.line(body, previous, current, tone, 3, cv2.LINE_AA)
        tip = past[-1]
        if tip is not None:
            cv2.circle(body, tip, 10, BACKGROUND, 3, cv2.LINE_AA)
            cv2.circle(body, tip, 9, color, 2, cv2.LINE_AA)
            cv2.circle(body, tip, 3, WHITE, -1, cv2.LINE_AA)
            decision = decisions.get(finger) if decisions is not None else None
            if decision is not None and (index - decision.frame) / fps < DECISION_RING_SEC:
                accent = ACCEPTED_COLOR if decision.accepted else REJECTED_COLOR
                cv2.circle(body, tip, 15, BACKGROUND, 4, cv2.LINE_AA)
                cv2.circle(body, tip, 15, accent, 2, cv2.LINE_AA)
    if decisions is not None:
        draw_decision_footer(canvas[HEADER + height:], decisions, tracks.get(index, {}), index, fps)
    return canvas


def draw_decision_footer(footer, latest, current_tips, frame, fps):
    width = footer.shape[1]
    panel_width = (width - 54) // 2
    label(footer, "Rest-stroke gesture check", (19, 22), MUTED, 0.50)
    for column, (finger, color) in enumerate(FINGERS.items()):
        x = 18 + column * (panel_width + 18)
        cv2.rectangle(footer, (x, 32), (x + panel_width, 91), (42, 37, 34), -1)
        cv2.rectangle(footer, (x, 32), (x + 3, 91), color, -1)
        label(footer, finger.capitalize(), (x + 15, 56), color, 0.58, 1)
        decision = latest.get(finger)
        if decision is None or (frame - decision.frame) / fps > DECISION_HOLD_SEC:
            message = "No recent candidate" if finger in current_tips else "Fingertip not tracked"
            label(footer, message, (x + 15, 79), MUTED, 0.52)
            continue
        status = "ACCEPTED" if decision.accepted else "REJECTED"
        accent = ACCEPTED_COLOR if decision.accepted else REJECTED_COLOR
        label(footer, f"{status}   {decision.time_sec:.3f} s", (x + 92, 56), accent, 0.57, 1)
        label(footer, decision.caption, (x + 15, 79), WHITE, 0.52)


def label(image, text, at, color, scale, weight=1):
    cv2.putText(image, text, at, FONT, scale, color, weight, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("tracks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--end", type=float, default=5)
    parser.add_argument("--slow-start", type=float, default=3.40)
    parser.add_argument("--slow-end", type=float, default=4.00)
    parser.add_argument("--normal-speed", action="store_true", help="Keep the entire clip at its original speed")
    parser.add_argument("--decisions", type=Path, help="Optional rest-stroke decisions CSV from the fusion benchmark")
    args = parser.parse_args()
    if not isfinite(args.end) or args.end <= 0:
        parser.error("The clip duration must be positive")
    if not args.normal_speed and not 0 < args.slow_start < args.slow_end < args.end:
        parser.error("The slow interval must lie inside the clip")

    tracks = read_tracks(args.tracks)
    ffmpeg = find_ffmpeg_executable()
    if ffmpeg is None:
        parser.error("FFmpeg is required")
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not cap.isOpened() or fps <= 0:
        parser.error("Cannot decode the source video")
    slow_start, slow_end, end = (round(t * fps) for t in (args.slow_start, args.slow_end, args.end))
    if (not args.normal_speed and not 0 < slow_start < slow_end < end) or any(i not in tracks for i in range(end)):
        parser.error("The landmark trace must cover the clip and the slow interval")
    by_frame = read_decisions(args.decisions, fps, end) if args.decisions is not None else None
    latest = {} if by_frame is not None else None
    canvas_height = height + HEADER + (DECISION_FOOTER if by_frame is not None else 0)
    canvas_height += canvas_height % 2
    crop = None
    if args.normal_speed:
        audio = f"[1:a]atrim=end={end / fps:.8f},apad[sound]"
    else:
        crop = closeup_bounds(tracks, slow_start, slow_end, width, height)
        a, b, stop = (frame / fps for frame in (slow_start, slow_end, end))
        audio = (
            "[1:a]asplit=3[a][b][c];"
            f"[a]atrim=end={a:.8f},asetpts=PTS-STARTPTS[before];"
            f"[b]atrim=start={a:.8f}:end={b:.8f},asetpts=PTS-STARTPTS,atempo=0.5,atempo=0.5[slow];"
            f"[c]atrim=start={b:.8f}:end={stop:.8f},asetpts=PTS-STARTPTS[after];"
            "[before][slow][after]concat=n=3:v=0:a=1,apad[sound]"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=args.output.parent) as directory:
            output = Path(directory) / "review.mp4"
            command = [
                ffmpeg, "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{canvas_height}",
                "-r", str(fps), "-i", "pipe:0", "-i", str(args.video),
                "-filter_complex", audio, "-map", "0:v:0", "-map", "[sound]", "-shortest",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-movflags", "+faststart", str(output),
            ]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                assert encoder.stdin is not None
                try:
                    for frame_index in range(end):
                        ok, frame = cap.read()
                        if not ok:
                            raise RuntimeError(f"Source ended at frame {frame_index}")
                        slow = crop is not None and slow_start <= frame_index < slow_end
                        if by_frame is not None:
                            latest.update(by_frame.get(frame_index, {}))
                        annotated = draw_frame(frame, tracks, frame_index, fps, crop if slow else None, latest)
                        if annotated.shape[0] < canvas_height:
                            annotated = cv2.copyMakeBorder(annotated, 0, 1, 0, 0, cv2.BORDER_CONSTANT, value=BACKGROUND)
                        for _ in range(SLOW_REPEAT if slow else 1):
                            encoder.stdin.write(memoryview(annotated))
                finally:
                    encoder.stdin.close()
                if encoder.wait() != 0:
                    raise RuntimeError("FFmpeg could not render the review")
            output.replace(args.output)
    finally:
        cap.release()
    if args.normal_speed:
        print(f"Exported {end} source frames at original speed.")
    else:
        print(f"Exported {end} source frames, replaying {slow_start} to {slow_end - 1} at quarter speed.")


if __name__ == "__main__":
    main()
