"""Render a synchronized review video from the saved string-motion comparison."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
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
from src.video.annotate import _read_frame_endpoints


FONT = cv2.FONT_HERSHEY_SIMPLEX
HEADER = 72
FOOTER = 66
GUTTER = 8
BACKGROUND = (25, 21, 19)
WHITE = (246, 241, 233)
MUTED = (186, 169, 154)
ORANGE = (46, 164, 255)
CYAN = (255, 228, 69)
MAGENTA = (235, 126, 247)
LIME = (103, 237, 186)


@dataclass(frozen=True)
class Highlight:
    event_index: int
    string_id: int
    frame: int


def make_highlights(
    comparison: dict, farneback: list[dict], *, challenger: str | None = None,
) -> tuple[list[Highlight], list[Highlight]]:
    flow, centers, other = [], [], []
    if challenger and any(f"{challenger}_string" not in event for event in comparison["events"]):
        raise ValueError(f"The comparison has no {challenger} results. Run it with --include-{challenger}.")
    methods = [("centerline", centers)] + ([(challenger, other)] if challenger else [])
    for event in comparison["events"]:
        index = event["event_index"]
        saved = farneback[index]
        flow_id = event["farneback_string"]
        if saved["frame_index"] != event["frame"] or saved.get("struck_id") != flow_id:
            raise ValueError(f"Farneback export does not match comparison event {index}")
        if flow_id is not None:
            peak = (saved.get("decision_debug") or {}).get("peak_frame")
            flow.append(Highlight(index, flow_id, event["frame"] if peak is None else peak))
        for method, picks in methods:
            sid = event.get(f"{method}_string")
            if sid is not None:
                onset = event["strings"][str(sid)][method]["onset_frame"]
                if onset is None:
                    raise ValueError(f"{method} selection at event {index} has no onset frame")
                picks.append(Highlight(index, sid, onset))
    return (centers, other) if challenger else (flow, centers)


def visible_by_frame(picks: list[Highlight], hold: int) -> dict[int, list[Highlight]]:
    visible = defaultdict(list)
    for pick in sorted(picks, key=lambda pick: (pick.frame, pick.event_index)):
        for frame in range(pick.frame, pick.frame + hold):
            visible[frame].append(pick)
    return visible


def label(image: np.ndarray, text: str, at: tuple[int, int], scale: float, color=WHITE, weight=1) -> None:
    cv2.putText(image, text, at, FONT, scale, color, weight, cv2.LINE_AA)


def draw_picks(
    image: np.ndarray, picks: list[Highlight], endpoints: dict, frame: int, hold: int, color: tuple[int, int, int],
) -> set[int]:
    selected = {pick.string_id: pick for pick in picks if pick.string_id in endpoints}
    if not selected:
        return set()
    height, width = image.shape[:2]
    ink = image.copy()
    callouts = []
    for sid, pick in selected.items():
        first, last = endpoints[sid]
        if first[0] > last[0]:
            first, last = last, first
        fade = 1 - (frame - pick.frame) / hold
        tint = tuple(round(c * (0.62 + 0.38 * fade)) for c in color)
        cv2.line(ink, first, last, (17, 13, 10), 4, cv2.LINE_AA)
        cv2.line(ink, first, last, tint, 2, cv2.LINE_AA)
        cv2.circle(ink, first, 3, tint, -1, cv2.LINE_AA)
        callouts.append((last, sid, tint))
    cv2.addWeighted(ink, 0.79, image, 0.21, 0, image)

    previous_y = -6
    ordered = sorted(callouts, key=lambda callout: callout[0][1])
    for index, ((x, y), sid, tint) in enumerate(ordered):
        tag_x = min(width - 40, max(2, x + 13))
        tag_y = max(previous_y + 19, min(y, height - 12 - 19 * (len(ordered) - 1 - index)))
        previous_y = tag_y
        cv2.line(image, (x, y), (tag_x, tag_y), tint, 1, cv2.LINE_AA)
        cv2.circle(image, (x, y), 3, tint, -1, cv2.LINE_AA)
        cv2.rectangle(image, (tag_x, tag_y - 8), (tag_x + 33, tag_y + 8), BACKGROUND, -1)
        label(image, f"{sid:02d}", (tag_x + 6, tag_y + 5), 0.44, tint, 1)
    return {pick.event_index for pick in picks if pick.string_id in selected}


def panel_header(
    panel: np.ndarray, title: str, description: str, color: tuple[int, int, int],
) -> None:
    cv2.rectangle(panel, (18, 16), (22, 54), color, -1)
    label(panel, title, (35, 35), 0.8, WHITE, 2)
    label(panel, description, (36, 56), 0.47, MUTED)
    cv2.line(panel, (0, HEADER - 1), (panel.shape[1] - 1, HEADER - 1), color, 1)


def panel_footer(
    panel: np.ndarray, y: int, picks: list[Highlight], frame: int, fps: float, color: tuple[int, int, int],
) -> None:
    seconds = frame / fps
    stamp = f"{int(seconds // 60):02d}:{seconds % 60:06.3f}  |  Frame {frame:04d}"
    label(panel, stamp, (18, y + 22), 0.46, MUTED)
    if not picks:
        label(panel, "No highlight", (18, y + 49), 0.54, MUTED)
        return

    latest = {pick.string_id: pick for pick in picks}
    x = 18
    for pick in sorted(latest.values(), key=lambda item: item.string_id):
        caption = f"String {pick.string_id:02d}  #{pick.event_index}"
        chip_width = cv2.getTextSize(caption, FONT, 0.44, 1)[0][0] + 17
        if x + chip_width > panel.shape[1] - 18:
            break
        cv2.rectangle(panel, (x, y + 32), (x + chip_width, y + 55), (52, 44, 40), -1)
        label(panel, caption, (x + 8, y + 49), 0.44, color)
        x += chip_width + 6


def annotate(
    video: Path, destination: Path, geometry: Path, comparison: dict, decisions: list[dict], hold_seconds: float,
    *, challenger: str | None = None,
) -> None:
    left_picks, right_picks = make_highlights(comparison, decisions, challenger=challenger)
    titles, colors = {
        None: (("Farneback optical flow", "Centerline tracker"), (ORANGE, CYAN)),
        "phase": (("Centerline tracker", "Local phase tracker"), (CYAN, MAGENTA)),
        "template": (("Centerline tracker", "1D template matching"), (CYAN, LIME)),
        "steger": (("Centerline tracker", "Steger subpixel ridge"), (CYAN, MAGENTA)),
        "joint": (("Centerline tracker", "Joint subpixel tracking"), (CYAN, MAGENTA)),
        "multiscale": (("Centerline tracker", "Multiscale phase tracking"), (CYAN, MAGENTA)),
    }[challenger]
    motion_caption = "Motion candidate | highlighted from earliest movement"
    left_caption = motion_caption if challenger else "Strike decision | highlighted from peak motion"
    render_highlights(
        video, destination, geometry, comparison["summary"]["fps"], hold_seconds,
        left_picks, right_picks, titles, colors, (left_caption, motion_caption),
    )


def render_highlights(
    video: Path, destination: Path, geometry: Path, expected_fps: float, hold_seconds: float,
    left_picks: list[Highlight], right_picks: list[Highlight],
    titles: tuple[str, str], colors: tuple, captions: tuple[str, str],
) -> None:
    tracks = _read_frame_endpoints(geometry)
    if not tracks:
        raise ValueError(f"No string tracks in {geometry}")
    ffmpeg = find_ffmpeg_executable()
    if ffmpeg is None:
        raise RuntimeError("FFmpeg is required to write the review video")
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or abs(fps - expected_fps) > 0.01 or width < 300 or height <= 0:
            raise ValueError("Video metadata does not match the comparison or cannot be read")
        hold = max(1, round(hold_seconds * fps))
        left_frames, right_frames = visible_by_frame(left_picks, hold), visible_by_frame(right_picks, hold)
        canvas_height = height + HEADER + FOOTER
        canvas_height += canvas_height % 2
        canvas_width = 2 * width + GUTTER
        canvas = np.full((canvas_height, canvas_width, 3), BACKGROUND, dtype=np.uint8)
        left, right = canvas[:, :width], canvas[:, width + GUTTER:]
        panel_header(left, titles[0], captions[0], colors[0])
        panel_header(right, titles[1], captions[1], colors[1])
        drawn_left, drawn_right = set(), set()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as temp_dir:
            temporary_video = Path(temp_dir) / "comparison.mp4"
            command = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{canvas_width}x{canvas_height}", "-r", str(fps), "-i", "pipe:0", "-i", str(video),
                "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(temporary_video),
            ]
            frame_index = 0
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                try:
                    output = encoder.stdin
                    assert output is not None
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        endpoints = tracks.get(frame_index, {})
                        left_foot = left_frames.get(frame_index, [])
                        right_foot = right_frames.get(frame_index, [])
                        body_start, body_end = HEADER, HEADER + height
                        left[body_start:body_end] = right[body_start:body_end] = frame
                        drawn_left |= draw_picks(left[body_start:body_end], left_foot, endpoints, frame_index, hold, colors[0])
                        drawn_right |= draw_picks(right[body_start:body_end], right_foot, endpoints, frame_index, hold, colors[1])
                        canvas[body_end:] = BACKGROUND
                        panel_footer(left, body_end, left_foot, frame_index, fps, colors[0])
                        panel_footer(right, body_end, right_foot, frame_index, fps, colors[1])
                        output.write(memoryview(canvas))
                        frame_index += 1
                    output.close()
                except BrokenPipeError as exc:
                    raise RuntimeError("FFmpeg closed the video stream early") from exc
                if encoder.wait() != 0 or not frame_index:
                    raise RuntimeError("FFmpeg did not produce a review video")
            temporary_video.replace(destination)
        print(f"Wrote {frame_index} frames at {fps:g} fps to {destination}")
        print(f"Events with visible string overlays: {titles[0]} {len(drawn_left)}/{len(left_picks)}, "
              f"{titles[1]} {len(drawn_right)}/{len(right_picks)}")
    finally:
        cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("farneback_decisions", type=Path)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hold-sec", type=float, default=0.24)
    extra = parser.add_mutually_exclusive_group()
    extra.add_argument("--with-phase", dest="challenger", action="store_const", const="phase",
                       help="Show centerline and local phase side by side")
    extra.add_argument("--with-template", dest="challenger", action="store_const", const="template",
                       help="Show centerline and 1D template matching side by side")
    extra.add_argument("--with-steger", dest="challenger", action="store_const", const="steger",
                       help="Show centerline and Steger ridge localization side by side")
    extra.add_argument("--with-joint", dest="challenger", action="store_const", const="joint",
                       help="Show centerline and joint subpixel tracking side by side")
    extra.add_argument("--with-multiscale", dest="challenger", action="store_const", const="multiscale",
                       help="Show centerline and multiscale phase tracking side by side")
    args = parser.parse_args()
    if not np.isfinite(args.hold_sec) or args.hold_sec <= 0:
        parser.error("--hold-sec must be positive")
    if args.video.resolve() == args.output.resolve():
        parser.error("The output must have a different path from the source video")
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    decisions = json.loads(args.farneback_decisions.read_text(encoding="utf-8"))["right_decision_events"]
    annotate(args.video, args.output, args.geometry, comparison, decisions, args.hold_sec, challenger=args.challenger)


if __name__ == "__main__":
    main()
