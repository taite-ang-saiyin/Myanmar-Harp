"""Compare native-resolution harp crops with full-frame centerline preparation."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import cv2
import numpy as np
import yaml

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from saung_strike_video_farneback_rules.src.centerline import collect_motion_profiles, score_motion_profiles
from saung_strike_video_farneback_rules.src.video_reader import VideoReader
from saung_strike_video_farneback_rules.src.windows import EventWindowResult, build_dynamic_action_windows, build_frame_windows
from scripts.compare_string_motion import geometry_from_frames, make_touch_event, window_settings


def crop_for_window(frames, tracks, fingertips, body_roi, padding):
    """Keep one crop for the whole window so relative motion is preserved."""
    first_frame = next(iter(frames.values()))
    height, width = first_frame.shape[:2]
    x, y, w, h = body_roi
    points = [np.array([[x, y], [x + w, y + h]])]
    for index in frames:
        points.extend(tracks.get(index, {}).values())
        if index in fingertips and fingertips[index].size:
            points.append(fingertips[index])
    points = np.concatenate(points)
    points = points[np.isfinite(points).all(axis=1)]
    x0, y0 = np.maximum(0, np.floor(points.min(axis=0)).astype(int) - padding)
    x1, y1 = np.minimum((width, height), np.ceil(points.max(axis=0)).astype(int) + padding + 1)
    return int(x0), int(y0), int(x1), int(y1)


def event_ranges(frame, settings):
    timing = dict(f0=frame, baseline_len=settings["baseline_len"], action_len=settings["action_len"])
    offset = settings["action_start_frame_offset"]
    gap = settings["baseline_gap_frames"]
    if settings["dynamic_action_enabled"]:
        baseline, actions = build_dynamic_action_windows(
            **timing, candidate_offsets=settings["dynamic_offsets"], baseline_gap=gap,
        )
        return baseline, actions.get(offset) or actions[min(actions)]
    return build_frame_windows(**timing, action_start_frame_offset=offset, baseline_gap_frames=gap)


def write_crop_preview(path, examples, fps):
    """Show the original frame and the exact crop used at two event windows."""
    rows = []
    for index, frame, (x0, y0, x1, y1), fraction in examples:
        marked = frame.copy()
        cv2.rectangle(marked, (x0, y0), (x1 - 1, y1 - 1), (253, 222, 48), 5, cv2.LINE_AA)
        sides = []
        for caption, img in (
            (f"Full frame at {index / fps:.2f} s", marked),
            (f"Harp crop | {x1 - x0} x {y1 - y0} | {fraction:.0%} of frame", frame[y0:y1, x0:x1]),
        ):
            canvas = np.full((382, 640, 3), (20, 23, 25), dtype=np.uint8)
            scale = min(640 / img.shape[1], 342 / img.shape[0])
            fitted = cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
            dx = (640 - fitted.shape[1]) // 2
            dy = 40 + (342 - fitted.shape[0]) // 2
            canvas[dy:dy + fitted.shape[0], dx:dx + fitted.shape[1]] = fitted
            cv2.putText(canvas, caption, (16, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.67, (245, 245, 245), 1, cv2.LINE_AA)
            sides.append(canvas)
        rows.append(np.hstack(sides))
    if rows and not cv2.imwrite(str(path), np.vstack(rows)):
        raise OSError(f"Could not write {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("decisions", type=Path)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("comparison", type=Path, help="Saved string-motion comparison using --local-geometry")
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=REPO_DIR / "saung_strike_video_farneback_rules/configs/config.yaml")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--padding", type=int, default=32)
    args = parser.parse_args()
    if args.passes < 1 or args.padding < 0:
        parser.error("--passes must be positive and --padding cannot be negative")
    reference = json.loads(args.comparison.read_text(encoding="utf-8"))
    source = reference["summary"]
    if source["geometry"] != "registered_pre_touch_endpoints":
        parser.error("The saved comparison must use --local-geometry")
    rows = json.loads(args.decisions.read_text(encoding="utf-8"))["right_decision_events"]
    strings, tips, tracks = geometry_from_frames(args.geometry)
    fps = source["fps"]
    regions = {0: tuple(source["body_roi"])}
    regions.update({int(frame): tuple(roi) for frame, roi in source["body_roi_changes"].items()})
    settings = window_settings(yaml.safe_load(args.config.read_text(encoding="utf-8")), fps)
    methods = ("full_frame", "harp_crop")
    timings = {name: [] for name in methods}
    detail = []
    samples = []
    coverage = []
    outcomes = {name: Counter() for name in methods}
    saved_mismatches = 0
    trace_changes = 0
    decision_changes = 0
    decode_sec = 0.0
    decoded_frames = 0
    args.output.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)

    ordered = sorted(reference["events"], key=lambda event: (event["frame"], event["event_index"]))
    for attempt in range(args.passes):
        times = {name: 0.0 for name in methods}
        retained = {}
        with VideoReader(args.video) as video:
            if abs(video.fps - fps) > 0.002:
                raise ValueError(f"Video frame rate differs from saved comparison: {video.fps} vs {fps}")
            for number, saved in enumerate(ordered):
                begin = perf_counter()
                needed = saved["frames"]
                if not needed:
                    raise ValueError(f"No frame list for event {saved['event_index']}")
                retained = {i: frame for i, frame in retained.items() if i >= needed[0]}
                while video.frame_index < needed[-1]:
                    packet = video.read()
                    if packet is None:
                        raise ValueError("Video ended before the last saved comparison frame")
                    if packet.frame_index >= needed[0]:
                        retained[packet.frame_index] = packet.frame
                frames = {index: retained[index] for index in needed}
                decode_sec += perf_counter() - begin
                index = saved["event_index"]
                touch = make_touch_event(rows[index], index)
                f0 = saved["frame"]
                baseline, action = event_ranges(f0, settings)
                window = EventWindowResult(touch, f0, baseline, action, list(map(int, saved["strings"])), {}, frames, {})
                body = regions[max(i for i in regions if i <= f0)]
                results = {}
                order = methods if (number + attempt) % 2 == 0 else reversed(methods)
                for method in order:
                    begin = perf_counter()
                    crop = crop_for_window(frames, tracks, tips, body, args.padding) if method == "harp_crop" else None
                    sections, registered = collect_motion_profiles(
                        window, strings, body, tips, endpoints_by_frame=tracks, crop_bounds=crop,
                    )
                    traces, winner, decision = score_motion_profiles(window, sections)
                    times[method] += perf_counter() - begin
                    results[method] = traces, winner, decision, registered
                    if crop is not None:
                        bounds = crop
                if attempt:
                    continue
                full, full_pick, full_decision, full_registered = results["full_frame"]
                cropped, crop_pick, crop_decision, crop_registered = results["harp_crop"]
                same_trace = full == cropped
                trace_changes += not same_trace
                decision_changes += (full_pick, full_decision) != (crop_pick, crop_decision)
                saved_traces = {int(sid): record["centerline"] for sid, record in saved["strings"].items()}
                actual_traces = json.loads(json.dumps({sid: asdict(trace) for sid, trace in full.items()}))
                saved_mismatches += ({str(sid): trace for sid, trace in saved_traces.items()} != actual_traces
                                     or full_pick != saved["centerline_string"])
                for method, outcome in (("full_frame", full_decision), ("harp_crop", crop_decision)):
                    outcomes[method][outcome] += 1
                x0, y0, x1, y1 = bounds
                fraction = (x1 - x0) * (y1 - y0) / (video.width * video.height)
                coverage.append(fraction)
                if number in (len(ordered) // 6, len(ordered) * 5 // 6):
                    samples.append((f0, frames.get(f0, frames[needed[0]]), bounds, fraction))
                detail.append((index, saved["time_sec"], full_pick, crop_pick, full_decision, crop_decision,
                               same_trace, full_registered, crop_registered, *bounds, round(fraction, 4)))
            decoded_frames += video.frame_index + 1
        for method in methods:
            timings[method].append(times[method])
        print(f"Pass {attempt + 1}/{args.passes}: full {times['full_frame']:.2f}s, crop {times['harp_crop']:.2f}s", flush=True)

    full_median, crop_median = (median(timings[method]) for method in methods)
    summary = {
        "events": len(ordered),
        "passes": args.passes,
        "crop_padding_px": args.padding,
        "median_crop_area_fraction": round(median(coverage), 4),
        "processing_seconds_by_pass": {name: [round(v, 3) for v in values] for name, values in timings.items()},
        "median_processing_seconds": {"full_frame": round(full_median, 3), "harp_crop": round(crop_median, 3)},
        "crop_savings_percent": round(100 * (full_median - crop_median) / full_median, 2),
        "shared_decode_seconds_total": round(decode_sec, 3),
        "shared_frames_decoded_total": decoded_frames,
        "outcomes": outcomes,
        "decision_changes": decision_changes,
        "trace_changes": trace_changes,
        "full_frame_events_differing_from_prior_analysis": saved_mismatches,
        "reference": str(args.comparison),
    }
    (args.output / "crop_benchmark.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.output / "crop_events.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("event", "time_sec", "full_frame_string", "crop_string", "full_frame_decision", "crop_decision",
                         "identical_traces", "full_frame_registered", "crop_registered", "crop_x0", "crop_y0",
                         "crop_x1", "crop_y1", "area_fraction"))
        writer.writerows(detail)
    write_crop_preview(args.output / "harp_crop_examples.jpg", samples, fps)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
