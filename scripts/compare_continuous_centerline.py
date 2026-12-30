"""Scan every harp string, then compare the detections with the touch-driven run."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import yaml

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from saung_strike_video_farneback_rules.src.centerline import (
    _profiles, _section_grid, baseline_level, instrument_transforms, registered_strings, ridge_section_shifts, track_ridge,
)
from saung_strike_video_farneback_rules.src.local_string_motion import local_measurements, retry_registration
from saung_strike_video_farneback_rules.src.multiscale_phase import phase_section_shifts, track_multiscale_phase
from saung_strike_video_farneback_rules.src.video_reader import VideoReader
from scripts.annotate_string_motion_comparison import CYAN, MAGENTA, Highlight, render_highlights
from scripts.benchmark_centerline_crop import event_ranges
from scripts.compare_string_motion import geometry_from_frames, window_settings
from src.audio.load import load_audio_mono
from src.audio.onset import find_audio_attack_times


@dataclass(frozen=True)
class Motion:
    string_id: int
    onset_frame: int
    peak_frame: int
    last_frame: int
    peak_px: float
    peak_over_threshold: float
    samples: int


def scan_block(gray, live_frames, baseline, roi, strings, tracks, fingertips, *, tracker="centerline", retry=False):
    """Measure the middle span of every string against a rolling quiet reference."""
    transforms = instrument_transforms(gray, baseline[-1], roi)
    if retry:
        transforms = retry_registration(gray, transforms, roi)
    geometries = registered_strings(strings, tracks, transforms, baseline)
    measurements = {}
    above_by_string = {}
    empty_tips = np.empty((0, 2))
    for string in geometries:
        sid = int(string.string_id)
        grid, spacing = _section_grid(string, None, geometries)
        if not len(grid):
            continue
        patches = {} if tracker in ("multiscale", "local-phase") else None
        profiles = {
            index: _profiles(gray[index], grid, matrix, fingertips.get(index, empty_tips), patches=patches, index=index)
            for index, matrix in transforms.items()
        }
        measurements[sid], above_by_string[sid] = measure_string_profiles(
            profiles, baseline, live_frames, spacing, tracker, patches,
        )
    return measurements, above_by_string, len(set(live_frames).intersection(transforms))


def measure_string_profiles(profiles, baseline, live_frames, spacing, tracker, patches=None):
    if tracker in ("local", "local-phase"):
        ridge = ridge_section_shifts(profiles, baseline, spacing)
        local = local_measurements(ridge, live_frames, len(baseline))
        weak = {f: item for f, item in local.items() if item.coherent and 0.75 <= item.ratio < 1.0}
        if patches is not None and weak:
            phase = local_measurements(
                phase_section_shifts(profiles, baseline, spacing, patches), live_frames, len(baseline),
            )
            for frame, item in weak.items():
                alternative = phase.get(frame)
                if (alternative is not None and alternative.coherent and alternative.ratio >= 1.0
                        and abs(item.first_section - alternative.first_section) <= 1
                        and item.displacement * alternative.displacement > 0):
                    local[frame] = alternative
        measured = {frame: (item.displacement, item.threshold) for frame, item in local.items()}
        above = {frame: (abs(item.displacement), item.ratio) for frame, item in local.items()
                 if item.coherent and item.ratio >= 1}
        return measured, above
    if tracker == "multiscale":
        trace = track_multiscale_phase(profiles, baseline, spacing, patches).displacement_px
    else:
        trace = track_ridge(profiles, baseline, spacing).displacement_px
    measured, above = {}, {}
    for frame in live_frames:
        if frame not in trace:
            continue
        history = [trace[i] for i in range(frame - len(baseline), frame) if i in trace]
        if len(history) < 3:
            continue
        zero, threshold = baseline_level(history)
        shift = trace[frame] - zero
        measured[frame] = (shift, threshold)
        if abs(shift) >= threshold:
            above[frame] = (abs(shift), abs(shift) / threshold)
    return measured, above


def merge_motion(above_by_string):
    """Require two above-threshold samples and merge across gaps of one frame."""
    detections = []
    for sid, points in above_by_string.items():
        run = []
        for frame in sorted(points):
            if run and frame - run[-1][-1] > 2:
                run.append([])
            if not run:
                run.append([])
            run[-1].append(frame)
        for group in run:
            if len(group) < 2:
                continue
            peak = max(group, key=lambda f: points[f][0])
            detections.append(Motion(sid, group[0], peak, group[-1], *points[peak], len(group)))
    return sorted(detections, key=lambda item: (item.onset_frame, item.string_id))


def scan_video(video_path, strings, tips, tracks, regions, baseline_length, block_length, *, tracker="centerline", retry=False):
    pending = {}
    measurements = defaultdict(dict)
    above = defaultdict(dict)
    registered = 0
    decoded = 0
    fps = 0.0
    decode_and_convert = 0.0
    scan_seconds = 0.0
    with VideoReader(video_path) as video:
        fps = video.fps
        for origin, stop in zip(sorted(regions), [*sorted(regions)[1:], sys.maxsize]):
            pending.clear()
            for begin in range(origin + baseline_length, stop, block_length):
                end = min(begin + block_length, stop)
                start = perf_counter()
                pending = {index: frame for index, frame in pending.items() if index >= begin - baseline_length}
                while video.frame_index + 1 < end:
                    packet = video.read()
                    if packet is None:
                        break
                    pending[packet.frame_index] = cv2.cvtColor(packet.frame, cv2.COLOR_BGR2GRAY)
                    decoded += 1
                decode_and_convert += perf_counter() - start
                live = range(begin, min(end, video.frame_index + 1))
                if live:
                    start = perf_counter()
                    values, above_threshold, stable = scan_block(
                        pending, live, list(range(begin - baseline_length, begin)), regions[origin],
                        strings, tracks, tips, tracker=tracker, retry=retry,
                    )
                    registered += stable
                    for sid, series in values.items():
                        measurements[sid].update(series)
                    for sid, series in above_threshold.items():
                        above[sid].update(series)
                    scan_seconds += perf_counter() - start
                if video.frame_index + 1 < end:
                    break
            if video.frame_index + 1 < stop:
                break
    summary = {
        "tracker": tracker, "retry_registration": retry, "fps": fps,
        "decoded_frames": decoded, "registered_scan_frames": registered,
        "frames_with_at_least_one_string_measurement": len({i for series in measurements.values() for i in series}),
        "string_frame_measurements": sum(map(len, measurements.values())),
        "strings_in_geometry": len(strings),
        "baseline_frames": baseline_length, "block_frames": block_length,
        "seconds": {"decode_and_grayscale": round(decode_and_convert, 3), "continuous_scan": round(scan_seconds, 3)},
    }
    return merge_motion(above), measurements, summary


def match_times(first, second, tolerance):
    """Match detections one-to-one, maximizing valid pairs before minimizing timing error."""
    distances = np.abs(np.asarray(first, dtype=float)[:, None] - np.asarray(second, dtype=float))
    rows, columns = linear_sum_assignment(np.where(distances <= tolerance, distances, 1e6))
    return {int(i): int(j) for i, j in zip(rows, columns) if distances[i, j] <= tolerance}


def compare(detections, summary, reference, attacks, settings):
    fps = summary["fps"]
    covered = set()
    string_covered = defaultdict(set)
    touch_picks = []
    for row in reference["events"]:
        f0 = row["frame"]
        _, action = event_ranges(f0, settings)
        action = set(action).intersection(row["frames"]) | {f0}
        covered.update(action)
        for sid in row["strings"]:
            string_covered[int(sid)].update(action)
        if (sid := row["centerline_string"]) is not None:
            onset = row["strings"][str(sid)]["centerline"]["onset_frame"]
            touch_picks.append(Highlight(row["event_index"], sid, onset))

    continuous_times = [item.onset_frame / fps for item in detections]
    touch_times = [item.frame / fps for item in touch_picks]
    continuous_audio = match_times(continuous_times, attacks, 0.10)
    touch_audio = match_times(touch_times, attacks, 0.10)
    touch_audio_hits = set(touch_audio.values())
    continuous_audio_hits = set(continuous_audio.values())
    matches = {}
    for sid in {item.string_id for item in detections}:
        whole = [i for i, item in enumerate(detections) if item.string_id == sid]
        gated = [i for i, item in enumerate(touch_picks) if item.string_id == sid]
        paired = match_times([continuous_times[i] for i in whole], [touch_times[i] for i in gated], 0.10)
        matches.update({whole[i]: touch_picks[gated[j]].event_index for i, j in paired.items()})

    rows = []
    for i, item in enumerate(detections):
        entire_burst = range(item.onset_frame, item.last_frame + 1)
        audio = continuous_audio.get(i)
        rows.append({
            "event": i, **asdict(item), "onset_sec": round(continuous_times[i], 3),
            "outside_all_touch_action_windows": covered.isdisjoint(entire_burst),
            "outside_same_string_candidate_windows": string_covered[item.string_id].isdisjoint(entire_burst),
            "matching_touch_event": matches.get(i),
            "matched_audio_attack_sec": None if audio is None else round(attacks[audio], 3),
            "audio_attack_unmatched_by_touch_centerline": audio is not None and audio not in touch_audio_hits,
        })
    summary.update({
        "touch_events": len(reference["events"]), "touch_triggered_picks": len(touch_picks),
        "continuous_motion_bursts": len(detections), "matching_string_and_time_picks": len(matches),
        "frames_in_any_touch_action_window": len(covered & set(range(summary["decoded_frames"]))),
        "continuous_bursts_outside_all_touch_windows": sum(row["outside_all_touch_action_windows"] for row in rows),
        "continuous_bursts_outside_same_string_candidate_windows": sum(row["outside_same_string_candidate_windows"] for row in rows),
        "audio_attack_total": len(attacks),
        "audio_attack_tolerance_sec": 0.10,
        "audio_attack_matches_touch": len(touch_audio_hits),
        "audio_attack_matches_continuous": len(continuous_audio_hits),
        "audio_attacks_matched_by_both": len(touch_audio_hits & continuous_audio_hits),
        "audio_attacks_matched_only_by_continuous": len(continuous_audio_hits - touch_audio_hits),
        "audio_attacks_matched_only_by_touch": len(touch_audio_hits - continuous_audio_hits),
        "audio_matches_outside_all_touch_windows": sum(
            row["matched_audio_attack_sec"] is not None and row["outside_all_touch_action_windows"] for row in rows
        ),
        "audio_matches_outside_same_string_candidate_windows": sum(
            row["matched_audio_attack_sec"] is not None and row["outside_same_string_candidate_windows"] for row in rows
        ),
    })
    return rows, touch_picks


def compare_continuous(rows, reference_rows, fps):
    """Pair continuous detections by string and onset, and compare audio timing separately."""
    matched = sum(
        len(match_times(
            [row["onset_frame"] / fps for row in rows if row["string_id"] == sid],
            [row["onset_frame"] / fps for row in reference_rows if row["string_id"] == sid],
            0.10,
        )) for sid in {row["string_id"] for row in rows}
    )
    current_audio = {row["matched_audio_attack_sec"] for row in rows if row["matched_audio_attack_sec"] is not None}
    reference_audio = {row["matched_audio_attack_sec"] for row in reference_rows if row["matched_audio_attack_sec"] is not None}
    return {
        "same_string_onset_matches": matched,
        "unmatched_current_motion": len(rows) - matched,
        "unmatched_reference_motion": len(reference_rows) - matched,
        "audio_attacks_matched_by_both_continuous": len(current_audio & reference_audio),
        "audio_attacks_matched_only_by_current": len(current_audio - reference_audio),
        "audio_attacks_matched_only_by_reference": len(reference_audio - current_audio),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("reference", type=Path, help="Saved touch-triggered centerline comparison")
    parser.add_argument("output", type=Path)
    parser.add_argument("--body-roi", nargs=4, type=int, required=True)
    parser.add_argument("--body-roi-from", nargs=5, action="append", type=int, default=[])
    parser.add_argument("--config", type=Path,
                        default=REPO_DIR / "saung_strike_video_farneback_rules/configs/config.yaml")
    parser.add_argument("--block-frames", type=int, default=16,
                        help="Refresh instrument registration after this many scanned frames")
    parser.add_argument("--tracker", choices=("centerline", "multiscale", "local", "local-phase"), default="centerline")
    parser.add_argument("--retry-registration", action="store_true")
    parser.add_argument("--continuous-reference", type=Path,
                        help="Compare and render against another continuous comparison.json")
    parser.add_argument("--annotate", action="store_true")
    args = parser.parse_args()
    regions = {0: tuple(args.body_roi)}
    for begin, *roi in args.body_roi_from:
        if begin <= 0 or begin in regions:
            parser.error("Specify unique positive frame numbers for ROI changes")
        regions[begin] = tuple(roi)
    if min(b - a for a, b in zip(sorted(regions), [*sorted(regions)[1:], sys.maxsize])) < 10:
        parser.error("Leave at least 10 frames between registration ROI changes")
    if args.block_frames < 1:
        parser.error("--block-frames must be positive")
    cv2.setNumThreads(1)
    strings, tips, tracks = geometry_from_frames(args.geometry)
    if not strings:
        parser.error("No strings were found in the geometry export")
    args.output.mkdir(parents=True, exist_ok=True)
    detections, measurements, summary = scan_video(
        args.video, strings, tips, tracks, regions, 8, args.block_frames,
        tracker=args.tracker, retry=args.retry_registration,
    )
    # Save the visual results before reading either the audio or touch timestamps.
    (args.output / "continuous_motion.json").write_text(
        json.dumps({"scan": summary, "motion": [asdict(item) for item in detections]}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Scanned {summary['decoded_frames']} frames, found {len(detections)} motion bursts", flush=True)
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if abs(summary["fps"] - reference["summary"]["fps"]) > 0.01:
        raise ValueError("Video FPS differs from the touch-triggered reference")
    audio = load_audio_mono(args.audio)
    if not audio.ok:
        raise ValueError(audio.error)
    attacks = find_audio_attack_times(audio.audio, audio.sr, hop_length=128)
    settings = window_settings(yaml.safe_load(args.config.read_text(encoding="utf-8")), summary["fps"])
    rows, touch_picks = compare(detections, summary, reference, attacks, settings)
    continuous_reference = None
    if args.continuous_reference is not None:
        continuous_reference = json.loads(args.continuous_reference.read_text(encoding="utf-8"))
        reference_summary = continuous_reference["summary"]
        for key in ("fps", "decoded_frames", "baseline_frames", "block_frames"):
            if summary[key] != reference_summary[key]:
                raise ValueError(f"Continuous reference uses different video or scan settings ({key})")
        if not np.array_equal(attacks, continuous_reference["audio_attacks_sec"]):
            raise ValueError("Continuous reference uses a different audio attack timeline")
        summary["continuous_comparison"] = compare_continuous(rows, continuous_reference["motion"], summary["fps"])
    (args.output / "comparison.json").write_text(
        json.dumps({"summary": summary, "audio_attacks_sec": attacks, "motion": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    if rows:
        with (args.output / "events.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (args.output / "displacement.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("frame", "time_sec", "string_id", "displacement_px", "threshold_px"))
        for sid, series in sorted(measurements.items()):
            for frame, (shift, threshold) in series.items():
                writer.writerow((frame, round(frame / summary["fps"], 3), sid, round(shift, 4), round(threshold, 4)))
    print(json.dumps(summary, indent=2), flush=True)
    if args.annotate:
        continuous_picks = [Highlight(i, item.string_id, item.onset_frame) for i, item in enumerate(detections)]
        tracker_titles = {
            "centerline": "Continuous centerline", "multiscale": "Continuous multiscale phase",
            "local": "Local section centerline", "local-phase": "Local sections + phase",
        }
        right_title = tracker_titles[args.tracker]
        if args.retry_registration and args.tracker == "centerline":
            right_title = "Centerline with stabilization retry"
        left_picks, left_title = touch_picks, "Touch-triggered centerline"
        left_caption = "Motion around detected contacts"
        filename = "touch_vs_continuous.mp4"
        if continuous_reference is not None:
            left_picks = [Highlight(row["event"], row["string_id"], row["onset_frame"])
                          for row in continuous_reference["motion"]]
            left_title = tracker_titles[continuous_reference["summary"].get("tracker", "centerline")]
            left_caption = "Motion scanned without touch triggers"
            filename = "continuous_comparison.mp4"
        render_highlights(
            args.video, args.output / filename, args.geometry, summary["fps"], 0.24,
            left_picks, continuous_picks, (left_title, right_title), (CYAN, MAGENTA),
            (left_caption, "Motion scanned without touch triggers"),
        )


if __name__ == "__main__":
    main()
