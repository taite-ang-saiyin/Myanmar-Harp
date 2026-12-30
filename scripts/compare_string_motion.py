"""Compare string motion trackers on a saved video analysis."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
from matplotlib import pyplot as plt

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from saung_strike_video_farneback_rules.src.centerline import (
    StringTrace, collect_motion_profiles, score_motion_profiles, select_motion_trace,
)
from saung_strike_video_farneback_rules.src.joint_motion import measure_joint_displacement, neighbor_offsets
from saung_strike_video_farneback_rules.src.multiscale_phase import measure_multiscale_phase
from saung_strike_video_farneback_rules.src.phase_motion import measure_phase_displacement
from saung_strike_video_farneback_rules.src.steger_motion import measure_steger_displacement
from saung_strike_video_farneback_rules.src.template_motion import measure_template_displacement
from saung_strike_video_farneback_rules.src.strings import StringGeometry
from saung_strike_video_farneback_rules.src.windows import (
    TouchEvent,
    build_dynamic_action_windows,
    build_frame_windows,
    event_frame_index,
    load_frames_for_indices,
    process_single_event_windows,
)


def geometry_from_frames(path: Path) -> tuple[list[StringGeometry], dict[int, np.ndarray], dict[int, dict[int, np.ndarray]]]:
    samples = {}
    tips = {}
    tracks = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            frame = json.loads(line)
            for sid, *endpoints in frame["strings"]:
                samples.setdefault(sid, []).append(endpoints)
            index = frame["frame_index"]
            tracks[index] = {sid: np.asarray(endpoints, dtype=np.float32).reshape(2, 2)
                             for sid, *endpoints in frame["strings"]}
            tips[index] = np.asarray(list(frame.get("right_fingertips", {}).values()), dtype=np.float32)
    strings = []
    for sid, endpoints in sorted(samples.items()):
        # The video pipeline uses the component-wise median of its per-frame endpoints.
        points = np.median(np.asarray(endpoints, dtype=np.float32), axis=0).reshape(2, 2)
        strings.append(StringGeometry(sid, "endpoints", tuple(tuple(map(float, p)) for p in points)))
    return strings, tips, tracks


def make_touch_event(row: dict, index: int) -> TouchEvent:
    return TouchEvent(
        timestamp_sec=row["time_sec"],
        hand_side="right",
        finger_type=row["finger_type"],
        touched_string_id=row["touched_id"],
        touch_conf=row["touch_conf"],
        contact_x=row["contact_x"],
        contact_y=row["contact_y"],
        finger_x=row.get("finger_x"),
        finger_y=row.get("finger_y"),
        row_index=index,
        distance_px=row.get("distance_px"),
    )


def window_settings(config: dict, fps: float) -> dict:
    windows, roi = config["windows"], config["ROI"]
    masks = config["masking"]
    return {
        "fps": fps,
        "baseline_len": max(1, round(windows["baseline_sec"] * fps)),
        "action_len": max(1, round(windows["action_sec"] * fps)),
        "action_start_frame_offset": windows["action_start_frame_offset"],
        "baseline_gap_frames": windows["baseline_gap_frames"],
        "dynamic_action_enabled": windows["dynamic_action_enabled"],
        "dynamic_offsets": windows["dynamic_offsets"],
        "dynamic_select_metric": windows["dynamic_select_metric"],
        **config["candidates"],
        **{key: roi[key] for key in (
            "roi_h", "roi_w", "trim_ends_ratio", "center_band_h", "adaptive_height_ratio",
            "min_roi_h", "max_roi_h", "min_neighbor_distance_px", "border_mode",
            "constant_border_value", "reject_if_out_of_frame", "min_inside_fraction",
        )},
        "adaptive_roi_enabled": roi["adaptive_enabled"],
        "enable_hand_mask": masks["enable_hand_mask"],
        "hand_mask_expand_px": masks["hand_mask_expand_px"],
        "hand_mask_mode": masks["mode"],
        "contact_band_exclusion_px": masks["contact_band_exclusion_px"],
        "mask_contact_region": masks["mask_contact_region"],
        "farneback_params": config["farneback_params"],
        "dy_thr": config["vibration"]["dy_thr"],
        "stabilize_enabled": config["stabilization"]["enabled"],
        **config["frame_transitions"],
    }


def frame_indices(f0: int, settings: dict) -> list[int]:
    timing = dict(f0=f0, baseline_len=settings["baseline_len"], action_len=settings["action_len"])
    gap = settings["baseline_gap_frames"]
    if settings["dynamic_action_enabled"]:
        baseline, windows = build_dynamic_action_windows(
            **timing, baseline_gap=gap, candidate_offsets=settings["dynamic_offsets"],
        )
        action = [index for frames in windows.values() for index in frames]
    else:
        baseline, action = build_frame_windows(
            **timing, baseline_gap_frames=gap, action_start_frame_offset=settings["action_start_frame_offset"],
        )
    return sorted(set([f0, *baseline, *action]))


def render_plots(events: list[dict], fps: float, path: Path, *, challenger: str | None = None) -> None:
    left_method, right_method = ("centerline", challenger) if challenger else ("farneback", "centerline")
    left_key, right_key = f"{left_method}_string", f"{right_method}_string"
    decision_key = f"{right_method}_decision"
    shown = []
    for predicate in (
        lambda row: row[left_key] is not None and row[right_key] == row[left_key],
        lambda row: row[left_key] is not None and row[right_key] is not None and row[right_key] != row[left_key],
        lambda row: row[left_key] is not None and row[right_key] is None,
        lambda row: row[left_key] is None and row[right_key] is not None,
        lambda row: row[decision_key] == "ambiguous_strings",
        lambda row: row[decision_key] == "insufficient_visibility",
    ):
        matches = [row for row in events if predicate(row) and row not in shown]
        if matches:
            shown.append(matches[len(matches) // 2])
    if not shown:
        shown = [events[0]]

    fig, axes = plt.subplots(
        len(shown), 2, figsize=(12, 2.65 * len(shown)), squeeze=False, sharey="row" if challenger else False,
    )
    names = {
        "farneback": "Farnebäck", "centerline": "Centerline", "phase": "Local phase",
        "template": "1D template", "steger": "Steger ridge", "joint": "Joint subpixel",
        "multiscale": "Multiscale phase",
    }
    for row, pair in zip(shown, axes):
        touched = row["touched_string"]
        relevant = {touched, row[left_key], row[right_key]}
        relevant.update(sorted(row["strings"], key=lambda sid: abs(sid - touched))[:3])
        relevant = sorted(relevant.intersection(row["strings"]))
        relative = [(index - row["frame"]) * 1000 / fps for index in row["frames"]]
        for axis, method in zip(pair, (left_method, right_method)):
            for sid in relevant:
                data = row["strings"][sid]
                color = plt.cm.tab10((sid - 1) % 10)
                label = f"String {sid}" + (" (touch)" if sid == touched else "")
                series = data["farneback_score"] if method == "farneback" else data[method]["displacement_px"]
                axis.plot(relative, [series.get(i, np.nan) for i in row["frames"]],
                          color=color, marker=".", label=label)
                if method != "farneback" and (onset := data[method]["onset_frame"]) is not None:
                    axis.scatter((onset - row["frame"]) * 1000 / fps, series[onset],
                                 marker="D", s=26, color=color, zorder=3)
            winner = row[f"{method}_string"]
            result = row["farneback_label"] if method == "farneback" else row[f"{method}_decision"]
            if winner is not None:
                result = f"string {winner}"
            stamp = f'#{row["event_index"]} · {row["time_sec"]:.3f} s · '
            axis.set_title(f'{stamp if method == left_method else ""}{names[method]} {result.replace("_", " ")}')
            axis.set_ylabel("Vibration score" if method == "farneback" else "Signed displacement (px)")
            if method != "farneback":
                axis.axhline(0, color="0.8", linewidth=0.75)
            axis.axvline(0, color="0.55", linestyle="--", linewidth=0.9)
            axis.set_xlabel("Time relative to touch (ms)")
            axis.grid(alpha=0.2)
            if relevant:
                axis.legend(loc="upper right", fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def evaluate_labels(labels: dict[int, int], events: list[dict], challenger: str | None) -> dict | None:
    graded = [event for event in events if event["event_index"] in labels]
    if not graded:
        return None
    results = {"labeled_events": len(graded)}
    methods = ["farneback", "centerline"] + ([challenger] if challenger else [])
    for method in methods:
        predictions = []
        for event in graded:
            prediction = event[f"{method}_string"]
            if event.get(f"{method}_decision") in {
                "ambiguous_strings", "insufficient_visibility",
            }:
                continue
            predictions.append((prediction or 0, labels[event["event_index"]]))
        results[method] = {
            "covered": len(predictions),
            "correct": sum(pred == actual for pred, actual in predictions),
            "missed_plucks_on_covered": sum(pred == 0 and actual > 0 for pred, actual in predictions),
            "false_plucks": sum(pred > 0 and actual == 0 for pred, actual in predictions),
            "wrong_strings": sum(pred > 0 and actual > 0 and pred != actual for pred, actual in predictions),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("decisions", type=Path, help="Saved *_right_decision_events.json")
    parser.add_argument("geometry", type=Path, help="Saved *_strings_by_frame.jsonl")
    parser.add_argument("--body-roi", type=int, nargs=4, required=True, metavar=("X", "Y", "W", "H"),
                        help="Textured fixed part of the harp body in source pixels")
    parser.add_argument("--body-roi-from", type=int, nargs=5, action="append",
                        metavar=("FRAME", "X", "Y", "W", "H"),
                        help="Use a different registration region from this touch frame onward")
    parser.add_argument("--local-geometry", action="store_true",
                        help="Anchor profile samples to registered endpoints from the pre-touch frames")
    parser.add_argument("--output", type=Path, default=Path("outputs/string-motion"))
    parser.add_argument("--config", type=Path,
                        default=REPO_DIR / "saung_strike_video_farneback_rules/configs/config.yaml")
    parser.add_argument("--event-index", type=int, action="append", help="Zero-based index, repeat to select events")
    parser.add_argument("--labels", type=Path, help="CSV with event_index,plucked_string; 0 means no pluck")
    extra = parser.add_mutually_exclusive_group()
    extra.add_argument("--include-phase", dest="challenger", action="store_const", const="phase",
                       help="Compare local phase with the centerline trace")
    extra.add_argument("--include-template", dest="challenger", action="store_const", const="template",
                       help="Compare 1D template matching with the centerline trace")
    extra.add_argument("--include-steger", dest="challenger", action="store_const", const="steger",
                       help="Compare Steger ridge localization with the centerline trace")
    extra.add_argument("--include-joint", dest="challenger", action="store_const", const="joint",
                       help="Compare joint subpixel fitting with the centerline trace")
    extra.add_argument("--include-multiscale", dest="challenger", action="store_const", const="multiscale",
                       help="Compare multiscale phase tracking with the centerline trace")
    args = parser.parse_args()
    regions = {0: args.body_roi}
    for start, *roi in args.body_roi_from or []:
        if start <= 0 or start in regions:
            parser.error("--body-roi-from requires unique positive frame indices")
        regions[start] = roi
    if any(min(roi[2:]) < 24 for roi in regions.values()):
        parser.error("--body-roi width and height must be at least 24 pixels")
    payload = json.loads(args.decisions.read_text(encoding="utf-8"))
    rows = payload["right_decision_events"]
    indices = sorted(set(args.event_index)) if args.event_index else list(range(len(rows)))
    if not indices or indices[0] < 0 or indices[-1] >= len(rows):
        parser.error("No valid event selection")
    fps = float(payload["fps"])
    if fps <= 0:
        parser.error("The saved decisions must provide a positive frame rate")
    strings, fingertips, tracks = geometry_from_frames(args.geometry)
    if not strings:
        parser.error("The per-frame export contains no string geometry")
    settings = window_settings(yaml.safe_load(args.config.read_text(encoding="utf-8")), fps)
    if settings["stabilize_enabled"]:
        parser.error("Use a Farnebäck configuration with global stabilization disabled for this comparison")
    labels = {}
    if args.labels:
        with args.labels.open(newline="", encoding="utf-8-sig") as stream:
            labels = {int(row["event_index"]): int(row["plucked_string"]) for row in csv.DictReader(stream)
                      if row["plucked_string"].strip()}
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    events = []
    elapsed = {"frame_loading": 0.0, "farneback_scoring": 0.0, "shared_sampling": 0.0, "centerline_scoring": 0.0}
    challenger = args.challenger
    if challenger:
        measure_challenger = {
            "phase": measure_phase_displacement, "template": measure_template_displacement,
            "steger": measure_steger_displacement,
        }.get(challenger)
        elapsed[f"{challenger}_scoring"] = 0.0
    candidate_mismatches = 0
    for index in indices:
        saved = rows[index]
        touch = make_touch_event(saved, index)
        f0 = event_frame_index(touch.timestamp_sec, fps)
        start = perf_counter()
        frames, _ = load_frames_for_indices(
            video_path=args.video, frame_indices=frame_indices(f0, settings),
        )
        elapsed["frame_loading"] += perf_counter() - start
        start = perf_counter()
        window = process_single_event_windows(
            video_path=args.video, event=touch, strings=strings, preloaded_frames=frames, **settings,
        )
        elapsed["farneback_scoring"] += perf_counter() - start
        if f0 in frames and window.frames_for_event is not None:
            window.frames_for_event.setdefault(f0, frames[f0])
        start = perf_counter()
        roi = regions[max(start_frame for start_frame in regions if start_frame <= f0)]
        section_geometry = {} if challenger == "joint" else None
        section_patches = {} if challenger == "multiscale" else None
        sections, registered = collect_motion_profiles(
            window, strings, tuple(roi), fingertips, endpoints_by_frame=tracks if args.local_geometry else None,
            section_geometry=section_geometry,
            section_patches=section_patches,
        )
        elapsed["shared_sampling"] += perf_counter() - start
        start = perf_counter()
        traces, winner, decision = score_motion_profiles(window, sections)
        elapsed["centerline_scoring"] += perf_counter() - start
        ranking = saved.get("decision_debug", {}).get("candidate_ranking", [])
        exported_ids = {r["candidate_string_id"] for r in ranking if r["source"] == "event_candidates"}
        candidate_mismatches += bool(exported_ids and exported_ids != set(window.candidates))
        row = {
            "event_index": index,
            "frame": window.f0,
            "time_sec": touch.timestamp_sec,
            "touched_string": touch.touched_string_id,
            "farneback_label": saved["label"],
            "farneback_string": saved.get("struck_id"),
            "centerline_decision": decision,
            "centerline_string": winner,
            "registered_frames": registered,
            "frames": sorted(window.frames_for_event or {}),
            "strings": {
                sid: {"farneback_score": window.candidate_results[sid].score_by_frame,
                      "centerline": asdict(traces[sid])} for sid in window.candidates
            },
        }
        if challenger:
            start = perf_counter()
            if section_geometry is not None:
                action = sorted({window.f0, *window.action_frames})
                fitted = {
                    sid: measure_joint_displacement(
                        profiles, window.baseline_frames, action, spacing,
                        neighbor_offsets(sid, *section_geometry[sid]),
                    ) if sid in section_geometry else StringTrace()
                    for sid, (profiles, spacing) in sections.items()
                }
                other_traces, other_winner, other_decision = select_motion_trace(touch.touched_string_id, fitted)
            elif section_patches is not None:
                action = sorted({window.f0, *window.action_frames})
                fitted = {
                    sid: measure_multiscale_phase(profiles, window.baseline_frames, action, spacing, section_patches[sid])
                    for sid, (profiles, spacing) in sections.items()
                }
                other_traces, other_winner, other_decision = select_motion_trace(touch.touched_string_id, fitted)
            else:
                other_traces, other_winner, other_decision = score_motion_profiles(window, sections, measure_challenger)
            elapsed[f"{challenger}_scoring"] += perf_counter() - start
            row[f"{challenger}_string"] = other_winner
            row[f"{challenger}_decision"] = other_decision
            for sid, trace in other_traces.items():
                row["strings"][sid][challenger] = asdict(trace)
        events.append(row)
        if len(events) % 50 == 0:
            print(f"Compared {len(events)}/{len(indices)} events", flush=True)

    farneback_plucks = sum(row["farneback_string"] is not None for row in events)
    centerline_plucks = sum(row["centerline_string"] is not None for row in events)
    same_plucks = sum(row["farneback_string"] == row["centerline_string"] and row["centerline_string"] is not None
                      for row in events)
    summary = {
        "events": len(events),
        "fps": fps,
        "body_roi": args.body_roi,
        "body_roi_changes": {frame: roi for frame, roi in sorted(regions.items()) if frame},
        "geometry": "registered_pre_touch_endpoints" if args.local_geometry else "clip_median_endpoints",
        "farneback_strikes": farneback_plucks,
        "centerline_motion_detections": centerline_plucks,
        "same_string_detected": same_plucks,
        "different_strings_detected": sum(
            row["farneback_string"] is not None and row["centerline_string"] is not None
            and row["farneback_string"] != row["centerline_string"] for row in events
        ),
        "centerline_outcomes": {label: sum(row["centerline_decision"] == label for row in events)
                                for label in sorted({row["centerline_decision"] for row in events})},
        "saved_candidate_set_mismatches": candidate_mismatches,
        "seconds": {key: round(value, 3) for key, value in elapsed.items()},
        "label_evaluation": evaluate_labels(labels, events, challenger),
    }
    if challenger:
        pick_key, decision_key = f"{challenger}_string", f"{challenger}_decision"
        both = [row for row in events if row["centerline_string"] is not None and row[pick_key] is not None]
        other_picks = sum(row[pick_key] is not None for row in events)
        same = sum(row["centerline_string"] == row[pick_key] for row in both)
        summary.update({
            f"{challenger}_motion_detections": other_picks,
            f"{challenger}_outcomes": {label: sum(row[decision_key] == label for row in events)
                                       for label in sorted({row[decision_key] for row in events})},
            "shared_motion_events": len(both),
            f"{challenger}_centerline_same_string": same,
            f"{challenger}_centerline_different_strings": len(both) - same,
        })
    (args.output / "comparison.json").write_text(
        json.dumps({"summary": summary, "events": events}, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    render_plots(events, fps, args.output / "comparison.png", challenger=challenger)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
