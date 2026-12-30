"""Rank strings around independently detected audio attacks, then score the labeled interval."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
from math import ceil, floor, isfinite
import sys

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from saung_strike_video_farneback_rules.src.centerline import (
    StringTrace, _profiles, _section_grid, baseline_level, instrument_transforms, record_frame,
    registered_strings, ridge_section_shifts,
)
from saung_strike_video_farneback_rules.src.exposure_motion import coherent_exposure, exposure_changes
from saung_strike_video_farneback_rules.src.local_string_motion import retry_registration
from saung_strike_video_farneback_rules.src.ridge_width import coherent_broadening, ridge_width_changes
from saung_strike_video_farneback_rules.src.video_reader import VideoReader
from scripts.compare_continuous_centerline import match_times
from scripts.compare_string_motion import geometry_from_frames
from scripts.evaluate_vibration_ground_truth import Event, read_events, score
from src.audio.load import load_audio_mono
from src.audio.onset import find_audio_attack_times


LOOK_BEFORE_SEC = 0.10
LOOK_AFTER_SEC = 0.20
BASELINE_SEC = 0.25


@dataclass(frozen=True)
class Candidate:
    string_id: int
    frame: int
    displacement_px: float
    threshold_px: float
    score: float
    baseline_samples: int
    visible_samples: int
    first_section: int | None

    @property
    def qualifies(self) -> bool:
        return abs(self.displacement_px) >= self.threshold_px


@dataclass(frozen=True)
class WidthCandidate:
    string_id: int
    frame: int
    broadening_px: float
    threshold_px: float
    score: float
    supporting_frames: int
    first_section: int

    @property
    def qualifies(self) -> bool:
        return self.broadening_px >= self.threshold_px and self.supporting_frames >= 2


@dataclass(frozen=True)
class ExposureCandidate:
    string_id: int
    frame: int
    apparent_amplitude_px: float
    fit_gain_ratio: float
    score: float
    supporting_frames: int
    first_section: int

    @property
    def qualifies(self) -> bool:
        return self.fit_gain_ratio >= 1 and self.supporting_frames >= 2


def candidate_priority(item: Candidate | WidthCandidate | ExposureCandidate):
    return item.qualifies, item.score


def attack_frames(attack, previous, following, fps, last_frame):
    """Keep nearby attacks from borrowing the same action frames."""
    first = max(0, ceil((attack - LOOK_BEFORE_SEC) * fps))
    last = min(last_frame, floor((attack + LOOK_AFTER_SEC) * fps))
    if previous is not None:
        first = max(first, floor((previous + attack) * fps / 2) + 1)
    if following is not None:
        last = min(last, floor((attack + following) * fps / 2))
    baseline = list(range(max(0, first - round(BASELINE_SEC * fps)), first))
    return baseline, list(range(first, last + 1))


def score_span(sid, quiet, action, attack_frame, fps, first_section=None):
    if len(quiet) < 3 or not action:
        return None
    zero, threshold = baseline_level(quiet)
    candidates = []
    for frame, values in action.items():
        delta = float(np.median(values)) - zero
        if first_section is not None and np.any((values - zero) * np.sign(delta) < 0.60 * threshold):
            continue
        # Prefer evidence close to the attack. Allow a single observed displacement.
        weight = 1 / (1 + abs(frame - attack_frame) / fps / LOOK_AFTER_SEC)
        candidates.append(Candidate(
            sid, frame, delta, threshold, abs(delta) / threshold * weight,
            len(quiet), len(action), first_section,
        ))
    return max(candidates, key=candidate_priority, default=None)


def score_width(sid, widths, action, attack, fps):
    observations = {
        f: evidence for f in action if f in widths and (evidence := coherent_broadening(*widths[f])) is not None
    }
    candidates = []
    for frame, (width, threshold, section) in observations.items():
        nearby = sum(abs(f - frame) <= 2 and abs(start - section) <= 1
                     for f, (_, _, start) in observations.items())
        weight = 1 / (1 + abs(frame / fps - attack) / LOOK_AFTER_SEC)
        candidates.append(WidthCandidate(sid, frame, width, threshold, width / threshold * weight, nearby, section))
    return max(candidates, key=candidate_priority, default=None)


def score_exposure(sid, changes, action, attack, fps):
    observations = {
        f: evidence for f in action if f in changes and (evidence := coherent_exposure(*changes[f])) is not None
    }
    candidates = []
    for frame, (amplitude, strength, section) in observations.items():
        nearby = sum(abs(f - frame) <= 2 and abs(start - section) <= 1
                     for f, (_, _, start) in observations.items())
        weight = 1 / (1 + abs(frame / fps - attack) / LOOK_AFTER_SEC)
        candidates.append(ExposureCandidate(sid, frame, amplitude, strength, strength * weight, nearby, section))
    return max(candidates, key=candidate_priority, default=None)


def rank_strings(gray, baseline, action, attack, fps, body_roi, strings, tips, tracks, *,
                 include_blur=False, include_exposure=False):
    whole, local, blur, exposure = [], [], [], []
    rankings = [whole, local]
    if include_blur:
        rankings.append(blur)
    if include_exposure:
        rankings.append(exposure)
    if len(baseline) < 3 or not action:
        return rankings
    available = {i: gray[i] for i in baseline + action if i in gray}
    anchor = baseline[-1]
    transforms = retry_registration(available, instrument_transforms(available, anchor, body_roi), body_roi)
    geometries = registered_strings(strings, tracks, transforms, baseline)
    missing_tips = np.empty((0, 2))
    for string in geometries:
        sid = int(string.string_id)
        grid, spacing = _section_grid(string, None, geometries)
        if not len(grid):
            continue
        profiles = {
            frame: _profiles(available[frame], grid, matrix, tips.get(frame, missing_tips))
            for frame, matrix in transforms.items()
        }
        if include_blur:
            width = score_width(sid, ridge_width_changes(profiles, baseline, spacing), action, attack, fps)
            if width is not None:
                blur.append(width)
        if include_exposure:
            blurred = score_exposure(sid, exposure_changes(profiles, baseline, spacing), action, attack, fps)
            if blurred is not None:
                exposure.append(blurred)
        offsets = ridge_section_shifts(profiles, baseline, spacing)
        motion = StringTrace()
        for frame, values in offsets.items():
            record_frame(motion, frame, values[np.isfinite(values)])
        trace = motion.displacement_px
        candidate = score_span(
            sid, [trace[f] for f in baseline if f in trace],
            {f: np.asarray([trace[f]]) for f in action if f in trace}, attack * fps, fps,
        )
        if candidate is not None:
            whole.append(candidate)

        windows = {f: sliding_window_view(values, 3) for f, values in offsets.items()}
        best = None
        for start in range(len(grid) - 2):
            span = {f: groups[start] for f, groups in windows.items()
                    if np.isfinite(groups[start]).all() and np.ptp(groups[start]) <= 0.55}
            candidate = score_span(
                sid, [float(np.median(span[f])) for f in baseline if f in span],
                {f: span[f] for f in action if f in span}, attack * fps, fps, first_section=start,
            )
            if candidate is not None and (best is None or candidate_priority(candidate) > candidate_priority(best)):
                best = candidate
        if best is not None:
            local.append(best)
    return [sorted(items, key=lambda c: -c.score) for items in rankings]


def format_ranking(items, limit):
    # Each method has a minimum evidence requirement for a reported candidate.
    qualified = [item for item in items if item.qualifies]
    return [item.string_id for item in qualified[:limit]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--end", type=float, required=True, help="Exclusive analysis end, starting at 0 s")
    parser.add_argument("--score-end", type=float, help="Score only the labeled interval up to this time")
    parser.add_argument("--body-roi", type=int, nargs=4, required=True)
    parser.add_argument("--body-roi-from", type=int, nargs=5, action="append", default=[])
    parser.add_argument("--continuous-reference", type=Path)
    parser.add_argument("--existing-audio", type=Path, help="Optional existing *_right_audio_decision_events.json")
    parser.add_argument("--include-blur", action="store_true", help="Also rank strings by coherent ridge broadening")
    parser.add_argument("--include-exposure", action="store_true", help="Also fit the sinusoidal exposure model")
    args = parser.parse_args()
    if not isfinite(args.end) or args.end <= 0:
        parser.error("Use a positive end time")
    score_end = args.end if args.score_end is None else args.score_end
    if not 0 < score_end <= args.end:
        parser.error("The labeled interval must end within the analysis interval")
    cv2.setNumThreads(1)
    regions = {0: tuple(args.body_roi)}
    for start, *roi in args.body_roi_from:
        if start <= 0 or start in regions:
            parser.error("ROI change frames must be positive and unique")
        regions[start] = tuple(roi)
    strings, tips, tracks = geometry_from_frames(args.geometry)
    audio = load_audio_mono(args.audio)
    if not audio.ok:
        raise ValueError(audio.error)
    attacks = find_audio_attack_times(audio.audio, audio.sr, hop_length=128)
    gray = {}
    with VideoReader(args.video) as video:
        fps = video.fps
        while video.frame_index < ceil((args.end + LOOK_AFTER_SEC) * fps):
            packet = video.read()
            if packet is None:
                break
            gray[packet.frame_index] = cv2.cvtColor(packet.frame, cv2.COLOR_BGR2GRAY)
    if not gray or not strings:
        raise ValueError("A readable clip and detected string geometry are required")
    modes = {name: [] for name in ("Audio-timed whole string", "Audio-timed local sections")}
    if args.include_blur:
        modes["Audio-timed ridge broadening"] = []
    if args.include_exposure:
        modes["Audio-timed sinusoidal exposure blur"] = []
    shortlists = {name: [] for name in modes}
    rows = []
    for index, attack in enumerate(attacks):
        if attack >= args.end:
            break
        previous = attacks[index - 1] if index else None
        following = attacks[index + 1] if index + 1 < len(attacks) else None
        baseline, action = attack_frames(attack, previous, following, fps, max(gray))
        origin = max(start for start in regions if start <= round(attack * fps))
        region_end = min((start for start in regions if start > origin), default=max(gray) + 1)
        baseline = [f for f in baseline if origin <= f < region_end]
        action = [f for f in action if origin <= f < region_end]
        rankings = rank_strings(
            gray, baseline, action, attack, fps, regions[origin], strings, tips, tracks, include_blur=args.include_blur,
            include_exposure=args.include_exposure,
        )
        for name, ranking in zip(modes, rankings, strict=True):
            picks = format_ranking(ranking, 2)
            modes[name].extend(Event(sid, attack) for sid in picks[:1])
            shortlists[name].extend(Event(sid, attack) for sid in picks)
            rows.append({
                "method": name, "attack_sec": attack, "selected_string": picks[0] if picks else None,
                "second_candidate": picks[1] if len(picks) > 1 else None,
                "baseline_frames": baseline, "action_frames": action, "ranked": [asdict(c) for c in ranking],
            })
    # Manual labels are used only for scoring, after all attack candidates are chosen.
    labeled = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    if labeled.get("version") != 1 or score_end > labeled["video"]["durationSec"]:
        parser.error("The label file must cover the requested scoring interval")
    truth = [Event(row["stringId"], row["startSec"]) for row in labeled["events"]
             if row["type"] == "pluck" and 0 <= row["startSec"] < score_end]
    if not truth:
        parser.error("No plucks are labeled in the selected interval")
    if args.continuous_reference:
        modes["Continuous centerline + stabilization retry"] = read_events(args.continuous_reference, None, 0, score_end)
    if args.existing_audio:
        data = json.loads(args.existing_audio.read_text(encoding="utf-8-sig"))
        modes["Existing audio pipeline"] = [
            Event(event["decision"]["struck_string_id"], event["audio"]["onset_time_sec"])
            for event in data["events"]
            if event["decision"]["struck_string_id"] is not None
            and 0 <= event["audio"]["onset_time_sec"] < score_end
        ]
    results, details = {}, []
    for name, predictions in {**modes, **{name + " top-two review": events for name, events in shortlists.items()}}.items():
        results[name], by_event = score(truth, [event for event in predictions if event.time_sec < score_end], LOOK_BEFORE_SEC)
        details.extend({"method": name, **row} for row in by_event)
    labeled_times = sorted({item.time_sec for item in truth})
    audio_times = [time for time in attacks if 0 <= time < args.end]
    summary = {
        "video": labeled["video"]["name"], "interval_sec": [0, args.end], "scored_interval_sec": [0, score_end], "fps": fps,
        "labeled_plucks": len(truth), "unique_label_times": len(labeled_times),
        "audio_attacks": len(audio_times), "labeled_times_with_an_attack": len(
            match_times(labeled_times, audio_times, LOOK_BEFORE_SEC)
        ),
        "match_tolerance_ms": round(1000 * LOOK_BEFORE_SEC),
        "look_before_ms": round(1000 * LOOK_BEFORE_SEC), "look_after_ms": round(1000 * LOOK_AFTER_SEC),
        "methods": results,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.json").write_text(
        json.dumps({"summary": summary, "audio_rankings": rows}, indent=2) + "\n", encoding="utf-8",
    )
    for filename, records in (
        ("scores.csv", [{"method": name, **result} for name, result in results.items()]),
        ("event_matches.csv", details),
        ("attack_picks.csv", [{k: v for k, v in row.items() if k not in {"ranked", "baseline_frames", "action_frames"}}
                              for row in rows]),
    ):
        if records:
            with (args.output / filename).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
