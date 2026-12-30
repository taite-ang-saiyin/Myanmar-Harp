"""Test an audio-timed, same-section motion envelope on a registered harp map."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from math import ceil
from pathlib import Path
import sys

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from saung_strike_video_farneback_rules.src.centerline import (
    _profiles, _section_grid, baseline_level, ridge_section_shifts,
)
from saung_strike_video_farneback_rules.src.strings import StringGeometry
from saung_strike_video_farneback_rules.src.video_reader import VideoReader
from scripts.benchmark_audio_timed_motion import attack_frames
from scripts.evaluate_vibration_ground_truth import Event, score
from src.audio.load import load_audio_mono
from src.audio.onset import find_audio_attack_times


RING_BINS = ((0.20, 0.60), (0.60, 1.20), (1.20, 2.0), (2.0, 3.0))


def sample_clip(video_path, geometry_path, end):
    with geometry_path.open(encoding="utf-8") as stream:
        records = {row["frame_index"]: row for line in stream if (row := json.loads(line))}
    profiles = defaultdict(dict)
    spacings = {}
    with VideoReader(video_path) as video:
        fps = video.fps
        while video.frame_index < ceil((end + RING_BINS[-1][1]) * fps):
            packet = video.read()
            if packet is None:
                break
            frame = packet.frame_index
            item = records.get(frame)
            if not item or not item["strings"]:
                continue
            strings = [StringGeometry(sid, "endpoints", ((a, b), (c, d))) for sid, a, b, c, d in item["strings"]]
            tips = np.asarray(list(item.get("right_fingertips", {}).values()), dtype=np.float32)
            gray = cv2.cvtColor(packet.frame, cv2.COLOR_BGR2GRAY)
            identity = np.eye(2, 3, dtype=np.float32)
            for string in strings:
                sid = int(string.string_id)
                grid, spacing = _section_grid(string, None, strings)
                if len(grid) < 3:
                    continue
                profiles[sid][frame] = _profiles(gray, grid, identity, tips)
                spacings[frame, sid] = spacing
        return profiles, spacings, fps, video.frame_index


def ranks_for_attack(profiles, distances, fps, attack, baseline, action):
    if len(baseline) < 3 or not action:
        return []
    scores = []
    end_frame = ceil((attack + RING_BINS[-1][1]) * fps)
    baseline_set, action_set = set(baseline), set(action)
    for sid, series in profiles.items():
        spacing = next((distances[f, sid] for f in reversed(baseline) if (f, sid) in distances), None)
        if spacing is None:
            continue
        relevant = {f: series[f] for f in range(baseline[0], end_frame) if f in series}
        shifts = ridge_section_shifts(relevant, baseline, spacing)
        if not shifts:
            continue
        frames = np.array(list(shifts))
        groups = sliding_window_view(np.stack(list(shifts.values())), 3, axis=-1)
        medians = np.median(groups, axis=-1)
        medians[np.ptp(groups, axis=-1) > 0.55] = np.nan
        quiet = np.isin(frames, list(baseline_set))
        early = np.isin(frames, list(action_set))
        elapsed = frames / fps - attack
        masks = [(elapsed >= start) & (elapsed < stop) for start, stop in RING_BINS]
        best = None
        for section in range(medians.shape[1]):
            valid = np.isfinite(medians[:, section])
            before = medians[quiet & valid, section]
            if len(before) < 3 or not np.any(early & valid):
                continue
            zero, threshold = baseline_level(before.tolist())
            delta = medians[:, section] - zero
            # Exclude an isolated response on one side of an otherwise stationary span.
            centered = groups[:, section] - zero
            coherent = (centered * np.sign(delta[:, None]) >= -0.08).all(axis=-1)
            relative = np.where(valid & coherent, np.abs(delta) / threshold, 0)
            peak = float(np.max(relative[early]))
            if peak < 1:
                continue
            values = [relative[mask & valid] for mask in masks]
            bins = [float(np.percentile(v, 75)) if len(v) >= 2 else None for v in values]
            if bins[0] is None or bins[0] < 0.5 or np.count_nonzero(values[0] >= 0.5) < 2:
                continue
            later = [level for level in bins[1:] if level is not None]
            # A sustained local tail should ease after release. Reject a larger later rise.
            if not later or max(later) > max(peak, bins[0]) * 1.20 or later[-1] > bins[0] * 1.20:
                continue
            strength = peak * (0.65 + 0.35 * min(1, bins[0] / peak))
            if best is None or strength > best["score"]:
                best = {"string_id": sid, "section": section, "score": strength,
                        "early_peak_over_threshold": peak, "ringdown_bins_over_threshold": bins}
        if best is not None:
            scores.append(best)
    return sorted(scores, key=lambda row: (-row["score"], row["string_id"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--end", type=float, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    audio = load_audio_mono(args.audio)
    if not audio.ok:
        raise ValueError(audio.error)
    attacks = find_audio_attack_times(audio.audio, audio.sr, hop_length=128)
    profiles, distances, fps, last = sample_clip(args.video, args.geometry, args.end)
    rows, primary, review = [], [], []
    for index, attack in enumerate(attacks):
        if attack >= args.end:
            break
        before = attacks[index - 1] if index else None
        after = attacks[index + 1] if index + 1 < len(attacks) else None
        baseline, action = attack_frames(attack, before, after, fps, last)
        candidates = ranks_for_attack(profiles, distances, fps, attack, baseline, action)
        review.extend(Event(item["string_id"], attack) for item in candidates[:2])
        if candidates:
            primary.append(Event(candidates[0]["string_id"], attack))
        rows.append({"audio_attack_sec": attack, "candidates": candidates})

    ground_truth = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    truth = [Event(row["stringId"], row["startSec"]) for row in ground_truth["events"]
             if row["type"] == "pluck" and 0 <= row["startSec"] < args.end]
    report = {"reviewed_sec": [0, args.end], "ringdown_bins_sec": RING_BINS, "audio_attacks": len(rows), "methods": {}}
    details = []
    for name, picks in (("Coherent motion decay", primary), ("Coherent motion decay top-two review", review)):
        report["methods"][name], matched = score(truth, picks, 0.10)
        details += [{"method": name, **item} for item in matched]
    args.output.mkdir(parents=True, exist_ok=True)
    formatted = json.dumps(report, indent=2) + "\n"
    (args.output / "summary.json").write_text(formatted, encoding="utf-8")
    (args.output / "ranked_attacks.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    with (args.output / "event_matches.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    print(formatted, end="")


if __name__ == "__main__":
    main()
