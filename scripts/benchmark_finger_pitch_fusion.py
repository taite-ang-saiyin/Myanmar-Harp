"""Test whether string-agnostic fingertip motion supports a second pluck."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import find_peaks

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.compare_continuous_centerline import match_times
from scripts.evaluate_vibration_ground_truth import Event, score
from src.audio.tuning import TuningEntry, cents_error, load_tuning_table


MATCH_SECONDS = 0.10
PAIR_SECONDS = 0.101  # Includes a three-frame span at the clip's nominal 30 fps.


@dataclass(frozen=True)
class Motion:
    finger: str
    seconds: float


@dataclass(frozen=True)
class MotionCheck:
    motion: Motion
    peak_step_pct: float
    decision: str


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_motion(path: Path, end: float) -> list[Motion]:
    """Reproduce the reviewed peaks from palm-relative motion in both tracking passes."""
    return [check.motion for check in read_motion_checks(path, end, require_stroke=False)]


def stroke_decision(tracks: list[dict[int, dict[str, str]]], frame: int, finger: str) -> str:
    """Check the documented rest stroke in this camera view using both tracks."""
    direction = 1 if finger == "thumb" else -1  # Image y grows downward.
    peak_steps = []
    for track in tracks:
        row = track[frame]
        dx, dy = float(row[f"{finger}_dx_px"]), float(row[f"{finger}_dy_px"])
        if direction * dy < 0.45 * np.hypot(dx, dy):
            return "direction inconsistent with rest stroke"
        peak_steps.append(float(row[f"{finger}_step_pct"]))

    quiet_frames = []
    for offset in range(1, 4):
        quiet = True
        for track, peak in zip(tracks, peak_steps, strict=True):
            row = track.get(frame + offset, {})
            step_text = row.get(f"{finger}_step_pct", "")
            if not step_text:
                return "follow-through unavailable"
            step = float(step_text)
            settled = step <= min(10.0, 0.45 * peak)
            quiet &= settled
            if not settled and direction * float(row[f"{finger}_dy_px"]) < 0:
                return "reversed before settling"
        quiet_frames.append(quiet)
        if len(quiet_frames) >= 2 and all(quiet_frames[-2:]):
            return "rest-stroke motion"
    return "did not settle for two frames"


def read_motion_checks(path: Path, end: float, *, require_stroke: bool) -> list[MotionCheck]:
    rows = read_rows(path)
    passes = {
        name: {int(row["frame"]): row for row in rows
               if row["pass"] == name and float(row["time_sec"]) < end}
        for name in ("hand_crop", "full_frame")
    }
    frames = sorted(passes["hand_crop"])
    if not frames or frames != list(range(len(frames))) or set(frames) != set(passes["full_frame"]):
        raise ValueError("Both fingertip reports must cover the same consecutive source frames")
    checks = []
    for finger in ("thumb", "index"):
        key = f"{finger}_step_pct"
        signal = [min(float(track[frame][key] or 0) for track in passes.values()) for frame in frames]
        # Allow smaller gestures into the shape check while preserving the speed-only comparison.
        peaks, _ = find_peaks([0, *signal, 0], height=8 if require_stroke else 12, prominence=5, distance=4)
        for index in peaks - 1:
            frame = frames[index]
            motion = Motion(finger, float(passes["hand_crop"][frame]["time_sec"]))
            decision = stroke_decision(list(passes.values()), frame, finger) if require_stroke else "speed peak"
            checks.append(MotionCheck(motion, signal[index], decision))
    return sorted(checks, key=lambda check: check.motion.seconds)


def link_motion(motions: list[Motion], attacks: list[float]) -> dict[int, list[Motion]]:
    linked = defaultdict(list)
    for motion in motions:
        index = min(range(len(attacks)), key=lambda i: abs(attacks[i] - motion.seconds))
        if abs(attacks[index] - motion.seconds) <= MATCH_SECONDS:
            linked[index].append(motion)
    return linked


def joint_motion(motions: list[Motion], attack: float) -> tuple[Motion, Motion] | None:
    pairs = product(
        (m for m in motions if m.finger == "thumb"),
        (m for m in motions if m.finger == "index"),
    )
    return min(
        (pair for pair in pairs if abs(pair[0].seconds - pair[1].seconds) <= PAIR_SECONDS),
        key=lambda pair: sum(abs(m.seconds - attack) for m in pair),
        default=None,
    )


def add_second_string(
    primary: int | None, has_two_motions: bool, pitch: list[int], ridge: list[int],
    template: list[int], tuning: dict[int, TuningEntry],
) -> tuple[list[int], str]:
    if primary is None:
        return [], "no primary string"
    if not has_two_motions:
        return [primary], "no paired finger motion"
    if len(template) == 2 and primary in template:
        secondary = next(sid for sid in template if sid != primary)
        return [primary, secondary], "paired motion plus two-string audio fit"

    # A lower-confidence pitch candidate can enter only with its own ridge support.
    # Defer octave or harmonic ambiguities to the independently validated two-string fit.
    for sid in pitch:
        if sid == primary or sid not in ridge:
            continue
        low, high = sorted((tuning[primary].frequency_hz, tuning[sid].frequency_hz))
        if abs(cents_error(high, round(high / low) * low)) > 45:
            return [primary, sid], "paired motion plus pitch and ridge for second string"
    return [primary], "paired motion with no supported second string"


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("finger_motion", type=Path)
    parser.add_argument("pitch_ridge_picks", type=Path)
    parser.add_argument("polyphonic_fits", type=Path)
    parser.add_argument("tuning", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--end", type=float, default=5)
    parser.add_argument("--require-stroke", action="store_true", help="Require directional follow-through and settling")
    args = parser.parse_args()
    tuning = load_tuning_table(args.tuning)
    checks = read_motion_checks(args.finger_motion, args.end, require_stroke=args.require_stroke)
    motions = [check.motion for check in checks if check.decision in {"rest-stroke motion", "speed peak"}]
    base = {
        float(row["attack_sec"]): row for row in read_rows(args.pitch_ridge_picks)
        if row["method"] == "Measured table" and 0 <= float(row["attack_sec"]) < args.end
    }
    templates = {
        float(row["attack_sec"]): json.loads(row["selected_strings"]) for row in read_rows(args.polyphonic_fits)
        if row["method"] == "Audio templates" and 0 <= float(row["attack_sec"]) < args.end
    }
    if not base or base.keys() != templates.keys():
        parser.error("Pitch/ridge and polyphonic reports need the same audio attacks")
    attacks = sorted(base)
    by_attack = link_motion(motions, attacks)
    rows = []
    for index, attack in enumerate(attacks):
        row = base[attack]
        primary = int(row["selected_string"]) if row["selected_string"] else None
        pair = joint_motion(by_attack.get(index, []), attack)
        pitch, ridge = json.loads(row["pitch_shortlist"]), json.loads(row["ridge_ranking"])
        picks, reason = add_second_string(primary, pair is not None, pitch, ridge, templates[attack], tuning)
        rows.append({
            "attack_sec": attack, "baseline_string": primary, "pitch_shortlist": pitch, "ridge_strings": ridge,
            "template_strings": templates[attack], "thumb_peak_sec": pair[0].seconds if pair else None,
            "index_peak_sec": pair[1].seconds if pair else None, "fused_strings": picks, "second_string_decision": reason,
        })

    # String labels are only used for the final evaluation.
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    if args.end > labels["video"]["durationSec"]:
        parser.error("The labels must cover the scoring interval")
    expected = [
        Event(row["stringId"], row["startSec"]) for row in labels["events"]
        if row["type"] == "pluck" and 0 <= row["startSec"] < args.end
    ]
    if not expected:
        parser.error("No labeled plucks in the selected interval")
    label_times = sorted({event.time_sec for event in expected})
    matched = match_times(label_times, attacks, MATCH_SECONDS)
    details = []
    for i, time in enumerate(label_times):
        attack_index = matched.get(i)
        observed = rows[attack_index] if attack_index is not None else {}
        expected_ids = {event.string_id for event in expected if event.time_sec == time}
        found_ids = set(observed.get("fused_strings", []))
        details.append({
            "label_sec": time, "labeled_strings": sorted(expected_ids), "attack_sec": observed.get("attack_sec"),
            "thumb_peak_sec": observed.get("thumb_peak_sec"), "index_peak_sec": observed.get("index_peak_sec"),
            "baseline_string": observed.get("baseline_string"), "fused_strings": sorted(found_ids),
            "missing_strings": sorted(expected_ids - found_ids), "extra_strings": sorted(found_ids - expected_ids),
            "second_string_decision": observed.get("second_string_decision", "no matched audio attack"),
        })
    base_events = [Event(r["baseline_string"], r["attack_sec"]) for r in rows if r["baseline_string"] is not None]
    fused_events = [Event(sid, r["attack_sec"]) for r in rows for sid in r["fused_strings"]]
    singles = [r for r in details if len(r["labeled_strings"]) == 1]
    doubles = [r for r in details if len(r["labeled_strings"]) == 2]
    summary = {
        "video": labels["video"]["name"], "interval_sec": [0, args.end], "match_tolerance_ms": 100,
        "finger_mode": "rest stroke" if args.require_stroke else "speed only",
        "finger_motions": dict(Counter(m.finger for m in motions)), "audio_attacks": len(attacks),
        "attacks_with_paired_finger_motion": [r["attack_sec"] for r in rows if r["thumb_peak_sec"] is not None],
        "labeled_singles_with_paired_finger_motion": [r["label_sec"] for r in singles if r["thumb_peak_sec"] is not None],
        "labeled_singles_with_extra_note": sum(len(r["fused_strings"]) > 1 for r in singles),
        "exact_double_plucks": sum(r["labeled_strings"] == r["fused_strings"] for r in doubles),
        "baseline": score(expected, base_events, MATCH_SECONDS)[0],
        "with_finger_motion": score(expected, fused_events, MATCH_SECONDS)[0],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "attack_fusion.csv", rows)
    write_csv(args.output / "label_matches.csv", details)
    if checks:
        write_csv(args.output / "finger_candidates.csv", [
            {"motion_sec": check.motion.seconds, "finger": check.motion.finger,
             "peak_step_pct": check.peak_step_pct, "decision": check.decision}
            for check in checks
        ])
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
