"""Stress-test the existing audio matcher with isolated saung gauk plucks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.benchmark_polyphonic_templates import SAMPLE_RATE, TemplateMatcher, attack_spectrum, build_templates
from src.audio.load import load_audio_mono
from src.audio.onset import find_audio_attack_times
from src.audio.tuning import load_tuning_table


PAIRS = ((5, 9), (4, 9))
LEVELS_DB = (0, -3, -6, -9, -12, -18, -24)
DELAYS_MS = (0, 8, 20, 33, 50, 75, 100, 150)
FIRST_ONSET = 0.30
BUFFER_SEC = 0.95


def isolated_pluck(audio: np.ndarray, onset: float) -> np.ndarray:
    """Extract an isolated pluck, normalized by RMS in its first 120 ms."""
    start = round((onset - 0.030) * SAMPLE_RATE)
    stop = round((onset + 0.400) * SAMPLE_RATE)
    if start < 0 or stop > len(audio):
        raise ValueError("The calibration onset is too close to the recording boundary")
    segment = audio[start:stop].astype(np.float64)
    attack = segment[round(0.030 * SAMPLE_RATE):round(0.150 * SAMPLE_RATE)]
    rms = float(np.sqrt(np.mean(attack**2)))
    if rms == 0:
        raise ValueError("The calibration pluck has no audio near its onset")
    # Taper the pre-roll and tail so cropping adds no sharp artificial attack.
    fade_in, fade_out = round(0.020 * SAMPLE_RATE), round(0.110 * SAMPLE_RATE)
    segment[:fade_in] *= np.linspace(0, 1, fade_in)
    segment[-fade_out:] *= np.linspace(1, 0, fade_out)
    return segment / rms


def mix_plucks(segments: dict[int, np.ndarray], parts: list[tuple[int, int, int]]) -> np.ndarray:
    audio = np.zeros(round(BUFFER_SEC * SAMPLE_RATE))
    for sid, level_db, delay_ms in parts:
        start = round((FIRST_ONSET - 0.030 + delay_ms / 1000) * SAMPLE_RATE)
        segment = segments[sid]
        audio[start:start + len(segment)] += segment * 10 ** (level_db / 20)
    return audio * (0.95 / np.max(np.abs(audio)))


def detect(audio: np.ndarray, matcher: TemplateMatcher):
    onsets = find_audio_attack_times(audio, SAMPLE_RATE, hop_length=128)
    groups = []
    for index, onset in enumerate(onsets):
        following = onsets[index + 1] if index + 1 < len(onsets) else len(audio) / SAMPLE_RATE
        picks, _, _, _ = matcher.fit(attack_spectrum(audio, onset, following))
        if picks:
            groups.append(tuple(sorted(picks)))
    return onsets, groups


def write_rows(destination: Path, rows: list[dict]) -> None:
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("tuning", type=Path)
    parser.add_argument("template_benchmark_summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tuning = load_tuning_table(args.tuning)
    report = json.loads(args.template_benchmark_summary.read_text(encoding="utf-8"))
    onsets = {int(sid): time for sid, time in report["calibration_onsets_sec"].items()}
    sample = load_audio_mono(args.audio, SAMPLE_RATE)
    if not sample.ok:
        parser.error(sample.error)
    if set(onsets) != set(tuning) or {sid for pair in PAIRS for sid in pair} - set(tuning):
        parser.error("The tuning table and calibration onsets must cover the tested strings")
    matcher = TemplateMatcher(build_templates(sample.audio, tuning, [onsets[sid] for sid in sorted(tuning)]))
    segments = {sid: isolated_pluck(sample.audio, onset) for sid, onset in onsets.items()}

    controls, mixtures = [], []
    for sid in sorted(segments):
        audio = mix_plucks(segments, [(sid, 0, 0)])
        detected, groups = detect(audio, matcher)
        predicted = [item for group in groups for item in group]
        controls.append({
            "string_id": sid, "detected_onsets_sec": json.dumps(detected), "picked_groups": json.dumps(groups),
            "exact_single": groups == [(sid,)], "false_string": any(item != sid for item in predicted),
            "extra_note": len(predicted) > 1,
        })

    for pair in PAIRS:
        for first, second in (pair, pair[::-1]):
            for level in LEVELS_DB:
                for delay in DELAYS_MS:
                    audio = mix_plucks(segments, [(first, 0, 0), (second, level, delay)])
                    detected, groups = detect(audio, matcher)
                    anchored, _, _, _ = matcher.fit(attack_spectrum(audio, FIRST_ONSET, BUFFER_SEC))
                    found = {item for group in groups for item in group}
                    mixtures.append({
                        "pair": "+".join(map(str, pair)), "first_string": first, "second_string": second,
                        "second_relative_rms_db": level, "delay_ms": delay, "onset_count": len(detected),
                        "detected_onsets_sec": json.dumps(detected), "picked_groups": json.dumps(groups),
                        "both_strings_no_extra_ids": found == set(pair), "extra_string_id": bool(found - set(pair)),
                        "one_correct_double": groups == [tuple(sorted(pair))],
                        "two_correct_in_order": groups == [(first,), (second,)],
                        "first_window_with_known_timing": json.dumps(anchored),
                    })
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output / "single_controls.csv", controls)
    write_rows(args.output / "duet_sweep.csv", mixtures)
    print(f"Single controls: {sum(r['exact_single'] for r in controls)}/{len(controls)} exact; "
          f"{sum(r['extra_note'] for r in controls)} with extra notes")
    print(f"Completed {len(mixtures)} waveform-mix cases")


if __name__ == "__main__":
    main()
