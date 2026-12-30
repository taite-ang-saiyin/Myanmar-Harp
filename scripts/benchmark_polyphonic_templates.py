"""Fit one or two calibrated string spectra to each audio attack."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from itertools import combinations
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
from src.audio.load import load_audio_mono
from src.audio.tuning import load_tuning_table


SAMPLE_RATE = 16000
FFT_SIZE = 8192
FREQUENCIES = np.fft.rfftfreq(FFT_SIZE, 1 / SAMPLE_RATE)
SECOND_STRING_GAIN = 0.08
SECOND_STRING_MIN_LEVEL = 0.25
MIN_EXPLAINED = 0.18
VISUAL_TIE_MARGIN = 0.02


@dataclass(frozen=True)
class Template:
    string_id: int
    spectrum: np.ndarray
    partials: np.ndarray
    fundamental: float


@dataclass(frozen=True)
class Fit:
    strings: tuple[int, ...]
    explained: float
    gains: tuple[float, ...]
    unique_partials: tuple[int, ...]


def spectrum(samples: np.ndarray, start: float, end: float) -> np.ndarray:
    part = samples[max(0, round(start * SAMPLE_RATE)):round(end * SAMPLE_RATE)]
    if len(part) < round(0.045 * SAMPLE_RATE):
        return np.zeros(len(FREQUENCIES))
    window = np.hanning(len(part))
    return np.abs(np.fft.rfft((part - part.mean()) * window, FFT_SIZE)) / window.sum()


def attack_spectrum(audio: np.ndarray, onset: float, following: float) -> np.ndarray:
    """Isolate increasing energy to limit the effect of overlapping note tails."""
    start = onset + 0.005
    end = min(onset + 0.135, following - 0.015, len(audio) / SAMPLE_RATE)
    before_end = onset - 0.055
    current = spectrum(audio, start, end)
    if before_end >= end - start:
        prior = spectrum(audio, before_end - (end - start), before_end)
        current = np.maximum(current - prior, 0)
    current[(FREQUENCIES < 75) | (FREQUENCIES > 3800)] = 0
    return current


def build_templates(audio, tuning, onsets):
    """Learn early and late harmonic shapes from each isolated pluck."""
    templates = []
    for (sid, entry), onset in zip(sorted(tuning.items()), onsets, strict=True):
        for lo, hi in ((0.025, 0.145), (0.10, 0.235)):
            measured = spectrum(audio, onset + lo, onset + hi)
            bins = find_peaks(measured)[0]
            partials, levels = [], []
            for harmonic in range(1, min(16, int(3700 / entry.frequency_hz)) + 1):
                nominal = harmonic * entry.frequency_hz
                near = bins[abs(FREQUENCIES[bins] - nominal) <= max(6, nominal * 0.025)]
                if len(near):
                    peak = near[np.argmax(measured[near])]
                    partials.append(FREQUENCIES[peak])
                    levels.append(measured[peak])
            partials, levels = np.asarray(partials), np.asarray(levels)
            if not levels.size or not levels.max():
                continue
            keep = levels >= 0.035 * levels.max()
            partials, levels = partials[keep], levels[keep]
            # Allow small pitch shifts between recordings while retaining the measured overtone balance.
            width = np.maximum(5, 0.010 * partials)
            for cents in (-20, 0, 20):
                shifted = partials * 2 ** (cents / 1200)
                peaks = np.exp(-0.5 * ((FREQUENCIES - shifted[:, None]) / width[:, None]) ** 2)
                shape = levels @ peaks
                templates.append(Template(sid, shape / np.linalg.norm(shape), shifted, entry.frequency_hz))
    if {template.string_id for template in templates} != set(tuning):
        raise ValueError("Every calibrated string needs an isolated pluck with measurable partials")
    return templates


class TemplateMatcher:
    def __init__(self, templates: list[Template]):
        self.templates = templates
        self.bank = np.stack([template.spectrum for template in templates])
        self.left, self.right = np.asarray([
            (a, b) for a, b in combinations(range(len(templates)), 2)
            if templates[a].string_id != templates[b].string_id
        ], dtype=int).T
        self.overlap = (self.bank @ self.bank.T)[self.left, self.right]

    def _unique_support(self, target, template, competitor):
        # A partial absent in the calibration recording may still be present during a performance.
        # Compare with the competing string's entire harmonic series to avoid octave duplicates.
        harmonic = np.maximum(1, np.rint(template.partials / competitor.fundamental))
        separation = abs(template.partials - harmonic * competitor.fundamental)
        distinct = separation > np.maximum(12, 0.027 * template.partials)
        return sum(
            bool(np.max(target[abs(FREQUENCIES - hz) <= max(7, hz * 0.012)]) >= 0.06 * target.max())
            for hz in template.partials[distinct]
        )

    def fit(self, target, visible_strings=()):
        """Solve each two-template nonnegative fit and require independent evidence for both strings."""
        norm = np.linalg.norm(target)
        if norm <= 1e-7:
            return (), (), None, None
        target = target / norm
        dot = self.bank @ target
        best_single = int(np.argmax(dot))
        single = Fit((self.templates[best_single].string_id,), float(dot[best_single] ** 2), (float(dot[best_single]),), ())
        strongest = sorted(range(len(dot)), key=lambda index: -dot[index])
        single_options = [
            index for index in strongest
            if dot[index] ** 2 >= max(MIN_EXPLAINED, single.explained - VISUAL_TIE_MARGIN)
            and self.templates[index].string_id in visible_strings
        ]
        a, b = dot[self.left], dot[self.right]
        denominator = np.maximum(1 - self.overlap**2, 1e-9)
        gain_a = (a - self.overlap * b) / denominator
        gain_b = (b - self.overlap * a) / denominator
        explained = gain_a * a + gain_b * b
        feasible = (gain_a > 0) & (gain_b > 0)
        order = np.argsort(-np.where(feasible, explained, -np.inf), kind="stable")
        best_pair = None
        accepted = []
        for index in order[feasible[order]]:
            t1, t2 = self.templates[self.left[index]], self.templates[self.right[index]]
            unique = self._unique_support(target, t1, t2), self._unique_support(target, t2, t1)
            g1, g2 = float(gain_a[index]), float(gain_b[index])
            pair = Fit((t1.string_id, t2.string_id), float(explained[index]), (g1, g2), unique)
            if best_pair is None:
                best_pair = pair
            if pair.explained < max(MIN_EXPLAINED, single.explained + SECOND_STRING_GAIN):
                break
            if accepted and pair.explained < accepted[0].explained - VISUAL_TIE_MARGIN:
                break
            if min(unique) >= 2 and min(g1, g2) >= SECOND_STRING_MIN_LEVEL * max(g1, g2):
                accepted.append(pair)
        if accepted:
            visual = max(accepted, key=lambda pair: (len(set(pair.strings).intersection(visible_strings)), pair.explained))
            return accepted[0].strings, visual.strings, single, best_pair
        pick = single.strings if single.explained >= MIN_EXPLAINED else ()
        visual_pick = (self.templates[single_options[0]].string_id,) if single_options else pick
        return pick, visual_pick, single, best_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration_audio", type=Path)
    parser.add_argument("tuning_table", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("ridge_benchmark", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--calibration-onsets", nargs="+", type=float, required=True)
    args = parser.parse_args()
    tuning = load_tuning_table(args.tuning_table)
    onsets = args.calibration_onsets
    calibration = load_audio_mono(args.calibration_audio, SAMPLE_RATE)
    recording = load_audio_mono(args.audio, SAMPLE_RATE)
    for audio in (calibration, recording):
        if not audio.ok:
            parser.error(audio.error)
    if len(onsets) != len(tuning) or not all(np.isfinite(onsets)) or not 0 <= onsets[0] < onsets[-1] < len(calibration.audio) / SAMPLE_RATE:
        parser.error("Supply one valid onset per string in order of string ID")
    if any(b - a <= 0.235 for a, b in zip(onsets, onsets[1:])):
        parser.error("Calibration plucks need at least 235 ms of separation")
    matcher = TemplateMatcher(build_templates(calibration.audio, tuning, onsets))

    ridge = json.loads(args.ridge_benchmark.read_text(encoding="utf-8"))
    begin, end = ridge["summary"]["interval_sec"]
    tolerance = ridge["summary"]["match_tolerance_ms"] / 1000
    attacks = [row for row in ridge["audio_rankings"] if row["method"] == "Audio-timed ridge broadening"]
    times = [row["attack_sec"] for row in attacks]
    if not times:
        parser.error("The benchmark contains no attack windows")
    rows = []
    methods = {"Audio templates": [], "Audio templates + ridge": []}
    for row, following in zip(attacks, times[1:] + [end], strict=True):
        onset = row["attack_sec"]
        visible = [row["selected_string"], row["second_candidate"]]
        picks, visual_picks, single, pair = matcher.fit(attack_spectrum(recording.audio, onset, following), visible)
        for (name, predictions), strings in zip(methods.items(), (picks, visual_picks), strict=True):
            predictions.append(strings)
            rows.append({
                "method": name, "attack_sec": onset, "selected_strings": list(strings),
                "best_single": list(single.strings) if single else [], "single_explained": round(single.explained, 4) if single else None,
                "best_pair": list(pair.strings) if pair else [], "pair_explained": round(pair.explained, 4) if pair else None,
                "pair_unique_partials": list(pair.unique_partials) if pair else [],
                "ridge_strings": [sid for sid in visible if sid is not None],
            })

    # Ground truth is read only after detections so it cannot influence the candidate sets.
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    if labels["video"]["name"] != ridge["summary"]["video"] or end > labels["video"]["durationSec"]:
        parser.error("The labels do not describe the video and interval used for ridge broadening")
    truth = defaultdict(set)
    for row in labels["events"]:
        if row["type"] == "pluck" and begin <= row["startSec"] < end:
            truth[row["startSec"]].add(row["stringId"])
    if not truth:
        parser.error("No plucks are labeled in the benchmark interval")
    label_times = sorted(truth)
    paired = match_times(label_times, times, tolerance)
    results, event_rows = {}, []
    for name, picks in methods.items():
        expected = [Event(sid, time) for time in label_times for sid in sorted(truth[time])]
        predicted = [Event(sid, time) for time, strings in zip(times, picks, strict=True) for sid in strings]
        metrics, _ = score(expected, predicted, tolerance)
        details = []
        for i, time in enumerate(label_times):
            attack_idx = paired.get(i)
            found = set(picks[attack_idx]) if attack_idx is not None else set()
            details.append({
                "method": name, "label_sec": time, "expected": sorted(truth[time]), "found": sorted(found),
                "attack_sec": times[attack_idx] if attack_idx is not None else None,
                "extra": sorted(found - truth[time]), "missing": sorted(truth[time] - found),
            })
        results[name] = {
            **metrics, "exact_label_sets": sum(not row["extra"] and not row["missing"] for row in details),
            "single_plucks_with_two_predictions": sum(len(row["expected"]) == 1 and len(row["found"]) == 2 for row in details),
            "double_plucks_detected_exactly": sum(len(row["expected"]) == 2 and not row["extra"] and not row["missing"] for row in details),
        }
        event_rows.extend(details)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, records in (("attack_fits.csv", rows), ("label_matches.csv", event_rows)):
        with (args.output / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    summary = {
        "interval_sec": [begin, end], "audio_attacks": len(times), "match_tolerance_ms": 1000 * tolerance,
        "calibration_onsets_sec": dict(zip(sorted(tuning), onsets, strict=True)), "methods": results,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
