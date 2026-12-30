"""Compare pitch shortlists and ridge broadening on the same audio attacks."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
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
from src.audio.tuning import TuningEntry, cents_error, load_tuning_table


MAX_WINDOW_SEC = 0.14
CALIBRATION_TOLERANCE_CENTS = 45
MIN_TIE_STRENGTH = 0.75
HARMONIC_WEIGHTS = np.array([1.0, 0.8, 0.6, 0.4, 0.30, 0.23])


@dataclass(frozen=True)
class Pitch:
    frequency_hz: float
    strength: float


def attack_pitches(audio: np.ndarray, sr: int, attack: float, following: float, *, max_f0_hz: float = 600) -> list[Pitch]:
    """Find pitches whose harmonics grow after the attack relative to the preceding audio."""
    start = round((attack + 0.005) * sr)
    stop = min(len(audio), round(min(attack + MAX_WINDOW_SEC, following - 0.010) * sr))
    length = stop - start
    if length < round(0.045 * sr):
        return []
    window = np.hanning(length)
    fft_size = 1 << (8 * length - 1).bit_length()

    def spectrum(samples):
        return np.abs(np.fft.rfft((samples - samples.mean()) * window, fft_size))

    after = spectrum(audio[start:stop])
    before_stop = round((attack - 0.05) * sr)
    if before_stop >= length:
        before = spectrum(audio[before_stop - length:before_stop])
        after = np.maximum(after - before, 0)
    peaks, _ = find_peaks(after)
    hz_per_bin = sr / fft_size
    peaks = peaks[(peaks * hz_per_bin >= 65) & (peaks * hz_per_bin <= 3600)]
    if not len(peaks) or after[peaks].max() < max(1e-7, 8 * np.median(after)):
        return []
    heights = after[peaks] / after[peaks].max()
    useful = heights >= 0.05
    frequencies = peaks[useful] * hz_per_bin
    heights = heights[useful]
    anchors = frequencies[np.argsort(heights)[-12:]]
    hypotheses = (anchors[:, None] / np.arange(1, 5)).ravel()
    hypotheses = hypotheses[(hypotheses >= 65) & (hypotheses <= max_f0_hz)]
    if not len(hypotheses):
        return []
    harmonics = hypotheses[:, None] * np.arange(1, len(HARMONIC_WEIGHTS) + 1)
    distance = np.abs(harmonics[..., None] - frequencies)
    scale = np.maximum(harmonics * 0.018, 5.0)
    support = np.max(heights * np.exp(-0.5 * (distance / scale[..., None]) ** 2), axis=-1)
    credible = (support[:, 0] >= 0.16) | ((support[:, 1] >= 0.18) & (support[:, 2] >= 0.18))
    scores = support @ HARMONIC_WEIGHTS
    by_strength = np.argsort(-scores, kind="stable")
    distinct = []
    for index in by_strength[credible[by_strength]]:
        freq = float(hypotheses[index])
        if all(abs(cents_error(freq, previous.frequency_hz)) > 40 for previous in distinct):
            distinct.append(Pitch(freq, float(scores[index])))
    return distinct


def held_out_tuning(attacks, pitches, single_labels, held_out, tolerance):
    """Fit repeatable pitches using other labeled attacks, excluding the entire held-out time."""
    training = [event for event in single_labels if abs(event.time_sec - attacks[held_out]) > tolerance]
    available = [i for i in range(len(attacks)) if i != held_out]
    pairs = match_times([event.time_sec for event in training], [attacks[i] for i in available], tolerance)
    by_string = defaultdict(list)
    for label_index, attack_index in pairs.items():
        measured = pitches[available[attack_index]]
        if measured:
            by_string[training[label_index].string_id].append(measured[0].frequency_hz)
    tuning = {}
    for sid, frequencies in by_string.items():
        agreement = [
            [other for other in frequencies if abs(cents_error(other, frequency)) <= CALIBRATION_TOLERANCE_CENTS]
            for frequency in frequencies
        ]
        cluster = max(agreement, key=len)
        if len(cluster) >= 2 and len(cluster) > len(frequencies) / 2:
            tuning[sid] = TuningEntry(sid, float(np.median(cluster)))
    return tuning


def pitch_shortlist(pitches: list[Pitch], tuning: dict[int, TuningEntry], tolerance: float):
    """Keep up to three plausibly tuned strings, ranked by new harmonic energy and pitch distance."""
    if not pitches:
        return []
    candidates = []
    for sid, entry in tuning.items():
        match_strength = 0.0
        for pitch in pitches:
            if pitch.strength < 0.65 * pitches[0].strength:
                break
            error = abs(cents_error(pitch.frequency_hz, entry.frequency_hz))
            if error <= tolerance:
                match_strength = max(match_strength, pitch.strength * np.exp(-0.5 * (error / tolerance) ** 2))
        if match_strength > 0:
            candidates.append((sid, match_strength))
    return sorted(candidates, key=lambda item: (-item[1], item[0]))[:3]


def break_pitch_ties(shortlist, ridge_ranking, *, minimum_relative_strength=MIN_TIE_STRENGTH):
    if not shortlist:
        return (ridge_ranking[0], "ridge fallback") if ridge_ranking else (None, "no evidence")
    best_id, best_strength = shortlist[0]
    tied = {sid for sid, strength in shortlist if strength >= best_strength * minimum_relative_strength}
    if len(tied) > 1:
        for sid in ridge_ranking:
            if sid in tied:
                return sid, "ridge tie-break"
    return best_id, "pitch"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("ridge_benchmark", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("tuning_table", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--measured-only", action="store_true", help="Skip the partial tuning learned from labels")
    args = parser.parse_args()
    ridge = json.loads(args.ridge_benchmark.read_text(encoding="utf-8"))
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    begin, end = ridge["summary"]["interval_sec"]
    score_begin, score_end = ridge["summary"].get("scored_interval_sec", (begin, end))
    tolerance = ridge["summary"]["match_tolerance_ms"] / 1000
    if labels["video"]["name"] != ridge["summary"]["video"] or score_end > labels["video"]["durationSec"]:
        parser.error("The label file must describe the same clip and interval as the ridge benchmark")
    truth = [
        Event(row["stringId"], row["startSec"]) for row in labels["events"]
        if row["type"] == "pluck" and score_begin <= row["startSec"] < score_end
    ]
    counts = Counter(event.time_sec for event in truth)
    single_labels = [event for event in truth if counts[event.time_sec] == 1]
    ridge_rows = [row for row in ridge["audio_rankings"] if row["method"] == "Audio-timed ridge broadening"]
    if not truth or not ridge_rows:
        parser.error("The benchmark requires labeled plucks and audio-timed ridge broadening results")
    attacks = [row["attack_sec"] for row in ridge_rows]
    sample = load_audio_mono(args.audio)
    if not sample.ok:
        parser.error(sample.error)
    supplied_tuning = load_tuning_table(args.tuning_table)
    tuning_payload = json.loads(args.tuning_table.read_text(encoding="utf-8"))
    is_measured = isinstance(tuning_payload, dict) and tuning_payload.get("meta", {}).get("calibrated") is True
    if args.measured_only and not is_measured:
        parser.error("--measured-only requires a measured tuning table")
    table_name = "Measured table" if is_measured else "Placeholder table"
    table_tolerance = CALIBRATION_TOLERANCE_CENTS if is_measured else 110
    # Include the highest measured string and its matching tolerance.
    max_f0_hz = max(600, max(entry.frequency_hz for entry in supplied_tuning.values()) * 2 ** (table_tolerance / 1200))
    pitches = [
        attack_pitches(sample.audio, sample.sr, attack, following, max_f0_hz=max_f0_hz)
        for attack, following in zip(attacks, attacks[1:] + [end], strict=True)
    ]

    predictions = defaultdict(list, {"Ridge broadening": []})
    diagnostics = []
    for index, (attack, row) in enumerate(zip(attacks, ridge_rows, strict=True)):
        # Use every qualified ridge, including those below the two shown in the ridge report.
        ridge_ranking = [
            item["string_id"] for item in row["ranked"]
            if item["broadening_px"] >= item["threshold_px"] and item["supporting_frames"] >= 2
        ]
        ridge_pick = ridge_ranking[0] if ridge_ranking else None
        if row["selected_string"] != ridge_pick:
            raise ValueError("Ridge ranking does not reproduce the baseline pick")
        if ridge_pick is not None:
            predictions["Ridge broadening"].append(Event(ridge_pick, attack))
        tuning_options = [(table_name, supplied_tuning, table_tolerance)]
        if not args.measured_only:
            held_out = held_out_tuning(attacks, pitches, single_labels, index, tolerance)
            tuning_options.append(("Held-out partial calibration", held_out, CALIBRATION_TOLERANCE_CENTS))
        for name, tuning, pitch_tolerance in tuning_options:
            shortlist = pitch_shortlist(pitches[index], tuning, pitch_tolerance)
            pick, reason = break_pitch_ties(shortlist, ridge_ranking)
            reranked_pick, reranked_reason = break_pitch_ties(shortlist, ridge_ranking, minimum_relative_strength=0)
            for method, ids in (
                (name + " pitch only", [sid for sid, _ in shortlist[:1]]),
                (name + " audio top-three", [sid for sid, _ in shortlist]),
                (name + " + ridge broadening", [pick] if pick is not None else []),
                (name + " with visual shortlist reranking", [reranked_pick] if reranked_pick is not None else []),
            ):
                predictions[method].extend(Event(sid, attack) for sid in ids)
            diagnostics.append({
                "method": name, "attack_sec": attack,
                "estimated_pitch_hz": round(pitches[index][0].frequency_hz, 1) if pitches[index] else None,
                "pitch_shortlist": [sid for sid, _ in shortlist], "ridge_ranking": ridge_ranking,
                "selected_string": pick, "selection_reason": reason,
                "visual_rerank_string": reranked_pick, "visual_rerank_reason": reranked_reason,
                "calibrated_hz": {sid: round(entry.frequency_hz, 1) for sid, entry in tuning.items()}
                if name != table_name else {},
            })

    scores, event_matches = [], []
    for name, picks in predictions.items():
        in_scope = [event for event in picks if score_begin <= event.time_sec < score_end]
        result, details = score(truth, in_scope, tolerance)
        scores.append({"method": name, **result})
        event_matches.extend({"method": name, **row} for row in details)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, records in (("scores.csv", scores), ("event_matches.csv", event_matches),
                              ("attack_picks.csv", diagnostics)):
        with (args.output / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
