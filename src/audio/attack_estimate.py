"""Rank weak evidence for attacks that have no confirmed string."""

from __future__ import annotations

from collections import defaultdict
from math import exp, isfinite

import numpy as np

from src.audio.tuning import TuningEntry, cents_error
from src.video.attack_motion import StringMotion
from src.video.releases import StringRelease


def _spectral_peak(samples: np.ndarray, sr: int, onset: float, next_attack: float) -> float | None:
    """A last-resort spectral cue when the pitch estimator returns no frequency."""
    start = round((onset + 0.008) * sr)
    end = min(len(samples), round(min(next_attack, onset + 0.14) * sr))
    clip = samples[start:end]
    if len(clip) < sr * 0.025:
        return None
    windowed = (clip - np.mean(clip)) * np.hanning(len(clip))
    fft_size = 1 << (len(clip) * 4 - 1).bit_length()
    spectrum = np.abs(np.fft.rfft(windowed, n=fft_size))
    frequencies = np.fft.rfftfreq(fft_size, 1 / sr)
    band = np.flatnonzero((frequencies >= 60) & (frequencies <= 1000))
    if not len(band):
        return None
    peak = band[int(np.argmax(spectrum[band]))]
    if spectrum[peak] <= max(1e-7, 5 * float(np.median(spectrum[band]))):
        return None
    return float(peak * sr / fft_size)


def estimate_attack_string(
    *,
    samples: np.ndarray,
    sr: int,
    onset: float,
    next_attack: float,
    contacts: list[tuple[float, int, float]],
    releases: list[StringRelease],
    motion: list[StringMotion],
    supported_motion_ids: set[int],
    video_strike_ids: set[int],
    tuning: dict[int, TuningEntry],
    calibrated: bool,
    f0_hz: float | None,
    pitch_conf: float | None,
) -> dict | None:
    """Choose a provisional string from audio and visual evidence, never a default ID."""
    votes: dict[int, dict[str, float]] = defaultdict(dict)
    for time, sid, confidence in contacts:
        weight = 0.70 * exp(-abs(time - onset) / 0.13) * (0.25 + 0.75 * confidence)
        votes[sid]["fingertip proximity"] = max(weight, votes[sid].get("fingertip proximity", 0.0))
    for release in releases:
        if release.score >= 0.40:
            votes[release.string_id]["visible release"] = 0.85 * release.score
    for peak in motion:
        supported = peak.string_id in supported_motion_ids
        votes[peak.string_id]["string motion"] = (0.85 if supported else 0.50) * min(1.0, peak.score / 5.0)
    for sid in video_strike_ids:
        # The two visual motion signals use the same footage.
        votes[sid]["string motion"] = max(0.50, votes[sid].get("string motion", 0.0))

    frequency = f0_hz if f0_hz is not None and isfinite(f0_hz) and 60 <= f0_hz <= 1000 else None
    estimated_pitch = "pitch"
    strength = (0.95 if calibrated else 0.42) * (0.30 + 0.70 * (pitch_conf or 0))
    if frequency is None and not votes and tuning:
        frequency = _spectral_peak(samples, sr, onset, next_attack)
        estimated_pitch, strength = "spectral peak", 0.25
    if frequency is not None:
        # Use the closest plausible frequencies. The provisional table has a
        # wider error range and a smaller vote than a measured tuning table.
        spread = 80 if calibrated else 160
        for sid, entry in tuning.items():
            distance = abs(cents_error(frequency, entry.frequency_hz))
            if distance <= 2 * spread:
                votes[sid][estimated_pitch] = strength * exp(-0.5 * (distance / spread) ** 2)

    if not votes:
        return None
    ranked = sorted(votes, key=lambda sid: (-sum(votes[sid].values()), sid))
    winner = ranked[0]
    evidence = sorted(votes[winner], key=votes[winner].get, reverse=True)
    return {
        "string_id": winner,
        "evidence": evidence,
        "ranked_strings": ranked[:3],
    }
