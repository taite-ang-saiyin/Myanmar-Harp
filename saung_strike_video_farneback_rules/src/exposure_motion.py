"""Compare sharp and exposure-averaged ridge shapes for thin strings."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .centerline import NORMAL_OFFSETS, Profiles, reference_ridge
from .ridge_width import SHIFTS, WIDTHS, _detrend


AMPLITUDES = np.array([0, 0.35, 0.55, 0.75, 1.0, 1.25, 1.5, 1.75], dtype=np.float32)
PHASE_SAMPLES = np.sin(np.arange(16, dtype=np.float32) * (2 * np.pi / 16))
MIN_FIT_GAIN = 0.008


def _unit_templates(shapes, weights, offsets):
    models = _detrend(shapes, weights[:, None], offsets[:, None])
    norms = np.maximum(np.linalg.norm(models, axis=-1), 1e-6)
    return models / norms[..., None], norms


def exposure_changes(
    profiles: Profiles, baseline: list[int], spacing: np.ndarray,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return apparent vibration amplitude and fit gain above baseline noise."""
    reference = reference_ridge(profiles, baseline, spacing)
    if reference is None or not reference.valid.any():
        return {}
    offsets = NORMAL_OFFSETS[None, :] - reference.position[:, None]
    room = np.minimum(3.4, np.minimum(spacing + 0.35, 1.75 * spacing - np.abs(reference.position)))
    radius = offsets / np.maximum(room[:, None], 0.5)
    weights = np.where(np.abs(radius) < 1, 0.5 * (1 + np.cos(np.pi * radius)), 0)
    weights /= np.maximum(weights.sum(axis=-1, keepdims=True), 1e-6)

    frames = list(profiles)
    values, visible = map(np.stack, zip(*profiles.values()))
    residual = _detrend(reference.polarity * values, weights, offsets)
    signal_norm = np.maximum(np.linalg.norm(residual, axis=-1), 1e-6)
    quiet = np.isin(frames, baseline)
    sections = np.arange(len(spacing))

    # Estimate the intrinsic width before the attack. Fit a shift independently in each frame.
    shifted = offsets[:, None, :] - SHIFTS[None, :, None]
    sharp_shapes = np.exp(-0.5 * (shifted[:, :, None, :] / WIDTHS[None, None, :, None]) ** 2)
    sharp_bank, _ = _unit_templates(sharp_shapes.reshape(len(spacing), -1, len(NORMAL_OFFSETS)), weights, offsets)
    quiet_dot = np.einsum("fsk,stk->fst", residual[quiet], sharp_bank)
    quiet_width = WIDTHS[np.argmax(quiet_dot, axis=-1) % len(WIDTHS)]
    quiet_corr = quiet_dot.max(axis=-1) / signal_norm[quiet]
    resting_width = np.zeros(len(spacing), dtype=np.float32)
    for section in np.flatnonzero(reference.valid & (room >= 1.65)):
        reliable = visible[quiet, section] & (quiet_corr[:, section] >= 0.8)
        if np.count_nonzero(reliable) >= 3:
            resting_width[section] = np.median(quiet_width[reliable, section])
    usable = (resting_width > 0) & (resting_width < WIDTHS[-2])
    if not usable.any():
        return {}

    # A full-cycle approximation averages the sharp ridge at sinusoidal positions.
    # Both hypotheses can shift sideways and scale in contrast.
    displacement = AMPLITUDES[:, None] * PHASE_SAMPLES
    distance = shifted[:, :, None, None, :] - displacement[None, None, :, :, None]
    widths = np.maximum(resting_width, WIDTHS[0])
    shapes = np.exp(-0.5 * (distance / widths[:, None, None, None, None]) ** 2).mean(axis=-2)
    bank, template_norm = _unit_templates(shapes.reshape(len(spacing), -1, len(NORMAL_OFFSETS)), weights, offsets)
    dot = np.einsum("fsk,stk->fst", residual, bank)
    best = np.argmax(dot, axis=-1)
    time = np.arange(len(frames))[:, None]
    best_dot = dot[time, sections, best]
    sharp_dot = dot[..., ::len(AMPLITUDES)].max(axis=-1)
    best_corr = np.maximum(best_dot, 0) / signal_norm
    sharp_corr = np.maximum(sharp_dot, 0) / signal_norm
    gain = np.maximum(best_corr**2 - sharp_corr**2, 0)
    contrast = best_dot / template_norm[sections, best]
    consistent = visible & usable & (best_corr >= 0.85)
    amplitudes = np.full(best.shape, np.nan)
    strength = np.full(best.shape, np.nan)
    for section in np.flatnonzero(usable):
        before = quiet & consistent[:, section]
        if np.count_nonzero(before) < 3:
            continue
        typical_contrast = np.median(contrast[before, section])
        quiet_gain = np.percentile(gain[before, section], 75)
        ratio = contrast[:, section] / typical_contrast
        accepted = consistent[:, section] & (ratio >= 0.55) & (ratio <= 1.65)
        amplitudes[accepted, section] = AMPLITUDES[best[accepted, section] % len(AMPLITUDES)]
        strength[accepted, section] = (gain[accepted, section] - quiet_gain) / max(MIN_FIT_GAIN, quiet_gain)
    return {frame: (amplitudes[i], strength[i]) for i, frame in enumerate(frames)}


def coherent_exposure(amplitudes: np.ndarray, strength: np.ndarray) -> tuple[float, float, int] | None:
    """Find the strongest supported group of three adjacent string sections."""
    if len(amplitudes) < 3:
        return None
    groups = sliding_window_view(amplitudes, 3)
    support = sliding_window_view(strength, 3)
    valid = (groups >= 0.55).all(axis=-1) & (np.ptp(groups, axis=-1) <= 0.70)
    valid &= (support >= 0.5).all(axis=-1)
    starts = np.flatnonzero(valid)
    if not len(starts):
        return None
    scores = np.median(support[starts], axis=-1)
    best = int(np.argmax(scores))
    start = int(starts[best])
    return float(np.median(groups[start])), float(scores[best]), start
