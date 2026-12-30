"""Estimate apparent string widening independently of fitted sideways motion."""

from __future__ import annotations

import numpy as np

from .centerline import NORMAL_OFFSETS, Profiles, reference_ridge


WIDTHS = np.arange(0.45, 1.81, 0.15, dtype=np.float32)
SHIFTS = np.linspace(-1.25, 1.25, 11, dtype=np.float32)
MIN_BROADENING = 0.20


def _detrend(curves: np.ndarray, weights: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Subtract a weighted linear background across the string."""
    x = offsets - np.sum(weights * offsets, axis=-1, keepdims=True)
    level = np.sum(curves * weights, axis=-1, keepdims=True)
    trend = np.sum(curves * weights * x, axis=-1, keepdims=True)
    trend /= np.maximum(np.sum(weights * x**2, axis=-1, keepdims=True), 1e-6)
    return (curves - level - trend * x) * np.sqrt(weights)


def ridge_width_changes(
    profiles: Profiles, baseline: list[int], spacing: np.ndarray,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return a width increase and a per-section threshold in image pixels."""
    reference = reference_ridge(profiles, baseline, spacing)
    if reference is None or not reference.valid.any():
        return {}
    x = NORMAL_OFFSETS[None, :] - reference.position[:, None]
    room = np.minimum(3.4, np.minimum(spacing + 0.35, 1.75 * spacing - np.abs(reference.position)))
    relative = x / np.maximum(room[:, None], 0.5)
    weights = np.where(np.abs(relative) < 1, 0.5 * (1 + np.cos(np.pi * relative)), 0)
    weights /= np.maximum(weights.sum(axis=-1, keepdims=True), 1e-6)
    shape = np.exp(-0.5 * ((x[:, None, None, :] - SHIFTS[None, :, None, None]) /
                          WIDTHS[None, None, :, None]) ** 2)
    templates = _detrend(shape.reshape(len(spacing), -1, len(NORMAL_OFFSETS)), weights[:, None], x[:, None])
    norm = np.maximum(np.linalg.norm(templates, axis=-1), 1e-6)
    frames = list(profiles)
    values, visible = map(np.stack, zip(*profiles.values()))
    residual = _detrend(reference.polarity * values, weights, x)
    dot = np.einsum("fsk,stk->fst", residual, templates / norm[..., None])
    best = np.argmax(dot, axis=-1)
    fitted_width = WIDTHS[best % len(WIDTHS)]
    row = np.arange(len(spacing))
    time = np.arange(len(frames))[:, None]
    correlation = dot[time, row, best] / np.maximum(np.linalg.norm(residual, axis=-1), 1e-6)
    integrated_contrast = fitted_width * dot[time, row, best] / norm[row, best]
    consistent = visible & reference.valid & (room >= 1.65) & (correlation >= 0.72)
    baseline_mask = np.isin(frames, baseline)
    fitted_change = np.full(fitted_width.shape, np.nan, dtype=np.float32)
    thresholds = np.full(len(spacing), np.inf, dtype=np.float32)
    for section in np.flatnonzero(np.count_nonzero(consistent[baseline_mask], axis=0) >= 3):
        before = baseline_mask & consistent[:, section]
        normal_width = np.median(fitted_width[before, section])
        normal_contrast = np.median(integrated_contrast[before, section])
        if normal_width >= WIDTHS[-2] or normal_contrast <= 0:
            continue
        noise = np.percentile(np.abs(fitted_width[before, section] - normal_width), 75)
        thresholds[section] = max(MIN_BROADENING, 3 * noise)
        ratio = integrated_contrast[:, section] / normal_contrast
        accepted = consistent[:, section] & (ratio >= 0.55) & (ratio <= 1.65)
        fitted_change[accepted, section] = fitted_width[accepted, section] - normal_width
    return {frame: (fitted_change[i], thresholds) for i, frame in enumerate(frames)}


def coherent_broadening(changes: np.ndarray, thresholds: np.ndarray) -> tuple[float, float, int] | None:
    """Accept widening only when three neighboring sections support it."""
    if len(changes) < 3:
        return None
    shifts = np.lib.stride_tricks.sliding_window_view(changes, 3)
    limits = np.lib.stride_tricks.sliding_window_view(thresholds, 3)
    valid = np.isfinite(shifts).all(axis=-1) & np.isfinite(limits).all(axis=-1)
    valid &= (shifts >= 0.5 * limits).all(axis=-1) & (np.ptp(shifts, axis=-1) <= 0.45)
    starts = np.flatnonzero(valid)
    if not len(starts):
        return None
    width = np.median(shifts[starts], axis=-1)
    threshold = np.median(limits[starts], axis=-1)
    best = np.argmax(width / threshold)
    return float(width[best]), float(threshold[best]), int(starts[best])
