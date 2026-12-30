"""Track a thin string by matching its pre-touch cross-sectional profile."""

from __future__ import annotations

import numpy as np

from .centerline import (
    NORMAL_OFFSETS,
    NORMAL_STEP,
    Profiles,
    StringTrace,
    record_frame,
    reference_ridge,
    summarize_trace,
)


SHIFT_STEP = 0.125
SHIFTS = np.arange(-2.0, 2.0 + SHIFT_STEP, SHIFT_STEP, dtype=np.float32)
TEMPLATE_COORDINATES = np.linspace(-1, 1, 9, dtype=np.float32)
TEMPLATE_WEIGHTS = 1.0 - 0.4 * TEMPLATE_COORDINATES ** 2
TEMPLATE_WEIGHTS /= np.sum(TEMPLATE_WEIGHTS)


def _profile_sampler(coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Precompute cubic interpolation on the half-pixel profile grid."""
    position = (coordinates - NORMAL_OFFSETS[0]) / NORMAL_STEP
    before = np.floor(position).astype(np.intp)
    t = position - before.astype(np.float32)
    t2, t3 = t * t, t * t * t
    indices = np.clip(before[..., None] + np.arange(-1, 3), 0, len(NORMAL_OFFSETS) - 1)
    weights = np.stack((-0.5 * t + t2 - 0.5 * t3, 1 - 2.5 * t2 + 1.5 * t3,
                        0.5 * t + 2 * t2 - 1.5 * t3, -0.5 * t2 + 0.5 * t3), axis=-1)
    return indices, weights


def _weighted_center(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.sum(samples * TEMPLATE_WEIGHTS, axis=-1)
    centered = samples - mean[..., None]
    contrast = np.sqrt(np.sum(centered ** 2 * TEMPLATE_WEIGHTS, axis=-1))
    return mean, centered, contrast


def measure_template_displacement(
    profiles: Profiles,
    baseline_frames: list[int],
    action_frames: list[int],
    half_spacing: np.ndarray,
) -> StringTrace:
    trace = StringTrace()
    reference = reference_ridge(profiles, baseline_frames, half_spacing)
    if reference is None:
        return trace

    # Fit both flanks of the same ridge while keeping their samples clear of the
    # nearest nominal neighboring string.
    radius = np.clip(0.75 * half_spacing, 1.0, 2.0)
    centers = reference.position[:, None] + SHIFTS
    permitted = (np.abs(centers) <= half_spacing[:, None] + 0.15)
    permitted &= np.abs(centers) + radius[:, None] <= 1.8 * half_spacing[:, None]
    permitted[:, [0, -1]] = False
    coordinates = centers[..., None] + radius[:, None, None] * TEMPLATE_COORDINATES
    indices, weights = _profile_sampler(coordinates)
    zero = len(SHIFTS) // 2
    rows = np.arange(len(radius))
    base = np.sum(reference.profiles[rows[:, None, None], indices[:, zero]] * weights[:, zero], axis=-1)
    base_mean, base_centered, base_contrast = _weighted_center(base)
    base_ok = reference.valid & permitted[:, zero] & (base_contrast >= 0.85)
    if np.count_nonzero(base_ok) == 0:
        return trace
    weighted_template = base_centered * TEMPLATE_WEIGHTS

    frame_ids = list(profiles)
    values, visible = map(np.stack, zip(*(profiles[frame] for frame in frame_ids)))
    samples = np.sum(values[:, rows[:, None, None, None], indices] * weights, axis=-1)
    mean, centered, contrast = _weighted_center(samples)
    covariance = np.sum(centered * weighted_template[:, None, :], axis=-1)
    correlation = covariance / np.maximum(base_contrast[:, None] * contrast, 1e-6)
    # Several lags can have similar scores near the same maximum. Only a
    # separated second peak indicates an ambiguous match.
    scores = np.where(permitted, correlation, -2.0)
    best = np.argmax(scores, axis=-1)
    time = np.arange(len(frame_ids))[:, None]
    before = np.maximum(best - 1, 0)
    after = np.minimum(best + 1, len(SHIFTS) - 1)
    left, peak, right = scores[time, rows, before], scores[time, rows, best], scores[time, rows, after]
    curvature = 2 * peak - left - right
    delta = 0.5 * (right - left) / np.maximum(curvature, 1e-6)
    displacement = SHIFTS[best] + SHIFT_STEP * np.clip(delta, -0.5, 0.5)
    local_peak = (scores[..., 1:-1] >= scores[..., :-2]) & (scores[..., 1:-1] >= scores[..., 2:])
    separated = np.abs(SHIFTS[1:-1] - SHIFTS[best, None]) >= 0.625
    competitor = np.max(np.where(local_peak & separated, scores[..., 1:-1], -2.0), axis=-1)
    best_contrast = contrast[time, rows, best]
    valid = visible & base_ok & (peak >= 0.82) & (peak - competitor >= 0.07)
    valid &= permitted[rows, before] & permitted[rows, after] & (curvature >= 1e-4)
    valid &= (best_contrast >= 0.45 * base_contrast) & (best_contrast <= 2.5 * base_contrast)
    valid &= np.abs(mean[time, rows, best] - base_mean) <= 24

    for i, frame in enumerate(frame_ids):
        record_frame(trace, frame, displacement[i, valid[i]])
    return summarize_trace(trace, baseline_frames, action_frames)
