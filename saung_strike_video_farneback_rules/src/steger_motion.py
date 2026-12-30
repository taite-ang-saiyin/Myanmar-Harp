"""Steger subpixel ridge localization along the known string normal."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .centerline import (
    NORMAL_OFFSETS,
    NORMAL_STEP,
    Profiles,
    StringTrace,
    record_frame,
    reference_ridge,
    summarize_trace,
)


SIGMA_PX = 0.65
MIN_CURVATURE = 0.7
FLANK = 3


def _ridge_candidates(values: np.ndarray, polarity: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sigma = SIGMA_PX / NORMAL_STEP
    first = gaussian_filter1d(values, sigma, order=1, axis=-1) / NORMAL_STEP
    second = gaussian_filter1d(values, sigma, order=2, axis=-1) / NORMAL_STEP ** 2
    # The truncated second derivative kernel must give zero on a constant field.
    dc = gaussian_filter1d(np.ones_like(NORMAL_OFFSETS), sigma, order=2)[0] / NORMAL_STEP ** 2
    second -= dc * values
    curvature = -polarity * second[..., FLANK:-FLANK]
    second = second[..., FLANK:-FLANK]
    # Solve for the normal derivative's zero in the local Taylor expansion.
    offset = -first[..., FLANK:-FLANK] / np.where(curvature >= MIN_CURVATURE, second, 1)
    position = NORMAL_OFFSETS[FLANK:-FLANK] + offset
    # A small tolerance at the half-sample boundary keeps the Taylor fit from
    # losing peaks midway between two samples.
    valid = (curvature >= MIN_CURVATURE) & (np.abs(offset) <= 0.60 * NORMAL_STEP)
    left, right = values[..., :-2 * FLANK], values[..., 2 * FLANK:]
    contrast = np.minimum(polarity * (values[..., FLANK:-FLANK] - left),
                          polarity * (values[..., FLANK:-FLANK] - right))
    valid &= contrast >= 2.0
    return position, curvature, (left + right) * 0.5, valid


def measure_steger_displacement(
    profiles: Profiles,
    baseline_frames: list[int],
    action_frames: list[int],
    half_spacing: np.ndarray,
) -> StringTrace:
    trace = StringTrace()
    anchor = reference_ridge(profiles, baseline_frames, half_spacing)
    if anchor is None:
        return trace

    frame_ids = list(profiles)
    values, visibility = map(np.stack, zip(*(profiles[frame] for frame in frame_ids)))
    reference = anchor.profiles[None, ...]
    position, curvature, background, valid = _ridge_candidates(
        np.concatenate((reference, values)).astype(np.float32, copy=False), anchor.polarity,
    )
    rows = np.arange(len(half_spacing))
    base_valid = valid[0] & (np.abs(position[0] - anchor.position[:, None]) <= 0.75)
    base_valid &= np.abs(position[0]) <= half_spacing[:, None] + 0.15
    base_index = np.argmax(np.where(base_valid, curvature[0], -np.inf), axis=1)
    base_ok = anchor.valid & base_valid[rows, base_index]
    base_position = position[0, rows, base_index]
    base_curvature = curvature[0, rows, base_index]
    base_background = background[0, rows, base_index]

    displacements = position[1:] - base_position[:, None]
    permitted = valid[1:] & (np.abs(displacements) <= 2.0)
    permitted &= np.abs(position[1:]) <= half_spacing[:, None] + 0.15
    permitted &= curvature[1:] >= 0.45 * base_curvature[:, None]
    permitted &= np.abs(background[1:] - base_background[:, None]) <= 24
    picked = np.argmax(np.where(permitted, curvature[1:], -np.inf), axis=-1)
    time = np.arange(len(frame_ids))[:, None]
    accepted = visibility & base_ok & permitted[time, rows, picked]
    estimated = displacements[time, rows, picked]
    for i, frame in enumerate(frame_ids):
        record_frame(trace, frame, estimated[i, accepted[i]])
    return summarize_trace(trace, baseline_frames, action_frames)
