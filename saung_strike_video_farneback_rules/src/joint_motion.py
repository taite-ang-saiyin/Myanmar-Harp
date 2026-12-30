"""Fit nearby string ridges together on each instrument-relative cross section."""

from __future__ import annotations

import numpy as np

from .centerline import NORMAL_OFFSETS, Profiles, StringTrace, record_frame, reference_ridge, summarize_trace
from .strings import StringGeometry


RIDGE_WIDTH = 0.85
NEIGHBOR_RANGE = 5.5


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def neighbor_offsets(
    sid: int, centers: np.ndarray, normals: np.ndarray, strings: list[StringGeometry],
) -> np.ndarray:
    """Find the nearest string on either side of each perpendicular cross section."""
    negative = np.full(len(centers), -np.inf)
    positive = np.full(len(centers), np.inf)
    for other in strings:
        if int(other.string_id) == sid:
            continue
        start, end = np.asarray(other.points)[[0, -1]]
        tangent = end - start
        denominator = _cross(normals, tangent)
        with np.errstate(divide="ignore", invalid="ignore"):
            offset = _cross(start - centers, tangent) / denominator
            along = _cross(start - centers, normals) / denominator
        usable = (along >= 0) & (along <= 1)
        negative = np.maximum(negative, np.where(usable & (offset < 0), offset, -np.inf))
        positive = np.minimum(positive, np.where(usable & (offset > 0), offset, np.inf))
    return np.column_stack((negative, positive))


def _model(positions: np.ndarray, enabled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distance = NORMAL_OFFSETS[:, None] - positions[..., None, :]
    ridges = np.exp(-0.5 * (distance / RIDGE_WIDTH) ** 2) * enabled[..., None, :]
    return ridges, distance / RIDGE_WIDTH**2 * ridges


def _fit(
    values: np.ndarray, anchor: np.ndarray, enabled: np.ndarray, limits: np.ndarray,
    *, correction: np.ndarray | float = 0, initial_amplitude: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the amplitudes, background and bounded position updates jointly."""
    positions = np.broadcast_to(anchor, (*values.shape[:-1], anchor.shape[-1])).copy()
    amplitude = np.zeros_like(positions) if initial_amplitude is None else np.broadcast_to(
        initial_amplitude, positions.shape,
    ).copy()
    background = np.broadcast_to(
        np.stack((np.ones_like(NORMAL_OFFSETS), NORMAL_OFFSETS / 7), axis=-1),
        (*values.shape, 2),
    )
    supported = np.min(np.where(enabled[..., None, :], np.abs(NORMAL_OFFSETS[:, None] - anchor[..., None, :]),
                                np.inf), axis=-1)
    spatial = 0.15 + 0.85 * np.exp(-0.5 * (supported / 2.2) ** 2)
    trend = np.stack((np.median(values, axis=-1), np.zeros_like(values[..., 0])), axis=-1)
    prior = np.diag([0.02] * 5 + [0.35] * 3)
    for _ in range(5):
        ridges, derivative = _model(positions, enabled)
        prediction = np.sum(ridges * amplitude[..., None, :], axis=-1)
        prediction += np.sum(background * trend[..., None, :], axis=-1) + correction
        residual = values - prediction
        weights = spatial / np.maximum(1, np.abs(residual) / 5)
        design = np.concatenate((ridges, background, derivative * amplitude[..., None, :]), axis=-1)
        weighted = np.swapaxes(design * weights[..., None], -2, -1)
        update = np.linalg.solve(weighted @ design + prior, weighted @ residual[..., None])[..., 0]
        amplitude += update[..., :3]
        trend += update[..., 3:5]
        positions = np.clip(positions + np.clip(update[..., 5:], -0.55, 0.55), anchor - limits, anchor + limits)
    ridges, _ = _model(positions, enabled)
    prediction = np.sum(ridges * amplitude[..., None, :], axis=-1)
    prediction += np.sum(background * trend[..., None, :], axis=-1)
    return positions, amplitude, values - prediction - correction


def measure_joint_displacement(
    profiles: Profiles, baseline_frames: list[int], action_frames: list[int],
    half_spacing: np.ndarray, neighbors: np.ndarray,
) -> StringTrace:
    trace = StringTrace()
    reference = reference_ridge(profiles, baseline_frames, half_spacing)
    if reference is None or not reference.valid.any():
        return trace

    nearby = np.abs(neighbors) <= NEIGHBOR_RANGE
    nearest = np.min(np.abs(neighbors), axis=-1)
    resolvable = nearest >= 1.75
    enabled = np.column_stack((np.ones(len(neighbors), dtype=bool), nearby))
    nominal = np.column_stack((reference.position, np.where(nearby, neighbors, 0)))
    # Keep fitted ridges in order, and restrict motion to the range the strip can observe.
    gaps = np.where(nearby, np.abs(neighbors - nominal[:, :1]), np.inf)
    limits = np.minimum(1.1, 0.42 * np.column_stack((gaps.min(axis=-1), gaps)))
    resting, strength, static_residual = _fit(reference.profiles, nominal, enabled, limits)
    before_ok = reference.valid & resolvable & (strength[:, 0] * reference.polarity >= 3.0)
    if np.count_nonzero(before_ok) < 3:
        return trace

    values, visible = map(np.stack, zip(*profiles.values()))
    motion_limit = np.minimum(1.8, 0.45 * np.column_stack((gaps.min(axis=-1), gaps)))
    # The resting fit's residual accounts for the static texture behind the strings.
    positions, amplitude, residual = _fit(
        values, resting, enabled, motion_limit, correction=static_residual, initial_amplitude=strength,
    )
    shift = positions[..., 0] - resting[:, 0]
    ratio = amplitude[..., 0] / np.where(before_ok, strength[:, 0], 1)
    local = np.abs(positions[..., :1] - NORMAL_OFFSETS) <= 1.75
    error = np.sqrt(np.sum(local * residual**2, axis=-1) / local.sum(axis=-1))
    valid = visible & before_ok & (ratio >= 0.45) & (ratio <= 2.5)
    valid &= error <= np.maximum(3.0, 0.8 * np.abs(strength[:, 0]))
    for index, frame in enumerate(profiles):
        record_frame(trace, frame, shift[index, valid[index]])
    return summarize_trace(trace, baseline_frames, action_frames)
