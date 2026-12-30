"""Estimate small normal displacements from local quadrature phase."""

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


CALIBRATION_SHIFTS = np.arange(-1.375, 1.376, 0.125)
ZERO_SHIFT = len(CALIBRATION_SHIFTS) // 2


def _quadrature(position: np.ndarray, radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    normal = NORMAL_OFFSETS[None, :] - position[:, None]
    distance = normal / radius[:, None]
    taper = np.where(np.abs(distance) < 1, 0.5 * (1 + np.cos(np.pi * distance)), 0)
    weights = taper / np.maximum(taper.sum(axis=1, keepdims=True), 1)
    wavelength = np.maximum(2.8, 1.55 * radius)
    kernel = np.exp(-2j * np.pi * normal / wavelength[:, None])

    # Remove constant brightness and linear gradients from the complex response.
    normal -= np.sum(weights * normal, axis=1, keepdims=True)
    kernel -= np.sum(weights * kernel, axis=1, keepdims=True)
    slope = np.sum(weights * normal * kernel, axis=1, keepdims=True)
    slope /= np.maximum(np.sum(weights * normal ** 2, axis=1, keepdims=True), 1e-6)
    return weights * (kernel - slope * normal), weights


def _shifted_reference(profiles: np.ndarray) -> np.ndarray:
    # Cubic interpolation on the half-pixel profile grid.
    positions = np.arange(len(NORMAL_OFFSETS))[None, :] - CALIBRATION_SHIFTS[:, None] / NORMAL_STEP
    before = np.floor(positions).astype(int)
    t = positions - before
    a, b, c, d = (profiles[:, np.clip(before + i, 0, len(NORMAL_OFFSETS) - 1)] for i in (-1, 0, 1, 2))
    return b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))


def measure_phase_displacement(
    profiles: Profiles,
    baseline_frames: list[int],
    action_frames: list[int],
    half_spacing: np.ndarray,
) -> StringTrace:
    trace = StringTrace()
    reference = reference_ridge(profiles, baseline_frames, half_spacing)
    if reference is None:
        return trace
    room = np.minimum(half_spacing, 1.8 * half_spacing - np.abs(reference.position))
    radius = np.clip(room, 1.25, 2.5)
    kernel, weights = _quadrature(reference.position, radius)

    def response(values: np.ndarray) -> np.ndarray:
        return np.sum(values * kernel, axis=1)

    base = reference.profiles
    baseline_response = response(base)
    amplitude = np.abs(baseline_response)
    brightness = np.sum(weights * base, axis=1)

    # A narrow taper makes phase nonlinear in pixel displacement. Map the
    # unambiguous part of that curve using shifted copies of the baseline.
    calibration = np.sum(_shifted_reference(base) * kernel[:, None, :], axis=2)
    angles = np.unwrap(np.angle(calibration * baseline_response[:, None].conj()), axis=1)
    angles -= angles[:, ZERO_SHIFT, None].copy()
    direction = np.sign(angles[:, ZERO_SHIFT + 1] - angles[:, ZERO_SHIFT - 1])
    angles *= direction[:, None]
    steps = np.diff(angles)
    safe = (np.abs(angles) <= 2.35) & (np.abs(CALIBRATION_SHIFTS) <= 0.68 * radius[:, None])
    safe &= np.abs(calibration) >= 0.30
    increasing = steps >= 0.02
    safe[:, :ZERO_SHIFT] &= increasing[:, :ZERO_SHIFT]
    safe[:, ZERO_SHIFT + 1:] &= increasing[:, ZERO_SHIFT:]
    safe[:, :ZERO_SHIFT] = np.logical_and.accumulate(safe[:, :ZERO_SHIFT][:, ::-1], axis=1)[:, ::-1]
    safe[:, ZERO_SHIFT + 1:] = np.logical_and.accumulate(safe[:, ZERO_SHIFT + 1:], axis=1)
    angle_table = np.where(safe, angles, np.where(CALIBRATION_SHIFTS < 0, -np.inf, np.inf))
    rows = np.arange(len(radius))
    calibrated = safe[:, ZERO_SHIFT - 1:ZERO_SHIFT + 2].all(axis=1)
    reference_ok = reference.valid & (room >= 1.25) & (amplitude >= 0.45) & calibrated

    for frame, (values, visible) in profiles.items():
        current = response(values)
        current_amplitude = np.abs(current)
        rotation = direction * np.angle(current * baseline_response.conj())
        upper = np.clip(np.sum(rotation[:, None] >= angle_table, axis=1), 1, len(CALIBRATION_SHIFTS) - 1)
        lower = upper - 1
        in_range = safe[rows, upper] & safe[rows, lower]
        span = np.maximum(angles[rows, upper] - angles[rows, lower], 0.02)
        fraction = np.clip((rotation - angles[rows, lower]) / span, 0, 1)
        shift = CALIBRATION_SHIFTS[lower] + fraction * 0.125
        expected = (1 - fraction) * np.abs(calibration[rows, lower]) + fraction * np.abs(calibration[rows, upper])
        valid = visible & reference_ok & in_range
        valid &= (current_amplitude >= 0.45 * expected) & (current_amplitude <= 2.5 * expected)
        valid &= np.abs(np.sum(weights * values, axis=1) - brightness) <= 24
        record_frame(trace, frame, shift[valid])

    return summarize_trace(trace, baseline_frames, action_frames)
