"""Track normal string motion from calibrated 2-D quadrature filters."""

from __future__ import annotations

import numpy as np

from .centerline import (
    MIN_SECTIONS, NORMAL_OFFSETS, Profiles, SectionPatches, StringTrace,
    record_frame, reference_ridge, summarize_trace,
)
from .phase_motion import CALIBRATION_SHIFTS, ZERO_SHIFT, _shifted_reference


WAVELENGTHS = np.array([2.8, 3.9, 5.3], dtype=np.float32)
ORIENTATIONS = np.deg2rad(np.array([-16, 0, 16], dtype=np.float32))


def _filters(position: np.ndarray, room: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    # Keep even the coarser filter inside the space available to this string.
    radius = np.minimum(room[:, None], 0.82 * WAVELENGTHS)
    normal = NORMAL_OFFSETS[None, None, :] - position[:, None, None]
    along = np.arange(length, dtype=np.float32) - length // 2
    ratio = normal / radius[..., None]
    across_taper = np.where(np.abs(ratio) < 1, 0.5 * (1 + np.cos(np.pi * ratio)), 0)
    along_taper = np.exp(-0.5 * (along / 2.1) ** 2)
    weights = across_taper[..., None] * along_taper
    weights /= np.maximum(weights.sum(axis=(-2, -1), keepdims=True), 1e-6)
    carrier = normal[:, :, None, :, None] * np.cos(ORIENTATIONS)[None, None, :, None, None]
    carrier = carrier + along * np.sin(ORIENTATIONS)[None, None, :, None, None]
    kernel = np.exp(-2j * np.pi * carrier / WAVELENGTHS[None, :, None, None, None])

    # Project out constant and sloping illumination in both patch directions.
    w = weights[:, :, None]
    kernel -= (kernel * w).sum(axis=(-2, -1), keepdims=True)
    across_coordinate = normal[..., None] - (weights * normal[..., None]).sum(axis=(-2, -1), keepdims=True)
    for coordinate in (across_coordinate[:, :, None], along):
        slope = (kernel * w * coordinate).sum(axis=(-2, -1), keepdims=True)
        slope /= np.maximum((w * coordinate**2).sum(axis=(-2, -1), keepdims=True), 1e-6)
        kernel -= slope * coordinate
    return (w * kernel).astype(np.complex64), weights.astype(np.float32)


def measure_multiscale_phase(
    profiles: Profiles, baseline_frames: list[int], action_frames: list[int],
    half_spacing: np.ndarray, patches: SectionPatches,
) -> StringTrace:
    trace = track_multiscale_phase(profiles, baseline_frames, half_spacing, patches)
    return summarize_trace(trace, baseline_frames, action_frames)


def track_multiscale_phase(
    profiles: Profiles, baseline_frames: list[int], half_spacing: np.ndarray, patches: SectionPatches,
) -> StringTrace:
    trace = StringTrace()
    for frame, values in phase_section_shifts(profiles, baseline_frames, half_spacing, patches).items():
        record_frame(trace, frame, values[np.isfinite(values)])
    return trace


def phase_section_shifts(
    profiles: Profiles, baseline_frames: list[int], half_spacing: np.ndarray, patches: SectionPatches,
) -> dict[int, np.ndarray]:
    reference = reference_ridge(profiles, baseline_frames, half_spacing)
    if reference is None or np.count_nonzero(reference.valid) < MIN_SECTIONS:
        return {}

    indices = list(profiles)
    baseline = [f for f in baseline_frames if f in profiles]
    visible_before = np.stack([profiles[f][1] for f in baseline])
    resting_patches = np.stack([patches[f] for f in baseline])
    rest = np.zeros(resting_patches.shape[1:], dtype=np.float32)
    for section in np.flatnonzero(reference.valid):
        rest[section] = np.median(resting_patches[visible_before[:, section], section], axis=0)
    count, width, length = rest.shape
    room = np.minimum(half_spacing, 1.8 * half_spacing - np.abs(reference.position))
    kernel, weights = _filters(reference.position, np.maximum(room, 0.5), length)
    bank = kernel.reshape(count, -1, width * length).transpose(0, 2, 1)
    brightness = np.sum(rest[:, None] * weights, axis=(-2, -1))

    # Calibrate each filter on translated resting patches. A narrow,
    # string-specific spatial window changes the phase-to-pixel relationship.
    shifted = _shifted_reference(rest.transpose(0, 2, 1).reshape(-1, width))
    shifted = shifted.reshape(count, length, len(CALIBRATION_SHIFTS), width)
    shifted = shifted.transpose(0, 2, 3, 1).reshape(count, len(CALIBRATION_SHIFTS), -1)
    calibration = (shifted.astype(np.float32) @ bank).transpose(0, 2, 1)
    zero_response = calibration[..., ZERO_SHIFT]
    strength = np.abs(calibration)
    angle = np.unwrap(np.angle(calibration * zero_response[..., None].conj()), axis=-1)
    angle -= angle[..., ZERO_SHIFT:ZERO_SHIFT + 1].copy()
    direction = np.sign(angle[..., ZERO_SHIFT + 1] - angle[..., ZERO_SHIFT - 1])
    angle *= direction[..., None]

    safe = (np.abs(angle) < 2.5) & (np.abs(CALIBRATION_SHIFTS) <= 0.8 * room[:, None, None])
    safe &= strength >= 0.32
    increasing = np.diff(angle, axis=-1) >= 0.018
    safe[..., :ZERO_SHIFT] &= increasing[..., :ZERO_SHIFT]
    safe[..., ZERO_SHIFT + 1:] &= increasing[..., ZERO_SHIFT:]
    safe[..., :ZERO_SHIFT + 1] = np.logical_and.accumulate(safe[..., :ZERO_SHIFT + 1][..., ::-1], axis=-1)[..., ::-1]
    safe[..., ZERO_SHIFT:] = np.logical_and.accumulate(safe[..., ZERO_SHIFT:], axis=-1)
    table = np.where(safe, angle, np.where(CALIBRATION_SHIFTS < 0, -np.inf, np.inf))
    anchor_ok = reference.valid[:, None] & (room[:, None] >= 1.25) & (np.abs(zero_response) >= 0.45)
    anchor_ok &= safe[..., ZERO_SHIFT - 1:ZERO_SHIFT + 2].all(axis=-1)

    frames = np.stack([patches[f] for f in indices], axis=1).astype(np.float32)
    response = (frames.reshape(count, len(indices), -1) @ bank).transpose(1, 0, 2)
    rotation = direction * np.angle(response * zero_response.conj())
    upper = np.clip((rotation[..., None] >= table).sum(axis=-1), 1, table.shape[-1] - 1)
    lower = upper - 1
    section = np.arange(count)[None, :, None]
    channel = np.arange(bank.shape[-1])[None, None, :]
    low, high = angle[section, channel, lower], angle[section, channel, upper]
    fraction = np.clip((rotation - low) / np.maximum(high - low, 0.018), 0, 1)
    shifts = CALIBRATION_SHIFTS[lower] + fraction * (CALIBRATION_SHIFTS[1] - CALIBRATION_SHIFTS[0])
    expected = strength[section, channel, lower] * (1 - fraction) + strength[section, channel, upper] * fraction
    coefficients = np.abs(response)
    valid = anchor_ok & safe[section, channel, lower] & safe[section, channel, upper]
    valid &= (coefficients >= 0.45 * expected) & (coefficients <= 2.5 * expected)

    # Pool orientations within each scale first. Require agreement between
    # distinct scales so one filter cannot pass a section on its own.
    shape = (len(indices), count, len(WAVELENGTHS), len(ORIENTATIONS))
    reliability = np.where(valid, np.minimum(expected, 8), 0).reshape(shape)
    scale_strength = reliability.sum(axis=-1)
    per_scale = (reliability * shifts.reshape(shape)).sum(axis=-1) / np.maximum(scale_strength, 1e-6)
    current_brightness = np.einsum("sfxy,skxy->fsk", frames, weights)
    supported = (scale_strength > 0) & (np.abs(current_brightness - brightness) <= 24)
    smallest = np.min(np.where(supported, per_scale, np.inf), axis=-1)
    largest = np.max(np.where(supported, per_scale, -np.inf), axis=-1)
    agreement = (supported.sum(axis=-1) >= 2) & (largest - smallest <= 0.36)
    scale_strength = np.where(supported, scale_strength, 0)
    displacement = (per_scale * scale_strength).sum(axis=-1) / np.maximum(scale_strength.sum(axis=-1), 1e-6)
    return {
        frame: np.where(profiles[frame][1] & agreement[index], displacement[index], np.nan)
        for index, frame in enumerate(indices)
    }
