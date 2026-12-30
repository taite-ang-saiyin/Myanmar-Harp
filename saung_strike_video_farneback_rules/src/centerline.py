"""Measure thin strings across their width in instrument-relative coordinates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from .strings import StringGeometry
from .windows import EventWindowResult


# A half-pixel sampling grid followed by a quadratic peak fit.
NORMAL_STEP = 0.5
NORMAL_OFFSETS = np.arange(-7, 7.1, NORMAL_STEP, dtype=np.float32)
FLANK_STEPS = 3
MIN_SECTIONS = 3
MIN_CONTRAST = 2.5
MIN_MOVEMENT = 0.32
Profiles = dict[int, tuple[np.ndarray, np.ndarray]]
SectionPatches = dict[int, np.ndarray]


@dataclass
class StringTrace:
    displacement_px: dict[int, float] = field(default_factory=dict)
    sections_by_frame: dict[int, int] = field(default_factory=dict)
    threshold_px: float | None = None
    onset_frame: int | None = None
    peak_px: float | None = None


@dataclass(frozen=True)
class RidgeReference:
    profiles: np.ndarray
    position: np.ndarray
    strength: np.ndarray
    background: np.ndarray
    valid: np.ndarray
    polarity: int


def instrument_transforms(
    frames: dict[int, np.ndarray], reference_frame: int, body_roi: tuple[int, int, int, int],
    *,
    frame_origin: tuple[int, int] = (0, 0),
) -> dict[int, np.ndarray]:
    """Return only frames where textured harp-body features agree on a transform."""
    x, y, w, h = body_roi
    height, width = frames[reference_frame].shape[:2]
    x2, y2 = min(width, x + w), min(height, y + h)
    x, y = max(x, 0), max(y, 0)
    if x2 - x < 24 or y2 - y < 24:
        return {}
    patch = frames[reference_frame][y:y2, x:x2]
    points = cv2.goodFeaturesToTrack(patch, 80, 0.012, 5, blockSize=5)
    if points is None or len(points) < 8:
        return {}

    transforms = {reference_frame: np.eye(2, 3, dtype=np.float32)}
    origin = np.array([x + frame_origin[0], y + frame_origin[1]], dtype=np.float32)
    lk = dict(winSize=(15, 15), maxLevel=2)
    for index, frame in frames.items():
        if index == reference_frame:
            continue
        target = frame[y:y2, x:x2]
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(patch, target, points, None, **lk)
        if tracked is None or status is None:
            continue
        backward, back_status, _ = cv2.calcOpticalFlowPyrLK(target, patch, tracked, None, **lk)
        if backward is None or back_status is None:
            continue
        good = (status[:, 0] == 1) & (back_status[:, 0] == 1)
        good &= np.linalg.norm((points - backward)[:, 0], axis=1) < 0.65
        if np.count_nonzero(good) < 8:
            continue
        source = points[good, 0] + origin
        destination = tracked[good, 0] + origin
        matrix, inliers = cv2.estimateAffinePartial2D(
            source, destination, method=cv2.RANSAC, ransacReprojThreshold=0.75,
        )
        if matrix is None or inliers is None:
            continue
        accepted = inliers[:, 0].astype(bool)
        if np.count_nonzero(accepted) < 8 or np.mean(accepted) < 0.65:
            continue
        if np.ptp(source[accepted, 0]) < (x2 - x) * 0.25:
            continue
        if not 0.96 <= np.hypot(matrix[0, 0], matrix[1, 0]) <= 1.04:
            continue
        transforms[index] = matrix.astype(np.float32)
    return transforms


def _section_grid(
    string: StringGeometry, contact: np.ndarray | None, strings: list[StringGeometry],
) -> tuple[np.ndarray, np.ndarray]:
    first, last = np.asarray(string.points, dtype=np.float32)[[0, -1]]
    tangent = last - first
    length = float(np.linalg.norm(tangent))
    if length < 30:
        return np.empty((0, len(NORMAL_OFFSETS), 9, 2), dtype=np.float32), np.empty(0)
    tangent /= length
    normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
    along = np.linspace(0.22, 0.78, 17) * length
    # Keep sections near the plucking region, with room on either side of the hand.
    if contact is not None:
        along = along[np.abs(along - (contact - first) @ tangent) <= 95]
    centers = first + along[:, None] * tangent
    grid = centers[:, None, None, :] + NORMAL_OFFSETS[None, :, None, None] * normal
    grid = grid + np.arange(-4, 5)[None, None, :, None] * tangent

    # The reference search cannot cross the midpoint to an adjacent string.
    half_spacing = np.full(len(centers), 4.5)
    for other in strings:
        if other.string_id == string.string_id:
            continue
        edge = np.asarray(other.points, dtype=np.float32)[[0, -1]]
        vector = edge[1] - edge[0]
        squared_length = float(vector @ vector)
        if squared_length > 0:
            nearest = edge[0] + np.clip(((centers - edge[0]) @ vector) / squared_length, 0, 1)[:, None] * vector
            half_spacing = np.minimum(half_spacing, 0.48 * np.linalg.norm(centers - nearest, axis=1))
    return grid.astype(np.float32), half_spacing


def _profiles(
    frame: np.ndarray, grid: np.ndarray, transform: np.ndarray, fingertips: np.ndarray,
    frame_origin: tuple[int, int] = (0, 0),
    *, patches: SectionPatches | None = None, index: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    coords = grid @ transform[:, :2].T + transform[:, 2]
    x, y = coords[..., 0] - frame_origin[0], coords[..., 1] - frame_origin[1]
    inside = (
        (x >= 0) & (y >= 0) & (x < frame.shape[1] - 1) & (y < frame.shape[0] - 1)
    ).all(axis=(1, 2))
    if fingertips.size:
        # The profile covers a short segment of the string. Exclude any section near a fingertip.
        section_centers = coords[:, len(NORMAL_OFFSETS) // 2, 4]
        distances = np.linalg.norm(section_centers[:, None] - fingertips[None, :], axis=2)
        inside &= (distances > 20).all(axis=1)
    pixels = cv2.remap(
        frame, x.reshape(-1, 9), y.reshape(-1, 9), cv2.INTER_LINEAR,
    ).reshape(x.shape)
    if patches is not None:
        patches[index] = pixels
    return np.mean(pixels, axis=2, dtype=np.float32), inside


def _ridge_response(
    profiles: np.ndarray, polarity: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    left = profiles[:, :-2 * FLANK_STEPS]
    right = profiles[:, 2 * FLANK_STEPS:]
    middle = profiles[:, FLANK_STEPS:-FLANK_STEPS]
    response = np.minimum(polarity * (middle - left), polarity * (middle - right))
    response = np.pad(response, ((0, 0), (FLANK_STEPS, FLANK_STEPS)), constant_values=-np.inf)
    return response, (left + right) * 0.5


def _peak_locations(response: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    rows = np.arange(len(peaks))
    left, center, right = (
        response[rows, peaks - 1], response[rows, peaks], response[rows, peaks + 1],
    )
    curved = np.isfinite(left) & np.isfinite(center) & np.isfinite(right)
    delta = np.zeros(len(peaks), dtype=np.float32)
    curvature = left[curved] - 2 * center[curved] + right[curved]
    delta[curved] = 0.5 * (left[curved] - right[curved]) / np.minimum(curvature, -0.01)
    return NORMAL_OFFSETS[peaks] + NORMAL_STEP * np.clip(delta, -0.5, 0.5)


def reference_ridge(
    profiles: Profiles, baseline_frames: list[int], half_spacing: np.ndarray,
) -> RidgeReference | None:
    """Anchor each section to a nearby ridge supported by pre-touch frames."""
    baseline = [profiles[frame] for frame in baseline_frames if frame in profiles]
    if len(baseline) < 3:
        return None
    values, visible = map(np.stack, zip(*baseline))
    reference = np.zeros_like(values[0])
    for section in np.flatnonzero(visible.sum(axis=0) >= 3):
        reference[section] = np.median(values[visible[:, section], section], axis=0)

    bright, _ = _ridge_response(reference, 1)
    dark, _ = _ridge_response(reference, -1)
    # A real string should form a ridge at a similar offset in several sections.
    permitted = np.abs(NORMAL_OFFSETS) <= half_spacing[:, None]
    scores = np.stack([bright, dark])
    support = np.where(permitted, np.clip(scores, 0, 16), 0)
    polarity_idx, shared_peak = np.unravel_index(np.argmax(support.sum(axis=1)), (2, len(NORMAL_OFFSETS)))
    polarity = (1, -1)[polarity_idx]
    ref_response, ref_flanks = _ridge_response(reference, polarity)
    aligned = np.abs(NORMAL_OFFSETS - NORMAL_OFFSETS[shared_peak]) <= 1.5
    peaks = np.argmax(np.where(permitted & aligned, ref_response, -np.inf), axis=1)
    peaks = np.clip(peaks, FLANK_STEPS + 1, len(NORMAL_OFFSETS) - FLANK_STEPS - 2)
    rows = np.arange(len(peaks))
    ref_strength = ref_response[rows, peaks]
    reference_ok = (ref_strength >= MIN_CONTRAST) & permitted[rows, peaks] & aligned[peaks]
    return RidgeReference(
        reference, _peak_locations(ref_response, peaks), ref_strength,
        ref_flanks[rows, peaks - FLANK_STEPS], reference_ok, polarity,
    )


def measure_displacement(
    profiles: Profiles,
    baseline_frames: list[int],
    action_frames: list[int],
    half_spacing: np.ndarray,
) -> StringTrace:
    """Find the same narrow ridge in each visible section relative to its baseline."""
    trace = track_ridge(profiles, baseline_frames, half_spacing)
    return summarize_trace(trace, baseline_frames, action_frames)


def track_ridge(profiles: Profiles, baseline_frames: list[int], half_spacing: np.ndarray) -> StringTrace:
    trace = StringTrace()
    for frame, values in ridge_section_shifts(profiles, baseline_frames, half_spacing).items():
        record_frame(trace, frame, values[np.isfinite(values)])
    return trace


def ridge_section_shifts(
    profiles: Profiles, baseline_frames: list[int], half_spacing: np.ndarray,
) -> dict[int, np.ndarray]:
    shifts = {}
    reference = reference_ridge(profiles, baseline_frames, half_spacing)
    if reference is None:
        return shifts
    rows = np.arange(len(half_spacing))
    search = np.abs(NORMAL_OFFSETS - reference.position[:, None]) <= 2.0
    search &= np.abs(NORMAL_OFFSETS) <= (half_spacing[:, None] + 0.15)
    search[:, :FLANK_STEPS + 1] = False
    search[:, -FLANK_STEPS - 1:] = False

    for frame, (values, visible) in profiles.items():
        response, flanks = _ridge_response(values, reference.polarity)
        nearest = np.argmax(np.where(search, response, -np.inf), axis=1)
        nearest = np.clip(nearest, FLANK_STEPS + 1, len(NORMAL_OFFSETS) - FLANK_STEPS - 2)
        contrast = response[rows, nearest]
        background = flanks[rows, nearest - FLANK_STEPS]
        valid = visible & reference.valid & search[rows, nearest]
        valid &= (contrast >= np.maximum(MIN_CONTRAST, 0.45 * reference.strength))
        valid &= np.abs(background - reference.background) <= 24
        offsets = _peak_locations(response, nearest) - reference.position
        shifts[frame] = np.where(valid, offsets, np.nan)

    return shifts


def record_frame(trace: StringTrace, frame: int, shifts: np.ndarray) -> None:
    if len(shifts):
        shifts = shifts[np.abs(shifts - np.median(shifts)) <= 0.55]
    trace.sections_by_frame[frame] = len(shifts)
    if len(shifts) >= MIN_SECTIONS:
        trace.displacement_px[frame] = float(np.median(shifts))


def summarize_trace(trace: StringTrace, baseline_frames: list[int], action_frames: list[int]) -> StringTrace:
    before = [trace.displacement_px[f] for f in baseline_frames if f in trace.displacement_px]
    after = [f for f in action_frames if f in trace.displacement_px]
    if len(before) < 3 or len(after) < 2:
        return trace
    zero, threshold = baseline_level(before)
    trace.displacement_px = {frame: value - zero for frame, value in trace.displacement_px.items()}
    trace.threshold_px = threshold
    trace.peak_px = max(abs(trace.displacement_px[f]) for f in after)
    above = [f for f in after if abs(trace.displacement_px[f]) >= trace.threshold_px]
    # Allow a missing or opposite-phase sample between the two observations.
    trace.onset_frame = next((a for a, b in zip(above, above[1:]) if b - a <= 2), None)
    return trace


def baseline_level(before: list[float]) -> tuple[float, float]:
    zero = float(np.median(before))
    noise = float(np.percentile(np.abs(np.asarray(before) - zero), 75))
    return zero, max(MIN_MOVEMENT, 4 * noise)


def registered_strings(
    strings: list[StringGeometry], endpoints_by_frame: dict[int, dict[int, np.ndarray]],
    transforms: dict[int, np.ndarray], baseline_frames: list[int],
) -> list[StringGeometry]:
    """Register endpoint observations into the reference frame before taking a median."""
    observations: dict[int, list[np.ndarray]] = {}
    for index in baseline_frames[-5:]:
        if index not in transforms:
            continue
        frame_to_reference = cv2.invertAffineTransform(transforms[index])
        for sid, endpoints in endpoints_by_frame.get(index, {}).items():
            points = endpoints @ frame_to_reference[:, :2].T + frame_to_reference[:, 2]
            observations.setdefault(sid, []).append(points)
    return [
        StringGeometry(
            string.string_id, "endpoints",
            tuple(tuple(row) for row in np.median(observations[int(string.string_id)], axis=0)),
        ) if int(string.string_id) in observations else string
        for string in strings
    ]


def collect_motion_profiles(
    window: EventWindowResult,
    strings: list[StringGeometry],
    body_roi: tuple[int, int, int, int],
    fingertips_by_frame: dict[int, np.ndarray],
    *,
    endpoints_by_frame: dict[int, dict[int, np.ndarray]] | None = None,
    crop_bounds: tuple[int, int, int, int] | None = None,
    section_geometry: dict[int, tuple[np.ndarray, np.ndarray, list[StringGeometry]]] | None = None,
    section_patches: dict[int, SectionPatches] | None = None,
) -> tuple[dict[int, tuple[Profiles, np.ndarray]], int]:
    frames = window.frames_for_event or {}
    origin = (0, 0)
    if crop_bounds is not None:
        x0, y0, x1, y1 = crop_bounds
        origin = (x0, y0)
        frames = {index: frame[y0:y1, x0:x1] for index, frame in frames.items()}
        body_roi = (body_roi[0] - x0, body_roi[1] - y0, body_roi[2], body_roi[3])
    gray = {index: cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for index, frame in frames.items()}
    reference_frame = next((index for index in reversed(window.baseline_frames) if index in gray), None)
    transforms = {} if reference_frame is None else instrument_transforms(
        gray, reference_frame, body_roi, frame_origin=origin,
    )
    if endpoints_by_frame and transforms:
        strings = registered_strings(strings, endpoints_by_frame, transforms, window.baseline_frames)
    contact = np.array([window.event.contact_x, window.event.contact_y], dtype=np.float32)
    geometries = {int(string.string_id): string for string in strings}
    sections = {}
    for sid in window.candidates:
        grid, spacing = _section_grid(geometries[sid], contact, strings)
        patches = section_patches.setdefault(sid, {}) if section_patches is not None else None
        profiles = {
            index: _profiles(
                gray[index], grid, matrix, fingertips_by_frame.get(index, np.empty((0, 2))), origin,
                patches=patches, index=index,
            )
            for index, matrix in transforms.items()
        } if len(grid) >= MIN_SECTIONS else {}
        sections[sid] = (profiles, spacing)
        if profiles and section_geometry is not None:
            centers = grid[:, len(NORMAL_OFFSETS) // 2, 4]
            normals = (grid[:, -1, 4] - grid[:, 0, 4]) / np.ptp(NORMAL_OFFSETS)
            section_geometry[sid] = (centers, normals, strings)
    return sections, len(transforms)


def score_motion_profiles(
    window: EventWindowResult,
    sections: dict[int, tuple[Profiles, np.ndarray]],
    measure: Callable[[Profiles, list[int], list[int], np.ndarray], StringTrace] = measure_displacement,
) -> tuple[dict[int, StringTrace], int | None, str]:
    action = sorted({window.f0, *window.action_frames})
    traces = {
        sid: measure(profiles, window.baseline_frames, action, spacing)
        for sid, (profiles, spacing) in sections.items()
    }
    return select_motion_trace(window.event.touched_string_id, traces)


def select_motion_trace(
    touched_string_id: int, traces: dict[int, StringTrace],
) -> tuple[dict[int, StringTrace], int | None, str]:
    moving = [sid for sid, trace in traces.items() if trace.onset_frame is not None]
    if not moving:
        touched = traces.get(touched_string_id)
        decision = "below_threshold" if touched and touched.threshold_px is not None else "insufficient_visibility"
        return traces, None, decision
    first = min(traces[sid].onset_frame for sid in moving)
    close = sorted(
        (sid for sid in moving if traces[sid].onset_frame <= first + 1),
        key=lambda sid: traces[sid].peak_px / traces[sid].threshold_px,
        reverse=True,
    )
    if len(close) > 1 and traces[close[0]].peak_px / traces[close[0]].threshold_px < (
        1.3 * traces[close[1]].peak_px / traces[close[1]].threshold_px
    ):
        return traces, None, "ambiguous_strings"
    return traces, close[0], "motion_detected"
