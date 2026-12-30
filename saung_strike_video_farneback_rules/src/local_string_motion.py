"""Measure coherent motion in short string spans and recover missed harp alignment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .centerline import MIN_MOVEMENT, instrument_transforms


@dataclass(frozen=True)
class LocalMeasurement:
    first_section: int
    displacement: float
    threshold: float
    coherent: bool

    @property
    def ratio(self) -> float:
        return abs(self.displacement) / self.threshold


def local_measurements(
    offsets: dict[int, np.ndarray], live: range, history: int,
) -> dict[int, LocalMeasurement]:
    """Require a visible run of three sections with similar signed motion."""
    if not offsets or not live or len(next(iter(offsets.values()))) < 3:
        return {}
    first = live.start - history
    raw = np.full((live.stop - first, len(next(iter(offsets.values())))), np.nan)
    for i, values in offsets.items():
        if first <= i < live.stop:
            raw[i - first] = values
    groups = sliding_window_view(raw, 3, axis=1)
    centers = np.median(groups, axis=-1)
    centers[np.ptp(groups, axis=-1) > 0.55] = np.nan
    past = sliding_window_view(centers, history, axis=0)[:-1]
    count = np.isfinite(past).sum(axis=-1)
    usable = np.isfinite(centers[history:]) & (count >= 3)
    ref = np.nanmedian(past[usable], axis=-1)
    deviations = np.sort(np.abs(past[usable] - ref[:, None]), axis=-1)
    quantile = 0.75 * (count[usable] - 1)
    low, high = np.floor(quantile).astype(int), np.ceil(quantile).astype(int)
    seq = np.arange(len(quantile))
    spread = deviations[seq, low] + (deviations[seq, high] - deviations[seq, low]) * (quantile - low)

    zero = np.full(usable.shape, np.nan)
    threshold = np.full(usable.shape, np.inf)
    zero[usable] = ref
    threshold[usable] = np.maximum(MIN_MOVEMENT, 4 * spread)
    displacement = centers[history:] - zero
    centered_sections = groups[history:] - zero[..., None]
    coherent = (centered_sections * np.sign(displacement[..., None]) >= 0.60 * threshold[..., None]).all(axis=-1)
    strength = np.abs(displacement) / threshold
    results = {}
    for i, frame in enumerate(live):
        available = np.flatnonzero(usable[i])
        if not len(available):
            continue
        candidates = available[coherent[i, available]]
        if not len(candidates):
            candidates = available
        best = candidates[np.argmax(strength[i, candidates])]
        results[frame] = LocalMeasurement(
            int(best), float(displacement[i, best]), float(threshold[i, best]), bool(coherent[i, best]),
        )
    return results


def retry_registration(
    gray: dict[int, np.ndarray], direct: dict[int, np.ndarray], roi: tuple[int, int, int, int],
) -> dict[int, np.ndarray]:
    """Retry missing frames using nearby successfully aligned harp anchors."""
    transforms = direct.copy()
    height, width = next(iter(gray.values())).shape[:2]
    probes = np.float32([[width * x, height * y, 1] for x in (0.18, 0.82) for y in (0.25, 0.77)])
    for target in gray.keys() - direct.keys():
        nearby = sorted((i for i in direct if abs(i - target) <= 4), key=lambda i: (abs(i - target), i))
        alternatives = []
        for anchor in nearby[:3]:
            step = instrument_transforms({anchor: gray[anchor], target: gray[target]}, anchor, roi).get(target)
            if step is None:
                continue
            old = direct[anchor]
            matrix = np.column_stack((step[:, :2] @ old[:, :2], step[:, :2] @ old[:, 2] + step[:, 2]))
            if not 0.96 <= np.hypot(matrix[0, 0], matrix[1, 0]) <= 1.04:
                continue
            alternatives.append((anchor, matrix))
        if len(alternatives) >= 2:
            first, second = alternatives[0][1], alternatives[1][1]
            if np.max(np.linalg.norm(probes @ (first - second).T, axis=1)) <= 0.65:
                transforms[target] = (first + second) * 0.5
        elif alternatives and abs(alternatives[0][0] - target) == 1:
            transforms[target] = alternatives[0][1]
    return transforms
