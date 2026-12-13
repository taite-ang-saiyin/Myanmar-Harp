from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.video.releases import read_frame_tracks


@dataclass(frozen=True)
class StringMotion:
    string_id: int
    time_sec: float
    motion_px: float
    baseline_px: float
    score: float


@dataclass(frozen=True)
class AttackMotion:
    frame_times: dict[int, float]
    candidates: dict[int, list[StringMotion]]


# Rectify the middle of each string. The outer rows provide a local background
# reference, while the center rows cover the string and its immediate motion.
_ALONG = np.linspace(0.20, 0.80, 96, dtype=np.float32)
_ACROSS = np.arange(-9, 10, dtype=np.float32)[:, None]


def _string_strip(cv, gray, coords, fingertips):
    ax, ay, bx, by = coords
    if (ax, ay) > (bx, by):
        ax, ay, bx, by = bx, by, ax, ay
    dx, dy = bx - ax, by - ay
    length = float(np.hypot(dx, dy))
    if length < 48:
        return None
    cx, cy = ax + dx * _ALONG, ay + dy * _ALONG
    x = np.float32(cx - _ACROSS * (dy / length))
    y = np.float32(cy + _ACROSS * (dx / length))
    height, width = gray.shape
    valid = ((x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1)).all(axis=0)
    for fx, fy in fingertips.values():
        # Exclude the moving finger and nearby skin from the flow estimate.
        valid &= (cx - fx) ** 2 + (cy - fy) ** 2 >= 30 ** 2
    if np.count_nonzero(valid) < 22:
        return None
    return cv.remap(gray, x, y, cv.INTER_LINEAR), valid


def _normal_motion(cv, previous, current) -> float | None:
    old, old_valid = previous
    new, new_valid = current
    valid = old_valid & new_valid
    if np.count_nonzero(valid) < 22:
        return None
    flow = cv.calcOpticalFlowFarneback(old, new, None, 0.5, 1, 9, 2, 5, 1.1, 0)
    dy = flow[:, valid, 1]
    background = np.median(np.concatenate((dy[:4], dy[-4:])), axis=0)
    return float(np.quantile(np.abs(dy[7:12] - background), 0.75))


def _rank_attacks(
    attacks: list[float], times: list[float], samples: list[dict[int, float]], frame_period: float,
) -> dict[int, list[StringMotion]]:
    ranked = {}
    for index, attack in enumerate(attacks):
        # Use an earlier interval to measure pre-existing ringing. Restrict the
        # new motion window to this attack, even when two attacks are close.
        baseline_lo = bisect_left(times, attack - 0.30)
        baseline_hi = bisect_left(times, attack - 0.105)
        start = attack - 0.075
        end = attack + min(0.05, frame_period)
        if index:
            start = max(start, (attacks[index - 1] + attack) / 2)
        if index + 1 < len(attacks):
            end = min(end, (attack + attacks[index + 1]) / 2)
        lo, hi = bisect_left(times, start), bisect_left(times, end)
        baseline_by_id: dict[int, list[float]] = defaultdict(list)
        attack_samples: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for row in samples[baseline_lo:baseline_hi]:
            for sid, value in row.items():
                baseline_by_id[sid].append(value)
        for row_index in range(lo, hi):
            for sid, value in samples[row_index].items():
                attack_samples[sid].append((times[row_index], value))
        candidates = []
        for sid, measures in attack_samples.items():
            history = baseline_by_id[sid]
            if len(history) < 2:
                continue
            base = float(np.median(history))
            mad = float(np.median(np.abs(np.asarray(history) - base)))
            noise = max(0.10, 1.4826 * mad)
            threshold = max(1.7 * max(base, 0.10), base + max(0.18, 2.2 * noise))
            first = next((time_sec for time_sec, value in measures if value >= threshold), None)
            if first is not None:
                peak = max(value for _, value in measures)
                candidates.append(StringMotion(sid, first, peak, base, (peak - base) / noise))
        if candidates:
            ranked[index] = sorted(candidates, key=lambda row: (-row.score, row.string_id))
    return ranked


def find_attack_motion(
    video_path: str | Path | None, track_path: str | Path | None, attacks: list[float], fps: float,
) -> AttackMotion:
    if video_path is None or track_path is None or not attacks or fps <= 0:
        return AttackMotion({}, {})
    try:
        import cv2 as cv
    except ImportError:
        return AttackMotion({}, {})

    tracks = {frame: (strings, fingers) for frame, strings, fingers in read_frame_tracks(track_path)}
    if not tracks:
        return AttackMotion({}, {})
    max_frame = max(tracks)
    cap = cv.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return AttackMotion({}, {})
        frame_times = {}
        sample_times, samples = [], []
        previous = {}
        frame_index = 0
        last_time = None
        while frame_index <= max_frame:
            ok, frame = cap.read()
            if not ok:
                break
            time_sec = float(cap.get(cv.CAP_PROP_POS_MSEC)) / 1000.0
            if not np.isfinite(time_sec) or time_sec < 0 or (last_time is not None and time_sec <= last_time):
                time_sec = frame_index / fps if last_time is None else last_time + 1.0 / fps
            frame_times[frame_index] = time_sec
            strings, fingers = tracks.get(frame_index, ({}, {}))
            # Include the frames needed to form pairs and the reference baseline.
            attack_index = bisect_left(attacks, time_sec - 2.0 / fps)
            current = {}
            if strings and attack_index < len(attacks) and attacks[attack_index] <= time_sec + 0.30 + 1.0 / fps:
                gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                for sid, coords in strings.items():
                    strip = _string_strip(cv, gray, coords, fingers)
                    if strip is not None:
                        current[sid] = strip
            if previous and current and last_time is not None:
                measures = {}
                for sid in previous.keys() & current.keys():
                    value = _normal_motion(cv, previous[sid], current[sid])
                    if value is not None:
                        measures[sid] = value
                if measures:
                    common = float(np.median(list(measures.values())))
                    sample_times.append((last_time + time_sec) / 2)
                    samples.append({sid: max(0.0, value - common) for sid, value in measures.items()})
            previous, last_time = current, time_sec
            frame_index += 1
    finally:
        cap.release()
    return AttackMotion(frame_times, _rank_attacks(attacks, sample_times, samples, 1.0 / fps))


def choose_clear_motion(candidates: list[StringMotion]) -> StringMotion | None:
    if not candidates:
        return None
    best = candidates[0]
    if len(candidates) > 1 and best.score < 1.35 * candidates[1].score:
        return None
    return best
