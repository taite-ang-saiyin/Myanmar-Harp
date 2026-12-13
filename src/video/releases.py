from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
import json
from math import hypot, isfinite
from pathlib import Path
from statistics import median


@dataclass(frozen=True)
class StringRelease:
    string_id: int
    finger: str
    frame_index: int
    time_sec: float
    point: tuple[float, float]
    distance_px: float
    score: float


@dataclass(frozen=True)
class _FingerSample:
    point: tuple[float, float]
    # String-relative signed distance and position along the segment.
    offsets: dict[int, tuple[float, float]]


def _finite_values(value: object, size: int) -> tuple[float, ...] | None:
    if not isinstance(value, list) or len(value) != size:
        return None
    try:
        numbers = tuple(map(float, value))
    except (TypeError, ValueError, OverflowError):
        return None
    return numbers if all(map(isfinite, numbers)) else None


def _relative_sample(point: tuple[float, float], lines: dict[int, tuple[float, ...]]) -> _FingerSample:
    offsets = {}
    x, y = point
    for sid, (ax, ay, bx, by) in lines.items():
        if (ax, ay) > (bx, by):
            ax, ay, bx, by = bx, by, ax, ay
        dx, dy = bx - ax, by - ay
        span = hypot(dx, dy)
        if span < 1.0:
            continue
        normal = (dx * (y - ay) - dy * (x - ax)) / span
        along = ((x - ax) * dx + (y - ay) * dy) / (span * span)
        offsets[sid] = normal, along
    return _FingerSample(point, offsets)


def read_frame_tracks(path: str | Path):
    """Yield each recorded frame, its string segments, and its right fingertips."""
    try:
        with Path(path).open(encoding="utf-8", errors="replace") as source:
            for line in source:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict):
                    continue
                frame, fingers, strings = (record.get(key) for key in ("frame_index", "right_fingertips", "strings"))
                if not isinstance(frame, int) or not isinstance(strings, list):
                    continue
                lines = {}
                for string in strings:
                    if not isinstance(string, list) or len(string) != 5 or not isinstance(string[0], int):
                        continue
                    coords = _finite_values(string[1:], 4)
                    if coords is not None:
                        lines[string[0]] = coords
                points = {}
                if isinstance(fingers, dict):
                    for finger in ("thumb", "index"):
                        point = _finite_values(fingers.get(finger), 2)
                        if point is not None:
                            points[finger] = (point[0], point[1])
                yield frame, lines, points
    except OSError:
        return


def _release_score(
    sid: int, before: _FingerSample, contact: _FingerSample, after: _FingerSample,
    later: _FingerSample | None,
) -> float | None:
    if sid not in before.offsets or sid not in after.offsets:
        return None
    signed, along = contact.offsets[sid]
    if not 0.02 <= along <= 0.98:
        return None
    adjacent = [abs(signed - contact.offsets[i][0]) for i in (sid - 1, sid + 1) if i in contact.offsets]
    if not adjacent or min(adjacent) < 4.0:
        return None
    spacing = median(adjacent)
    distance = abs(signed)
    near_limit = min(5.0, spacing * 0.45)
    if distance > near_limit:
        return None

    previous = abs(before.offsets[sid][0])
    away = abs(after.offsets[sid][0])
    departure = away - distance
    if departure < max(2.5, spacing * 0.45) or away > max(30.0, spacing * 3.0):
        return None
    image_step = hypot(after.point[0] - contact.point[0], after.point[1] - contact.point[1])
    if image_step > max(28.0, spacing * 3.0):
        return None
    # A release follows an approach or a finger already resting near the string.
    if previous > near_limit and previous - distance < spacing * 0.12:
        return None

    closeness = 1.0 - distance / near_limit
    movement = min(1.0, departure / spacing)
    follow_through = 0.6
    if later is not None and sid in later.offsets:
        follow_through = min(1.0, abs(later.offsets[sid][0]) / max(away, 1.0))
    return 0.40 * closeness + 0.27 * movement + 0.13 * follow_through


def find_attack_releases(
    track_path: str | Path | None, attacks: list[float], fps: float, *, window_sec: float,
    frame_times: dict[int, float] | None = None,
) -> dict[int, list[StringRelease]]:
    if track_path is None or not attacks or fps <= 0 or window_sec <= 0:
        return {}
    ranked: dict[int, dict[int, StringRelease]] = defaultdict(dict)
    tracks: dict[str, dict[int, _FingerSample]] = defaultdict(dict)
    for frame, strings, fingers in read_frame_tracks(track_path):
        for finger, point in fingers.items():
            tracks[finger][frame] = _relative_sample(point, strings)
    times = frame_times or {}
    after_window = min(window_sec, 1.0 / fps)
    for finger, track in tracks.items():
        for frame, contact in track.items():
            before, after = track.get(frame - 1), track.get(frame + 1)
            if before is None or after is None:
                continue
            # The release is between the last close measurement and the move away.
            contact_time = times.get(frame, frame / fps)
            release_time = (contact_time + times.get(frame + 1, (frame + 1) / fps)) / 2
            pos = bisect_left(attacks, release_time)
            options = [i for i in range(max(0, pos - 1), min(len(attacks), pos + 1))
                       if contact_time <= attacks[i] and -window_sec <= release_time - attacks[i] <= after_window]
            if not options:
                continue
            attack = min(options,
                         key=lambda i: abs(attacks[i] - release_time))
            delay = abs(attacks[attack] - release_time)
            tolerance = window_sec if release_time <= attacks[attack] else after_window
            for sid, (distance, _) in contact.offsets.items():
                quality = _release_score(sid, before, contact, after, track.get(frame + 2))
                if quality is None:
                    continue
                score = quality + 0.20 * (1.0 - delay / tolerance)
                candidate = StringRelease(sid, finger, frame, release_time, contact.point, abs(distance), score)
                best = ranked[attack].get(sid)
                if best is None or score > best.score:
                    ranked[attack][sid] = candidate
    return {attack: sorted(by_string.values(), key=lambda row: (-row.score, row.string_id))
            for attack, by_string in ranked.items()}


def choose_clear_release(candidates: list[StringRelease]) -> StringRelease | None:
    if not candidates or candidates[0].score < 0.65:
        return None
    if len(candidates) > 1 and candidates[0].score - candidates[1].score < 0.10:
        return None
    return candidates[0]
