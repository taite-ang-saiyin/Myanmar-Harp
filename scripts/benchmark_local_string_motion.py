"""Check continuous string measurements against known synthetic shifts."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from saung_strike_video_farneback_rules.src.centerline import NORMAL_OFFSETS
from scripts.compare_continuous_centerline import measure_string_profiles, merge_motion


BASELINE = list(range(8))
LIVE = range(8, 14)
METHODS = ("centerline", "local", "local-phase")
CASES = ("uniform_motion", "local_motion", "local_motion_with_occlusion", "stationary", "isolated_distractor")


def case(kind: str, rng: np.random.Generator):
    count = 17
    x = NORMAL_OFFSETS[None, :, None]
    along = np.arange(-4, 5)[None, None, :]
    position = rng.uniform(-0.18, 0.18, (count, 1, 1))
    contrast = rng.uniform(8, 18, (count, 1, 1)) * rng.choice([-1, 1])
    width = rng.uniform(0.48, 0.79, (count, 1, 1))
    neighbor = 8 * np.exp(-0.5 * ((x - 4.4) / 0.65) ** 2)
    truth = np.zeros(LIVE.stop)
    if kind not in ("stationary", "isolated_distractor"):
        truth[LIVE.start:] = rng.uniform(0.52, 0.98) * np.array([0, 1, -0.94, 0.81, -0.70, 0.37])
    envelope = np.ones(count)
    if kind.startswith("local_motion"):
        center = rng.integers(5, 12)
        envelope = np.clip(1.5 - np.abs(np.arange(count) - center) / 2.4, 0, 1)
    profiles, patches = {}, {}
    for frame in range(LIVE.stop):
        shift = truth[frame] * envelope[:, None, None]
        ridge = contrast * np.exp(-0.5 * ((x - position - shift) / width) ** 2)
        patch = 94 + ridge + neighbor + 0.16 * x + 0.20 * along
        patch += rng.uniform(-5, 5) + rng.normal(0, 0.72, (count, x.shape[1], along.shape[-1]))
        visible = np.ones(count, dtype=bool)
        if kind == "isolated_distractor" and frame in (9, 10, 11):
            patch[7] += 21 * np.exp(-0.5 * ((x[0] - 0.8) / 0.48) ** 2)
        if kind == "local_motion_with_occlusion" and frame >= LIVE.start:
            visible[center + 1:center + 4] = False
            patch[~visible] = 200
        patches[frame] = patch
        profiles[frame] = (patch.mean(axis=-1), visible)
    return profiles, patches, np.full(count, 0.48 * 4.4), truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    seed = 7124
    rng = np.random.default_rng(seed)
    results = {}
    for kind in CASES:
        metrics = {method: Counter() for method in METHODS}
        errors = dict.fromkeys(METHODS, 0.0)
        samples = 0
        for _ in range(40):
            profiles, patches, spacing, truth = case(kind, rng)
            measured = {}
            for method in METHODS:
                points, above = measure_string_profiles(
                    profiles, BASELINE, LIVE, spacing, method, patches if method == "local-phase" else None,
                )
                measured[method] = points
                metrics[method]["trials"] += 1
                metrics[method]["motion_bursts_detected"] += bool(merge_motion({1: above}))
            for frame in LIVE:
                if truth[frame] and all(frame in points for points in measured.values()):
                    samples += 1
                    for method in METHODS:
                        errors[method] += abs(measured[method][frame][0] - truth[frame])
        results[kind] = {
            "by_method": metrics, "common_nonzero_samples": samples,
            "mean_absolute_peak_region_displacement_error_px": {
                method: round(errors[method] / samples, 4) if samples else None for method in METHODS
            },
        }
    result = {"seed": seed, "trials": 40 * len(CASES), "scenarios": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(result, indent=2) + "\n"
    args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
