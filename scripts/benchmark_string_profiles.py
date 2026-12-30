"""Compare centerline with another tracker on labeled synthetic profiles."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from saung_strike_video_farneback_rules.src.centerline import (
    NORMAL_OFFSETS, measure_displacement, score_motion_profiles, select_motion_trace,
)
from saung_strike_video_farneback_rules.src.joint_motion import measure_joint_displacement
from saung_strike_video_farneback_rules.src.multiscale_phase import measure_multiscale_phase
from saung_strike_video_farneback_rules.src.steger_motion import measure_steger_displacement
from saung_strike_video_farneback_rules.src.template_motion import measure_template_displacement
from saung_strike_video_farneback_rules.src.windows import EventWindowResult, TouchEvent


CONDITIONS = {
    "clear": (4.0, 6.5, 0.5, 6.0, 0.12),
    "closely_spaced": (2.9, 4.0, 0.7, 6.0, 0.16),
    "changing_light": (3.2, 6.5, 0.7, 13.0, 0.16),
    "partly_hidden": (3.2, 6.5, 0.8, 7.0, 0.36),
    "moving_neighbor": (3.2, 4.8, 0.7, 6.0, 0.16),
}
CASES = ("pluck",) * 30 + ("stationary", "press_and_hold") * 15
ACTIVE_SHAPE = np.array([0, 1, -0.85, 0.70, -0.6, 0.39, 0])
HOLD_SHAPE = np.array([0, 0.35, 0.65, 1, 1, 1, 1])


def generate_case(rng: np.random.Generator, condition: str, kind: str, index: int) -> tuple:
    lower, upper, noise, light, occlusion = CONDITIONS[condition]
    spacing = rng.uniform(lower, upper)
    centers = np.arange(3) * spacing
    widths = rng.uniform(0.45, 0.77, size=(3, 1, 1))
    contrast = rng.uniform(6, 26, size=(3, 9, 1)) * rng.choice((-1, 1), size=(3, 1, 1))
    geometric_error = rng.uniform(-0.4, 0.4, size=(3, 9, 1))
    shift = {"pluck": ACTIVE_SHAPE, "stationary": np.zeros(7), "press_and_hold": HOLD_SHAPE}[kind]
    shift = shift * rng.uniform(0.38, 1.03)
    touched = index % 3 + 1
    neighbor = 2 if touched != 2 else (1 if index % 2 else 3)
    secondary_shift = np.zeros(7)
    if condition == "moving_neighbor" and kind == "pluck":
        secondary_shift[1:] = shift[:-1] * rng.uniform(0.6, 1.15)
    baseline_light = rng.uniform(-light, light, size=15)
    gain = rng.uniform(0.7, 1.3, size=15)
    gradient = rng.uniform(-light / 6, light / 6, size=15)
    sections = {}
    neighbors = {}
    for sid, (center, offset) in enumerate(zip(centers, geometric_error), start=1):
        x = center + offset + NORMAL_OFFSETS
        profiles = {}
        for f in range(15):
            motions = np.zeros((3, 1, 1))
            if f >= 8:
                motions[touched - 1] = shift[f - 8]
                motions[neighbor - 1] = secondary_shift[f - 8]
            distance = x - centers[:, None, None] - motions
            ridge = np.exp(-0.5 * (distance / widths) ** 2)
            values = 100 + baseline_light[f] + (x - center) * gradient[f]
            values += gain[f] * (ridge * contrast).sum(axis=0) + rng.normal(0, noise, x.shape)
            visible = rng.random(9) > (occlusion if f >= 8 else 0.08)
            profiles[f] = (values, visible)
        sections[sid] = (profiles, np.full(9, 0.48 * spacing))
        neighbors[sid] = np.column_stack((
            -spacing - offset[:, 0] if sid > 1 else np.full(9, -np.inf),
            spacing - offset[:, 0] if sid < 3 else np.full(9, np.inf),
        ))
    event = TouchEvent(8 / 30, "right", "index", touched, 1, 0, 0, None, None, index)
    window = EventWindowResult(event, 8, list(range(8)), list(range(9, 15)), list(sections), {}, None, {})
    return window, sections, shift, neighbors


def update_metrics(
    metrics: Counter, kind: str, touched: int, winner: int | None, decision: str,
) -> None:
    if kind == "pluck":
        metrics["pluck_cases"] += 1
        metrics["correct_string"] += winner == touched
        metrics["wrong_string"] += winner is not None and winner != touched
        metrics["missed_pluck"] += winner is None
    else:
        metrics[f"{kind}_cases"] += 1
        metrics[f"false_detections_{kind}"] += winner is not None
    metrics["unresolved"] += decision in ("ambiguous_strings", "insufficient_visibility")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--challenger", choices=("template", "steger", "joint", "multiscale"), default="template")
    args = parser.parse_args()
    seed = 3152026
    rng = np.random.default_rng(seed)
    challengers = {"template": measure_template_displacement, "steger": measure_steger_displacement}
    scorers = {"centerline": measure_displacement, args.challenger: challengers.get(args.challenger)}
    methods = tuple(scorers)
    overall = {method: Counter() for method in methods}
    by_condition = {}
    elapsed = dict.fromkeys(methods, 0.0)
    errors = dict.fromkeys(methods, 0.0)
    paired_samples = 0

    for name in CONDITIONS:
        scores = {method: Counter() for method in methods}
        for index, kind in enumerate(CASES):
            window, sections, truth, neighbors = generate_case(rng, name, kind, index)
            touched = window.event.touched_string_id
            displacements = {}
            for method, scorer in scorers.items():
                start = perf_counter()
                if method == "joint":
                    action = sorted({window.f0, *window.action_frames})
                    fitted = {
                        sid: measure_joint_displacement(profiles, window.baseline_frames, action, spacing, neighbors[sid])
                        for sid, (profiles, spacing) in sections.items()
                    }
                    traces, winner, decision = select_motion_trace(touched, fitted)
                elif method == "multiscale":
                    # Use the same labeled normal profiles as Centerline. The
                    # synthetic strings are uniform along each short section.
                    action = sorted({window.f0, *window.action_frames})
                    fitted = {
                        sid: measure_multiscale_phase(
                            profiles, window.baseline_frames, action, spacing,
                            {frame: np.repeat(values[..., None], 9, axis=-1) for frame, (values, _) in profiles.items()},
                        )
                        for sid, (profiles, spacing) in sections.items()
                    }
                    traces, winner, decision = select_motion_trace(touched, fitted)
                else:
                    traces, winner, decision = score_motion_profiles(window, sections, scorer)
                elapsed[method] += perf_counter() - start
                update_metrics(scores[method], kind, touched, winner, decision)
                displacements[method] = traces[touched].displacement_px
            if kind == "pluck":
                for frame in sorted(displacements["centerline"].keys() & displacements[args.challenger].keys()):
                    if 8 <= frame < 15 and truth[frame - 8]:
                        paired_samples += 1
                        for method in methods:
                            errors[method] += abs(displacements[method][frame] - truth[frame - 8])
        by_condition[name] = scores
        for method in methods:
            overall[method].update(scores[method])

    summary = {
        "seed": seed,
        "trials": len(CONDITIONS) * len(CASES),
        "methods": overall,
        "by_condition": by_condition,
        "shared_moving_samples": paired_samples,
        "mean_abs_error_px_on_shared_moving_samples": {
            method: round(errors[method] / paired_samples, 4) if paired_samples else None for method in methods
        },
        "scoring_seconds": {method: round(elapsed[method], 3) for method in methods},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
