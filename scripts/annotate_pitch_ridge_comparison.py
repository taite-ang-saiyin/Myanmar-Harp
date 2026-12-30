"""Render the ridge-only and calibrated pitch plus ridge predictions side by side."""

from __future__ import annotations

import argparse
import ast
import csv
import json
from math import isfinite
from pathlib import Path
import sys

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.annotate_string_motion_comparison import CYAN, ORANGE, Highlight, render_highlights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("ridge_comparison", type=Path)
    parser.add_argument("pitch_picks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hold-sec", type=float, default=0.20)
    args = parser.parse_args()
    if not isfinite(args.hold_sec) or args.hold_sec <= 0:
        parser.error("Highlight duration must be positive")

    ridge = json.loads(args.ridge_comparison.read_text(encoding="utf-8"))
    fps = ridge["summary"]["fps"]
    ridge_rows = [
        row for row in ridge["audio_rankings"] if row["method"] == "Audio-timed ridge broadening"
    ]
    with args.pitch_picks.open(encoding="utf-8", newline="") as stream:
        pitch_rows = [row for row in csv.DictReader(stream) if row["method"] == "Measured table"]
    if not ridge_rows or len(ridge_rows) != len(pitch_rows):
        parser.error("The ridge and pitch reports must contain the same audio attacks")

    ridge_picks, combined_picks = [], []
    for index, (visual, combined) in enumerate(zip(ridge_rows, pitch_rows, strict=True), 1):
        attack = visual["attack_sec"]
        ridge_pick = visual["selected_string"]
        ridge_ranking = ast.literal_eval(combined["ridge_ranking"])
        if abs(attack - float(combined["attack_sec"])) > 1e-6 or ridge_pick != next(iter(ridge_ranking), None):
            parser.error(f"The reports disagree on audio attack {index}")
        frame = round(attack * fps)
        if ridge_pick is not None:
            ridge_picks.append(Highlight(index, ridge_pick, frame))
        if combined["selected_string"]:
            combined_picks.append(Highlight(index, int(combined["selected_string"]), frame))

    render_highlights(
        args.video, args.output, args.geometry, fps, args.hold_sec,
        ridge_picks, combined_picks, ("Ridge broadening", "Calibrated pitch + ridge broadening"),
        (ORANGE, CYAN), ("Video motion at each audio attack", "Pale tuning | video breaks close ties"),
    )


if __name__ == "__main__":
    main()
