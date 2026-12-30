"""Score saved harp motion candidates against a manually labeled interval."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.compare_continuous_centerline import match_times


@dataclass(frozen=True)
class Event:
    string_id: int
    time_sec: float


def read_events(path: Path, tracker: str | None, start: float, end: float) -> list[Event]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    fps = float(data["summary"]["fps"])
    if tracker is None:
        candidates = [Event(row["string_id"], row["onset_frame"] / fps) for row in data["motion"]]
    else:
        candidates = []
        for row in data["events"]:
            sid = row[tracker + "_string"]
            if sid is None:
                continue
            onset = row["strings"][str(sid)][tracker]["onset_frame"]
            candidates.append(Event(sid, onset / fps))
    return sorted(
        (event for event in candidates if start <= event.time_sec < end),
        key=lambda event: (event.time_sec, event.string_id),
    )


def score(labels: list[Event], predictions: list[Event], tolerance: float):
    """Pair the same string first, then pair remaining predictions by timing."""
    correct = {}
    for sid in {label.string_id for label in labels}:
        left = [i for i, label in enumerate(labels) if label.string_id == sid]
        right = [i for i, pick in enumerate(predictions) if pick.string_id == sid]
        match = match_times([labels[i].time_sec for i in left], [predictions[i].time_sec for i in right], tolerance)
        correct.update({left[i]: right[j] for i, j in match.items()})
    left = [i for i in range(len(labels)) if i not in correct]
    right = [i for i in range(len(predictions)) if i not in correct.values()]
    match = match_times([labels[i].time_sec for i in left], [predictions[i].time_sec for i in right], tolerance)
    wrong = {left[i]: right[j] for i, j in match.items()}
    paired = correct | wrong
    details = []
    for i, label in enumerate(labels):
        pick = predictions[paired[i]] if i in paired else None
        details.append({
            "label_sec": round(label.time_sec, 3),
            "label_string": label.string_id,
            "result": "correct" if i in correct else "different_string" if i in wrong else "no_prediction",
            "pick_sec": round(pick.time_sec, 3) if pick else None,
            "pick_string": pick.string_id if pick else None,
            "signed_offset_ms": round((pick.time_sec - label.time_sec) * 1000) if pick else None,
        })
    for i, pick in enumerate(predictions):
        if i not in paired.values():
            details.append({
                "label_sec": None, "label_string": None, "result": "unmatched_prediction",
                "pick_sec": round(pick.time_sec, 3), "pick_string": pick.string_id, "signed_offset_ms": None,
            })
    result = {
        "labeled_plucks": len(labels),
        "predictions": len(predictions),
        "correct_string_and_time": len(correct),
        "different_string_near_label": len(wrong),
        "labels_without_nearby_prediction": len(labels) - len(paired),
        "unmatched_predictions": len(predictions) - len(paired),
        "median_abs_error_ms_on_correct": round(median(
            abs(predictions[j].time_sec - labels[i].time_sec) * 1000 for i, j in correct.items()
        ), 1) if correct else None,
    }
    return result, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path, help="JSON from the ground-truth labeling page")
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float, required=True, help="Exclusive end of the reviewed interval in seconds")
    parser.add_argument("--continuous", nargs=2, action="append", default=[], metavar=("NAME", "COMPARISON_JSON"))
    parser.add_argument("--touch", nargs=3, action="append", default=[], metavar=("NAME", "TRACKER", "COMPARISON_JSON"))
    args = parser.parse_args()
    data = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    start, end = args.start, args.end
    if data.get("version") != 1 or not isfinite(start) or not isfinite(end) or not 0 <= start < end <= data["video"]["durationSec"]:
        parser.error("Use a labeling-page JSON and an interval inside the video")
    sources = [(name, None, Path(path)) for name, path in args.continuous]
    sources += [(name, tracker, Path(path)) for name, tracker, path in args.touch]
    if not sources or len({name for name, _, _ in sources}) != len(sources):
        parser.error("Provide at least one comparison with a unique name")
    reviewed = [row for row in data["events"] if start <= row["startSec"] < end]
    labels = sorted(
        (Event(row["stringId"], row["startSec"]) for row in reviewed if row["type"] == "pluck"),
        key=lambda label: (label.time_sec, label.string_id),
    )
    if not labels:
        parser.error("No plucks were labeled in the selected interval")
    if any(not isinstance(event.string_id, int) or event.string_id < 1 for event in labels):
        parser.error("Each pluck must have a valid string ID")

    tolerance = 0.10
    results, details, sensitivity = {}, [], {}
    for name, tracker, path in sources:
        picks = read_events(path, tracker, start, end)
        result, pairs = score(labels, picks, tolerance)
        results[name] = result
        details.extend({"method": name, **row} for row in pairs)
        sensitivity[name] = {
            str(round(window * 1000)): score(labels, picks, window)[0]["correct_string_and_time"]
            for window in (0.067, 0.10, 0.15)
        }
    reference = json.loads(sources[0][2].read_text(encoding="utf-8-sig"))
    attacks = [time for time in reference.get("audio_attacks_sec", []) if start <= time < end]
    unique_times = sorted({label.time_sec for label in labels})
    summary = {
        "video": data["video"]["name"],
        "reviewed_interval_sec": [start, end],
        "tolerance_ms": round(tolerance * 1000),
        "labeled_plucks": len(labels),
        "unique_labeled_times": len(unique_times),
        "explicit_touch_only_or_mute_labels": sum(row["type"] in ("touch_only", "mute") for row in reviewed),
        "labeled_plucks_with_visible_end": sum(row["type"] == "pluck" and row["endSec"] is not None for row in reviewed),
        "audio_review": {"attacks": len(attacks), "labeled_times_with_attack": len(match_times(unique_times, attacks, tolerance))},
        "methods": results,
        "correct_matches_by_tolerance_ms": sensitivity,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for filename, rows in (
        ("scores.csv", [{"method": name, **values} for name, values in results.items()]),
        ("event_matches.csv", details),
    ):
        with (args.output / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
