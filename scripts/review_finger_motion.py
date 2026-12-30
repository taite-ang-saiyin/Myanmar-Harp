"""Measure thumb and index motion relative to the palm without reading string geometry."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


PALM = [0, 5, 9, 13, 17]
FINGERS = {
    "thumb": ([2, 3, 4], (65, 210, 255)),
    "index": ([5, 6, 7, 8], (255, 220, 60)),
}


def select_hand(result, width, height, origin, reference):
    hands = [
        np.array([(p.x * width + origin[0], p.y * height + origin[1]) for p in hand.landmark])
        for hand in result.multi_hand_landmarks or ()
    ]
    if len(hands) <= 1:
        return next(iter(hands), None)
    if reference:
        return min(hands, key=lambda p: np.mean([np.linalg.norm(p[FINGERS[finger][0][-1]] - xy)
                                                for finger, xy in reference.items() if finger in FINGERS]))
    return max(hands, key=lambda p: p[0, 1])


def finger_angle(points, ids):
    a, joint, b = points[ids[:3]]
    v1, v2 = a - joint, b - joint
    denominator = max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-8)
    return float(np.degrees(np.arccos(np.clip(v1 @ v2 / denominator, -1, 1))))


def describe_step(previous, current):
    # Remove the whole hand's translation, rotation, and scale change using the wrist and knuckles.
    matrix, _ = cv2.estimateAffinePartial2D(previous[PALM], current[PALM], method=cv2.LMEDS)
    if matrix is None:
        return None
    expected = previous @ matrix[:, :2].T + matrix[:, 2]
    palm_size = np.linalg.norm(current[0] - current[9])
    if palm_size < 5:
        return None
    palm_error = np.median(np.linalg.norm(current[PALM] - expected[PALM], axis=1)) / palm_size
    result = {"palm_fit_error_pct": round(float(palm_error) * 100, 2)}
    for finger, (ids, _) in FINGERS.items():
        tip = ids[-1]
        dx, dy = current[tip] - expected[tip]
        result.update({
            f"{finger}_dx_px": round(float(dx), 2),
            f"{finger}_dy_px": round(float(dy), 2),
            f"{finger}_step_pct": round(float(np.hypot(dx, dy) / palm_size * 100), 2),
            f"{finger}_bend_change_deg": round(finger_angle(current, ids) - finger_angle(previous, ids), 2),
        })
    return result


def review_sheet(frames, tracks, fps, panel_crop, path):
    tiles = []
    x0, y0, x1, y1 = panel_crop
    for index, raw in frames.items():
        body = raw[y0:y1, x0:x1].copy()
        panel = cv2.resize(body, (430, 258), interpolation=cv2.INTER_CUBIC)
        points = tracks.get(index)
        if points is not None:
            xy = (points - [x0, y0]) * [430 / (x1 - x0), 258 / (y1 - y0)]
            xy = xy.round().astype(int)
            for finger, (ids, color) in FINGERS.items():
                cv2.polylines(panel, [xy[ids]], False, (18, 18, 18), 4, cv2.LINE_AA)
                cv2.polylines(panel, [xy[ids]], False, color, 2, cv2.LINE_AA)
                cv2.circle(panel, tuple(xy[ids[-1]]), 5, color, 2, cv2.LINE_AA)
                cv2.putText(panel, finger, tuple(xy[ids[-1]] + [10, -5]), cv2.FONT_HERSHEY_SIMPLEX,
                            0.51, color, 1, cv2.LINE_AA)
        title = np.full((34, 430, 3), (28, 25, 22), dtype=np.uint8)
        cv2.putText(title, f"{index/fps:.3f} s   |   frame {index}", (12, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (242, 241, 240), 1, cv2.LINE_AA)
        tiles.append(np.vstack((title, panel)))
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i+3]) for i in range(0, len(tiles), 3)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("right_tip_cache", type=Path, help="Read only frame indexes and cached fingertip positions")
    parser.add_argument("output", type=Path)
    parser.add_argument("--end", type=float, default=5.0)
    parser.add_argument("--review-time", type=float, default=3.667)
    args = parser.parse_args()
    tips = {}
    with args.right_tip_cache.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            tips[item["frame_index"]] = item.get("right_fingertips", {})

    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not cap.isOpened() or fps <= 0:
        parser.error("Cannot decode the video")
    if not 0 < args.review_time < args.end:
        parser.error("Review time must fall inside the analysis interval")
    refs = np.asarray([xy for frame, points in tips.items() if frame / fps < args.end
                       for finger, xy in points.items() if finger in FINGERS], dtype=np.float64)
    if not len(refs):
        parser.error("No right-fingertip references in the interval")
    roi_lo = np.maximum(0, np.floor(refs.min(axis=0)).astype(int) - [200, 70])
    roi_hi = np.minimum([width, height], np.ceil(refs.max(axis=0)).astype(int) + [70, 65])
    ox, oy = roi_lo
    ex, ey = roi_hi
    rows, review_frames = [], {}
    tracks = {"hand_crop": {}, "full_frame": {}}
    models = dict(opts for opts in (("hand_crop", 1), ("full_frame", 2)))
    hands = mp.solutions.hands
    with hands.Hands(model_complexity=1, max_num_hands=models["hand_crop"]) as cropped, \
            hands.Hands(model_complexity=1, max_num_hands=models["full_frame"]) as full:
        for index in range(int(np.ceil(args.end * fps))):
            ok, frame = cap.read()
            if not ok or index / fps >= args.end:
                break
            if abs(index - round(args.review_time * fps)) <= 5:
                review_frames[index] = frame.copy()
            for tag, engine, region, origin in (
                ("hand_crop", cropped, frame[oy:ey, ox:ex], (ox, oy)),
                ("full_frame", full, frame, (0, 0)),
            ):
                result = engine.process(cv2.cvtColor(region, cv2.COLOR_BGR2RGB))
                points = select_hand(result, region.shape[1], region.shape[0], origin, tips.get(index))
                if points is not None:
                    tracks[tag][index] = points
                before = tracks[tag].get(index - 1)
                report = describe_step(before, points) if before is not None and points is not None else None
                row = {"pass": tag, "frame": index, "time_sec": round(index / fps, 4), "tracked": points is not None}
                for finger, (ids, _) in FINGERS.items():
                    xy = points[ids[-1]] if points is not None else [None, None]
                    row[f"{finger}_x_px"], row[f"{finger}_y_px"] = [round(float(p), 2) if p is not None else None for p in xy]
                    row[f"{finger}_bend_deg"] = round(finger_angle(points, ids), 2) if points is not None else None
                rows.append({**row, **(report or {})})
    cap.release()
    args.output.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output / "finger_motion.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    target = np.asarray([xy for i in review_frames for xy in tips.get(i, {}).values()], dtype=float)
    low = np.maximum(0, target.min(axis=0).astype(int) - [105, 45])
    high = np.minimum([width, height], target.max(axis=0).astype(int) + [65, 62])
    review_sheet(review_frames, tracks["hand_crop"], fps, (*low, *high), args.output / "release_frames.jpg")
    review_sheet(review_frames, {}, fps, (*low, *high), args.output / "release_frames_unmarked.jpg")
    for tag, points in tracks.items():
        print(f"{tag}: {len(points)} tracked frames")


if __name__ == "__main__":
    main()
