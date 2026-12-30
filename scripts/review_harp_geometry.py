"""Propagate manually marked string lines and compare them at labeled releases."""

from __future__ import annotations

import argparse
import csv
import json
from math import ceil
from pathlib import Path
import sys

import cv2
import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from saung_strike_video_farneback_rules.src.centerline import instrument_transforms
from saung_strike_video_farneback_rules.src.local_string_motion import retry_registration
from saung_strike_video_farneback_rules.src.video_reader import VideoReader


def mark_lines(record, anchors):
    """Keep the exported span of each string and set its line through two image marks."""
    corrected = []
    for sid, x0, _, x1, _ in record["strings"]:
        (ax, ay), (bx, by) = anchors[sid]
        if ax == bx:
            raise ValueError(f"String {sid} anchors must have distinct x coordinates")
        slope = (by - ay) / (bx - ax)
        corrected.append([sid, x0, ay + (x0 - ax) * slope, x1, ay + (x1 - ax) * slope])
    return corrected


def project_lines(lines, transform):
    return [
        [sid, *map(float, (np.asarray(points).reshape(2, 2) @ transform[:, :2].T + transform[:, 2]).reshape(-1))]
        for sid, *points in lines
    ]


def propagate_body_map(gray, anchor, roi, direct):
    """Link nearby harp-body frames and snap back to a consistent direct alignment."""
    if anchor not in direct:
        return {}
    height, width = gray[anchor].shape
    probes = np.float32([[width * x, height * y, 1] for x in (0.2, 0.8) for y in (0.35, 0.8)])
    tracked = {anchor: direct[anchor]}
    for direction, stop in ((1, max(gray) + 1), (-1, min(gray) - 1)):
        for frame in range(anchor + direction, stop, direction):
            if frame not in gray:
                continue
            linked = None
            for gap in range(1, 5):
                previous = frame - gap * direction
                if previous not in tracked:
                    continue
                local = instrument_transforms(
                    {previous: gray[previous], frame: gray[frame]}, previous, roi,
                ).get(frame)
                if local is None:
                    continue
                parent = tracked[previous]
                linked = np.column_stack((local[:, :2] @ parent[:, :2],
                                          local[:, :2] @ parent[:, 2] + local[:, 2]))
                if 0.94 <= np.hypot(linked[0, 0], linked[1, 0]) <= 1.06:
                    break
                linked = None
            known = direct.get(frame)
            if known is not None and (linked is None or
                    np.max(np.linalg.norm(probes @ (known - linked).T, axis=1)) <= 2):
                tracked[frame] = known
            elif linked is not None:
                tracked[frame] = linked
    return tracked


def offsets(original, corrected):
    """Measure guide-to-guide separation at 60% of the playable image segment."""
    orig = {sid: np.asarray(row).reshape(2, 2) for sid, *row in original}
    results = {}
    for sid, *row in corrected:
        if sid not in orig:
            continue
        p, q = orig[sid]
        if p[0] > q[0]:
            p, q = q, p
        a, b = np.asarray(row).reshape(2, 2)
        target = a + 0.60 * (b - a) if a[0] < b[0] else b + 0.60 * (a - b)
        v = q - p
        length = np.linalg.norm(v)
        if length > 0:
            results[sid] = float((v[0] * (target - p)[1] - v[1] * (target - p)[0]) / length)
    return results


def draw_panel(image, lines, labeled, title, color):
    marked = image.copy()
    for sid, x0, y0, x1, y1 in lines:
        start, end = sorted(((x0, y0), (x1, y1)))
        highlight = sid in labeled
        ink = (112, 228, 255) if highlight else color
        cv2.line(marked, tuple(np.rint(start).astype(int)), tuple(np.rint(end).astype(int)),
                 ink, 2 if highlight else 1, cv2.LINE_AA)
        fraction = np.clip((813 - start[0]) / max(end[0] - start[0], 1), 0, 1)
        point = np.rint(np.array(start) + fraction * (np.array(end) - start)).astype(int)
        x, y = int(point[0]), int(point[1])
        cv2.rectangle(marked, (x - 23, y - 10), (x - 3, y + 3), (25, 24, 22), -1)
        cv2.putText(marked, f"{sid:02d}", (x - 21, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, ink, 1, cv2.LINE_AA)
    crop = marked[240:570, 557:1080]
    panel = np.full((crop.shape[0] + 29, crop.shape[1], 3), (25, 24, 22), dtype=np.uint8)
    panel[29:] = crop
    cv2.putText(panel, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .50, (241, 243, 248), 1, cv2.LINE_AA)
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("marks", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--body-roi", type=int, nargs=4, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    marked = json.loads(args.marks.read_text(encoding="utf-8-sig"))
    anchors = {int(sid): coords for sid, coords in marked["anchors"].items()}
    anchor = int(marked["frame_index"])
    original = {}
    with args.geometry.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            original[row["frame_index"]] = row
    if anchor not in original or set(anchors) != {sid for sid, *_ in original[anchor]["strings"]}:
        parser.error("Mark two visible points on each numbered string in the reference frame")
    manual_lines = mark_lines(original[anchor], anchors)
    truth = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    review = {}
    gray, pictures = {}, {}
    with VideoReader(args.video) as reader:
        fps = reader.fps
        for event in truth["events"]:
            if event["type"] == "pluck" and 0 <= event["startSec"] < args.end:
                review.setdefault(round(event["startSec"] * fps), []).append(event["stringId"])
        stop = ceil((args.end + 0.22) * fps)
        while reader.frame_index < stop:
            packet = reader.read()
            if packet is None:
                break
            i = packet.frame_index
            gray[i] = cv2.cvtColor(packet.frame, cv2.COLOR_BGR2GRAY)
            if i in review or i == anchor:
                pictures[i] = packet.frame
    args.output.mkdir(exist_ok=True, parents=True)
    direct = instrument_transforms(gray, anchor, tuple(args.body_roi))
    direct_with_retries = retry_registration(gray, direct, tuple(args.body_roi))
    registered = propagate_body_map(gray, anchor, tuple(args.body_roi), direct_with_retries)
    corrected = {i: project_lines(manual_lines, matrix) for i, matrix in registered.items()}
    with (args.output / "manual_geometry.jsonl").open("w", encoding="utf-8") as stream:
        for i in sorted(set(gray) & set(original)):
            # Leave missing frames without manual lines rather than copying the original geometry.
            row = {**original[i], "strings": corrected.get(i, [])}
            stream.write(json.dumps(row) + "\n")

    details = []
    sheets = []
    for frame, labeled in sorted(review.items()):
        if frame not in pictures or frame not in original:
            continue
        old = original[frame]["strings"]
        new = corrected.get(frame, [])
        for sid, distance in offsets(old, new).items():
            details.append((frame, round(frame / fps, 3), sid, sid in labeled, round(distance, 3)))
        left = draw_panel(pictures[frame], old, labeled, "Detected string map", (239, 188, 70))
        right = draw_panel(pictures[frame], new, labeled,
                           "Manually marked map" if new else "Manual alignment unavailable", (130, 228, 106))
        pair = np.hstack((left, right))
        title = np.full((32, pair.shape[1], 3), (25, 24, 22), dtype=np.uint8)
        cv2.putText(title, f"{frame / fps:.3f} s   |   Frame {frame}   |   Labeled string(s) {', '.join(map(str, labeled))}",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (241, 243, 248), 1, cv2.LINE_AA)
        sheets.append(np.vstack((title, pair)))
    for start in range(0, len(sheets), 3):
        path = args.output / f"alignment_review_{start // 3 + 1}.jpg"
        if not cv2.imwrite(str(path), np.vstack(sheets[start:start + 3]), [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"Could not write {path}")
    with (args.output / "guide_offsets.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("frame", "time_sec", "string_id", "labeled_at_this_time", "signed_guide_separation_px"))
        writer.writerows(details)
    labeled_offsets = [abs(value) for _, _, _, labeled, value in details if labeled]
    summary = {
        "frame_used_for_manual_marks": anchor,
        "frames_decoded": len(gray), "frames_aligned_directly": len(direct),
        "frames_aligned_without_chaining": len(direct_with_retries), "frames_with_manual_map": len(corrected),
        "reviewed_release_frames": len(review), "review_frames_with_manual_map": len(set(review) & set(corrected)),
        "labeled_string_positions_compared": len(labeled_offsets),
        "median_labeled_guide_separation_px": round(float(np.median(labeled_offsets)), 2) if labeled_offsets else None,
        "max_labeled_guide_separation_px": round(max(labeled_offsets), 2) if labeled_offsets else None,
        "first_manual_map_frame": min(corrected) if corrected else None,
        "last_manual_map_frame": max(corrected) if corrected else None,
    }
    rendered = json.dumps(summary, indent=2) + "\n"
    (args.output / "geometry_summary.json").write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
