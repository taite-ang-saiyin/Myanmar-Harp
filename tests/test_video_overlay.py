import json
import numpy as np
import pytest

from src.video.annotate import overlay_av_decisions_on_video


def test_overlay_draws_detected_strings_in_the_same_color_during_strikes(tmp_path):
    cv2 = pytest.importorskip("cv2")
    base_video = tmp_path / "base.mp4"
    writer = cv2.VideoWriter(str(base_video), cv2.VideoWriter_fourcc(*"mp4v"), 20, (96, 96))
    if not writer.isOpened():
        pytest.skip("MP4 codec unavailable")
    for _ in range(4):
        writer.write(np.zeros((96, 96, 3), dtype=np.uint8))
    writer.release()

    tracks = tmp_path / "strings_by_frame.jsonl"
    records = [
        {"frame_index": 0, "strings": [[7, 20, 24, 75, 24], [8, 20, 56, 75, 56]]},
        {"frame_index": 3, "strings": [[8, 20, 56, 75, 56]]},
        {"frame_index": 1, "strings": [[7, 20, 47, 75, 47], [8, 20, 56, 75, 56]]},
    ]
    tracks.write_text("malformed record\n" + "\n".join(map(json.dumps, records)), encoding="utf-8")
    output = overlay_av_decisions_on_video(
        input_video_path=base_video,
        output_video_path=tmp_path / "highlighted.mp4",
        fusion_decision_payload={},
        fusion_strike_payload={"events": [{"struck_string_id": 7, "frame_index": 1}]},
        string_geometries=[{"string_id": 7, "endpoints": [[20, 67], [75, 67]]}],
        strings_by_frame_jsonl_path=tracks,
        hold_frames=3,
    )
    assert output["ok"] and output["strike_highlight_geometry_source"] == "per_frame"
    assert output["detected_string_highlight_frames"] == 3
    assert output["strike_highlight_frames"] == 1
    assert output["strike_highlight_frames_missing_geometry"] == 2

    capture = cv2.VideoCapture(output["output_video_path"])
    try:
        for expected_cyan in ({24, 56}, {47, 56}, set(), {56}):
            ok, frame = capture.read()
            assert ok
            blue, green, red = frame[12:72, 48].astype(int).T
            cyan = set(np.flatnonzero((green > 95) & (blue - red > 65)) + 12)
            assert expected_cyan <= cyan
            assert not np.any((green > 95) & (red - blue > 85))
            assert all(any(abs(row - expected) <= 3 for expected in expected_cyan) for row in cyan)
    finally:
        capture.release()
