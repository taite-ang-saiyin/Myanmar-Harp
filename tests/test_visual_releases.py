import json

import numpy as np

from src.audio import decision
from src.audio.pitch import PitchEstimateResult
from src.audio.tuning import TuningEntry
from src.fusion.fuse import fuse_audio_video_decisions
from src.video.releases import StringRelease, choose_clear_release, find_attack_releases


def _write_tracks(tmp_path, *, fingertip_y, camera_y=None):
    path = tmp_path / "tracks.jsonl"
    shifts = camera_y or [0] * len(fingertip_y)
    records = []
    for frame, (tip, shift) in enumerate(zip(fingertip_y, shifts), start=9):
        records.append({
            "frame_index": frame,
            "right_fingertips": {"index": [50, tip + shift]} if tip is not None else {},
            "strings": [[sid, 0, y + shift, 100, y + shift] for sid, y in enumerate((20, 30, 40), start=1)],
        })
    path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    return path


def test_release_uses_relative_motion_and_nearest_audio_attack(tmp_path):
    tracks = _write_tracks(tmp_path, fingertip_y=[26, 30, 36, 38], camera_y=[0, 5, 10, 15])
    candidates = find_attack_releases(tracks, [0.46, 0.52], 20.0, window_sec=0.13)
    assert 0 not in candidates
    release = choose_clear_release(candidates[1])
    assert release is not None
    assert (release.string_id, release.finger, release.frame_index) == (2, "index", 10)


def test_stationary_and_missing_fingertip_are_not_releases(tmp_path):
    static = _write_tracks(tmp_path, fingertip_y=[30, 30, 30, 30], camera_y=[0, 6, 12, 18])
    assert not find_attack_releases(static, [0.52], 20.0, window_sec=0.13)
    missing = _write_tracks(tmp_path, fingertip_y=[26, 30, None, 39])
    assert not find_attack_releases(missing, [0.52], 20.0, window_sec=0.13)


def test_visual_assignment_abstains_on_nearly_tied_strings():
    first = StringRelease(2, "thumb", 10, 0.52, (50.0, 30.0), 1.0, 0.88)
    second = StringRelease(3, "index", 10, 0.52, (50.0, 40.0), 1.0, 0.83)
    assert choose_clear_release([first, second]) is None


def test_audio_attack_uses_visual_assignment_without_guessed_note(tmp_path, monkeypatch):
    tracks = _write_tracks(tmp_path, fingertip_y=[26, 30, 36, 38])
    monkeypatch.setattr(decision, "find_audio_attack_times", lambda *args, **kwargs: [0.52, 0.80])
    monkeypatch.setattr(
        decision, "estimate_pitch_with_fallbacks",
        lambda *args, **kwargs: PitchEstimateResult(110.0, 0.9, "test", "ok", {}),
    )
    config = {"audio": {"decision_mode": "audio_first"}}
    args = dict(
        touch_events=[], fps=20.0, audio=np.zeros(16000, dtype=np.float32), sr=16000, config=config,
        tuning_by_string={1: TuningEntry(1, 110.0, "A2"), 2: TuningEntry(2, 123.47, "B2")},
        strings_by_frame_jsonl_path=tracks,
    )
    audio = decision.run_audio_decision_for_right_events(**args)
    fused = fuse_audio_video_decisions(
        touch_events=[], fps=20.0, config=config, video_decision_payload=None,
        audio_decision_payload=audio.decision_payload,
    )
    [strike] = fused.strike_payload["events"]
    assert (strike["timestamp_sec"], strike["struck_string_id"], strike["note_name"]) == (0.52, 2, None)
    assert strike["strategy"] == "audio_onset_visual_release"
    assert audio.decision_payload["events"][1]["audio"]["status"] == "string_unknown"
    conflict = decision.run_audio_decision_for_right_events(**args, tuning_is_calibrated=True)
    assert conflict.decision_payload["events"][0]["audio"]["status"] == "string_unknown"
