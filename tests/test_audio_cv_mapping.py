from __future__ import annotations

import numpy as np

from backend.app import _build_touch_events_for_decision
from src.audio import decision
from src.audio.onset import OnsetDetectionResult, OnsetStrengthCache, find_duplicate_plucks
from src.audio.pitch import PitchEstimateResult
from src.audio.tuning import TuningEntry
from src.fusion.fuse import fuse_audio_video_decisions
from src.pipeline.config import load_pipeline_config
from src.pipeline.run import _annotate_av_payloads_with_beat_alignment, _build_alternating_on_off_slots_summary


def _config() -> dict:
    return {
        "audio": {
            "enabled": True,
            "decision_mode": "onset_pitch_match",
            "pitch_backend": "test",
            "pitch_fallback_to_onset": True,
            "require_cv_vibration_for_audio_strike": True,
            "onset_window_sec": 0.18,
            "baseline_window_sec": 0.30,
            "onset_threshold": 1.40,
            "pitch_window_sec": 0.12,
            "min_f0_hz": 60.0,
            "max_f0_hz": 1000.0,
            "min_pitch_conf": 0.50,
            "max_cents_error": 50.0,
            "confidence_weights": {
                "onset_z": 1.2,
                "pitch_conf": 1.5,
                "cents_penalty": 1.0,
                "bias": -0.4,
            },
        },
        "fusion": {
            "confidence_thresholds": {
                "high": 0.80,
                "medium": 0.55,
            }
        },
    }


def _touch_event() -> dict:
    return {
        "timestamp_sec": 0.5,
        "frame_index": 15,
        "hand_side": "right",
        "finger_type": "index",
        "touched_string_id": 1,
        "touch_conf": 0.9,
    }


def _patch_audio_detection(monkeypatch, *, f0_hz: float) -> None:
    monkeypatch.setattr(decision, "prepare_onset_strength", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        decision,
        "detect_onset_in_window",
        lambda *args, **kwargs: OnsetDetectionResult(
            onset_time_sec=0.52,
            onset_score=2.2,
            status="onset",
            debug={},
        ),
    )
    monkeypatch.setattr(
        decision,
        "estimate_pitch_with_fallbacks",
        lambda *args, **kwargs: PitchEstimateResult(
            f0_hz=f0_hz,
            pitch_conf=0.9,
            backend="test",
            status="ok",
            debug={},
        ),
    )


def test_high_pitch_is_removed_and_note_uses_cv_vibrated_string(monkeypatch) -> None:
    _patch_audio_detection(monkeypatch, f0_hz=1500.0)
    tuning = {
        1: TuningEntry(string_id=1, frequency_hz=110.0, note_name="A2"),
        2: TuningEntry(string_id=2, frequency_hz=123.47, note_name="B2"),
    }
    video_decision = {
        "time_sec": 0.5,
        "frame_index": 15,
        "finger_type": "index",
        "touched_id": 1,
        "struck_id": 2,
        "label": "strike",
    }

    artifacts = decision.run_audio_decision_for_right_events(
        touch_events=[_touch_event()],
        fps=30.0,
        audio=np.zeros(16000, dtype=np.float32),
        sr=16000,
        config=_config(),
        video_decision_events=[video_decision],
        tuning_by_string=tuning,
    )

    event = artifacts.decision_payload["events"][0]
    assert event["touch"]["cv_vibrated_string_id"] == 2
    assert event["audio"]["status"] == "strike"
    assert event["audio"]["matched_string_id"] == 2
    assert event["audio"]["note_name"] == "B2"
    assert event["audio"]["f0_hz"] is None
    assert event["audio"]["recognition_source"] == "cv_vibration_fallback"
    assert artifacts.strike_payload["events"][0]["struck_string_id"] == 2


def test_audio_onset_without_cv_vibration_is_not_a_strike(monkeypatch) -> None:
    _patch_audio_detection(monkeypatch, f0_hz=220.0)
    video_decision = {
        "time_sec": 0.5,
        "frame_index": 15,
        "finger_type": "index",
        "touched_id": 1,
        "struck_id": None,
        "label": "touch_only",
    }

    artifacts = decision.run_audio_decision_for_right_events(
        touch_events=[_touch_event()],
        fps=30.0,
        audio=np.zeros(16000, dtype=np.float32),
        sr=16000,
        config=_config(),
        video_decision_events=[video_decision],
        tuning_by_string={
            1: TuningEntry(string_id=1, frequency_hz=110.0, note_name="A2"),
        },
    )

    event = artifacts.decision_payload["events"][0]
    assert event["audio"]["status"] == "no_cv_vibration"
    assert event["decision"]["struck_string_id"] is None
    assert artifacts.strike_payload["events"] == []


def test_default_audio_ceiling_is_1000_hz() -> None:
    assert load_pipeline_config(None)["audio"]["max_f0_hz"] == 1000.0


def _video_event(touch: dict, struck_id: int | None) -> dict:
    return {
        "frame_index": touch["frame_index"],
        "time_sec": touch["timestamp_sec"],
        "finger_type": touch["finger_type"],
        "touched_id": touch["touched_string_id"],
        "struck_id": struck_id,
        "label": "strike" if struck_id is not None else "touch_only",
    }


def _fuse(touches: list[dict], videos: list[dict], config: dict, audio: dict | None = None) -> dict:
    return fuse_audio_video_decisions(
        touch_events=touches,
        fps=30.0,
        config=config,
        video_decision_payload={"events": videos},
        audio_decision_payload=audio,
    ).strike_payload


def test_fast_touches_on_different_strings_survive_and_unmatched_contacts_reach_audio() -> None:
    first = _touch_event()
    duplicate = {**first, "frame_index": 16, "timestamp_sec": 16 / 30}
    second = {**first, "frame_index": 19, "timestamp_sec": 19 / 30, "touched_string_id": 2}
    touches, stats = _build_touch_events_for_decision(
        [first, duplicate, second], fps=30.0, max_events=500, min_gap_frames=6,
    )
    assert [touch.touched_string_id for touch in touches] == [1, 2]
    assert stats["dropped_by_gap"] == 1

    canonical = decision.build_canonical_right_events(
        touch_events=[first, second], fps=30.0, video_decision_events=[_video_event(first, 1)],
    )
    assert [(ev["touched_string_id"], ev.get("cv_vibrated_string_id")) for ev in canonical] == [(1, 1), (2, None)]


def test_pitch_can_correct_a_visual_string_or_recover_a_missed_vibration(monkeypatch) -> None:
    _patch_audio_detection(monkeypatch, f0_hz=130.81)
    tuning = {
        1: TuningEntry(string_id=1, frequency_hz=110.0, note_name="A2"),
        3: TuningEntry(string_id=3, frequency_hz=130.81, note_name="C3"),
    }
    touch = {**_touch_event(), "touched_string_id": 3}
    config = _config()
    config["audio"]["require_cv_vibration_for_audio_strike"] = False
    for visual_string, strategy in [(1, "audio_preferred"), (None, "fallback_audio")]:
        videos = [_video_event(touch, visual_string)]
        audio = decision.run_audio_decision_for_right_events(
            touch_events=[touch], fps=30.0, audio=np.zeros(16000, dtype=np.float32), sr=16000,
            config=config, video_decision_events=videos, tuning_by_string=tuning,
        )
        [strike] = _fuse([touch], videos, config, audio.decision_payload)["events"]
        assert (strike["struck_string_id"], strike["note_name"], strike["strategy"]) == (3, "C3", strategy)
        assert strike["timestamp_sec"] == 0.52


def test_visual_fallback_does_not_boost_confidence_or_override_confident_pitch_mismatch(monkeypatch) -> None:
    tuning = {1: TuningEntry(string_id=1, frequency_hz=110.0, note_name="A2")}
    touch = _touch_event()
    videos = [_video_event(touch, 1)]
    config = _config()
    [visual] = _fuse([touch], videos, config)["events"]
    for pitch, expected_audio_status in [(1500.0, "strike"), (130.81, "no_match")]:
        _patch_audio_detection(monkeypatch, f0_hz=pitch)
        audio = decision.run_audio_decision_for_right_events(
            touch_events=[touch], fps=30.0, audio=np.zeros(16000, dtype=np.float32), sr=16000,
            config=config, video_decision_events=videos, tuning_by_string=tuning,
        )
        assert audio.decision_payload["events"][0]["audio"]["status"] == expected_audio_status
        [strike] = _fuse([touch], videos, config, audio.decision_payload)["events"]
        assert (strike["strategy"], strike["confidence"]) == ("fallback_video", visual["confidence"])
        if expected_audio_status == "no_match":
            assert strike["note_name"] is None


def test_audio_does_not_reuse_a_later_pluck_for_an_earlier_touch(monkeypatch) -> None:
    first = {**_touch_event(), "frame_index": 30, "timestamp_sec": 1.0}
    second = {**first, "frame_index": 33, "timestamp_sec": 1.1, "touched_string_id": 2}
    cache = OnsetStrengthCache(
        np.array([0.0, 1.0, 0.0, 2.0, 0.0, 8.0, 0.0]),
        np.array([0.8, 0.9, 0.99, 1.02, 1.08, 1.12, 1.17]),
        256, 16000, {},
    )
    monkeypatch.setattr(decision, "prepare_onset_strength", lambda *args, **kwargs: cache)
    config = _config()
    config["audio"]["decision_mode"] = "onset_only"
    audio = decision.run_audio_decision_for_right_events(
        touch_events=[first, second], fps=30.0, audio=np.zeros(32000, dtype=np.float32), sr=16000,
        config=config, video_decision_events=[_video_event(first, 1), _video_event(second, 2)],
        tuning_by_string={},
    )
    assert [event["audio"]["onset_time_sec"] for event in audio.decision_payload["events"]] == [1.02, 1.12]


def test_fusion_joins_video_by_contact_instead_of_list_position() -> None:
    first = _touch_event()
    second = {**first, "frame_index": 30, "timestamp_sec": 1.0, "touched_string_id": 2}
    strikes = _fuse([first, second], [_video_event(second, 2), _video_event(first, 1)], _config())
    assert [(ev["touched_string_id"], ev["struck_string_id"]) for ev in strikes["events"]] == [(1, 1), (2, 2)]


def test_note_grid_keeps_offbeat_between_its_surrounding_beats() -> None:
    beat_times = [1.0, 1.5]
    strikes = {"events": [
        {"event_id": str(i), "timestamp_sec": time, "finger_type": "index", "struck_string_id": i}
        for i, time in enumerate([1.0, 1.35, 1.5], start=1)
    ]}
    _annotate_av_payloads_with_beat_alignment(
        decision_payload={}, strike_payload=strikes, beat_info={"ok": True, "beat_times_sec": beat_times},
    )
    slots = _build_alternating_on_off_slots_summary(
        strike_payload=strikes, touch_events=[], beat_times_sec=beat_times,
    )
    assert slots is not None
    assert [(kind, slot["beat_time_sec"], slot["strings"]) for row in slots["sequence"] for kind, slot in row.items()] == [
        ("on_beat", 1.0, [1]),
        ("off_beat", 1.25, [2]),
        ("on_beat", 1.5, [3]),
    ]


def test_thumb_and_index_share_one_strike_in_audio_and_fusion(monkeypatch) -> None:
    _patch_audio_detection(monkeypatch, f0_hz=110.0)
    index = _touch_event()
    thumb = {**index, "finger_type": "thumb"}
    videos = [_video_event(index, None), _video_event(thumb, None)]
    config = _config()
    config["audio"]["require_cv_vibration_for_audio_strike"] = False
    audio = decision.run_audio_decision_for_right_events(
        touch_events=[index, thumb], fps=30.0, audio=np.zeros(16000, dtype=np.float32), sr=16000,
        config=config, video_decision_events=videos,
        tuning_by_string={1: TuningEntry(string_id=1, frequency_hz=110.0, note_name="A2")},
    )
    [audio_strike] = audio.strike_payload["events"]
    assert audio.decision_payload["counts"]["status_counts"] == {"strike": 1, "duplicate_strike": 1}
    [audio_duplicate] = [event for event in audio.decision_payload["events"] if event["audio"]["status"] == "duplicate_strike"]
    assert audio_duplicate["audio"]["duplicate_of_event_id"] == audio_strike["event_id"]

    fused = fuse_audio_video_decisions(
        touch_events=[index, thumb], fps=30.0, config=config,
        video_decision_payload={"events": videos}, audio_decision_payload=audio.decision_payload,
    )
    [strike] = fused.strike_payload["events"]
    assert (strike["struck_string_id"], strike["timestamp_sec"], strike["note_name"]) == (1, 0.52, "A2")
    assert fused.decision_payload["counts"]["fusion_status_counts"] == {"strike": 1, "duplicate_strike": 1}
    [duplicate] = [row for row in fused.decision_payload["events"] if row["fusion"]["status"] == "duplicate_strike"]
    assert duplicate["fusion"]["duplicate_of_event_id"] == strike["event_id"]


def test_duplicate_rule_keeps_separate_onsets_and_other_strings() -> None:
    index = dict(event_id="index", finger_type="index", struck_string_id=7, onset_time_sec=1.0, confidence=0.9)
    thumb = {**index, "event_id": "thumb", "finger_type": "thumb", "confidence": 0.95}
    next_pluck = {**index, "event_id": "next", "onset_time_sec": 1.016}
    other_string = {**index, "event_id": "other", "struck_string_id": 8}

    assert find_duplicate_plucks([index, thumb, next_pluck, other_string]) == {"index": "thumb"}


def test_audio_first_uses_prior_contacts_and_preserves_unassigned_attacks(monkeypatch) -> None:
    _patch_audio_detection(monkeypatch, f0_hz=110.0)
    monkeypatch.setattr(decision, "find_audio_attack_times", lambda *args, **kwargs: [0.54, 0.75])
    contact = _touch_event()
    thumb = {**contact, "finger_type": "thumb"}
    unrelated = {**contact, "timestamp_sec": 0.85, "frame_index": 26}
    videos = [_video_event(contact, None), _video_event(thumb, None), _video_event(unrelated, 1)]
    config = _config()
    config["audio"]["decision_mode"] = "audio_first"
    audio = decision.run_audio_decision_for_right_events(
        touch_events=[contact, thumb], fps=30.0, audio=np.zeros(16000, dtype=np.float32), sr=16000,
        config=config, video_decision_events=videos,
        tuning_by_string={1: TuningEntry(string_id=1, frequency_hz=110.0, note_name="A2")},
    )
    assert [(row["audio"]["onset_time_sec"], row["audio"]["status"]) for row in audio.decision_payload["events"]] == [
        (0.54, "strike"), (0.75, "string_unknown"),
    ]
    report = fuse_audio_video_decisions(
        touch_events=[contact, thumb], fps=30.0, config=config,
        video_decision_payload={"events": videos}, audio_decision_payload=audio.decision_payload,
    )
    [strike] = report.strike_payload["events"]
    assert (strike["timestamp_sec"], strike["struck_string_id"], strike["recognition_source"]) == (0.54, 1, "provisional_pitch_match")
    unknown = report.decision_payload["events"][1]["fusion"]
    assert unknown["status"] == "string_unknown"
    assert unknown["struck_string_id"] is None
    assert unknown["timing"]["onset_time_sec"] == 0.75


def test_audio_first_can_use_measured_tuning_without_a_tracked_hand(monkeypatch) -> None:
    _patch_audio_detection(monkeypatch, f0_hz=130.81)
    monkeypatch.setattr(decision, "find_audio_attack_times", lambda *args, **kwargs: [0.46])
    config = _config()
    config["audio"]["decision_mode"] = "audio_first"
    tuning = {3: TuningEntry(string_id=3, frequency_hz=130.81, note_name="C3")}
    args = dict(touch_events=[], fps=30.0, audio=np.zeros(16000, dtype=np.float32), sr=16000,
                config=config, tuning_by_string=tuning, tuning_is_calibrated=True)
    audio = decision.run_audio_decision_for_right_events(**args)
    [strike] = _fuse([], [], config, audio.decision_payload)["events"]
    assert (strike["timestamp_sec"], strike["struck_string_id"], strike["note_name"]) == (0.46, 3, "C3")
    assert not strike["finger_type"]

    tuning[4] = TuningEntry(string_id=4, frequency_hz=131.0, note_name="C3")
    ambiguous = decision.run_audio_decision_for_right_events(**args)
    assert ambiguous.decision_payload["events"][0]["audio"]["status"] == "string_unknown"


def test_audio_first_keeps_estimates_on_the_timeline_without_exporting_notes(monkeypatch) -> None:
    _patch_audio_detection(monkeypatch, f0_hz=110.0)
    monkeypatch.setattr(decision, "find_audio_attack_times", lambda *args, **kwargs: [0.54, 0.75])
    contact = _touch_event()
    config = _config()
    config["audio"].update(decision_mode="audio_first", estimate_unresolved_attacks=True)
    audio = decision.run_audio_decision_for_right_events(
        touch_events=[contact], fps=30.0, audio=np.zeros(16000, dtype=np.float32), sr=16000,
        config=config, tuning_by_string={1: TuningEntry(string_id=1, frequency_hz=110.0, note_name="A2")},
    )
    first, estimated = audio.decision_payload["events"]
    assert first["audio"]["status"] == "strike"
    assert estimated["audio"]["status"] == "estimated_string"
    assert estimated["audio"]["estimated_string_id"] == 1
    assert estimated["audio"]["note_name"] is None
    assert estimated["decision"]["struck_string_id"] is None
    fused = fuse_audio_video_decisions(
        touch_events=[contact], fps=30.0, config=config, video_decision_payload=None,
        audio_decision_payload=audio.decision_payload,
    )
    assert len(fused.strike_payload["events"]) == 1
    estimate = fused.decision_payload["events"][1]["fusion"]
    assert estimate["status"] == "estimated_string"
    assert estimate["estimated_string_id"] == 1
    assert estimate["struck_string_id"] is None
    assert estimate["timing"]["onset_time_sec"] == 0.75


def test_estimate_uses_spectral_evidence_when_pitch_and_video_are_missing() -> None:
    from src.audio.attack_estimate import estimate_attack_string

    sr = 16000
    args = dict(sr=sr, onset=0.05, next_attack=0.20, contacts=[], releases=[], motion=[],
                supported_motion_ids=set(), video_strike_ids=set(), f0_hz=None, pitch_conf=None,
                calibrated=False, tuning={1: TuningEntry(1, 110.0), 7: TuningEntry(7, 196.0)})
    samples = np.sin(2 * np.pi * 196 * np.arange(sr) / sr)
    estimate = estimate_attack_string(samples=samples, **args)
    assert estimate["string_id"] == 7 and estimate["evidence"] == ["spectral peak"]
    assert estimate_attack_string(samples=np.zeros(sr), **args) is None


def test_one_video_vibration_only_supports_the_closest_audio_attack(monkeypatch) -> None:
    monkeypatch.setattr(decision, "find_audio_attack_times", lambda *args, **kwargs: [0.46, 0.54])
    monkeypatch.setattr(
        decision, "estimate_pitch_with_fallbacks",
        lambda *args, **kwargs: PitchEstimateResult(None, None, "test", "no_pitch", {}),
    )
    contact = _touch_event()
    videos = [{**_video_event(contact, 1), "decision_debug": {"peak_frame": 16}}]
    config = _config()
    config["audio"]["decision_mode"] = "audio_first"
    audio = decision.run_audio_decision_for_right_events(
        touch_events=[contact], fps=30.0, audio=np.zeros(16000, dtype=np.float32), sr=16000,
        config=config, video_decision_events=videos, tuning_by_string={},
    )
    [strike] = _fuse([contact], videos, config, audio.decision_payload)["events"]
    assert strike["timestamp_sec"] == 0.54
    assert strike["recognition_source"] == "audio_onset_video_motion"
    assert strike["note_name"] is None
