import numpy as np

from src.audio import decision
from src.audio.pitch import PitchEstimateResult
from src.audio.tuning import TuningEntry
from src.fusion.fuse import fuse_audio_video_decisions
from src.video.attack_motion import AttackMotion, StringMotion, _rank_attacks
from src.video.releases import StringRelease


def test_motion_ranking_prefers_the_start_of_new_motion_over_existing_ringing():
    times = [.75, .80, .85, .93, .98, 1.03, 1.08]
    samples = [
        {3: fresh, 4: ringing}
        for fresh, ringing in zip([.10, .12, .09, .15, .65, .85, .92], [.70, .78, .75, .76, .78, .80, .79])
    ]
    [motion] = _rank_attacks([1.0, 1.14], times, samples, .05)[0]
    assert motion.string_id == 3
    assert motion.time_sec == .98
    assert motion.motion_px == .85


def test_fresh_motion_needs_earlier_contact_and_preserves_audio_timing(monkeypatch):
    monkeypatch.setattr(decision, "find_audio_attack_times", lambda *_args, **_kwargs: [1.0, 1.5])
    monkeypatch.setattr(decision, "estimate_pitch_with_fallbacks",
                        lambda *_args, **_kwargs: PitchEstimateResult(None, None, "test", "no_pitch", {}))
    monkeypatch.setattr(decision, "find_attack_motion", lambda *_args, **_kwargs: AttackMotion(
        {17: .86, 19: .95, 30: 1.49, 31: 1.54},
        {0: [StringMotion(4, .97, 2.0, .1, 14), StringMotion(7, .98, 1.2, .1, 10)],
         1: [StringMotion(8, 1.49, .9, .1, 8), StringMotion(9, 1.46, .8, .1, 7)]},
    ))
    contacts = [
        dict(frame_index=17, timestamp_sec=.85, touched_string_id=7, hand_side="right", finger_type="index"),
        dict(frame_index=30, timestamp_sec=1.50, touched_string_id=9, hand_side="right", finger_type="index"),
        dict(frame_index=31, timestamp_sec=1.55, touched_string_id=8, hand_side="right", finger_type="thumb"),
    ]
    config = {"audio": {"decision_mode": "audio_first"}}
    result = decision.run_audio_decision_for_right_events(
        touch_events=contacts, fps=20, audio=np.zeros(32000, dtype=np.float32), sr=16000, config=config,
        tuning_by_string={},
    )
    fused = fuse_audio_video_decisions(touch_events=contacts, fps=20, config=config,
                                       video_decision_payload=None, audio_decision_payload=result.decision_payload)
    [strike] = fused.strike_payload["events"]
    assert (strike["timestamp_sec"], strike["struck_string_id"]) == (1.0, 7)
    assert strike["strategy"] == "audio_onset_fresh_vibration"
    assert fused.decision_payload["events"][1]["fusion"]["status"] == "string_unknown"

    monkeypatch.setattr(decision, "find_attack_releases", lambda *_args, **_kwargs: {
        0: [StringRelease(2, "thumb", 19, .975, (30., 40.), 1., .88)],
    })
    args = dict(touch_events=contacts, fps=20, audio=np.zeros(32000, dtype=np.float32), sr=16000, config=config,
                tuning_by_string={7: TuningEntry(7, 196., "G3")})
    conflict = decision.run_audio_decision_for_right_events(**args)
    assert conflict.decision_payload["events"][0]["audio"]["status"] == "string_unknown"
    monkeypatch.setattr(decision, "estimate_pitch_with_fallbacks",
                        lambda *_args, **_kwargs: PitchEstimateResult(196., .95, "test", "ok", {}))
    resolved = decision.run_audio_decision_for_right_events(**args, tuning_is_calibrated=True)
    assert resolved.decision_payload["events"][0]["decision"]["struck_string_id"] == 7
