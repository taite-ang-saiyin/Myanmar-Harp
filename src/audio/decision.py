from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.audio.attack_estimate import estimate_attack_string
from src.audio.onset import detect_onset_in_window, find_audio_attack_times, find_duplicate_plucks, prepare_onset_strength
from src.audio.pitch import PitchEstimateResult, estimate_pitch_with_fallbacks
from src.audio.tuning import TuningEntry, load_tuning_table, match_f0_to_tuning, select_candidate_string_ids
from src.io.json_utils import build_meta
from src.pipeline.config import confidence_label
from src.video.attack_motion import choose_clear_motion, find_attack_motion
from src.video.releases import choose_clear_release, find_attack_releases


@dataclass(frozen=True)
class AudioDecisionArtifacts:
    decision_payload: dict[str, Any]
    strike_payload: dict[str, Any]
    canonical_right_events: list[dict[str, Any]]


def _float_or_none(v: Any) -> float | None:
    try:
        if v is None:
            return None
        return float(v)
    except Exception:
        return None


def _int_or_none(v: Any) -> int | None:
    try:
        if v is None:
            return None
        return int(round(float(v)))
    except Exception:
        return None


def _touch_time_sec(item: dict[str, Any]) -> float | None:
    return _float_or_none(item.get("timestamp_sec", item.get("time_sec")))


def _touch_frame_index(item: dict[str, Any], fps: float) -> int | None:
    frame_idx = _int_or_none(item.get("frame_index"))
    if frame_idx is not None:
        return frame_idx
    ts = _touch_time_sec(item)
    if ts is None:
        return None
    return int(round(float(ts) * max(float(fps), 1e-6)))


def _is_right_hand(item: dict[str, Any]) -> bool:
    return str(item.get("hand_side") or item.get("hand") or "").strip().lower() == "right"


def _cv_vibrated_string_id(video_decision: dict[str, Any]) -> int | None:
    label = str(video_decision.get("label") or "").strip().lower()
    best_metrics = (
        video_decision.get("best_metrics")
        if isinstance(video_decision.get("best_metrics"), dict)
        else {}
    )
    if label != "strike" and not bool(best_metrics.get("vibrates", False)):
        return None
    return _int_or_none(video_decision.get("struck_id"))


def _normalize_touch_subset(item: dict[str, Any], fps: float) -> dict[str, Any]:
    ts = _touch_time_sec(item)
    return {
        "timestamp_sec": float(ts) if ts is not None else None,
        "frame_index": _touch_frame_index(item, fps),
        "hand_side": str(item.get("hand_side") or item.get("hand") or ""),
        "finger_type": str(item.get("finger_type") or ""),
        "touched_string_id": _int_or_none(item.get("touched_string_id", item.get("string_id"))),
        "touch_conf": _float_or_none(item.get("touch_conf")),
        "contact_x": _float_or_none(item.get("contact_x")),
        "contact_y": _float_or_none(item.get("contact_y")),
        "finger_x": _float_or_none(item.get("finger_x")),
        "finger_y": _float_or_none(item.get("finger_y")),
        "distance_px": _float_or_none(item.get("distance_px")),
        "cv_vibrated_string_id": _int_or_none(item.get("cv_vibrated_string_id")),
    }


def _build_event_id(item: dict[str, Any], index_1based: int, fps: float) -> str:
    frame_idx = _touch_frame_index(item, fps)
    finger = str(item.get("finger_type") or "").strip().lower() or "unknown"
    touched = _int_or_none(item.get("touched_string_id", item.get("string_id")))
    if frame_idx is not None:
        return f"rh_{index_1based:05d}_f{frame_idx:06d}_{finger}_s{touched if touched is not None else 'na'}"
    ts = _touch_time_sec(item)
    if ts is not None:
        ms = int(round(float(ts) * 1000.0))
        return f"rh_{index_1based:05d}_t{ms:08d}_{finger}_s{touched if touched is not None else 'na'}"
    return f"rh_{index_1based:05d}_{finger}_s{touched if touched is not None else 'na'}"


def _sorted_right_touch_events(touch_events: list[dict[str, Any]], fps: float) -> list[dict[str, Any]]:
    items = [dict(ev) for ev in touch_events if isinstance(ev, dict) and _is_right_hand(ev)]
    items.sort(
        key=lambda ev: (
            _touch_frame_index(ev, fps) if _touch_frame_index(ev, fps) is not None else 10**9,
            _touch_time_sec(ev) if _touch_time_sec(ev) is not None else 10**9,
            str(ev.get("finger_type") or ""),
            _int_or_none(ev.get("touched_string_id", ev.get("string_id"))) or -1,
        )
    )
    for i, ev in enumerate(items, start=1):
        ev.setdefault("hand_side", "right")
        ts = _touch_time_sec(ev)
        if ts is not None:
            ev["timestamp_sec"] = float(ts)
            ev.setdefault("time_sec", float(ts))
        frame_idx = _touch_frame_index(ev, fps)
        if frame_idx is not None:
            ev["frame_index"] = int(frame_idx)
        ev["event_id"] = _build_event_id(ev, i, fps)
    return items


def _synthesize_touch_from_video_decision(vd: dict[str, Any], fps: float) -> dict[str, Any]:
    ts = _float_or_none(vd.get("time_sec"))
    frame_idx = _int_or_none(vd.get("frame_index"))
    if ts is None and frame_idx is not None:
        ts = float(frame_idx) / max(float(fps), 1e-6)
    return {
        "timestamp_sec": ts,
        "time_sec": ts,
        "frame_index": frame_idx if frame_idx is not None else (int(round(float(ts) * fps)) if ts is not None else None),
        "hand_side": "right",
        "finger_type": str(vd.get("finger_type") or ""),
        "touched_string_id": _int_or_none(vd.get("touched_id")),
        "touch_conf": _float_or_none(vd.get("touch_conf")),
        "distance_px": _float_or_none(vd.get("distance_px")),
        "contact_x": _float_or_none(vd.get("contact_x")),
        "contact_y": _float_or_none(vd.get("contact_y")),
        "finger_x": _float_or_none(vd.get("finger_x")),
        "finger_y": _float_or_none(vd.get("finger_y")),
        "cv_vibrated_string_id": _cv_vibrated_string_id(vd),
        "cv_vibration_label": str(vd.get("label") or ""),
    }


def _align_touches_to_video_decisions(
    touch_events: list[dict[str, Any]],
    video_decision_events: list[dict[str, Any]],
    fps: float,
) -> list[dict[str, Any]]:
    def key(ev: dict[str, Any]) -> tuple[int | None, str, int | None]:
        touch = _normalize_touch_subset(ev, fps)
        return touch["frame_index"], touch["finger_type"].strip().lower(), touch["touched_string_id"]

    right_touches = _sorted_right_touch_events(touch_events, fps)
    touches_by_key = defaultdict(deque)
    for ev in right_touches:
        touches_by_key[key(ev)].append(ev)

    synthetic_touches = []
    for vd in video_decision_events:
        if not isinstance(vd, dict):
            continue
        synthetic = _synthesize_touch_from_video_decision(vd, fps)
        matches = touches_by_key.get(key(synthetic))
        if matches:
            matched = matches.popleft()
            matched["cv_vibrated_string_id"] = synthetic["cv_vibrated_string_id"]
            matched["cv_vibration_label"] = synthetic["cv_vibration_label"]
        else:
            synthetic_touches.append(synthetic)
    return _sorted_right_touch_events(right_touches + synthetic_touches, fps)


def build_canonical_right_events(
    *,
    touch_events: list[dict[str, Any]],
    fps: float,
    video_decision_events: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if video_decision_events:
        return _align_touches_to_video_decisions(touch_events, video_decision_events, fps)
    return _sorted_right_touch_events(touch_events, fps)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-float(x))))


def _compute_confidence(
    onset_z: float,
    pitch_conf: float,
    cents_error_abs: float,
    max_cents_error: float,
    weights: dict[str, Any],
) -> float:
    x = (
        float(weights.get("bias", -0.4))
        + float(weights.get("onset_z", 1.2)) * float(onset_z)
        + float(weights.get("pitch_conf", 1.5)) * float(pitch_conf)
        - float(weights.get("cents_penalty", 1.0)) * (float(cents_error_abs) / max(float(max_cents_error), 1e-6))
    )
    return max(0.0, min(1.0, _sigmoid(x)))


def _compute_onset_only_confidence(
    onset_z: float,
    touch_conf: float | None,
    weights: dict[str, Any],
) -> float:
    # Reuse the same weight keys for consistency, but ignore pitch/tuning terms.
    x = (
        float(weights.get("bias", -0.4))
        + float(weights.get("onset_z", 1.2)) * float(onset_z)
        + 0.35 * float(touch_conf if touch_conf is not None else 0.5)
    )
    return max(0.0, min(1.0, _sigmoid(x)))


def _audio_reject_event(
    *,
    ev: dict[str, Any],
    fps: float,
    thresholds: dict[str, Any],
    pitch_backend: str,
    status: str,
    audio_window: dict[str, float | None],
    onset_time_sec: float | None = None,
    onset_score: float | None = None,
    f0_hz: float | None = None,
    pitch_conf: float | None = None,
    candidate_strings: list[int] | None = None,
    cents_error: float | None = None,
    debug: dict[str, Any] | None = None,
) -> dict[str, Any]:
    conf = 0.0
    return {
        "event_id": str(ev.get("event_id")),
        "touch": _normalize_touch_subset(ev, fps),
        "audio": {
            "status": status,
            "touch_time_sec": _touch_time_sec(ev),
            "audio_window": audio_window,
            "onset_time_sec": onset_time_sec,
            "onset_score": onset_score,
            "pitch_backend": pitch_backend,
            "f0_hz": f0_hz,
            "pitch_conf": pitch_conf,
            "matched_string_id": None,
            "cents_error": cents_error,
            "note_name": None,
            "target_frequency_hz": None,
            "recognition_source": "unmatched",
            "candidate_strings": candidate_strings or [],
            "debug": debug or {},
        },
        "decision": {
            "struck_string_id": None,
            "confidence": conf,
            "confidence_label": confidence_label(conf, thresholds),
            "reject_reason": status,
        },
    }


def _audio_strike_event(
    *,
    ev: dict[str, Any],
    fps: float,
    thresholds: dict[str, Any],
    pitch_backend: str,
    audio_window: dict[str, float | None],
    onset_time_sec: float,
    onset_score: float,
    f0_hz: float | None,
    pitch_conf: float | None,
    matched_string_id: int,
    cents_error: float | None,
    candidate_strings: list[int],
    debug: dict[str, Any],
    confidence: float,
    note_name: str | None = None,
    target_frequency_hz: float | None = None,
    recognition_source: str = "onset_only",
) -> dict[str, Any]:
    return {
        "event_id": str(ev.get("event_id")),
        "touch": _normalize_touch_subset(ev, fps),
        "audio": {
            "status": "strike",
            "touch_time_sec": _touch_time_sec(ev),
            "audio_window": audio_window,
            "onset_time_sec": float(onset_time_sec),
            "onset_score": float(onset_score),
            "pitch_backend": pitch_backend,
            "f0_hz": (float(f0_hz) if f0_hz is not None else None),
            "pitch_conf": (float(pitch_conf) if pitch_conf is not None else None),
            "matched_string_id": int(matched_string_id),
            "cents_error": (float(cents_error) if cents_error is not None else None),
            "note_name": (str(note_name) if note_name else None),
            "target_frequency_hz": (
                float(target_frequency_hz) if target_frequency_hz is not None else None
            ),
            "recognition_source": str(recognition_source),
            "candidate_strings": [int(s) for s in candidate_strings],
            "debug": debug,
        },
        "decision": {
            "struck_string_id": int(matched_string_id),
            "confidence": float(confidence),
            "confidence_label": confidence_label(float(confidence), thresholds),
            "reject_reason": None,
        },
    }


def _audio_strike_summary_row(event: dict[str, Any], fps: float) -> dict[str, Any]:
    touch_subset = event["touch"]
    audio = event["audio"]
    return {
        "event_id": str(event["event_id"]),
        "timestamp_sec": _float_or_none(touch_subset.get("timestamp_sec")),
        "frame_index": _int_or_none(touch_subset.get("frame_index")),
        "finger_type": str(touch_subset.get("finger_type") or ""),
        "touched_string_id": _int_or_none(touch_subset.get("touched_string_id")),
        "struck_string_id": _int_or_none(event["decision"].get("struck_string_id")),
        "onset_time_sec": _float_or_none(audio.get("onset_time_sec")),
        "onset_frame_index": (
            int(round(float(audio.get("onset_time_sec")) * max(float(fps), 1e-6)))
            if audio.get("onset_time_sec") is not None
            else None
        ),
        "f0_hz": _float_or_none(audio.get("f0_hz")),
        "pitch_conf": _float_or_none(audio.get("pitch_conf")),
        "cents_error": _float_or_none(audio.get("cents_error")),
        "note_name": (str(audio.get("note_name")) if audio.get("note_name") else None),
        "target_frequency_hz": _float_or_none(audio.get("target_frequency_hz")),
        "recognition_source": str(audio.get("recognition_source") or ""),
        "confidence": float(event["decision"].get("confidence") or 0.0),
        "confidence_label": str(event["decision"].get("confidence_label") or ""),
    }


def _decide_audio_attacks(
    *, audio: np.ndarray, sr: int, fps: float, config: dict[str, Any],
    touch_events: list[dict[str, Any]], video_decisions: list[dict[str, Any]],
    tuning: dict[int, TuningEntry], calibrated: bool, source_video: str | None,
    touch_events_json_path: str | None,
    strings_by_frame_jsonl_path: str | Path | None,
) -> AudioDecisionArtifacts:
    audio_cfg = config.get("audio") or {}
    fusion_cfg = config.get("fusion") or {}
    thresholds = fusion_cfg.get("confidence_thresholds") or {}
    use_video = str(fusion_cfg.get("mode", "av_fuse")).lower() != "audio_only"
    estimate_unresolved = bool(audio_cfg.get("estimate_unresolved_attacks", False))
    radius = max(0, int(audio_cfg.get("candidate_radius_default", 2)))
    close_radius = max(0, int(audio_cfg.get("candidate_radius_close_contact", 1)))
    close_distance = float(audio_cfg.get("contact_dist_px_thr", 8))
    tolerance = max(0.0, float(audio_cfg.get("attack_video_window_sec", 0.08)))
    contact_lookback = max(0.0, float(audio_cfg.get("attack_contact_lookback_sec", 0.18)))
    max_cents = float(audio_cfg.get("max_cents_error", 50))
    min_conf = float(audio_cfg.get("min_pitch_conf", 0.50))
    backend = str(audio_cfg.get("pitch_backend", "torchcrepe"))
    min_f0 = float(audio_cfg.get("min_f0_hz", 60))
    max_f0 = float(audio_cfg.get("max_f0_hz", 1000))
    samples = np.asarray(audio, dtype=np.float32)
    attacks = find_audio_attack_times(samples, sr, hop_length=int(audio_cfg.get("attack_hop_length", 128)))
    motion = find_attack_motion(source_video if use_video else None, strings_by_frame_jsonl_path, attacks, fps)
    frame_times = motion.frame_times
    releases_by_attack = find_attack_releases(
        strings_by_frame_jsonl_path if use_video else None, attacks, fps,
        window_sec=float(audio_cfg.get("attack_release_window_sec", 0.08)), frame_times=frame_times,
    )
    right_touches = _sorted_right_touch_events(touch_events, fps) if use_video else []
    contacts = []
    for event in right_touches:
        t = frame_times.get(_touch_frame_index(event, fps), _touch_time_sec(event))
        if t is not None and np.isfinite(t):
            contacts.append((t, {**event, "timestamp_sec": t}))
    contacts.sort(key=lambda item: item[0])
    contact_times = [t for t, _ in contacts]
    estimate_contacts = []
    if use_video and estimate_unresolved:
        for event in touch_events:
            if not isinstance(event, dict):
                continue
            ts = frame_times.get(_touch_frame_index(event, fps), _touch_time_sec(event))
            sid = _int_or_none(event.get("touched_string_id", event.get("string_id")))
            if ts is None or not np.isfinite(ts) or sid is None or sid <= 0:
                continue
            confidence = _float_or_none(event.get("touch_conf"))
            strength = float(np.clip(confidence, 0, 1)) if confidence is not None and np.isfinite(confidence) else 0.5
            estimate_contacts.append((ts, sid, strength if _is_right_hand(event) else strength * 0.8))
    estimate_contacts.sort()
    estimate_contact_times = [ts for ts, _, _ in estimate_contacts]
    motion_by_attack: dict[int, list[tuple[float, int, dict[str, Any]]]] = defaultdict(list)
    for event in video_decisions if use_video and attacks else ():
        debug = event.get("decision_debug") or {}
        frame = _int_or_none(debug.get("peak_frame")) if isinstance(debug, dict) else None
        sid = _cv_vibrated_string_id(event)
        if event.get("label") != "strike" or sid is None or frame is None or frame < 0:
            continue
        time_sec = frame_times.get(frame, frame / fps)
        pos = bisect_left(attacks, time_sec)
        nearest = min(
            range(max(0, pos - 1), min(len(attacks), pos + 1)),
            key=lambda index: abs(attacks[index] - time_sec),
        )
        if abs(attacks[nearest] - time_sec) <= tolerance:
            motion_by_attack[nearest].append((time_sec, sid, event))

    decisions, strikes, canonical = [], [], []
    duration = len(samples) / sr
    for index, onset in enumerate(attacks):
        lo = bisect_left(contact_times, onset - contact_lookback)
        hi = bisect_right(contact_times, onset)
        nearby = contacts[lo:hi]
        nearby.sort(key=lambda item: (abs(item[0] - onset), -(_float_or_none(item[1].get("touch_conf")) or 0)))
        vibrations = sorted(
            motion_by_attack[index],
            key=lambda item: abs(item[0] - onset),
        )
        motion_ids = {sid for _, sid, _ in vibrations}
        releases = releases_by_attack.get(index, [])
        release = choose_clear_release(releases)
        support = {}
        exact_contacts = {}
        motion_contacts = {}
        raw_motion = motion.candidates.get(index, [])
        motion_times = {peak.string_id: peak.time_sec for peak in raw_motion}
        for contact_time, contact in nearby:
            sid = _int_or_none(contact.get("touched_string_id", contact.get("string_id")))
            dist = _float_or_none(contact.get("distance_px"))
            span = close_radius if dist is not None and dist <= close_distance else radius
            if sid is not None:
                exact_contacts.setdefault(sid, contact)
                if sid in motion_times and contact_time <= motion_times[sid]:
                    motion_contacts.setdefault(sid, contact)
                for candidate in range(sid - span, sid + span + 1):
                    support.setdefault(candidate, contact)
        visual_ids = {candidate.string_id for candidate in releases if candidate.score >= 0.55}
        motion_release_ids = {
            candidate.string_id for candidate in releases
            if candidate.string_id in visual_ids and candidate.string_id in motion_times
            and frame_times.get(candidate.frame_index, candidate.frame_index / fps) <= motion_times[candidate.string_id]
        }
        supported_motion = [peak for peak in raw_motion if peak.string_id in motion_contacts or peak.string_id in motion_release_ids]
        fresh = choose_clear_motion(supported_motion)
        if frame_times:
            motion_ids = {fresh.string_id} if fresh is not None else set()
        candidate_ids = sorted(tuning if calibrated else (set(support) | motion_ids | visual_ids) & tuning.keys())
        next_attack = attacks[index + 1] if index + 1 < len(attacks) else duration
        t0 = onset + 0.012
        t1 = min(next_attack, duration, onset + float(audio_cfg.get("pitch_window_sec", 0.12)))
        pitch = PitchEstimateResult(None, None, backend, "short_window", {})
        if t1 - t0 >= 0.035:
            pitch = estimate_pitch_with_fallbacks(
                samples, sr, t0_sec=t0, t1_sec=t1, preferred_backend=backend,
                min_f0_hz=min_f0, max_f0_hz=max_f0,
            )
        hz = pitch.f0_hz
        pitch_conf = pitch.pitch_conf if pitch.pitch_conf is not None and np.isfinite(pitch.pitch_conf) else None
        usable_pitch = (
            pitch.status == "ok" and hz is not None and np.isfinite(hz)
            and min_f0 <= hz <= max_f0 and pitch_conf is not None and pitch_conf >= min_conf
        )
        match = match_f0_to_tuning(
            f0_hz=hz, tuning_by_string=tuning, candidate_string_ids=candidate_ids, max_cents_error=max_cents,
        ) if usable_pitch and candidate_ids else None
        sid = match.matched_string_id if match else None
        errors = sorted(abs(row["cents_error"]) for row in match.debug.get("candidate_evals", [])) if match else []
        ambiguous_pitch = len(errors) > 1 and errors[1] - errors[0] < float(audio_cfg.get("attack_pitch_margin_cents", 15))
        source = "pitch_match" if calibrated else "provisional_pitch_match"
        reason = "no_pitch_match"
        if ambiguous_pitch or (sid is not None and motion_ids and sid not in motion_ids):
            sid, reason = None, "conflicting_string_evidence"
        elif sid is None and len(motion_ids) == 1 and (not usable_pitch or not tuning):
            sid, source = next(iter(motion_ids)), "audio_onset_video_motion"
        elif not candidate_ids and not motion_ids:
            reason = "no_string_reference"
        elif not usable_pitch:
            reason = "unclear_pitch"

        pitch_sid = match.matched_string_id if match is not None and not ambiguous_pitch else None
        visual_choice = release.string_id if release is not None else fresh.string_id if fresh is not None else None
        if visual_choice is not None:
            competing_visual_ids = {visual_choice} | motion_ids
            if len(competing_visual_ids) > 1:
                visual_choice = pitch_sid if calibrated and pitch_sid in competing_visual_ids else None
            elif calibrated and pitch_sid is not None and pitch_sid != visual_choice:
                visual_choice = None
            if visual_choice is None:
                sid, reason = None, "conflicting_visual_evidence"
            else:
                sid = visual_choice
                used_release = release is not None and release.string_id == sid
                used_fresh = fresh is not None and fresh.string_id == sid
                if used_release and used_fresh:
                    source = "visual_release_vibration"
                elif used_release:
                    source = "visual_release" if pitch_sid != sid else "visual_release_pitch_match"
                elif used_fresh:
                    source = "audio_onset_fresh_vibration"
                else:
                    source = "pitch_match"

        video = next((event for _, struck_sid, event in vibrations if struck_sid == sid), None)
        selected_release = next((candidate for candidate in releases if candidate.string_id == sid and candidate.score >= 0.55), None)
        contact = (exact_contacts.get(sid) or support.get(sid)) if sid is not None else None
        if fresh is not None and fresh.string_id == sid:
            contact = motion_contacts.get(sid)
        if selected_release is not None and (contact is None or release == selected_release):
            contact = {
                "hand_side": "right",
                "finger_type": selected_release.finger,
                "touched_string_id": selected_release.string_id,
                "frame_index": selected_release.frame_index,
                "timestamp_sec": frame_times.get(selected_release.frame_index, selected_release.frame_index / fps),
                "finger_x": selected_release.point[0],
                "finger_y": selected_release.point[1],
                "distance_px": selected_release.distance_px,
            }
        if contact is None and video is not None:
            contact = _synthesize_touch_from_video_decision(video, fps)
        if contact is None and nearby:
            contact = nearby[0][1]
        event = {**(contact or {}), "event_id": f"attack_{index + 1:05d}"}
        window = {"t0": onset, "t1": t1}
        diagnostic = {
            "pitch": pitch.debug, "match": match.debug if match else None,
            "reason": reason if sid is None else None,
            "visual_releases": [asdict(candidate) for candidate in releases[:3]],
            "pre_attack_contacts": [
                {"string_id": string_id, "finger": row.get("finger_type"), "time_sec": _touch_time_sec(row)}
                for string_id, row in exact_contacts.items()
            ],
            "fresh_motion": [asdict(peak) for peak in raw_motion[:5]],
            "contact_supported_motion": [asdict(peak) for peak in supported_motion[:5]],
        }
        if sid is None:
            row = _audio_reject_event(
                ev=event, fps=fps, thresholds=thresholds, pitch_backend=pitch.backend,
                status="string_unknown", audio_window=window, onset_time_sec=onset,
                f0_hz=hz if usable_pitch else None, pitch_conf=pitch_conf,
                candidate_strings=candidate_ids, debug=diagnostic,
            )
            if estimate_unresolved:
                first = max(onset - 0.25, (attacks[index - 1] + onset) / 2) if index else onset - 0.25
                last = min(onset + 0.08, (onset + next_attack) / 2)
                lo = bisect_left(estimate_contact_times, first)
                hi = bisect_right(estimate_contact_times, last)
                estimate = estimate_attack_string(
                    samples=samples, sr=sr, onset=onset, next_attack=next_attack,
                    contacts=estimate_contacts[lo:hi], releases=releases, motion=raw_motion,
                    supported_motion_ids={peak.string_id for peak in supported_motion},
                    video_strike_ids={candidate_id for _, candidate_id, _ in vibrations},
                    tuning=tuning, calibrated=calibrated, f0_hz=hz, pitch_conf=pitch_conf,
                )
                if estimate is not None:
                    row["audio"].update(
                        status="estimated_string", estimated_string_id=estimate["string_id"],
                        string_estimate=estimate,
                    )
                    row["decision"].update(estimated_string_id=estimate["string_id"], reject_reason="provisional_estimate")
        else:
            entry = tuning.get(sid)
            # With an unmeasured tuning table, a pitch label is only a hypothesis.
            pitch_agrees = pitch_sid == sid
            has_note = entry is not None and (pitch_agrees or calibrated and source == "audio_onset_video_motion")
            confidence = min(1.0, max(0.0, pitch_conf)) if usable_pitch and pitch_conf is not None else 0.60
            if release is not None and sid == release.string_id:
                confidence = release.score
            elif fresh is not None and sid == fresh.string_id and source == "audio_onset_fresh_vibration":
                confidence = min(0.85, 0.55 + 0.04 * fresh.score)
            row = _audio_strike_event(
                ev=event, fps=fps, thresholds=thresholds, pitch_backend=pitch.backend,
                audio_window=window, onset_time_sec=onset, onset_score=0.0,
                f0_hz=hz if usable_pitch else None, pitch_conf=pitch_conf, matched_string_id=sid,
                cents_error=match.cents_error if match and match.matched_string_id == sid else None,
                candidate_strings=candidate_ids, debug=diagnostic,
                confidence=confidence,
                note_name=entry.note_name if has_note else None,
                target_frequency_hz=entry.frequency_hz if has_note else None,
                recognition_source=source,
            )
            strikes.append(_audio_strike_summary_row(row, fps))
            if video is not None:
                row["video_evidence"] = video
        decisions.append(row)
        canonical.append(event)

    meta = build_meta(source_video=source_video, touch_events_json_path=touch_events_json_path, fps=fps,
                      extra={"phase": "audio_attack_timeline", "decision_mode": "audio_first", "tuning_calibrated": calibrated})
    counts = {
        "events_total": len(decisions), "strike_events_count": len(strikes),
        "status_counts": dict(Counter(row["audio"]["status"] for row in decisions)),
        "confidence_counts": dict(Counter(row["confidence_label"] for row in strikes)),
    }
    return AudioDecisionArtifacts(
        decision_payload={"meta": meta, "events": decisions, "counts": counts},
        strike_payload={"meta": meta.copy(), "events": strikes, "counts": {
            "strike_events_count": len(strikes), "confidence_counts": counts["confidence_counts"],
        }},
        canonical_right_events=canonical,
    )


def run_audio_decision_for_right_events(
    *,
    touch_events: list[dict[str, Any]],
    fps: float,
    audio: np.ndarray | None,
    sr: int | None,
    config: dict[str, Any],
    source_video: str | None = None,
    touch_events_json_path: str | None = None,
    video_decision_events: list[dict[str, Any]] | None = None,
    tuning_by_string: dict[int, TuningEntry] | None = None,
    tuning_is_calibrated: bool = False,
    strings_by_frame_jsonl_path: str | Path | None = None,
) -> AudioDecisionArtifacts:
    fps_safe = max(float(fps), 1e-6)
    audio_cfg = dict(config.get("audio") or {})
    fusion_cfg = dict(config.get("fusion") or {})
    thresholds = dict(fusion_cfg.get("confidence_thresholds") or {})
    preferred_pitch_backend = str(audio_cfg.get("pitch_backend", "crepe"))
    decision_mode = str(audio_cfg.get("decision_mode", "onset_only")).strip().lower()
    use_pitch_tuning_match = decision_mode in {"onset_pitch_match", "pitch_match", "pitch", "pitch_tuning"}
    pitch_fallback_to_onset = bool(audio_cfg.get("pitch_fallback_to_onset", False))
    require_cv_vibration = bool(audio_cfg.get("require_cv_vibration_for_audio_strike", False))
    tuning_load_error: str | None = None
    # Load the tuning table for every audio mode.  Pitch matching needs it to
    # choose a string, while onset-only/fallback strikes need it to turn the
    # resolved string into a musical note.
    if tuning_by_string is None:
        tuning_path = Path(str(audio_cfg.get("tuning_table_path", "configs/saung_tuning.json")))
        try:
            tuning_by_string = load_tuning_table(tuning_path)
        except Exception as exc:  # noqa: BLE001
            tuning_by_string = {}
            tuning_load_error = str(exc)
            if use_pitch_tuning_match:
                # Degrade gracefully to onset-only if tuning is not available.
                use_pitch_tuning_match = False
                decision_mode = "onset_only"
    if tuning_by_string is None:
        tuning_by_string = {}

    if (
        decision_mode == "audio_first" and audio is not None and sr is not None
        and len(audio) > 0 and str(fusion_cfg.get("mode", "av_fuse")).lower() != "video_only"
    ):
        return _decide_audio_attacks(
            audio=audio, sr=sr, fps=fps_safe, config=config, touch_events=touch_events,
            video_decisions=video_decision_events or [], tuning=tuning_by_string, calibrated=tuning_is_calibrated,
            source_video=source_video, touch_events_json_path=touch_events_json_path,
            strings_by_frame_jsonl_path=strings_by_frame_jsonl_path,
        )

    canonical_events = build_canonical_right_events(
        touch_events=touch_events,
        fps=fps_safe,
        video_decision_events=video_decision_events,
    )

    events_out: list[dict[str, Any]] = []
    strike_out: list[dict[str, Any]] = []
    onset_cache = None
    onset_prep_error: str | None = None
    if audio is not None and sr is not None:
        try:
            onset_cache = prepare_onset_strength(
                np.asarray(audio, dtype=np.float32),
                int(sr),
                hop_length=int(audio_cfg.get("onset_strength_hop", 256)),
            )
        except Exception as exc:  # noqa: BLE001
            onset_prep_error = str(exc)

    if audio is None or sr is None or onset_cache is None:
        status = "no_audio"
        debug = {"reason": status}
        if onset_prep_error:
            debug["onset_prepare_error"] = onset_prep_error
        for ev in canonical_events:
            events_out.append(
                _audio_reject_event(
                    ev=ev,
                    fps=fps_safe,
                    thresholds=thresholds,
                    pitch_backend=preferred_pitch_backend,
                    status=status,
                    audio_window={"t0": None, "t1": None},
                    debug=debug,
                )
            )
    else:
        next_touch_by_event: dict[str, float] = {}
        next_touch_by_finger: dict[str, float] = {}
        for ev in reversed(canonical_events):
            time_sec = _touch_time_sec(ev)
            finger = str(ev.get("finger_type") or "").strip().lower()
            if time_sec is None or not finger:
                continue
            next_time = next_touch_by_finger.get(finger)
            if next_time is not None and next_time > time_sec:
                next_touch_by_event[ev["event_id"]] = next_time
            next_touch_by_finger[finger] = time_sec

        for ev in canonical_events:
            touch_time = _touch_time_sec(ev)
            next_touch = next_touch_by_event.get(ev["event_id"])
            window_end = touch_time + float(audio_cfg.get("onset_window_sec", 0.25)) if touch_time is not None else None
            if window_end is not None and next_touch is not None:
                window_end = min(window_end, next_touch)
            audio_window = {
                "t0": float(touch_time) if touch_time is not None else None,
                "t1": window_end,
            }
            if touch_time is None:
                events_out.append(
                    _audio_reject_event(
                        ev=ev,
                        fps=fps_safe,
                        thresholds=thresholds,
                        pitch_backend=preferred_pitch_backend,
                        status="no_audio",
                        audio_window=audio_window,
                        debug={"reason": "missing_touch_timestamp"},
                    )
                )
                continue

            distance_px = _float_or_none(ev.get("distance_px"))
            touched_sid = _int_or_none(ev.get("touched_string_id", ev.get("string_id")))
            cv_vibrated_sid = _int_or_none(ev.get("cv_vibrated_string_id"))
            resolved_sid = cv_vibrated_sid if cv_vibrated_sid is not None else touched_sid
            resolved_tuning = tuning_by_string.get(int(resolved_sid)) if resolved_sid is not None else None
            candidate_strings = select_candidate_string_ids(
                touched_string_id=touched_sid if touched_sid is not None else cv_vibrated_sid,
                available_string_ids=list(tuning_by_string),
                distance_px=distance_px,
                candidate_radius_default=int(audio_cfg.get("candidate_radius_default", 2)),
                candidate_radius_close_contact=int(audio_cfg.get("candidate_radius_close_contact", 1)),
                contact_dist_px_thr=float(audio_cfg.get("contact_dist_px_thr", 8)),
            )
            if cv_vibrated_sid is not None and cv_vibrated_sid not in candidate_strings:
                candidate_strings.append(cv_vibrated_sid)

            onset = detect_onset_in_window(
                onset_cache,
                touch_time_sec=float(touch_time),
                onset_window_sec=float(audio_cfg.get("onset_window_sec", 0.25)),
                baseline_window_sec=float(audio_cfg.get("baseline_window_sec", 0.20)),
                onset_threshold=float(audio_cfg.get("onset_threshold", 0.65)),
                end_before_sec=next_touch,
            )
            if onset.onset_time_sec is None:
                events_out.append(
                    _audio_reject_event(
                        ev=ev,
                        fps=fps_safe,
                        thresholds=thresholds,
                        pitch_backend=preferred_pitch_backend,
                        status="no_onset",
                        audio_window=audio_window,
                        onset_score=_float_or_none(onset.onset_score),
                        candidate_strings=candidate_strings,
                        debug={"onset": onset.debug, "distance_px": distance_px},
                    )
                )
                continue

            if cv_vibrated_sid is None and (require_cv_vibration or not use_pitch_tuning_match or touched_sid is None):
                events_out.append(
                    _audio_reject_event(
                        ev=ev,
                        fps=fps_safe,
                        thresholds=thresholds,
                        pitch_backend=preferred_pitch_backend,
                        status="no_cv_vibration",
                        audio_window=audio_window,
                        onset_time_sec=float(onset.onset_time_sec),
                        onset_score=_float_or_none(onset.onset_score),
                        candidate_strings=[],
                        debug={
                            "mode": decision_mode,
                            "reason": "audio_onset_without_cv_vibrated_string",
                            "onset": onset.debug,
                            "touched_string_id": touched_sid,
                        },
                    )
                )
                continue

            if not use_pitch_tuning_match:
                if resolved_sid is None:
                    events_out.append(
                        _audio_reject_event(
                            ev=ev,
                            fps=fps_safe,
                            thresholds=thresholds,
                            pitch_backend="none",
                            status="no_match",
                            audio_window=audio_window,
                            onset_time_sec=float(onset.onset_time_sec),
                            onset_score=_float_or_none(onset.onset_score),
                            candidate_strings=candidate_strings,
                            debug={
                                "mode": decision_mode,
                                "reason": "missing_resolved_string_id",
                                "onset": onset.debug,
                                "distance_px": distance_px,
                            },
                        )
                    )
                    continue

                onset_z = float(onset.onset_score or 0.0)
                touch_conf = _float_or_none(ev.get("touch_conf"))
                conf = _compute_onset_only_confidence(
                    onset_z=onset_z,
                    touch_conf=touch_conf,
                    weights=dict(audio_cfg.get("confidence_weights") or {}),
                )
                onset_only_candidates = [int(resolved_sid)]
                event = _audio_strike_event(
                    ev=ev,
                    fps=fps_safe,
                    thresholds=thresholds,
                    pitch_backend="none",
                    audio_window=audio_window,
                    onset_time_sec=float(onset.onset_time_sec),
                    onset_score=onset_z,
                    f0_hz=None,
                    pitch_conf=None,
                    matched_string_id=int(resolved_sid),
                    cents_error=None,
                    candidate_strings=onset_only_candidates,
                    confidence=conf,
                    note_name=(resolved_tuning.note_name if resolved_tuning is not None else None),
                    target_frequency_hz=(resolved_tuning.frequency_hz if resolved_tuning is not None else None),
                    recognition_source=(
                        "cv_vibration_map"
                        if cv_vibrated_sid is not None
                        else ("string_tuning_map" if resolved_tuning is not None else "onset_only")
                    ),
                    debug={
                        "mode": decision_mode,
                        "rule": "onset_detected_at_touch",
                        "onset": onset.debug,
                        "distance_px": distance_px,
                        "touch_conf": touch_conf,
                        "cv_vibrated_string_id": cv_vibrated_sid,
                    },
                )
                events_out.append(event)
                strike_out.append(_audio_strike_summary_row(event, fps_safe))
                continue

            def _append_pitch_fallback_strike(
                *,
                fallback_reason: str,
                pitch_backend: str,
                pitch_debug: dict[str, Any] | None = None,
                f0_hz: float | None = None,
                pitch_conf: float | None = None,
                cents_error: float | None = None,
                candidate_strings_override: list[int] | None = None,
            ) -> bool:
                if not pitch_fallback_to_onset or cv_vibrated_sid is None or resolved_sid is None:
                    return False
                onset_z = float(onset.onset_score or 0.0)
                touch_conf = _float_or_none(ev.get("touch_conf"))
                conf = _compute_onset_only_confidence(
                    onset_z=onset_z,
                    touch_conf=touch_conf,
                    weights=dict(audio_cfg.get("confidence_weights") or {}),
                )
                # Keep fallback confidence below "high" so true pitch matches win conflicts.
                conf = min(float(conf), 0.74)
                event = _audio_strike_event(
                    ev=ev,
                    fps=fps_safe,
                    thresholds=thresholds,
                    pitch_backend=pitch_backend,
                    audio_window=audio_window,
                    onset_time_sec=float(onset.onset_time_sec),
                    onset_score=onset_z,
                    f0_hz=f0_hz,
                    pitch_conf=pitch_conf,
                    matched_string_id=int(resolved_sid),
                    cents_error=cents_error,
                    candidate_strings=candidate_strings_override or [int(resolved_sid)],
                    confidence=conf,
                    note_name=(resolved_tuning.note_name if resolved_tuning is not None else None),
                    target_frequency_hz=(resolved_tuning.frequency_hz if resolved_tuning is not None else None),
                    recognition_source=(
                        "cv_vibration_fallback"
                        if cv_vibrated_sid is not None
                        else ("string_tuning_fallback" if resolved_tuning is not None else "onset_fallback")
                    ),
                    debug={
                        "mode": decision_mode,
                        "rule": "pitch_failed_fallback_to_onset",
                        "fallback_reason": fallback_reason,
                        "onset": onset.debug,
                        "pitch": pitch_debug or {},
                        "distance_px": distance_px,
                        "touch_conf": touch_conf,
                        "cv_vibrated_string_id": cv_vibrated_sid,
                    },
                )
                events_out.append(event)
                strike_out.append(_audio_strike_summary_row(event, fps_safe))
                return True

            pitch_window_t0 = float(onset.onset_time_sec)
            pitch_window_t1 = pitch_window_t0 + float(audio_cfg.get("pitch_window_sec", 0.12))
            pitch = estimate_pitch_with_fallbacks(
                np.asarray(audio, dtype=np.float32),
                int(sr),
                t0_sec=pitch_window_t0,
                t1_sec=pitch_window_t1,
                min_f0_hz=float(audio_cfg.get("min_f0_hz", 60)),
                max_f0_hz=float(audio_cfg.get("max_f0_hz", 1000)),
                preferred_backend=preferred_pitch_backend,
            )
            if pitch.f0_hz is None:
                if _append_pitch_fallback_strike(
                    fallback_reason="no_pitch",
                    pitch_backend=str(pitch.backend),
                    pitch_debug=pitch.debug,
                    candidate_strings_override=candidate_strings,
                ):
                    continue
                events_out.append(
                    _audio_reject_event(
                        ev=ev,
                        fps=fps_safe,
                        thresholds=thresholds,
                        pitch_backend=str(pitch.backend),
                        status="low_pitch_conf",
                        audio_window=audio_window,
                        onset_time_sec=float(onset.onset_time_sec),
                        onset_score=_float_or_none(onset.onset_score),
                        candidate_strings=candidate_strings,
                        debug={"onset": onset.debug, "pitch": pitch.debug, "pitch_window": {"t0": pitch_window_t0, "t1": pitch_window_t1}},
                    )
                )
                continue

            pitch_conf = float(pitch.pitch_conf if pitch.pitch_conf is not None else 0.0)
            f0_hz = float(pitch.f0_hz)
            min_f0 = float(audio_cfg.get("min_f0_hz", 60))
            max_f0 = float(audio_cfg.get("max_f0_hz", 1000))
            if not (min_f0 <= f0_hz <= max_f0):
                if _append_pitch_fallback_strike(
                    fallback_reason="pitch_out_of_range",
                    pitch_backend=str(pitch.backend),
                    pitch_debug=pitch.debug,
                    f0_hz=None,
                    pitch_conf=None,
                    candidate_strings_override=candidate_strings,
                ):
                    continue
                events_out.append(
                    _audio_reject_event(
                        ev=ev,
                        fps=fps_safe,
                        thresholds=thresholds,
                        pitch_backend=str(pitch.backend),
                        status="pitch_out_of_range",
                        audio_window=audio_window,
                        onset_time_sec=float(onset.onset_time_sec),
                        onset_score=_float_or_none(onset.onset_score),
                        f0_hz=None,
                        pitch_conf=None,
                        candidate_strings=candidate_strings,
                        debug={
                            "onset": onset.debug,
                            "pitch": pitch.debug,
                            "discarded_f0_hz": f0_hz,
                            "max_f0_hz": max_f0,
                        },
                    )
                )
                continue

            min_pitch_conf = float(audio_cfg.get("min_pitch_conf", 0.50))
            if pitch_conf < min_pitch_conf:
                if _append_pitch_fallback_strike(
                    fallback_reason="low_pitch_conf",
                    pitch_backend=str(pitch.backend),
                    pitch_debug=pitch.debug,
                    f0_hz=f0_hz,
                    pitch_conf=pitch_conf,
                    candidate_strings_override=candidate_strings,
                ):
                    continue
                events_out.append(
                    _audio_reject_event(
                        ev=ev,
                        fps=fps_safe,
                        thresholds=thresholds,
                        pitch_backend=str(pitch.backend),
                        status="low_pitch_conf",
                        audio_window=audio_window,
                        onset_time_sec=float(onset.onset_time_sec),
                        onset_score=_float_or_none(onset.onset_score),
                        f0_hz=f0_hz,
                        pitch_conf=pitch_conf,
                        candidate_strings=candidate_strings,
                        debug={"onset": onset.debug, "pitch": pitch.debug, "min_pitch_conf": min_pitch_conf},
                    )
                )
                continue

            match = match_f0_to_tuning(
                f0_hz=f0_hz,
                tuning_by_string=tuning_by_string,
                candidate_string_ids=candidate_strings,
                max_cents_error=float(audio_cfg.get("max_cents_error", 50)),
            )
            if match.matched_string_id is None:
                events_out.append(
                    _audio_reject_event(
                        ev=ev,
                        fps=fps_safe,
                        thresholds=thresholds,
                        pitch_backend=str(pitch.backend),
                        status="no_match",
                        audio_window=audio_window,
                        onset_time_sec=float(onset.onset_time_sec),
                        onset_score=_float_or_none(onset.onset_score),
                        f0_hz=f0_hz,
                        pitch_conf=pitch_conf,
                        cents_error=_float_or_none(match.cents_error),
                        candidate_strings=match.candidate_strings,
                        debug={"onset": onset.debug, "pitch": pitch.debug, "match": match.debug},
                    )
                )
                continue

            onset_z = float(onset.onset_score or 0.0)
            cents_err = float(match.cents_error or 0.0)
            conf = _compute_confidence(
                onset_z=onset_z,
                pitch_conf=pitch_conf,
                cents_error_abs=abs(cents_err),
                max_cents_error=float(audio_cfg.get("max_cents_error", 50)),
                weights=dict(audio_cfg.get("confidence_weights") or {}),
            )
            matched_tuning = tuning_by_string.get(int(match.matched_string_id))
            event = _audio_strike_event(
                ev=ev,
                fps=fps_safe,
                thresholds=thresholds,
                pitch_backend=str(pitch.backend),
                audio_window=audio_window,
                onset_time_sec=float(onset.onset_time_sec),
                onset_score=onset_z,
                f0_hz=f0_hz,
                pitch_conf=pitch_conf,
                matched_string_id=int(match.matched_string_id),
                cents_error=cents_err,
                candidate_strings=match.candidate_strings,
                confidence=conf,
                note_name=(matched_tuning.note_name if matched_tuning is not None else None),
                target_frequency_hz=(matched_tuning.frequency_hz if matched_tuning is not None else None),
                recognition_source=(
                    "cv_vibration_pitch_match" if cv_vibrated_sid == match.matched_string_id else "pitch_match"
                ),
                debug={
                    "onset": onset.debug,
                    "pitch": pitch.debug,
                    "match": match.debug,
                    "pitch_window": {"t0": pitch_window_t0, "t1": pitch_window_t1},
                    "distance_px": distance_px,
                    "cv_vibrated_string_id": cv_vibrated_sid,
                },
            )
            events_out.append(event)
            strike_out.append(_audio_strike_summary_row(event, fps_safe))

    duplicate_plucks = find_duplicate_plucks(strike_out)
    for event in events_out:
        winner_id = duplicate_plucks.get(event["event_id"])
        if winner_id is not None:
            event["audio"].update(status="duplicate_strike", duplicate_of_event_id=winner_id)
    strike_out = [strike for strike in strike_out if strike["event_id"] not in duplicate_plucks]

    status_counts = Counter(str(ev.get("audio", {}).get("status", "")) for ev in events_out)
    reject_counts = Counter(
        str(ev.get("decision", {}).get("reject_reason", ""))
        for ev in events_out
        if ev.get("decision", {}).get("reject_reason") is not None
    )
    conf_counts = Counter(str(strike["confidence_label"]) for strike in strike_out)
    meta = build_meta(
        source_video=source_video,
        touch_events_json_path=touch_events_json_path,
        fps=fps_safe,
        extra={
            "phase": "audio_first",
            "audio_enabled": bool(audio_cfg.get("enabled", True)),
            "decision_mode": decision_mode,
            "audio_sample_rate": (int(sr) if sr is not None else None),
            "pitch_backend_preference": preferred_pitch_backend,
            "tuning_table_size": int(len(tuning_by_string)),
            "min_f0_hz": float(audio_cfg.get("min_f0_hz", 60)),
            "max_f0_hz": float(audio_cfg.get("max_f0_hz", 1000)),
            "require_cv_vibration_for_audio_strike": require_cv_vibration,
        },
    )
    if tuning_load_error is not None:
        meta["tuning_load_error"] = tuning_load_error
    decision_payload = {
        "meta": meta,
        "events": events_out,
        "counts": {
            "events_total": int(len(events_out)),
            "strike_events_count": len(strike_out),
            "status_counts": dict(status_counts),
            "reject_reason_counts": dict(reject_counts),
            "confidence_counts": dict(conf_counts),
        },
    }
    strike_payload = {
        "meta": meta,
        "events": strike_out,
        "counts": {
            "strike_events_count": int(len(strike_out)),
            "confidence_counts": dict(conf_counts),
        },
    }
    return AudioDecisionArtifacts(
        decision_payload=decision_payload,
        strike_payload=strike_payload,
        canonical_right_events=canonical_events,
    )
