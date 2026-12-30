import unittest

import cv2
import numpy as np

from saung_strike_video_farneback_rules.src.centerline import (
    NORMAL_OFFSETS,
    collect_motion_profiles,
    instrument_transforms,
    measure_displacement,
    score_motion_profiles,
)
from saung_strike_video_farneback_rules.src.exposure_motion import coherent_exposure, exposure_changes
from saung_strike_video_farneback_rules.src.phase_motion import measure_phase_displacement
from saung_strike_video_farneback_rules.src.joint_motion import measure_joint_displacement, neighbor_offsets
from saung_strike_video_farneback_rules.src.local_string_motion import local_measurements, retry_registration
from saung_strike_video_farneback_rules.src.multiscale_phase import measure_multiscale_phase
from saung_strike_video_farneback_rules.src.ridge_width import coherent_broadening, ridge_width_changes
from saung_strike_video_farneback_rules.src.steger_motion import measure_steger_displacement
from saung_strike_video_farneback_rules.src.template_motion import measure_template_displacement
from saung_strike_video_farneback_rules.src.strings import StringGeometry
from saung_strike_video_farneback_rules.src.windows import EventWindowResult, TouchEvent


class StringCenterlineTests(unittest.TestCase):
    def test_faint_ridges_follow_subpixel_motion_in_both_polarities(self):
        for polarity in (1, -1):
            with self.subTest(polarity=polarity):
                profiles = {}
                offsets = np.linspace(-0.23, 0.23, 7)[:, None]
                shifts = (0.03, -0.04, 0, 0.02, 0.67, -0.75, 0)
                for frame, shift in enumerate(shifts):
                    profile = 90 + polarity * 11 * np.exp(-0.5 * ((NORMAL_OFFSETS - offsets - shift) / 0.6) ** 2)
                    visible = np.ones(7, dtype=bool)
                    visible[-2:] = False
                    profile[-2:] = 200
                    profiles[frame] = (profile, visible)

                trace = measure_displacement(profiles, [0, 1, 2, 3], [4, 5, 6], np.full(7, 3))

                self.assertEqual(trace.onset_frame, 4)
                self.assertEqual(trace.sections_by_frame[4], 5)
                self.assertAlmostEqual(trace.displacement_px[4], shifts[4], delta=0.12)
                self.assertAlmostEqual(trace.displacement_px[5], shifts[5], delta=0.12)

    def test_insufficient_visible_sections_leave_displacement_unmeasured(self):
        ridge = np.tile(80 + 10 * np.exp(-0.5 * NORMAL_OFFSETS ** 2), (5, 1))
        visible = np.array([True, True, False, False, False])
        profiles = {frame: (ridge, visible if frame >= 4 else np.ones(5, dtype=bool))
                    for frame in range(8)}

        trace = measure_displacement(profiles, [0, 1, 2, 3], [4, 5, 6, 7], np.full(5, 3))

        self.assertEqual(trace.sections_by_frame[4], 2)
        self.assertNotIn(4, trace.displacement_px)
        self.assertIsNone(trace.onset_frame)
        self.assertIsNone(trace.threshold_px)

    def test_harp_body_tracking_ignores_motion_outside_the_registration_area(self):
        first = np.zeros((180, 240), dtype=np.uint8)
        rng = np.random.default_rng(25)
        for x, y in rng.integers((45, 114), (191, 156), size=(45, 2)):
            cv2.circle(first, (int(x), int(y)), 2, 255, -1)
        known = np.float32([[1, 0, 1.35], [0, 1, -0.8]])
        second = cv2.warpAffine(first, known, (240, 180))
        second[:90] = rng.integers(0, 256, size=(90, 240), dtype=np.uint8)

        transforms = instrument_transforms({0: first, 1: second, 2: np.zeros_like(first)}, 0, (35, 100, 170, 66))

        point = np.array([112, 130, 1])
        np.testing.assert_allclose(transforms[1] @ point, known @ point, atol=0.23)
        self.assertNotIn(2, transforms)

    def test_native_harp_crop_preserves_registered_centerline_traces(self):
        height, width = 210, 320
        rows = np.arange(height)[:, None]
        base = np.full((height, width), 65, dtype=np.uint8)
        rng = np.random.default_rng(82)
        for x, y in rng.integers((95, 143), (227, 172), size=(50, 2)):
            cv2.circle(base, (int(x), int(y)), 2, 220, -1)

        frames = {}
        for index, displacement in enumerate((0, 0, 0, 0, 0.72, -0.74, 0.50)):
            image = base.copy()
            image[:110, 70:251] += np.round(
                46 * np.exp(-0.5 * ((rows[:110] - 80 - displacement) / 0.70) ** 2)
            ).astype(np.uint8)
            camera_shift = np.float32([[1, 0, index * 0.24], [0, 1, index * 0.13]])
            moved = cv2.warpAffine(image, camera_shift, (width, height))
            frames[index] = cv2.cvtColor(moved, cv2.COLOR_GRAY2BGR)

        line = StringGeometry(1, "endpoints", ((70, 80), (250, 80)))
        event = TouchEvent(4 / 30, "right", "index", 1, 1, 160, 80, None, None, 0)
        window = EventWindowResult(event, 4, [0, 1, 2, 3], [5, 6], [1], {}, frames, {})
        body = (84, 130, 160, 55)
        full, full_registered = collect_motion_profiles(window, [line], body, {})
        cropped, crop_registered = collect_motion_profiles(window, [line], body, {}, crop_bounds=(45, 45, 282, 199))

        self.assertEqual(full_registered, len(frames))
        self.assertEqual(full_registered, crop_registered)
        full_result = score_motion_profiles(window, full)
        self.assertEqual(full_result, score_motion_profiles(window, cropped))
        self.assertEqual(full_result[1], 1)


class RidgeWidthTests(unittest.TestCase):
    def test_exposure_blur_widens_a_stationary_center_and_translation_does_not(self):
        x = NORMAL_OFFSETS[None, :]
        position = np.linspace(-0.12, 0.12, 7)[:, None]
        visible = np.ones(7, dtype=bool)
        width = 0.60
        resting = 17 * np.exp(-0.5 * ((x - position) / width) ** 2)
        baseline = list(range(5))
        profiles = {f: (91 + 0.30 * x + resting, visible) for f in baseline}
        translation = 17 * np.exp(-0.5 * ((x - position - 0.62) / width) ** 2)
        profiles[5] = (94 + 0.35 * x + translation, visible)
        positions = 0.98 * np.sin(np.arange(32) * (2 * np.pi / 32))
        blurred = 17 * np.mean(np.exp(-0.5 * ((x[..., None] - position[..., None] - positions) / width) ** 2), axis=-1)
        profiles[6] = (93 + 0.24 * x + blurred, visible)
        profiles[7] = (93 + 0.24 * x + blurred, np.array([True, True, False, True, True, False, True]))
        measured = ridge_width_changes(profiles, baseline, np.full(7, 2.8))
        shifted = coherent_broadening(*measured[5])
        self.assertTrue(shifted is None or shifted[0] < shifted[1])
        broadened = coherent_broadening(*measured[6])
        self.assertIsNotNone(broadened)
        self.assertGreaterEqual(broadened[0], broadened[1])
        self.assertIsNone(coherent_broadening(*measured[7]))


class ExposureMotionTests(unittest.TestCase):
    def test_separates_vibration_from_translation_and_rejects_occluded_sections(self):
        offsets = NORMAL_OFFSETS[None, :] - np.linspace(-0.12, 0.12, 7)[:, None]
        width = 0.6
        visible = np.ones(7, dtype=bool)
        phases = 2 * np.pi * np.arange(32) / 32
        resting = np.exp(-0.5 * (offsets / width) ** 2)
        translated = np.exp(-0.5 * ((offsets - 0.62) / width) ** 2)
        displaced = offsets[..., None] - 0.25 - np.sin(phases)
        blurred = np.exp(-0.5 * (displaced / width) ** 2).mean(axis=-1)
        baseline = list(range(5))
        background = 90 + 0.3 * NORMAL_OFFSETS
        profiles = {frame: (background + 17 * resting, visible) for frame in baseline}
        profiles[5] = (background + 17 * translated, visible)
        profiles[6] = (background + 17 * blurred, visible)
        profiles[7] = (background + 17 * blurred, np.array([True, True, False, True, True, False, True]))
        measured = exposure_changes(profiles, baseline, np.full(7, 2.8))
        self.assertIsNone(coherent_exposure(*measured[5]))
        amplitude, evidence, _ = coherent_exposure(*measured[6])
        self.assertAlmostEqual(amplitude, 1.0, delta=0.25)
        self.assertGreater(evidence, 1)
        self.assertIsNone(coherent_exposure(*measured[7]))


class LocalStringMotionTests(unittest.TestCase):
    def test_contiguous_motion_is_measured_without_promoting_isolated_motion(self):
        offsets = {frame: np.zeros(11) for frame in range(12)}
        offsets[8][4:8] = [0.58, 0.62, 0.60, 0.61]
        offsets[9][6] = -1.1
        offsets[10][4:7] = [0.83, np.nan, 0.83]
        measurements = local_measurements(offsets, range(8, 12), 8)
        self.assertTrue(measurements[8].coherent)
        self.assertAlmostEqual(measurements[8].displacement, 0.61)
        self.assertFalse(measurements[9].coherent)
        self.assertFalse(measurements[10].coherent)

    def test_retry_recovers_known_subpixel_camera_translation(self):
        width, height = 290, 195
        resting = np.full((height, width), 45, dtype=np.uint8)
        rng = np.random.default_rng(812)
        for x, y in rng.integers((45, 125), (240, 178), size=(90, 2)):
            cv2.circle(resting, (int(x), int(y)), 2, 220, -1)
        truth, frames = {}, {}
        for frame in range(4):
            affine = np.float32([[1, 0, 0.33 * frame], [0, 1, -0.24 * frame]])
            truth[frame] = affine
            frames[frame] = cv2.warpAffine(resting, affine, (width, height))
        anchors = {frame: truth[frame] for frame in (0, 1, 3)}
        recovered = retry_registration(frames, anchors, (34, 116, 220, 67))
        self.assertIn(2, recovered)
        point = np.array([150, 80, 1])
        np.testing.assert_allclose(recovered[2] @ point, truth[2] @ point, atol=0.18)


class JointMotionTests(unittest.TestCase):
    def test_neighbor_intersections_keep_only_the_nearest_segment_on_each_side(self):
        strings = [StringGeometry(sid, "endpoints", ((5, y), (20, y)))
                   for sid, y in enumerate((6, 10, 13, 16), start=1)]
        centers = np.array([[12., 10.], [22., 10.]])
        normals = np.array([[0., 1.], [0., 1.]])
        actual = neighbor_offsets(2, centers, normals, strings)
        np.testing.assert_allclose(actual, [[-4, 3], [-np.inf, np.inf]])

    def test_joint_fit_does_not_transfer_neighbor_motion_to_stationary_string(self):
        offsets = np.linspace(-0.16, 0.16, 7)[:, None]
        profile_x = NORMAL_OFFSETS - offsets
        profiles = {}
        for frame, movement in enumerate((0, 0, 0, 0, -0.63, 0.66, -0.50)):
            target = 14 * np.exp(-0.5 * (profile_x / 0.85) ** 2)
            neighbor = 23 * np.exp(-0.5 * ((profile_x - 2.8 - movement) / 0.85) ** 2)
            visible = np.array([True, True, True, True, True, False, False])
            profiles[frame] = (78 + target + neighbor + frame + 0.3 * profile_x, visible)
        neighbors = np.column_stack((np.full(7, -np.inf), np.full(7, 2.8)))
        trace = measure_joint_displacement(profiles, [0, 1, 2, 3], [4, 5, 6], np.full(7, 1.34), neighbors)
        self.assertIsNone(trace.onset_frame)
        self.assertLess(trace.peak_px, 0.12)
        self.assertEqual(trace.sections_by_frame[4], 5)


class MultiscalePhaseTests(unittest.TestCase):
    def test_oriented_filters_recover_small_motion_and_reject_a_hidden_section(self):
        normal = NORMAL_OFFSETS[None, :, None]
        along = np.arange(-4, 5)[None, None, :]
        position = np.linspace(-0.12, 0.12, 7)[:, None, None]
        baseline = [0, 1, 2, 3]
        action = [4, 5, 6]
        for polarity in (1, -1):
            profiles, patches = {}, {}
            for frame, shift in enumerate((0, 0, 0, 0, 0.63, -0.54, 0)):
                string = 17 * np.exp(-0.5 * ((normal - position - shift) / 0.64) ** 2)
                neighbor = 13 * np.exp(-0.5 * ((normal - 4) / 0.68) ** 2)
                patch = 97 + polarity * string + neighbor + normal * 0.15 + along * 0.25
                visible = np.array([True, True, True, True, True, True, frame < 4])
                patch[-1] = patch[-1] if visible[-1] else 210
                profiles[frame] = (patch.mean(axis=-1), visible)
                patches[frame] = patch
            trace = measure_multiscale_phase(profiles, baseline, action, np.full(7, 1.92), patches)
            self.assertEqual(trace.onset_frame, 4)
            self.assertEqual(trace.sections_by_frame[4], 6)
            self.assertAlmostEqual(trace.displacement_px[4], 0.63, delta=0.10)
            self.assertAlmostEqual(trace.displacement_px[5], -0.54, delta=0.10)


class LocalPhaseTests(unittest.TestCase):
    def test_phase_measures_signed_subpixel_motion_with_an_adjacent_ridge(self):
        x = NORMAL_OFFSETS
        sections = np.linspace(-0.3, 0.3, 7)[:, None]
        shifts = [0, 0, 0, 0, 0.64, -0.68, 0.45]
        for polarity in (1, -1):
            with self.subTest(polarity=polarity):
                profiles = {}
                for frame, shift in enumerate(shifts):
                    ridge = polarity * 12 * np.exp(-0.5 * ((x - sections - shift) / 0.56) ** 2)
                    neighbor = 25 * np.exp(-0.5 * ((x - 3.9) / 0.52) ** 2)
                    profile = 105 + 2 * frame + frame * 0.3 * x + ridge + neighbor
                    visible = np.array([True, True, True, True, True, False, False])
                    profiles[frame] = (profile, visible)

                trace = measure_phase_displacement(profiles, [0, 1, 2, 3], [4, 5, 6], np.full(7, 1.85))

                self.assertEqual(trace.onset_frame, 4)
                self.assertEqual(trace.sections_by_frame[4], 5)
                np.testing.assert_allclose([trace.displacement_px[f] for f in (4, 5, 6)], shifts[4:], atol=0.17)

    def test_brightness_ramp_and_occluded_sections_do_not_trigger_motion(self):
        x = NORMAL_OFFSETS
        stable = np.tile(80 + 12 * np.exp(-0.5 * (x / 0.55) ** 2), (7, 1))
        profiles = {frame: (stable + 2 * frame + 0.5 * frame * x, np.ones(7, dtype=bool))
                    for frame in range(8)}
        profiles[6] = (stable, np.array([True, True, False, False, False, False, False]))
        trace = measure_phase_displacement(profiles, [0, 1, 2, 3], [4, 5, 6, 7], np.full(7, 3))

        self.assertIsNotNone(trace.threshold_px)
        self.assertIsNone(trace.onset_frame)
        self.assertNotIn(6, trace.displacement_px)
        self.assertLess(trace.peak_px, 0.02)


class TemplateMotionTests(unittest.TestCase):
    def test_matches_the_full_profile_with_changes_in_brightness_and_contrast(self):
        x = NORMAL_OFFSETS
        offsets = np.linspace(-0.25, 0.25, 7)[:, None]
        shifts = (0, 0, 0, 0, 0.66, -0.63, 0.47)
        profiles = {}
        for frame, shift in enumerate(shifts):
            ridge = 14 * np.exp(-0.5 * ((x - offsets - shift) / 0.58) ** 2)
            neighbor = 22 * np.exp(-0.5 * ((x - 3.7) / 0.55) ** 2)
            values = 91 + 2 * frame + (0.9 + 0.035 * frame) * (ridge + neighbor)
            profiles[frame] = (values, np.ones(7, dtype=bool))

        trace = measure_template_displacement(profiles, [0, 1, 2, 3], [4, 5, 6], np.full(7, 1.8))

        self.assertEqual(trace.onset_frame, 4)
        np.testing.assert_allclose([trace.displacement_px[f] for f in (4, 5, 6)], shifts[4:], atol=0.09)

    def test_does_not_reassign_a_hidden_string_to_its_neighbor(self):
        x = NORMAL_OFFSETS
        string = 12 * np.exp(-0.5 * (x / 0.55) ** 2)
        neighbor = 25 * np.exp(-0.5 * ((x - 3.0) / 0.53) ** 2)
        profiles = {
            frame: (np.tile(95 + neighbor + (string if frame < 4 else 0), (7, 1)),
                    np.ones(7, dtype=bool))
            for frame in range(8)
        }

        trace = measure_template_displacement(profiles, [0, 1, 2, 3], [4, 5, 6, 7], np.full(7, 1.45))

        self.assertTrue(trace.displacement_px)
        self.assertFalse(set(trace.displacement_px).intersection(range(4, 8)))
        self.assertIsNone(trace.onset_frame)


class StegerMotionTests(unittest.TestCase):
    def test_recovers_fractional_shifts_in_bright_and_dark_ridges(self):
        x = NORMAL_OFFSETS
        centers = np.linspace(-0.21, 0.21, 7)[:, None]
        shifts = (0, 0, 0, 0, 0.59, -0.71, 0.48)
        for polarity in (1, -1):
            with self.subTest(polarity=polarity):
                profiles = {}
                for frame, shift in enumerate(shifts):
                    ridge = polarity * 13 * np.exp(-0.5 * ((x - centers - shift) / 0.58) ** 2)
                    neighbor = 24 * np.exp(-0.5 * ((x - 3.8) / 0.52) ** 2)
                    profiles[frame] = (95 + 1.3 * frame + ridge + neighbor, np.ones(7, dtype=bool))
                trace = measure_steger_displacement(profiles, [0, 1, 2, 3], [4, 5, 6], np.full(7, 1.8))
                self.assertEqual(trace.onset_frame, 4)
                np.testing.assert_allclose([trace.displacement_px[f] for f in (4, 5, 6)], shifts[4:], atol=0.10)

    def test_does_not_follow_a_brightness_edge_when_the_ridge_disappears(self):
        x = NORMAL_OFFSETS
        ridge = 14 * np.exp(-0.5 * (x / 0.60) ** 2)
        edge = 35 * (x > 0.25)
        profiles = {frame: (np.tile(90 + (ridge if frame < 4 else edge), (7, 1)), np.ones(7, dtype=bool))
                    for frame in range(8)}
        trace = measure_steger_displacement(profiles, [0, 1, 2, 3], [4, 5, 6, 7], np.full(7, 2.0))
        self.assertIn(3, trace.displacement_px)
        self.assertFalse(set(trace.displacement_px).intersection(range(4, 8)))
        self.assertIsNone(trace.onset_frame)
