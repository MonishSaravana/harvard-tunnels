"""The stored calibration, and what it is honest about.

Three things about this payload are assumed rather than measured. This file
exists so that when a session learns one of them, the answer survives, and so
that the record says which kind of fact each answer is — a payload's own
measurement and a person's judgement at one distance are not interchangeable,
and the wording is checked here rather than left to drift.
"""

from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from thermal.calibration import (FROM_EYE, FROM_NOTHING, FROM_PAYLOAD, StoredCalibration,
                                 describe_payload_geometry, from_payload_geometry)


class EmptyStateTests(unittest.TestCase):
    def test_nothing_stored_is_the_starting_point_not_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            stored = StoredCalibration.load(Path(directory))
            self.assertFalse(stored.has_pointing)
            self.assertFalse(stored.has_overlay)
            self.assertFalse(stored.has_temperature)
            self.assertEqual(stored.overlay_offset, (0.0, 0.0))

    def test_the_empty_state_still_explains_itself(self):
        """A wizard nobody has run yet must still say where things stand."""
        lines = StoredCalibration().summary()
        self.assertEqual(len(lines), 3)
        self.assertTrue(all(line and line[0].isupper() for line in lines))
        joined = " ".join(lines).lower()
        self.assertIn("not been recorded", joined)
        self.assertIn("not aligned", joined)


class RoundTripTests(unittest.TestCase):
    def test_what_was_learned_survives(self):
        with tempfile.TemporaryDirectory() as directory:
            StoredCalibration(expected_pan_deg=12.0, expected_tilt_deg=-20.0,
                              overlay_dx_px=-4.0, overlay_dy_px=2.5,
                              overlay_source=FROM_EYE, aligned_at_m=4.0,
                              temperature_offset_c=1.8, reference_c=36.6
                              ).save(Path(directory))
            back = StoredCalibration.load(Path(directory))
            self.assertEqual(back.expected_pan_deg, 12.0)
            self.assertEqual(back.overlay_offset, (-4.0, 2.5))
            self.assertEqual(back.overlay_source, FROM_EYE)
            self.assertEqual(back.aligned_at_m, 4.0)
            self.assertEqual(back.temperature_offset_c, 1.8)

    def test_saving_records_when(self):
        with tempfile.TemporaryDirectory() as directory:
            path = StoredCalibration(overlay_source=FROM_PAYLOAD).save(Path(directory))
            self.assertTrue(json.loads(path.read_text())["when"])

    def test_a_corrupt_file_is_treated_as_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "calibration.json").write_text("{ not json")
            self.assertFalse(StoredCalibration.load(Path(directory)).has_overlay)

    def test_a_file_that_is_not_an_object_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "calibration.json").write_text("[1, 2]")
            self.assertFalse(StoredCalibration.load(Path(directory)).has_overlay)

    def test_an_absurd_stored_nudge_is_clamped_not_obeyed(self):
        """A stored file is input too. A hand-edited nudge must not blank the view."""
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "calibration.json").write_text(
                json.dumps({"overlay_dx_px": 99999, "overlay_dy_px": -99999,
                            "overlay_source": FROM_EYE}))
            back = StoredCalibration.load(Path(directory))
            self.assertEqual(back.overlay_offset, (512.0, -512.0))

    def test_an_unknown_source_falls_back_to_none(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "calibration.json").write_text(
                json.dumps({"overlay_source": "measured_by_magic", "overlay_dx_px": 3}))
            self.assertEqual(StoredCalibration.load(Path(directory)).overlay_source,
                             FROM_NOTHING)

    def test_a_nan_does_not_survive_the_read(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "calibration.json").write_text(
                '{"expected_pan_deg": NaN, "overlay_source": "aligned_by_eye"}')
            self.assertIsNone(StoredCalibration.load(Path(directory)).expected_pan_deg)


class HonestyTests(unittest.TestCase):
    """The wording is the point. These assertions are about what is claimed."""

    def test_an_alignment_by_eye_does_not_claim_to_be_a_measurement(self):
        note = StoredCalibration(overlay_source=FROM_EYE, aligned_at_m=4.0).overlay_note()
        self.assertIn("by eye", note)
        self.assertIn("not a measurement", note)
        self.assertIn("4 m", note)

    def test_an_alignment_by_eye_says_it_degrades_with_distance(self):
        """The one thing an operator must know before trusting it up close."""
        note = StoredCalibration(overlay_source=FROM_EYE, aligned_at_m=4.0).overlay_note()
        self.assertIn("closer", note)

    def test_a_reported_transform_is_described_as_measured(self):
        note = StoredCalibration(overlay_source=FROM_PAYLOAD).overlay_note()
        self.assertIn("measured", note)
        self.assertNotIn("by eye", note)

    def test_no_alignment_says_what_is_wrong_rather_than_nothing(self):
        note = StoredCalibration().overlay_note()
        self.assertIn("one lens", note)

    def test_a_temperature_offset_says_it_changes_no_finding(self):
        """Findings are differences. An absolute offset must not look relevant."""
        lines = " ".join(StoredCalibration(temperature_offset_c=1.8,
                                           reference_c=36.6).summary())
        self.assertIn("changes no finding", lines)

    def test_the_summary_never_shows_a_field_name(self):
        """The operator is never asked to read the file."""
        every = StoredCalibration(expected_pan_deg=1.0, expected_tilt_deg=2.0,
                                  overlay_source=FROM_EYE, aligned_at_m=4.0,
                                  temperature_offset_c=1.0, reference_c=20.0)
        joined = " ".join(every.summary() + [every.overlay_note()])
        for name in every.__dataclass_fields__:
            self.assertNotIn(name, joined)


class PayloadGeometryTests(unittest.TestCase):
    """What the payload reports, read without being believed."""

    def camera(self, **overrides):
        base = {"name": "ir", "base_frame_name": "payload",
                "base_tform_sensor": {"position": {"x": 0.1, "y": 0.0, "z": 0.0}},
                "intrinsics": {"focal_length_px": {"x": 300.0, "y": 300.0}}}
        base.update(overrides)
        return base

    def test_nothing_reported_is_said_plainly(self):
        self.assertIn("did not say", describe_payload_geometry(None))
        self.assertIsNone(from_payload_geometry([]))

    def test_the_thermal_camera_is_picked_out_of_the_list(self):
        found = from_payload_geometry([{"name": "pano"}, self.camera()])
        self.assertIsNotNone(found)
        self.assertTrue(found["has_position"])
        self.assertTrue(found["has_focal_length"])

    def test_a_full_report_is_offered_not_applied(self):
        """A wrong extrinsic applied confidently is worse than a known-absent one."""
        said = describe_payload_geometry(from_payload_geometry([self.camera()]))
        self.assertIn("offered rather than applied", said)

    def test_a_position_without_a_lens_still_helps_the_overlay(self):
        found = from_payload_geometry([self.camera(intrinsics=None)])
        self.assertTrue(found["has_position"])
        self.assertIn("position is the part the overlay needs",
                      describe_payload_geometry(found))

    def test_a_lens_without_a_position_does_not(self):
        found = from_payload_geometry([self.camera(base_tform_sensor=None)])
        self.assertFalse(found["has_position"])
        self.assertIn("by eye", describe_payload_geometry(found))

    def test_an_empty_report_says_so_rather_than_implying_success(self):
        found = from_payload_geometry([self.camera(base_tform_sensor=None,
                                                   intrinsics=None)])
        self.assertIn("neither", describe_payload_geometry(found))


class OverlayOffsetTests(unittest.TestCase):
    """The nudge has to actually move the image, or the wizard is theatre."""

    def frames(self):
        from scope.data import Intrinsics
        thermal = np.zeros((48, 64), dtype=float)
        thermal[20:28, 28:36] = 50.0           # a hot square in the middle
        rgb = np.full((96, 128, 3), 120, dtype=np.uint8)
        t_k = Intrinsics(64, 48, 60.0, 60.0, 31.5, 23.5)
        v_k = Intrinsics(128, 96, 120.0, 120.0, 63.5, 47.5)
        return thermal, t_k, rgb, v_k

    def test_no_offset_leaves_the_image_where_it_was(self):
        from thermal.viewer import thermal_over_visual
        thermal, t_k, rgb, v_k = self.frames()
        a, _ = thermal_over_visual(thermal, t_k, rgb, v_k, low=0.0, high=50.0)
        b, _ = thermal_over_visual(thermal, t_k, rgb, v_k, low=0.0, high=50.0,
                                   offset_px=(0.0, 0.0))
        self.assertTrue(np.array_equal(a, b))

    def test_an_offset_moves_the_hot_patch(self):
        from thermal.viewer import thermal_over_visual
        thermal, t_k, rgb, v_k = self.frames()
        def centre_of_hot(image):
            # Brightest overall, rather than reddest: inferno's hot end is pale
            # yellow, so a red threshold finds nothing. Brightness holds
            # whatever colour map the viewer uses.
            brightness = image.astype(float).sum(axis=2)
            rows, cols = np.nonzero(brightness >= np.percentile(brightness, 99))
            return (rows.mean(), cols.mean()) if len(rows) else (None, None)

        before = centre_of_hot(thermal_over_visual(
            thermal, t_k, rgb, v_k, low=0.0, high=50.0)[0])
        after = centre_of_hot(thermal_over_visual(
            thermal, t_k, rgb, v_k, low=0.0, high=50.0, offset_px=(8.0, 0.0))[0])
        self.assertIsNotNone(before[1])
        self.assertIsNotNone(after[1])
        # Sampling shifts right in thermal space, so the patch moves left on screen.
        self.assertLess(after[1], before[1] - 4)

    def test_the_offset_does_not_change_the_image_size(self):
        from thermal.viewer import thermal_over_visual
        thermal, t_k, rgb, v_k = self.frames()
        shifted, _ = thermal_over_visual(thermal, t_k, rgb, v_k, low=0.0, high=50.0,
                                         offset_px=(6.0, -3.0))
        self.assertEqual(shifted.shape, rgb.shape)


if __name__ == "__main__":
    unittest.main()
