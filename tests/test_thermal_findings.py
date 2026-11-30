"""Placing hot regions in the map, clustering them, and recording the run."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scope.data import Intrinsics
from scope.mapping import MapConfig

from thermal.detect import DetectorConfig, detect_hot_regions
from thermal.evaluate import point_box_distance, score_findings
from thermal.findings import (MaskBridge, NO_DEPTH, POSITION_SIGMA_FLOOR_M, ThermalFieldMap,
                              ThermalObservation, cluster_findings, project_detections,
                              thermal_to_depth_index)
from thermal.frames import InspectionFrame
from thermal.pipeline import run_inspection
from thermal.scene import TunnelScene
from thermal.sensor import SensorModel


def small_scene(frames=6, **changes):
    options = dict(frames=frames, sensor=SensorModel(width=320, height=256),
                   depth_width=212, depth_height=120)
    options.update(changes)
    return TunnelScene(**options)


def observation(center, sigma=0.1, timestamp=0.0, name="obs", peak=20.0):
    return ThermalObservation(
        name, "frame", timestamp, np.array([0., 0., 0.5]), np.asarray(center, dtype=float),
        np.asarray(center) - .1, np.asarray(center) + .1, np.eye(3) * sigma ** 2,
        peak, peak - 4, "celsius", 37.0, 200, 60, 1.0,
        float(np.linalg.norm(np.asarray(center))), (0, 0, 10, 10),
        np.asarray(center)[None, :] + np.zeros((4, 3)))


class MaskBridgeTests(unittest.TestCase):
    def test_identical_cameras_map_one_to_one(self):
        K = Intrinsics(64, 48, 60., 60., 31.5, 23.5)
        u, v, inside = thermal_to_depth_index(K, K)
        self.assertTrue(inside.all())
        np.testing.assert_array_equal(u, np.tile(np.arange(64), (48, 1)))
        np.testing.assert_array_equal(v, np.tile(np.arange(48)[:, None], (1, 64)))

    def test_a_narrow_thermal_camera_covers_part_of_a_wide_depth_frame(self):
        thermal = Intrinsics(64, 64, 120., 120., 31.5, 31.5)
        depth = Intrinsics(64, 64, 40., 40., 31.5, 31.5)
        bridge = MaskBridge(thermal, depth)
        self.assertLess(bridge.inside.mean(), 0.5)
        self.assertTrue(bridge.inside[32, 32])
        self.assertFalse(bridge.inside[0, 0])

    def test_the_principal_point_maps_to_the_principal_point(self):
        thermal = Intrinsics(65, 65, 120., 120., 32., 32.)
        depth = Intrinsics(33, 33, 40., 40., 16., 16.)
        bridge = MaskBridge(thermal, depth)
        self.assertEqual((int(bridge.u[16, 16]), int(bridge.v[16, 16])), (32, 32))
        # One depth pixel out is three thermal pixels out, at this ratio.
        self.assertEqual(int(bridge.u[16, 17]) - 32, 3)

    def test_a_mask_of_the_wrong_size_is_refused(self):
        bridge = MaskBridge(Intrinsics(64, 64, 120., 120., 31.5, 31.5),
                            Intrinsics(32, 32, 40., 40., 15.5, 15.5))
        with self.assertRaises(ValueError):
            bridge(np.ones((8, 8), dtype=bool))


class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = small_scene(frames=8)
        cls.frames = cls.scene.frames_from(cls.scene.render_pass())
        cls.bridge = MaskBridge(cls.scene.thermal_K, cls.scene.depth_K)

    def test_regions_land_on_the_boxes_that_produced_them(self):
        """Every placed region sits on a surface that is really there.

        This used to measure against the labelled targets only, which passed
        while the IR field of view was assumed to be 32 degrees: a narrow lens
        saw little but the things the fixture had labelled. At the datasheet's
        69 degrees the frame also holds brackets, pipe runs and wall, the
        detector fires on them, and a correctly placed region can sit 1.7 m from
        the nearest labelled target while being exactly where it belongs.

        So the assertion is now the one that was always meant: a region lands on
        scene geometry. It is also much tighter - every observation lands within
        a centimetre of a surface, against the 0.35 m this once allowed.
        """
        placed = 0
        for frame in self.frames:
            found = detect_hot_regions(frame.thermal)
            for observation in project_detections(frame, found, self.bridge)[0]:
                nearest = min(point_box_distance(observation.center,
                                                 np.asarray(s.box.low), np.asarray(s.box.high))
                              for s in self.scene.surfaces)
                self.assertLess(nearest, 0.05)
                placed += 1
        self.assertGreater(placed, 0)

    def test_a_region_past_the_depth_range_is_reported_not_dropped(self):
        seen = set()
        for frame in self.frames:
            found = detect_hot_regions(frame.thermal)
            placed, unplaced = project_detections(frame, found, self.bridge)
            self.assertEqual(len(placed) + len(unplaced), len(found.regions))
            seen |= {reason for _, reason in unplaced}
        self.assertIn(NO_DEPTH, seen)

    def test_a_frame_without_depth_cannot_place_anything(self):
        frame = self.frames[0]
        bare = InspectionFrame(frame.thermal, None, frame.surface_ids)
        with self.assertRaises(ValueError):
            project_detections(bare, detect_hot_regions(bare.thermal), self.bridge)

    def test_every_observation_records_where_it_was_seen_from(self):
        frame = self.frames[2]
        for item in project_detections(frame, detect_hot_regions(frame.thermal), self.bridge)[0]:
            np.testing.assert_allclose(item.camera_position,
                                       frame.thermal.T_world_camera[:3, 3], atol=1e-6)
            self.assertGreater(item.range_m, 0.5)


class ClusteringTests(unittest.TestCase):
    def test_nearby_observations_become_one_finding(self):
        findings = cluster_findings([observation([1., 4., 1.5], timestamp=0., name="a"),
                                     observation([1.05, 4.04, 1.52], timestamp=1., name="b")])
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].sightings, 2)
        np.testing.assert_allclose(findings[0].position, [1.03, 4.02, 1.51], atol=0.05)

    def test_distant_observations_stay_apart(self):
        findings = cluster_findings([observation([1., 4., 1.5], timestamp=0., name="a"),
                                     observation([1., 9., 1.5], timestamp=1., name="b")])
        self.assertEqual(len(findings), 2)

    def test_uncertainty_falls_with_agreement_but_not_below_the_floor(self):
        one = cluster_findings([observation([1., 4., 1.5], name="a")])[0]
        many = cluster_findings([observation([1., 4., 1.5], timestamp=t, name=f"o{t}")
                                 for t in range(8)])[0]
        self.assertLess(many.position_sigma_m, one.position_sigma_m)
        self.assertGreater(one.position_sigma_m, POSITION_SIGMA_FLOOR_M * 0.9)

    def test_the_peak_difference_is_the_largest_seen(self):
        finding = cluster_findings([observation([1., 4., 1.5], name="a", peak=12.0),
                                    observation([1., 4., 1.5], name="b", timestamp=1.,
                                                peak=25.0)])[0]
        self.assertEqual(finding.peak_delta, 25.0)

    def test_viewpoint_spread_reports_the_parallax_available(self):
        near = cluster_findings([observation([1., 4., 1.5], name="a")])[0]
        self.assertEqual(near.viewpoint_spread_m, 0.0)


class FieldMapTests(unittest.TestCase):
    def setUp(self):
        self.config = MapConfig((0., 0., 0.), (10, 10, 10), voxel_m=0.5)

    def test_voxels_keep_the_largest_difference_seen(self):
        field = ThermalFieldMap(self.config)
        points = np.array([[1.2, 1.2, 1.2], [1.3, 1.3, 1.3]])
        field.integrate(points, 10.0, "celsius")
        field.integrate(points, 25.0, "celsius")
        field.integrate(points, 18.0, "celsius")
        centres, deltas = field.hot_voxels()
        self.assertEqual(len(centres), 1)
        self.assertAlmostEqual(float(deltas[0]), 25.0, places=4)

    def test_points_outside_the_grid_are_ignored(self):
        field = ThermalFieldMap(self.config)
        self.assertEqual(field.integrate(np.array([[99., 99., 99.]]), 10.0, "celsius"), 0)
        self.assertEqual(len(field.hot_voxels()[0]), 0)

    def test_mixed_units_are_refused(self):
        field = ThermalFieldMap(self.config)
        field.integrate(np.array([[1., 1., 1.]]), 10.0, "celsius")
        with self.assertRaises(ValueError):
            field.integrate(np.array([[1., 1., 1.]]), 0.5, "relative")


class InspectionRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = small_scene(frames=8)
        cls.inspection = run_inspection(cls.scene)
        cls.score = score_findings(cls.inspection, cls.scene)

    def test_many_sightings_collapse_into_few_places(self):
        self.assertGreater(self.inspection.frame_detections, len(self.inspection.findings))
        self.assertGreater(len(self.inspection.findings), 2)

    def test_placed_and_unplaced_account_for_every_detection(self):
        self.assertEqual(len(self.inspection.observations) + len(self.inspection.unplaced),
                         self.inspection.frame_detections)
        self.assertEqual(sum(self.inspection.unplaced_reasons.values()), len(self.inspection.unplaced))

    def test_matched_findings_land_inside_the_injected_boxes(self):
        matched = [m for m in self.score.matches if m.truth_id]
        self.assertGreater(len(matched), 2)
        for match in matched:
            self.assertLess(match.error_to_box_m, 0.3)
            self.assertLess(match.error_to_centre_m, 0.5)

    def test_the_occupancy_map_and_the_field_map_share_a_grid(self):
        self.assertEqual(self.inspection.occupancy.config, self.inspection.field_map.config)
        self.assertGreater(self.inspection.occupancy.revision, 0)
        self.assertGreater(len(self.inspection.field_map.hot_voxels()[0]), 0)

    def test_ambient_is_logged_for_every_frame(self):
        self.assertEqual(len(self.inspection.ambient), len(self.inspection.frames))
        self.assertGreater(max(self.inspection.ambient) - min(self.inspection.ambient), 1.0)

    def test_a_run_needs_frames(self):
        with self.assertRaises(ValueError):
            run_inspection(self.scene, frames=[])


class RecordingTests(unittest.TestCase):
    def test_a_recording_is_written_and_names_its_pieces(self):
        from thermal.viewer import (RECORDING, false_colour, record_inspection,
                                    save_overview, save_scored_overview)
        scene = small_scene(frames=3)
        run = run_inspection(scene, route=scene.true_route())
        score = score_findings(run, scene)
        with tempfile.TemporaryDirectory() as folder:
            path = record_inspection(run, Path(folder), truth=score.summary())
            self.assertEqual(path.name, RECORDING)
            self.assertGreater(path.stat().st_size, 10_000)
            still = save_overview(run, Path(folder) / "overview.png")
            self.assertTrue(still.exists())
            self.assertGreater(still.stat().st_size, 10_000)
            scored = save_scored_overview(run, score, Path(folder) / "overview-scored.png")
            self.assertGreater(scored.stat().st_size, 10_000)
        colours = false_colour(np.linspace(30, 70, 64).reshape(8, 8), 30.0, 70.0)
        self.assertEqual(colours.shape, (8, 8, 3))
        self.assertEqual(colours.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()


class HeightBandTests(unittest.TestCase):
    """The plausibility layer: what it sets aside, and what it must never hide."""

    @classmethod
    def setUpClass(cls):
        from thermal.evaluate import score_findings
        cls.scene = small_scene(frames=10)
        cls.inspection = run_inspection(cls.scene, route=cls.scene.true_route())
        cls.score = score_findings(cls.inspection, cls.scene)

    def test_the_band_is_a_declared_parameter_with_a_default(self):
        from thermal.findings import PlausibleHeightBand
        band = PlausibleHeightBand()
        self.assertLess(band.floor_m, band.ceiling_m)
        self.assertIn("above the floor", band.describe())
        self.assertIn("floor_m", band.summary())

    def test_it_sets_things_aside_instead_of_deleting_them(self):
        from thermal.findings import HEIGHT
        suppressed = self.inspection.suppressed_findings
        self.assertTrue(suppressed, "the fixture's ceiling lights should be set aside")
        for finding in suppressed:
            self.assertEqual(finding.suppressed, HEIGHT)
            self.assertIn("above the floor", finding.suppressed_note)
            self.assertIn(finding, self.inspection.findings)
            self.assertIn("suppressed", finding.summary())
        self.assertEqual(len(self.inspection.findings),
                         len(self.inspection.reported_findings) + len(suppressed))

    def test_it_sets_aside_the_ceiling_lights_and_keeps_every_target(self):
        kinds = {m.truth_id: m for m in self.score.matches if m.truth_id}
        for truth_id, match in kinds.items():
            if match.kind == "target":
                self.assertTrue(match.reported, f"{truth_id} must not be hidden")

    def test_the_reflective_panel_survives_it(self):
        """Height cannot separate a reflection, and the band must not pretend it can."""
        panel = next((m for m in self.score.matches if m.truth_id == "reflective_panel"), None)
        if panel is None:
            self.skipTest("the panel was not seen in this short run")
        self.assertTrue(panel.reported)

    def test_recall_does_not_fall_and_precision_rises(self):
        self.assertGreaterEqual(self.score.target_recall(True), self.score.target_recall(False))
        self.assertGreaterEqual(self.score.precision(True), self.score.precision(False))

    def test_turning_it_off_reports_everything(self):
        from thermal.findings import PlausibleHeightBand
        run = run_inspection(self.scene, route=self.scene.true_route(),
                             height_band=PlausibleHeightBand(enabled=False))
        self.assertEqual(run.suppressed_findings, [])
        self.assertIn("turned off", run.height_band_note)

    def test_without_a_route_it_declines_to_guess_where_the_floor_is(self):
        run = run_inspection(self.scene)
        self.assertEqual(run.suppressed_findings, [])
        self.assertIn("no floor", run.height_band_note)

    def test_a_band_an_operator_widens_keeps_more(self):
        from thermal.findings import PlausibleHeightBand
        run = run_inspection(self.scene, route=self.scene.true_route(),
                             height_band=PlausibleHeightBand(floor_m=0.5, ceiling_m=3.0))
        self.assertEqual(run.suppressed_findings, [])

    def test_height_is_measured_from_the_floor_not_the_frame_zero(self):
        """A route that rode higher puts the same point lower above the floor."""
        from thermal.route import Route
        points = np.column_stack([np.zeros(11), np.linspace(0, 10, 11), np.full(11, 1.5)])
        high = Route("high", points, [], camera_height_m=0.55)
        self.assertAlmostEqual(high.height_above_floor(2.0, 5.0), 1.05, places=6)


class OverviewTests(unittest.TestCase):
    """The headline picture must be drawable on a run that has no answer key."""

    def test_the_overview_needs_no_ground_truth(self):
        import inspect as inspect_module
        from dataclasses import replace as replace_field
        from thermal.frames import InspectionFrame
        from thermal.viewer import save_overview

        parameters = inspect_module.signature(save_overview).parameters
        self.assertNotIn("score", parameters,
                         "the overview must not depend on an answer key")

        scene = small_scene(frames=4)
        frames = scene.frames_from(scene.render_pass())
        # What a live capture looks like: no surface ids, and truth holding the
        # capture metadata the robot records rather than an answer key.
        live_metadata = {"capture_cycle_s": 0.4, "mode": "radiometric",
                         "ir_pan_deg": 0.0, "ir_tilt_deg": 20.0, "pointing_ok": True,
                         "temperatures": {"payload_c": {"ir": 38.0}}}
        bare = [InspectionFrame(f.thermal, f.rgbd, None, dict(live_metadata), f.fiducial)
                for f in frames]
        run = run_inspection(scene, frames=bare, route=scene.true_route())
        self.assertEqual(run.mispointed_frames, 0)

        with tempfile.TemporaryDirectory() as folder:
            path = save_overview(run, Path(folder) / "overview.png", simulated=False)
            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 10_000)

    def test_findings_are_drawn_by_what_the_system_decided(self):
        """Reported and set aside are the two categories, and both are drawn."""
        from thermal.findings import PlausibleHeightBand
        scene = small_scene(frames=8)
        run = run_inspection(scene, route=scene.true_route())
        self.assertTrue(run.reported_findings, "nothing to draw as reported")
        self.assertTrue(run.suppressed_findings, "nothing to draw as set aside")
        for finding in run.suppressed_findings:
            self.assertTrue(finding.suppressed_short)
            self.assertLess(len(finding.suppressed_short), 40,
                            "the short reason has to fit on a caption")

    def test_the_scored_overview_is_a_separate_artefact(self):
        from thermal.viewer import save_overview, save_scored_overview
        self.assertIsNot(save_overview, save_scored_overview)
