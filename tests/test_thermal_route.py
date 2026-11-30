"""Route-relative addressing, odometry drift, and what the anchors are worth."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from thermal.evaluate import score_findings, score_route
from thermal.frames import FiducialSighting
from thermal.pipeline import run_inspection
from thermal.route import (Anchor, Route, RoutePosition, RouteTracker, fuse_route_positions,
                           route_from_frames)
from thermal.scene import TunnelScene
from thermal.sensor import SensorModel


def straight_route(length=20.0, height=0.55, anchors=()):
    points = np.column_stack([np.zeros(21), np.linspace(0, length, 21), np.full(21, height)])
    return Route.from_walk("straight", points, list(anchors), camera_height_m=height)


class RouteGeometryTests(unittest.TestCase):
    def test_a_point_beside_the_route_projects_onto_it(self):
        route = straight_route()
        along, lateral = route.project(np.array([1.0, 8.0, 1.5]))
        self.assertAlmostEqual(along, 8.0, places=3)
        self.assertAlmostEqual(lateral, -1.0, places=3)   # +y travel, +x is to the right

    def test_the_side_follows_the_direction_of_travel(self):
        route = straight_route()
        self.assertEqual(route.locate(np.array([-1.0, 5.0, 1.5])).side, "left")
        self.assertEqual(route.locate(np.array([1.0, 5.0, 1.5])).side, "right")
        self.assertEqual(route.locate(np.array([0.05, 5.0, 1.5])).side, "centre")

    def test_an_address_names_the_last_anchor_passed(self):
        route = straight_route(anchors=[("door", np.array([-1.0, 2.0, 1.2])),
                                        ("junction", np.array([1.0, 12.0, 1.2]))])
        address = route.locate(np.array([-0.9, 15.0, 1.8]))
        self.assertEqual(address.anchor, "junction")
        self.assertAlmostEqual(address.from_anchor_m, 3.0, places=2)
        self.assertIn("3.0 m past junction", address.describe())
        self.assertIn("0.9 m to the left", address.describe())

    def test_a_point_before_every_anchor_has_none(self):
        route = straight_route(anchors=[("door", np.array([-1.0, 8.0, 1.2]))])
        self.assertIsNone(route.locate(np.array([0.0, 3.0, 1.2])).anchor)

    def test_a_route_round_trips_through_a_file(self):
        route = straight_route(anchors=[("door", np.array([-1.0, 2.0, 1.2]))])
        with tempfile.TemporaryDirectory() as folder:
            path = route.save(Path(folder) / "route.json")
            loaded = Route.load(path)
        self.assertAlmostEqual(loaded.length_m, route.length_m, places=6)
        self.assertEqual([a.name for a in loaded.anchors], ["door"])
        self.assertAlmostEqual(loaded.anchors[0].along_m, route.anchors[0].along_m, places=6)

    def test_a_route_needs_more_than_one_point(self):
        with self.assertRaises(ValueError):
            Route("short", np.zeros((1, 3)))

    def test_fusing_addresses_takes_the_median(self):
        route = straight_route(anchors=[("door", np.array([-1.0, 2.0, 1.2]))])
        positions = [RoutePosition(9.0, -1.0, 1.8, "door", 7.0),
                     RoutePosition(9.2, -1.1, 1.82, "door", 7.2),
                     RoutePosition(14.0, -1.0, 1.8, "door", 12.0)]   # one bad sighting
        fused = fuse_route_positions(positions, route)
        self.assertAlmostEqual(fused.along_m, 9.2, places=2)
        self.assertEqual(fused.anchor, "door")


class RouteTrackerTests(unittest.TestCase):
    def test_distance_accumulates_from_the_reported_positions(self):
        route = straight_route()
        tracker = RouteTracker(route)
        for y in np.linspace(0, 5, 11):
            tracker.update(np.array([0.0, y, 0.55]))
        self.assertAlmostEqual(tracker.along_m, 5.0, places=3)

    def test_a_fiducial_resets_the_accumulated_distance(self):
        route = straight_route(anchors=[("door", np.array([0.0, 10.0, 1.2]))])
        tracker = RouteTracker(route)
        for y in np.linspace(0, 9.0, 19):            # odometry reports short
            tracker.update(np.array([0.0, y * 0.9, 0.55]))
        drifted = tracker.along_m
        self.assertLess(drifted, 9.0)
        tracker.update(np.array([0.0, 8.2, 0.55]),
                       FiducialSighting(1, "door", np.array([0.0, 1.0, 0.65]), 0.0, 1.0))
        self.assertAlmostEqual(tracker.along_m, 9.0, delta=0.05)
        self.assertEqual(tracker.resets, 1)

    def test_without_anchors_a_sighting_changes_nothing(self):
        route = straight_route(anchors=[("door", np.array([0.0, 10.0, 1.2]))])
        tracker = RouteTracker(route, use_anchors=False)
        tracker.update(np.array([0.0, 0.0, 0.55]))
        tracker.update(np.array([0.0, 5.0, 0.55]),
                       FiducialSighting(1, "door", np.array([0.0, 5.0, 0.65]), 0.0, 5.0))
        self.assertAlmostEqual(tracker.along_m, 5.0, places=3)
        self.assertEqual(tracker.resets, 0)

    def test_what_is_seen_now_is_added_to_where_the_robot_thinks_it_is(self):
        route = straight_route()
        tracker = RouteTracker(route)
        camera = np.array([0.0, 6.0, 0.55])
        tracker.update(np.array([0.0, 0.0, 0.55]))     # a run starts at the route's start
        tracker.update(camera)
        address = tracker.locate(np.array([-0.9, 9.0, 1.8]), camera)
        self.assertAlmostEqual(address.along_m, 9.0, places=2)
        self.assertAlmostEqual(address.lateral_m, 0.9, places=2)
        self.assertAlmostEqual(address.height_m, 1.8, places=2)


class TagHeadingTests(unittest.TestCase):
    """A robot cannot measure its own heading drift, so it measures a tag's.

    The tag has not moved between visits. Whatever change the robot sees in its
    heading is the change in the frame doing the measuring, which is the one
    useful number here.
    """

    def anchored_route(self, recorded_yaw):
        route = straight_route(anchors=[("door", np.array([0.0, 10.0, 1.2]))])
        route.anchors = [Anchor(a.name, a.position_m, a.along_m, 1, recorded_yaw)
                         for a in route.anchors]
        return route

    def test_a_tag_seen_at_a_turned_heading_gives_the_drift(self):
        route = self.anchored_route(0.0)
        tracker = RouteTracker(route)
        tracker.update(np.array([0.0, 9.0, 0.55]),
                       FiducialSighting(1, "door", np.array([0.0, 1.0, 0.65]), 0.0, 1.0,
                                        tag_yaw_rad=np.radians(6.0)))
        self.assertAlmostEqual(tracker.yaw_correction_rad, -np.radians(6.0), places=6)

    def test_the_difference_wraps_rather_than_running_round_the_circle(self):
        route = self.anchored_route(np.radians(179.0))
        tracker = RouteTracker(route)
        tracker.update(np.array([0.0, 9.0, 0.55]),
                       FiducialSighting(1, "door", np.array([0.0, 1.0, 0.65]), 0.0, 1.0,
                                        tag_yaw_rad=np.radians(-179.0)))
        self.assertAlmostEqual(tracker.yaw_correction_rad, -np.radians(2.0), places=6)

    def test_without_a_recorded_heading_the_sighting_s_own_figure_is_used(self):
        route = self.anchored_route(None)
        tracker = RouteTracker(route)
        tracker.update(np.array([0.0, 9.0, 0.55]),
                       FiducialSighting(1, "door", np.array([0.0, 1.0, 0.65]),
                                        np.radians(4.0), 1.0, tag_yaw_rad=np.radians(30.0)))
        self.assertAlmostEqual(tracker.yaw_correction_rad, -np.radians(4.0), places=6)

    def test_a_route_built_from_a_walk_keeps_the_heading_it_measured(self):
        from thermal.frames import ThermalFrame, InspectionFrame
        from scope.data import Intrinsics

        def frame(index, sighting=None):
            pose = np.eye(4)
            pose[1, 3] = index * 1.0
            thermal = ThermalFrame(np.zeros((4, 4), dtype=np.float32), "celsius",
                                   Intrinsics(4, 4, 4.0, 4.0, 1.5, 1.5), pose,
                                   float(index), "stub", f"f{index}")
            return InspectionFrame(thermal, None, None, None, sighting)

        seen = FiducialSighting(7, "door", np.array([0.0, 2.0, 0.6]), 0.0, 2.0,
                                tag_yaw_rad=np.radians(12.0))
        route = route_from_frames("walk", [frame(0), frame(1, seen), frame(2)])
        self.assertAlmostEqual(route.anchors[0].yaw_rad, np.radians(12.0), places=6)
        with tempfile.TemporaryDirectory() as folder:
            path = route.save(Path(folder) / "route.json")
            self.assertAlmostEqual(Route.load(path).anchors[0].yaw_rad,
                                   np.radians(12.0), places=6)


class AnchorNamingTests(unittest.TestCase):
    def test_an_even_split_between_anchors_resolves_the_same_way_every_time(self):
        """Taking the max over a set would depend on iteration order.

        The same run would then address the same finding differently from one
        process to the next, which is not something a report can carry.
        """
        route = straight_route(anchors=[("door", np.array([0.0, 4.0, 1.2])),
                                        ("junction", np.array([0.0, 12.0, 1.2]))])
        positions = [RoutePosition(8.0, 0.0, 1.8, "door", 4.0),
                     RoutePosition(8.1, 0.0, 1.8, "junction", -3.9)]
        self.assertEqual(fuse_route_positions(positions, route).anchor, "door")
        self.assertEqual(fuse_route_positions(list(reversed(positions)), route).anchor,
                         "junction")

    def test_the_anchor_named_most_often_wins_outright(self):
        route = straight_route(anchors=[("door", np.array([0.0, 4.0, 1.2])),
                                        ("junction", np.array([0.0, 12.0, 1.2]))])
        positions = [RoutePosition(8.0, 0.0, 1.8, "junction", -3.9),
                     RoutePosition(8.0, 0.0, 1.8, "door", 4.0),
                     RoutePosition(8.1, 0.0, 1.8, "door", 4.1)]
        self.assertEqual(fuse_route_positions(positions, route).anchor, "door")


class OdometryDriftTests(unittest.TestCase):

    def test_a_clean_scene_reports_what_is_true(self):
        scene = TunnelScene(frames=6, render_rgbd=False)
        for index in range(6):
            np.testing.assert_allclose(scene.reported_pose_at(index),
                                       scene.true_pose_at(index), atol=1e-9)
        self.assertFalse(scene.has_drift)

    def test_drift_grows_with_distance_walked(self):
        scene = TunnelScene(frames=12, render_rgbd=False, odometry_drift_m_per_m=0.02,
                            odometry_yaw_drift_deg_per_m=0.4, odometry_scale_error=-0.03)
        errors = [float(np.linalg.norm(scene.drift_at(i)[0])) for i in range(12)]
        self.assertAlmostEqual(errors[0], 0.0, places=6)
        self.assertGreater(errors[-1], errors[len(errors) // 2])
        self.assertGreater(errors[-1], 0.1)

    def test_a_scale_error_makes_the_odometry_report_short(self):
        scene = TunnelScene(frames=12, render_rgbd=False, odometry_scale_error=-0.05)
        reported = np.array([scene.reported_pose_at(i)[:3, 3] for i in range(12)])
        true = np.array([scene.true_pose_at(i)[:3, 3] for i in range(12)])
        walked = np.linalg.norm(np.diff(true, axis=0), axis=1).sum()
        believed = np.linalg.norm(np.diff(reported, axis=0), axis=1).sum()
        self.assertAlmostEqual(believed / walked, 0.95, places=2)

    def test_the_image_is_rendered_from_where_the_camera_really_is(self):
        """Otherwise the world moves with the robot and drift cancels itself out."""
        scene = TunnelScene(frames=4, render_rgbd=False, odometry_scale_error=-0.05)
        scene_pass = scene.render_at(3)
        np.testing.assert_allclose(scene_pass.T_true, scene.true_pose_at(3), atol=1e-9)
        self.assertGreater(float(np.linalg.norm(
            scene_pass.T_world_camera[:3, 3] - scene_pass.T_true[:3, 3])), 0.05)

    def test_a_tag_is_seen_only_within_range(self):
        scene = TunnelScene(frames=24, render_rgbd=False, fiducial_range_m=2.0)
        sightings = [scene.fiducial_at(i) for i in range(24)]
        seen = [s for s in sightings if s is not None]
        self.assertTrue(seen)
        self.assertLess(len(seen), 24)
        for sighting in seen:
            self.assertLessEqual(sighting.range_m, 2.0)
            self.assertIn(sighting.name, [name for _, name, _ in scene.fiducials])

    def test_a_route_can_be_built_from_the_tags_a_walk_saw(self):
        scene = TunnelScene(frames=10, render_rgbd=False)
        frames = [scene.measure(scene.render_at(i)) for i in range(10)]
        route = route_from_frames("walked", frames)
        self.assertGreater(route.length_m, 5.0)
        self.assertTrue(route.anchors)
        for anchor in route.anchors:
            self.assertIsNotNone(anchor.tag_id)


class AnchorBenefitTests(unittest.TestCase):
    """The claim the stage exists to test, measured rather than asserted."""

    @classmethod
    def setUpClass(cls):
        cls.scene = TunnelScene(frames=14, sensor=SensorModel(width=256, height=204),
                                depth_width=212, depth_height=120,
                                odometry_drift_m_per_m=0.02,
                                odometry_yaw_drift_deg_per_m=0.4,
                                odometry_scale_error=-0.04)
        cls.inspection = run_inspection(cls.scene, route=cls.scene.true_route())
        cls.scored = score_route(cls.inspection, cls.scene,
                                 score_findings(cls.inspection, cls.scene))

    def test_anchors_were_actually_used(self):
        self.assertGreater(self.scored.anchor_resets, 0)
        self.assertGreater(self.scored.odometry_error_m, 0.1)

    def test_an_anchored_address_does_not_care_how_bad_the_odometry_is(self):
        """The claim anchors actually make, tested across drift rather than at one point.

        This used to assert that the anchored error beats the unanchored one in
        this single scenario, and it did while the IR field of view was assumed
        to be 32 degrees. At the datasheet's 69 degrees a target stays in frame
        far longer, so it is fused from viewpoints spread along several metres
        of walk, and that averaging absorbs this fixture's drift on its own:
        both errors land near 0.07 m and the comparison is noise.

        That is not the anchors failing, it is the scenario no longer separating
        them. What anchors do is make the address independent of accumulated
        odometry error, so the honest test is to triple the drift and watch the
        two diverge: anchored stays put, unanchored follows the odometry.
        """
        from thermal.evaluate import score_findings as score
        anchored, loose = [], []
        for scale, yaw in ((-0.04, 0.4), (-0.12, 1.2)):
            scene = TunnelScene(frames=14, sensor=SensorModel(width=256, height=204),
                                depth_width=212, depth_height=120,
                                odometry_drift_m_per_m=0.02,
                                odometry_yaw_drift_deg_per_m=yaw,
                                odometry_scale_error=scale)
            run = run_inspection(scene, route=scene.true_route())
            scored = score_route(run, scene, score(run, scene))
            anchored.append(np.median([m.anchored_error_m for m in scored.matches]))
            loose.append(np.median([m.loose_error_m for m in scored.matches]))

        # Tripling the drift must not move the anchored address.
        self.assertLess(abs(anchored[1] - anchored[0]), 0.05)
        # It must move the unanchored one, and by then anchors clearly win.
        self.assertGreater(loose[1], loose[0] * 1.5)
        self.assertLess(anchored[1], loose[1])
        self.assertLess(max(anchored), 0.35)

    def test_the_unanchored_error_grows_along_the_route(self):
        ordered = sorted(self.scored.matches, key=lambda m: m.truth_along_m)
        early = np.mean([m.loose_error_m for m in ordered[:len(ordered) // 2]])
        late = np.mean([m.loose_error_m for m in ordered[len(ordered) // 2:]])
        self.assertGreater(late, early)

    def test_a_run_without_a_route_cannot_be_scored_against_one(self):
        from thermal.pipeline import inspect_frames
        bare = inspect_frames(self.inspection.frames[:3], "no-route")
        with self.assertRaises(ValueError):
            score_route(bare, self.scene, score_findings(bare, self.scene))


if __name__ == "__main__":
    unittest.main()
