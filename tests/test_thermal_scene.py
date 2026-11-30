"""Synthetic tunnel scenes: grey-body apparent temperature and the sensor model."""

from dataclasses import replace
import subprocess
import sys
import unittest

import numpy as np

from thermal.frames import CELSIUS, RELATIVE, ThermalFrame
from thermal.scene import (BASE_AMBIENT_C, POCKET_CENTER_M, Surface, TunnelScene,
                           ambient_c, flicker_phase, tunnel_surfaces)
from thermal.sensor import SensorModel, colourise
from scope.synthetic import Box


def _box(name="patch"):
    return Box(name, (0., 0., 0.), (1., 1., 1.), (10, 10, 10))


class ApparentTemperatureTests(unittest.TestCase):
    def test_a_blackbody_reads_its_own_temperature(self):
        surface = Surface(_box(), 80.0, emissivity=1.0, tracks_ambient=False)
        self.assertAlmostEqual(float(surface.apparent_c(37.0, 0.0)), 80.0, places=6)

    def test_low_emissivity_reads_between_surface_and_reflected(self):
        surface = Surface(_box(), 96.0, emissivity=0.35, tracks_ambient=False)
        apparent = float(surface.apparent_c(37.5, 0.0))
        self.assertLess(apparent, 70.0)
        self.assertGreater(apparent, 37.5)
        # The whole point of the fixture: 96 C of bare steel reads like 60-odd.
        self.assertLess(apparent, 96.0 - 30.0)

    def test_a_reflective_surface_at_ambient_reads_hot(self):
        panel = Surface(_box(), 37.2, emissivity=0.08, reflected_c=58.0)
        apparent = float(panel.apparent_c(37.2, 0.0))
        self.assertGreater(apparent - 37.2, 15.0)

    def test_surfaces_that_track_ambient_move_with_the_pocket(self):
        wall = Surface(_box(), 37.4, emissivity=0.93)
        cool = float(wall.apparent_c(BASE_AMBIENT_C, 0.0))
        warm = float(wall.apparent_c(BASE_AMBIENT_C + 7.0, 0.0))
        self.assertAlmostEqual(warm - cool, 7.0, delta=0.2)
        leak = Surface(_box(), 68.0, emissivity=0.97, tracks_ambient=False)
        self.assertAlmostEqual(float(leak.apparent_c(BASE_AMBIENT_C, 0.0)),
                               float(leak.apparent_c(BASE_AMBIENT_C + 7.0, 0.0)), delta=0.3)

    def test_flicker_moves_with_time(self):
        plume = Surface(_box(), 68.0, flicker_c=6.0, flicker_hz=1.0, tracks_ambient=False)
        samples = [float(plume.apparent_c(37.0, t)) for t in np.linspace(0, 1, 9)]
        self.assertGreater(max(samples) - min(samples), 5.0)

    def test_emissivity_is_bounded(self):
        with self.assertRaises(ValueError):
            Surface(_box(), 40.0, emissivity=0.0)
        with self.assertRaises(ValueError):
            Surface(_box(), 40.0, kind="unknown")

    def test_the_hot_pocket_is_the_warmest_part_of_the_route(self):
        y = np.linspace(0, 24, 200)
        profile = ambient_c(y)
        self.assertAlmostEqual(float(y[profile.argmax()]), POCKET_CENTER_M, delta=1.0)
        self.assertGreater(profile.max() - profile[0], 5.0)


class SensorModelTests(unittest.TestCase):
    def test_bias_is_inside_the_published_accuracy_and_stable_within_a_run(self):
        sensor = SensorModel(width=32, height=24)
        self.assertLessEqual(abs(sensor.bias_c), sensor.accuracy_c)
        self.assertEqual(sensor.bias_c, sensor.bias_c)
        self.assertNotAlmostEqual(sensor.bias_c, replace(sensor, seed=7).bias_c, places=3)

    def test_drift_is_bounded_and_moves(self):
        sensor = SensorModel(width=32, height=24)
        samples = [sensor.drift_at(t) for t in np.linspace(0, 200, 60)]
        self.assertLessEqual(max(np.abs(samples)), sensor.drift_c + 1e-9)
        self.assertGreater(max(samples) - min(samples), sensor.drift_c)

    def test_errors_can_be_turned_off(self):
        clean = SensorModel(width=32, height=24, accuracy_c=0., drift_c=0.,
                            nonuniformity_c=0., noise_c=0., quantisation_c=0.)
        scene = np.full((24, 32), 41.0)
        values, units = clean.measure(scene, 3.0, 1)
        self.assertEqual(units, CELSIUS)
        np.testing.assert_allclose(values, scene, atol=1e-5)

    def test_offsets_are_common_mode_across_the_frame(self):
        sensor = SensorModel(width=32, height=24, noise_c=0., nonuniformity_c=0.,
                             quantisation_c=0.)
        scene = np.linspace(30, 60, 24 * 32).reshape(24, 32)
        early, _ = sensor.measure(scene, 0.0, 0)
        late, _ = sensor.measure(scene, 31.0, 7)
        difference = late - early
        self.assertGreater(abs(float(difference.mean())), 0.5)
        self.assertLess(float(difference.std()), 1e-4)   # float32 output rounding only

    def test_colourised_output_is_relative_and_per_frame(self):
        sensor = SensorModel(width=32, height=24)
        scene = np.linspace(30, 60, 24 * 32).reshape(24, 32)
        values, units = sensor.measure(scene, 0.0, 0, radiometric=False)
        self.assertEqual(units, RELATIVE)
        self.assertGreaterEqual(values.min(), 0.0)
        self.assertLessEqual(values.max(), 1.0)
        # Auto-gain throws the span away: a 3 C spread and a 30 C spread come
        # back looking the same, which is why the degraded mode cannot report C.
        narrow = colourise(np.linspace(40, 43, 24 * 32).reshape(24, 32))
        wide = colourise(scene)
        np.testing.assert_allclose(narrow, wide, atol=0.02)

    def test_a_mismatched_render_is_rejected(self):
        with self.assertRaises(ValueError):
            SensorModel(width=32, height=24).measure(np.zeros((8, 8)), 0.0, 0)


class TunnelSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = TunnelScene(frames=4, sensor=SensorModel(width=96, height=76),
                                depth_width=96, depth_height=72)
        cls.passes = cls.scene.render_pass()

    def test_frames_validate_and_match_the_sensor(self):
        frames = self.scene.frames_from(self.passes)
        self.assertEqual(len(frames), 4)
        for frame in frames:
            frame.validate()
            self.assertEqual(frame.thermal.values.shape, (76, 96))
            self.assertEqual(frame.thermal.units, CELSIUS)
            self.assertEqual(frame.surface_ids.shape, frame.thermal.values.shape)

    def test_rendering_is_deterministic(self):
        again = TunnelScene(frames=4, sensor=SensorModel(width=96, height=76),
                            depth_width=96, depth_height=72).render_pass()
        np.testing.assert_array_equal(again[2].apparent_c, self.passes[2].apparent_c)
        np.testing.assert_array_equal(again[2].surface_ids, self.passes[2].surface_ids)

    def test_one_render_can_be_measured_by_several_sensors(self):
        first = self.scene.measure(self.passes[1])
        second = self.scene.measure(self.passes[1], replace(self.scene.sensor, seed=99))
        self.assertGreater(float(np.abs(first.thermal.values - second.thermal.values).mean()), .5)
        np.testing.assert_array_equal(first.surface_ids, second.surface_ids)

    def test_the_walk_moves_down_the_corridor_and_looks_up(self):
        start, end = self.scene.pose_at(0), self.scene.pose_at(3)
        self.assertLess(start[1, 3], end[1, 3])
        forward = self.scene.pose_at(0)[:3, 2]
        self.assertGreater(forward[1], 0.8)
        self.assertGreater(forward[2], 0.1)

    def test_injected_truth_covers_targets_and_distractors(self):
        truth = self.scene.truth_regions()
        self.assertEqual({key for key, item in truth.items() if item["kind"] == "target"},
                         {"bare_lagging_gap", "failed_trap", "leak_plume", "warm_patch"})
        self.assertIn("reflective_panel", truth)
        for key, item in truth.items():
            self.assertGreater(item["apparent_c"] - item["ambient_c"], 5.0,
                               f"{key} is not warm enough to be worth injecting")

    def test_the_lagged_pipe_runs_stay_under_the_detector_threshold(self):
        ambient = float(ambient_c(4.0))
        for surface in tunnel_surfaces():
            if surface.kind != "background":
                continue
            delta = float(surface.apparent_c(ambient, 0.0)) - ambient
            self.assertLess(delta, 6.0, f"{surface.box.name} would detect as a hot spot")


class ThermalFrameValidationTests(unittest.TestCase):
    def _frame(self, **changes):
        scene = TunnelScene(frames=2, sensor=SensorModel(width=32, height=26),
                            depth_width=32, depth_height=24)
        frame = scene.measure(scene.render_at(0)).thermal
        return replace(frame, **changes)

    def test_a_good_frame_validates(self):
        self._frame().validate()

    def test_unknown_units_are_rejected(self):
        with self.assertRaises(ValueError):
            self._frame(units="fahrenheit").validate()

    def test_wrong_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            self._frame(values=np.zeros((4, 4), dtype=np.float32)).validate()

    def test_a_non_rigid_pose_is_rejected(self):
        bad = np.eye(4)
        bad[:3, :3] *= 2.0
        with self.assertRaises(ValueError):
            self._frame(T_world_camera=bad).validate()

    def test_non_finite_values_are_rejected(self):
        frame = self._frame()
        values = frame.values.copy()
        values[0, 0] = np.nan
        with self.assertRaises(ValueError):
            replace(frame, values=values).validate()

RENDER_A_SMALL_SCENE = """
import numpy as np
from thermal.scene import TunnelScene
from thermal.sensor import SensorModel
scene = TunnelScene(frames=6, sensor=SensorModel(width=64, height=48), render_rgbd=False)
print(repr(float(sum(p.apparent_c.sum() for p in scene.render_pass()))))
"""


class ReproducibilityTests(unittest.TestCase):
    """A seeded run has to give the same numbers in a different process.

    `hash` of a string is salted per process, so a phase taken from it moved the
    rendered frames between runs that asked for the same seed. Only a flickering
    surface was affected, and only by a fraction of a degree, which is exactly
    the kind of drift that is read as a real change when two visits are
    compared. The test spends a subprocess because that is the only place the
    difference showed.
    """

    def _render_in_a_new_process(self) -> float:
        result = subprocess.run([sys.executable, "-c", RENDER_A_SMALL_SCENE],
                                capture_output=True, text=True, check=True)
        return float(result.stdout.strip())

    def test_the_same_scene_renders_the_same_in_another_process(self):
        # Six frames, because the flickering surface is two thirds of the way
        # along and a shorter walk never looks at it.
        here = TunnelScene(frames=6, sensor=SensorModel(width=64, height=48),
                           render_rgbd=False)
        mine = float(sum(p.apparent_c.sum() for p in here.render_pass()))
        self.assertEqual(self._render_in_a_new_process(), mine)

    def test_the_flicker_phase_is_pinned(self):
        """A literal, so swapping the digest back for `hash` fails here first."""
        self.assertAlmostEqual(flicker_phase("leak plume"), 5.7616809, places=6)
        self.assertEqual(flicker_phase("leak plume"), flicker_phase("leak plume"))

    def test_different_surfaces_get_different_phases(self):
        self.assertNotEqual(flicker_phase("leak plume"), flicker_phase("failed trap"))


if __name__ == "__main__":
    unittest.main()
