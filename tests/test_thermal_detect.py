"""Hot-spot detection: the background estimate, and what it does and does not survive."""

from dataclasses import replace
import unittest

import numpy as np

from thermal.detect import (DetectorConfig, background_map, detect_absolute,
                            detect_hot_regions, temporal_delta_std)
from thermal.evaluate import score_run
from thermal.frames import CELSIUS, RELATIVE, ThermalFrame
from thermal.scene import TunnelScene
from thermal.sensor import SensorModel
from scope.data import Intrinsics


def make_frame(values, units=CELSIUS, frame_id="test-0000"):
    height, width = values.shape
    K = Intrinsics(width, height, width, width, (width - 1) / 2, (height - 1) / 2)
    return ThermalFrame(values.astype(np.float32), units, K, np.eye(4), 0.0,
                        "SIMULATED", frame_id)


def planted(width=160, height=128, background=37.0, delta=20.0,
            box=(40, 60, 70, 95), gradient=0.0):
    """A flat frame with one hot rectangle. box is (y0, y1, x0, x1)."""
    values = np.full((height, width), background, dtype=np.float64)
    if gradient:
        values += np.linspace(0, gradient, width)[None, :]
    y0, y1, x0, x1 = box
    values[y0:y1, x0:x1] += delta
    return values


class BackgroundEstimateTests(unittest.TestCase):
    def test_a_hot_region_does_not_pull_the_background_the_way_a_mean_does(self):
        values = planted(box=(30, 70, 30, 90), delta=40.0)
        estimate, _ = background_map(values)
        mask = np.zeros(values.shape, dtype=bool)
        mask[30:70, 30:90] = True
        self.assertLess(abs(float(estimate[mask].mean()) - 37.0), 2.0)
        self.assertGreater(float(values.mean()) - 37.0, 4.0)

    def test_the_estimate_follows_a_slow_gradient(self):
        values = planted(delta=0.0, gradient=12.0)
        estimate, _ = background_map(values)
        # The low quantile biases the estimate a little under the true
        # background, which costs precision and buys the rescue below.
        self.assertLess(float(np.abs(estimate - values).max()), 3.0)

    def test_a_tile_filled_by_a_hot_region_borrows_from_its_neighbours(self):
        values = planted(box=(0, 20, 0, 40), delta=30.0)   # one corner tile
        estimate, _ = background_map(values)
        self.assertLess(float(estimate[10, 10]) - 37.0, 8.0)

    def test_a_hot_area_that_fills_the_frame_becomes_the_background(self):
        """A known limit, and the reason ambient is logged separately.

        Nothing inside a uniformly hot frame says it is hot, so a within-frame
        comparison cannot see it. In a tunnel that is the hot pocket: detection
        will not report it, and the ambient series along the route will.
        """
        values = planted(background=67.0, delta=0.0)
        estimate, _ = background_map(values)
        self.assertAlmostEqual(float(estimate[60, 50]), 67.0, delta=0.5)
        self.assertEqual(len(detect_hot_regions(make_frame(values))), 0)


class DetectorTests(unittest.TestCase):
    def test_a_planted_region_is_found_where_it_was_planted(self):
        frame = make_frame(planted(delta=20.0))
        found = detect_hot_regions(frame)
        self.assertEqual(len(found), 1)
        region = found.regions[0]
        self.assertAlmostEqual(region.peak_delta, 20.0, delta=1.5)
        x0, y0, x1, y1 = region.box_xyxy
        self.assertEqual((x0, y0, x1, y1), (70, 40, 95, 60))
        self.assertAlmostEqual(region.centroid_px[0], 82.0, delta=2.0)
        self.assertAlmostEqual(region.centroid_px[1], 49.5, delta=2.0)

    def test_a_global_offset_changes_nothing(self):
        """Bias and drift are common-mode, so a difference detector ignores them."""
        base = planted(delta=20.0)
        first = detect_hot_regions(make_frame(base))
        shifted = detect_hot_regions(make_frame(base + 9.0))
        self.assertEqual(len(first), len(shifted))
        self.assertAlmostEqual(first.regions[0].peak_delta, shifted.regions[0].peak_delta,
                               delta=0.2)
        self.assertEqual(first.regions[0].box_xyxy, shifted.regions[0].box_xyxy)

    def test_the_absolute_comparison_does_not_survive_that_offset(self):
        base = planted(delta=20.0)
        first = detect_absolute(make_frame(base), 47.0)
        self.assertEqual(len(first), 1)
        # +12 C lifts a 37 C background past a 47 C threshold: the whole frame
        # becomes one hot spot. The same offset leaves the delta detector alone.
        shifted = detect_absolute(make_frame(base + 12.0), 47.0)
        self.assertGreater(shifted.regions[0].area_px, base.size * 0.9)
        # And an offset the other way hides a real one.
        self.assertEqual(len(detect_absolute(make_frame(base - 12.0), 47.0)), 0)

    def test_regions_below_the_threshold_or_too_small_are_dropped(self):
        self.assertEqual(len(detect_hot_regions(make_frame(planted(delta=3.0)))), 0)
        self.assertEqual(len(detect_hot_regions(make_frame(
            planted(delta=20.0, box=(60, 62, 40, 42))))), 0)

    def test_the_peak_margin_rejects_a_region_that_only_grazes_the_threshold(self):
        config = DetectorConfig(delta_celsius=6.0, peak_margin_fraction=0.25)
        self.assertEqual(len(detect_hot_regions(make_frame(planted(delta=7.0)), config)), 0)
        self.assertEqual(len(detect_hot_regions(make_frame(planted(delta=9.0)), config)), 1)

    def test_thresholds_follow_the_units(self):
        config = DetectorConfig(delta_celsius=6.0, delta_relative=0.18)
        self.assertEqual(config.threshold(CELSIUS), 6.0)
        self.assertEqual(config.threshold(RELATIVE), 0.18)
        with self.assertRaises(ValueError):
            config.threshold("fahrenheit")

    def test_a_colourised_frame_is_detected_in_relative_units(self):
        # The relative threshold is a fraction of the frame's own range, so a
        # region has to stand well clear of it to survive the peak margin.
        values = planted(background=0.2, delta=0.6)
        found = detect_hot_regions(make_frame(values, units=RELATIVE))
        self.assertEqual(len(found), 1)
        self.assertEqual(found.units, RELATIVE)
        self.assertEqual(found.regions[0].units, RELATIVE)

    def test_regions_come_back_hottest_first(self):
        values = planted(delta=12.0)
        values[20:40, 100:130] += 30.0
        found = detect_hot_regions(make_frame(values))
        self.assertEqual(len(found), 2)
        self.assertGreater(found.regions[0].peak_delta, found.regions[1].peak_delta)


class TemporalVarianceTests(unittest.TestCase):
    def _stack(self, frames=12):
        rng = np.random.default_rng(3)
        stack = np.full((frames, 32, 32), 37.0)
        stack[:, 4:10, 4:10] = 70.0                                  # a steady hot pipe
        flicker = 6.0 * np.sin(np.linspace(0, 6 * np.pi, frames))
        stack[:, 20:26, 20:26] = 68.0 + flicker[:, None, None]       # a plume
        stack += rng.normal(0, 0.05, stack.shape)
        stack += np.linspace(-4, 4, frames)[:, None, None]           # drift
        return stack

    def test_a_flickering_region_separates_from_a_steady_one(self):
        deviation = temporal_delta_std(self._stack())
        self.assertGreater(float(deviation[20:26, 20:26].mean()),
                           5 * float(deviation[4:10, 4:10].mean()))

    def test_drift_does_not_show_up_as_variance(self):
        self.assertLess(float(temporal_delta_std(self._stack())[15, 15]), 0.5)

    def test_a_single_frame_is_rejected(self):
        with self.assertRaises(ValueError):
            temporal_delta_std(np.zeros((1, 8, 8)))


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = TunnelScene(frames=6, sensor=SensorModel(width=192, height=152),
                                depth_width=128, depth_height=96)
        cls.frames = cls.scene.frames_from(cls.scene.render_pass())

    def test_targets_are_seen_and_scored(self):
        score = score_run(self.scene, frames=self.frames)
        self.assertGreater(score.target_frames_visible, 0)
        self.assertGreaterEqual(score.recall, 0.5)
        self.assertLessEqual(score.precision, 1.0)
        self.assertEqual(score.detections,
                         score.on_target + score.on_mirror + score.on_decoy + score.unmatched)

    def test_a_measured_frame_cannot_be_scored(self):
        from thermal.frames import InspectionFrame
        bare = [InspectionFrame(f.thermal, f.rgbd) for f in self.frames]
        with self.assertRaises(ValueError):
            score_run(self.scene, frames=bare)

    def test_an_unknown_detector_is_refused(self):
        with self.assertRaises(ValueError):
            score_run(self.scene, "guesswork", frames=self.frames)
        with self.assertRaises(ValueError):
            score_run(self.scene, "absolute", frames=self.frames)

    def test_raising_the_threshold_cannot_increase_recall(self):
        low = score_run(self.scene, config=DetectorConfig(delta_celsius=4.0),
                        frames=self.frames)
        high = score_run(self.scene, config=DetectorConfig(delta_celsius=16.0),
                         frames=self.frames)
        self.assertGreaterEqual(low.recall, high.recall)


class ContrastLimitTests(unittest.TestCase):
    """What a local-contrast detector cannot see, measured rather than argued.

    The background is a low quantile over a 3x3 window of tile medians. A warm
    area smaller than that window sits against cool neighbours and reads at
    its full difference. One larger than the window becomes its own background
    in the middle: the edge still fires and the region is still found, but the
    inside of it reads as nothing, so what is reported is a band around the
    warm thing rather than the warm thing.

    That matters now that the page puts a size in metres on each finding. The
    size of a band is not the size of what it surrounds.

    This is the cost of measuring difference instead of temperature, and it is
    the right trade for a sensor whose absolute reading is uncalibrated — a
    warm pocket lifts a whole frame at once and a fixed threshold would fire
    on all of it. Pinned here so that changing the tile grid cannot quietly
    change what the detector can see.
    """

    def window_px(self, config, shape):
        """The 3x3 tile window, in pixels, for this frame."""
        height, width = shape
        return (config.neighbourhood * (height // config.tile_rows),
                config.neighbourhood * (width // config.tile_cols))

    def square(self, side, width=640, height=512, delta=25.0):
        values = np.full((height, width), 20.0, dtype=np.float64)
        top, left = (height - side) // 2, (width - side) // 2
        values[top:top + side, left:left + side] += delta
        return values, (top, left)

    def test_a_patch_smaller_than_the_window_reads_at_its_full_difference(self):
        config = DetectorConfig()
        values, (top, left) = self.square(120)
        background, _ = background_map(values, config)
        inside = (values - background)[top:top + 120, left:left + 120]
        self.assertGreater(inside.min(), config.delta_celsius,
                           "a small warm patch did not read as warm throughout")

    def test_a_patch_larger_than_the_window_hollows_out(self):
        """The edge fires, the middle does not, and the region is still found.

        The claim is specifically about the middle: it is not that the thing
        is missed, which would be easy to notice, but that it is reported as
        its own outline, which is not.
        """
        config = DetectorConfig()
        values, _ = self.square(400)
        rows, cols = self.window_px(config, values.shape)
        self.assertGreater(400, max(rows, cols), "the fixture is not large enough")

        background, _ = background_map(values, config)
        delta = values - background
        middle = delta[246:266, 310:330]
        self.assertLess(middle.max(), config.delta_celsius,
                        "the middle of a large warm area still read as warm")

        found = detect_hot_regions(make_frame(values), config)
        self.assertTrue(found.regions, "a large warm area was missed entirely")
        reported = sum(region.area_px for region in found.regions)
        self.assertLess(reported, 400 * 400,
                        "the whole patch was reported, so it did not hollow out")

    def test_the_limit_tracks_the_tile_grid_rather_than_a_fixed_size(self):
        """Coarser tiles see larger things; finer tiles see smaller ones.

        Which is the knob to reach for if a run is full of warm walls, and
        the reason the limit is derived here instead of written down as a
        number that would rot the first time the grid changed.
        """
        coarse = replace(DetectorConfig(), tile_rows=3, tile_cols=4)
        values, (top, left) = self.square(400)
        background, _ = background_map(values, coarse)
        inside = (values - background)[top:top + 400, left:left + 400]
        self.assertGreater(inside.min(), coarse.delta_celsius,
                           "a coarser grid did not widen what can be seen whole")


if __name__ == "__main__":
    unittest.main()
