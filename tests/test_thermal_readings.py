"""The numbers behind the picture, and the finding record behind the dot.

The console serves the thermal frame as a false-colour JPEG. That picture
cannot be read back to degrees — the ramp is not invertible once it has been
written to a lossy image, and the low and high it was scaled against are not in
the file either — so pointing at it could say nothing until the numbers were
served separately. These tests hold the two halves together: the grid the page
indexes has to match the picture's shape, and the difference it reports has to
be the same difference the detector acts on, not a second opinion computed a
different way.

The finding record is the other half. The page had a count and a mark on the
map, which say how many and roughly where and nothing about what. These assert
that the address, the agreement and the reason a finding was set aside all
reach the page, because each of those was already in the record and each was
invisible.
"""

import unittest

import numpy as np

from thermal.console import (READING_GRID_WIDTH, ConsoleWatch, RunState,
                             best_sighting, finding_shot, frame_readings)
from thermal.detect import DetectorConfig, background_map
from thermal.findings import PlausibleHeightBand
from thermal.pipeline import run_inspection
from thermal.scene import classroom_scene
from thermal.sensor import SensorModel


def _small_room(**overrides):
    options = dict(frames=4, sensor=SensorModel(width=160, height=128),
                   depth_width=212, depth_height=120)
    options.update(overrides)
    return classroom_scene(**options)


class ReadingGridTests(unittest.TestCase):
    """What the pointer reads has to be what the detector compares."""

    @classmethod
    def setUpClass(cls):
        # A full-size sensor, so the thinning this is about actually happens.
        # Against the 160-wide test sensor the step is 1 and the grid is the
        # frame, which would have left every assertion below true and the
        # thinning itself unexercised.
        scene = classroom_scene(frames=2, sensor=SensorModel())
        cls.frame = scene.measure(scene.render_at(0))
        cls.readings = frame_readings(cls.frame)

    def test_the_two_grids_are_the_same_shape(self):
        """A reading and its background are indexed by one number on the page.

        If these ever differ in length, the page silently reads one pixel's
        temperature against another pixel's background and reports the
        difference between two unrelated places.
        """
        self.assertEqual(len(self.readings["values"]), len(self.readings["background"]))
        self.assertEqual(len(self.readings["values"]),
                         self.readings["width"] * self.readings["height"])

    def test_the_grid_keeps_the_frame_s_shape(self):
        """`object-fit: contain` letterboxes by aspect, and the page maps the
        pointer through that aspect. A grid of a different shape puts every
        reading in the wrong place, worst at the edges."""
        full = self.readings["full_width"] / self.readings["full_height"]
        grid = self.readings["width"] / self.readings["height"]
        self.assertAlmostEqual(full, grid, delta=0.02)

    def test_it_is_thinned_rather_than_sent_whole(self):
        values = self.frame.thermal.values
        self.assertEqual(self.readings["full_width"], values.shape[1])
        self.assertLessEqual(self.readings["width"], READING_GRID_WIDTH)

    def test_the_background_is_the_detector_s_own(self):
        """Not a second estimate that could drift from the first.

        The page tells the operator how far a spot sits above its surroundings,
        and the detector decides whether to report it on the same quantity. If
        this is computed any other way, the page and the run disagree about the
        number in front of them both.
        """
        values = self.frame.thermal.values
        expected, _coarse = background_map(
            values, DetectorConfig().scaled_for(self.frame.thermal))
        step = max(1, int(np.ceil(values.shape[1] / READING_GRID_WIDTH)))
        thinned = expected[::step, ::step].ravel()
        served = np.array(self.readings["background"])
        self.assertEqual(len(served), len(thinned))
        # Compared against the estimate itself rather than against a second
        # rounding of it. Serving rounds to one decimal, so half a step is the
        # whole allowance; rounding both sides instead made a value sitting
        # exactly on a tie fail for the tie-break rule rather than for drift.
        self.assertLess(float(np.abs(served - thinned).max()), 0.0501)

    def test_the_threshold_served_is_the_one_in_force(self):
        """The histogram draws this line. A default drawn against a run set to
        3 would show the operator a threshold the run is not using."""
        self.assertEqual(frame_readings(self.frame)["threshold"],
                         DetectorConfig().delta_celsius)
        self.assertEqual(frame_readings(self.frame, delta_c=3.0)["threshold"], 3.0)

    def test_a_room_reads_like_a_room(self):
        """Guards the byte order and the units in one assertion: a classroom
        that comes back at 300 or at -200 is a frame decoded the wrong way."""
        values = np.array(self.readings["values"])
        self.assertEqual(self.readings["units"], "celsius")
        self.assertGreater(float(np.median(values)), 10.0)
        self.assertLess(float(np.median(values)), 30.0)
        self.assertGreater(float(values.max()), 35.0)

    def test_the_colour_range_brackets_the_frame(self):
        """`low` and `high` label the ramp under the picture. They are the same
        percentiles `render_view` paints with, so the legend and the image
        cannot drift apart."""
        self.assertLess(self.readings["low"], self.readings["high"])
        values = self.frame.thermal.values
        self.assertAlmostEqual(self.readings["low"],
                               round(float(np.percentile(values, 1)), 2), delta=0.01)
        self.assertAlmostEqual(self.readings["high"],
                               round(float(np.percentile(values, 99)), 2), delta=0.01)


class FindingRecordTests(unittest.TestCase):
    """Everything the page draws a row from."""

    @classmethod
    def setUpClass(cls):
        scene = _small_room()
        cls.walk = run_inspection(scene, DetectorConfig(delta_celsius=3.0),
                                  route=scene.true_route(),
                                  height_band=PlausibleHeightBand(enabled=False))
        state = RunState()
        ConsoleWatch(state).findings(cls.walk)
        cls.marks = state.snapshot()["marks"]

    def test_there_is_a_mark_for_each_placed_finding(self):
        self.assertTrue(self.marks, "a room with a radiator in it produced no marks")

    def test_each_mark_carries_the_address_a_person_would_walk_to(self):
        """The coordinates were always there; the sentence was not, and the
        sentence is the only part anyone can act on with a tape measure."""
        addressed = [mark for mark in self.marks if mark.get("where")]
        self.assertTrue(addressed, "no mark carried a route address")
        for mark in addressed:
            self.assertIn("off the floor", mark["where"])

    def test_each_mark_says_how_well_its_sightings_agree(self):
        for mark in self.marks:
            self.assertIn("sightings", mark)
            self.assertIn("sigma_m", mark)
            self.assertGreaterEqual(mark["sigma_m"], 0.0)

    def test_nothing_absent_is_sent_as_a_zero(self):
        """The page draws what it is handed, so a missing measurement has to be
        missing rather than zero: a range of 0.0 m reads as a finding under the
        camera."""
        for mark in self.marks:
            for key in ("height_m", "sigma_m", "range_m", "spread_m"):
                if key in mark:
                    self.assertIsInstance(mark[key], float)

    def test_a_set_aside_finding_carries_its_reason(self):
        """Set aside is not deleted, and the page says why on the row itself."""
        banded = run_inspection(_small_room(), DetectorConfig(delta_celsius=3.0),
                                route=_small_room().true_route(),
                                height_band=PlausibleHeightBand())
        state = RunState()
        ConsoleWatch(state).findings(banded)
        aside = [mark for mark in state.snapshot()["marks"] if not mark["reported"]]
        if not aside:
            self.skipTest("this walk placed nothing outside the height band")
        for mark in aside:
            self.assertIn("set_aside", mark)
            self.assertTrue(mark["set_aside"] or mark["why"],
                            "a finding was set aside with no reason attached")


class SnapshotTests(unittest.TestCase):
    """The counts the diagnostics pane reads."""

    def test_an_untouched_state_reports_nothing_rather_than_guessing(self):
        snapshot = RunState().snapshot()
        self.assertEqual(snapshot["unplaced"], {})
        self.assertEqual(snapshot["mispointed"], 0)

    def test_regions_the_run_could_not_place_are_counted_by_reason(self):
        """The gap between the detector firing and a finding coming out. It was
        written to the recording and nowhere else, so while a run was going the
        only evidence that something warm had been seen and dropped was its
        absence from the list."""
        scene = _small_room()
        walk = run_inspection(scene, DetectorConfig(delta_celsius=3.0),
                              route=scene.true_route(),
                              height_band=PlausibleHeightBand(enabled=False))
        state = RunState()
        ConsoleWatch(state).findings(walk)
        self.assertEqual(state.snapshot()["unplaced"], walk.unplaced_reasons)


class SightingTests(unittest.TestCase):
    """What a picked finding opens, and which frame it comes from.

    A finding is several sightings fused. That is the right answer for where
    it is, and the wrong one for how big it is and what it looks like: the
    mean of two bounding boxes measured from different angles is a box nobody
    measured, and there is no such thing as the mean of two photographs. So
    one sighting is picked and the page says which.
    """

    @classmethod
    def setUpClass(cls):
        scene = _small_room(frames=8)
        cls.walk = run_inspection(scene, DetectorConfig(delta_celsius=3.0),
                                  route=scene.true_route(),
                                  height_band=PlausibleHeightBand(enabled=False))
        cls.finding = max(cls.walk.findings, key=lambda f: f.peak_delta)
        cls.frames = {f.frame_id: f for f in cls.walk.frames}

    def test_the_sighting_shown_is_the_one_the_reported_figure_came_from(self):
        """Not the first, not the nearest: the hottest.

        The row says "+37.6 above the surface around it" and that figure is
        the maximum over sightings. If the detail came from a different frame
        the picture and the number would be about different moments.
        """
        detail = best_sighting(self.finding)
        hottest = max(self.finding.observations, key=lambda o: o.peak_delta)
        self.assertEqual(detail["frame"], hottest.frame_id)
        self.assertAlmostEqual(self.finding.peak_delta, hottest.peak_delta, places=6)

    def test_the_size_is_the_measured_extent_rather_than_a_pixel_count(self):
        """Pixels are a fact about the camera and the distance, not the thing.

        Both go to the page — the pixel count is what the area threshold was
        applied to — but the size in metres is the one a person can act on.
        """
        detail = best_sighting(self.finding)
        hottest = max(self.finding.observations, key=lambda o: o.peak_delta)
        expected = [float(h - l) for l, h in zip(hottest.low, hottest.high)]
        for measured, want in zip(detail["size_m"], expected):
            self.assertAlmostEqual(measured, want, places=2)
        self.assertAlmostEqual(detail["across_m"], round(max(expected), 2), places=2)
        self.assertEqual(detail["area_px"], hottest.area_px)

    def test_a_finding_with_no_sightings_says_nothing_rather_than_zero(self):
        from thermal.findings import Finding
        self.assertEqual(best_sighting(Finding("f-empty")), {})


class ShotTests(unittest.TestCase):
    """The picture of a place, and the one thing it has to get right.

    Which is that the two crops are of the same place. A thermal crop showing
    a hot patch beside a colour crop of somewhere else is worse than no
    picture at all: it would be read as what the hot thing is.
    """

    @classmethod
    def setUpClass(cls):
        scene = _small_room(frames=8)
        cls.walk = run_inspection(scene, DetectorConfig(delta_celsius=3.0),
                                  route=scene.true_route(),
                                  height_band=PlausibleHeightBand(enabled=False))
        cls.finding = max(cls.walk.findings, key=lambda f: f.peak_delta)
        cls.best = max(cls.finding.observations, key=lambda o: o.peak_delta)
        cls.frame = {f.frame_id: f for f in cls.walk.frames}[cls.best.frame_id]

    def shot(self, kind, **kwargs):
        from io import BytesIO
        from PIL import Image
        return Image.open(BytesIO(finding_shot(self.frame, self.best, kind, **kwargs)))

    def test_both_crops_are_square_so_they_can_be_read_side_by_side(self):
        for kind in ("thermal", "visual"):
            picture = self.shot(kind)
            self.assertEqual(picture.width, picture.height, kind)

    def test_the_crop_contains_the_whole_hot_region(self):
        """A crop that cuts the thing it is a crop of is worse than none."""
        from thermal.console import SHOT_FLOOR, SHOT_MARGIN, _square
        x0, y0, x1, y1 = self.best.box_xyxy
        intrinsics = self.frame.thermal.intrinsics
        half = max(max(x1 - x0, y1 - y0) * SHOT_MARGIN / 2,
                   intrinsics.width * SHOT_FLOOR)
        box = _square((x0 + x1) / 2, (y0 + y1) / 2, half,
                      intrinsics.width, intrinsics.height)
        self.assertLessEqual(box[0], x0)
        self.assertLessEqual(box[1], y0)
        self.assertGreaterEqual(box[2], x1)
        self.assertGreaterEqual(box[3], y1)

    def test_a_bigger_margin_shows_more_around_the_region(self):
        """The margin is the whole reason for showing the colour camera: a
        crop tight to the region is a picture of the region and says nothing
        about what it is attached to."""
        from thermal.console import _square
        tight = _square(200, 200, 20, 800, 800)
        loose = _square(200, 200, 60, 800, 800)
        self.assertGreater(loose[2] - loose[0], tight[2] - tight[0])

    def test_a_region_too_small_to_read_still_gets_a_crop_worth_looking_at(self):
        """Six pixels across is the smallest the detector reports, and six
        pixels is not a picture of anything."""
        picture = self.shot("thermal")
        floor = self.frame.thermal.intrinsics.width * 0.06
        self.assertGreaterEqual(picture.width, min(floor, 64))

    def test_the_two_cameras_are_cropped_to_the_same_place(self):
        """Measured as a fraction of each frame, since the two differ in size.

        The cameras are treated as sharing an optical centre, which they do
        not exactly — so this allows a tenth of a frame of disagreement and
        would still catch a crop taken from the wrong half of the picture,
        which is the failure that would mislead somebody.
        """
        import numpy as np
        from thermal.console import _square, SHOT_MARGIN
        from thermal.findings import thermal_to_depth_index

        thermal = self.frame.thermal
        rgbd = self.frame.rgbd
        x0, y0, x1, y1 = self.best.box_xyxy
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(x1 - x0, y1 - y0) * SHOT_MARGIN / 2

        u, v, _ = thermal_to_depth_index(thermal.intrinsics, rgbd.intrinsics)
        here = (u == int(round(cx))) & (v == int(round(cy)))
        self.assertTrue(here.any(), "the hot region did not land in the depth frame")
        yy, xx = np.nonzero(here)
        scale = rgbd.intrinsics.fx / thermal.intrinsics.fx
        tbox = _square(cx, cy, half, thermal.intrinsics.width, thermal.intrinsics.height)
        vbox = _square(float(xx.mean()), float(yy.mean()), half * scale,
                       rgbd.intrinsics.width, rgbd.intrinsics.height)
        tmid = (((tbox[0] + tbox[2]) / 2) / thermal.intrinsics.width,
                ((tbox[1] + tbox[3]) / 2) / thermal.intrinsics.height)
        vmid = (((vbox[0] + vbox[2]) / 2) / rgbd.intrinsics.width,
                ((vbox[1] + vbox[3]) / 2) / rgbd.intrinsics.height)
        self.assertAlmostEqual(tmid[0], vmid[0], delta=0.1)
        self.assertAlmostEqual(tmid[1], vmid[1], delta=0.1)

    def test_a_region_at_the_edge_is_pushed_inside_rather_than_clipped(self):
        """Clipping gives a crop whose centre is not the thing it is a crop of."""
        from thermal.console import _square
        box = _square(2.0, 2.0, 40.0, 200, 200)
        self.assertEqual(box[2] - box[0], box[3] - box[1])
        self.assertGreaterEqual(box[0], 0)
        self.assertEqual(box[2] - box[0], 80)

    def test_a_frame_with_no_depth_still_gives_a_thermal_picture(self):
        """The colour camera is a convenience. The thermal one is the evidence."""
        from dataclasses import replace
        blind = replace(self.frame, rgbd=None)
        self.assertTrue(finding_shot(blind, self.best, "thermal"))
        with self.assertRaises(ValueError):
            finding_shot(blind, self.best, "visual")


if __name__ == "__main__":
    unittest.main()
