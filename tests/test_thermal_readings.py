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

from thermal.console import READING_GRID_WIDTH, ConsoleWatch, RunState, frame_readings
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


if __name__ == "__main__":
    unittest.main()
