"""The live map, and the three promises it makes.

The map is a view. The run folder is the record. These tests are mostly about
keeping those two apart, because the tempting bug is to let the view slow the
capture down or to let a dropped frame look like a captured one.

What is deliberately not tested here is whether the map is correct — that is the
pipeline's map, tested elsewhere. What is tested is that a map which cannot keep
up says so instead of showing a room that quietly stopped being current.
"""

from dataclasses import replace
import threading
import time
import unittest

import numpy as np

from scope.data import Intrinsics, RgbdFrame
from thermal.frames import ThermalFrame
from thermal.livemap import (HEAT_SPAN_FACTOR, QUEUE_DEPTH, LiveMap, heat_rgbd,
                             heat_span, read_heat)


def rgbd(seed: float = 1.0) -> RgbdFrame:
    """A small depth frame. Shape matters; content does not."""
    height, width = 24, 32
    depth = np.full((height, width), seed, dtype=np.float32)
    rgb = np.full((height, width, 3), 120, dtype=np.uint8)
    return RgbdFrame(rgb=rgb, depth_m=depth,
                     intrinsics=Intrinsics(width, height, 30.0, 30.0,
                                           (width - 1) / 2, (height - 1) / 2),
                     T_world_camera=np.eye(4), timestamp_s=0.0,
                     depth_timestamp_s=0.0, source="test", frame_id="f")


def thermal(ambient: float = 20.0, hot: float = 0.0, *, width: int = 32,
            height: int = 24, fx: float = 30.0) -> ThermalFrame:
    """A flat frame, optionally with a warm square in the middle of it.

    `fx` is what decides how much of the depth frame this camera covers: the
    index map between the two cameras is a ratio of focal lengths, so raising
    it narrows the thermal field of view and leaves the depth frame's edges
    with no temperature at all, which is the real payload's situation.
    """
    values = np.full((height, width), ambient, dtype=np.float64)
    if hot:
        values[height // 2 - 2:height // 2 + 2, width // 2 - 2:width // 2 + 2] += hot
    return ThermalFrame(
        values=values, units="celsius",
        intrinsics=Intrinsics(width, height, fx, fx,
                              (width - 1) / 2, (height - 1) / 2),
        T_world_camera=np.eye(4), timestamp_s=0.0, source="test", frame_id="t")


class Frame:
    """What the capture loop hands over."""

    def __init__(self, seed=1.0, thermal_frame=None):
        self.rgbd = rgbd(seed)
        self.thermal = thermal_frame


class HandoverTests(unittest.TestCase):
    """Capture must never wait for the map."""

    def test_integrate_returns_immediately(self):
        """The capture loop has a deadline. Drawing the room does not."""
        live = LiveMap()
        self.addCleanup(live.close)
        start = time.monotonic()
        for _ in range(QUEUE_DEPTH * 3):
            live.integrate(Frame())
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 0.5,
                        "handing frames to the map blocked the caller")

    def test_a_frame_without_depth_is_ignored_rather_than_raising(self):
        class NoDepth:
            rgbd = None
        live = LiveMap()
        self.addCleanup(live.close)
        live.integrate(NoDepth())
        live.integrate(None)
        self.assertEqual(live.snapshot()["integrated"], 0)

    def test_integrating_never_raises_even_when_the_worker_is_broken(self):
        live = LiveMap()
        self.addCleanup(live.close)
        live.voxel_m = "not a number"          # breaks the worker, not the caller
        for _ in range(3):
            live.integrate(Frame())
        time.sleep(0.4)
        self.assertEqual(live.snapshot()["integrated"], 0)


class BacklogTests(unittest.TestCase):
    """A map that is behind says so."""

    def test_nothing_to_say_when_it_is_keeping_up(self):
        live = LiveMap()
        self.addCleanup(live.close)
        self.assertEqual(live.snapshot()["note"], "")

    def test_a_backlog_is_reported_in_words(self):
        live = LiveMap()
        self.addCleanup(live.close)
        # Fill the queue without starting the worker, so it cannot drain.
        for _ in range(4):
            live.queue.put_nowait(rgbd())
        note = live.snapshot()["note"]
        self.assertIn("behind", note)
        self.assertIn("catching up", note)

    def test_dropping_says_the_record_is_unaffected(self):
        """The dangerous reading is that a dropped frame was never captured."""
        live = LiveMap()
        self.addCleanup(live.close)
        for _ in range(QUEUE_DEPTH):
            live.queue.put_nowait(rgbd())
        with live.lock:
            live.dropped = 3
        note = live.snapshot()["note"]
        self.assertIn("still captured", note)
        self.assertIn("still goes into the report", note)

    def test_a_broken_map_says_the_run_is_unaffected(self):
        live = LiveMap()
        self.addCleanup(live.close)
        with live.lock:
            live.last_error = "ValueError: nonsense"
        self.assertIn("run is unaffected", live.snapshot()["note"])


class RecordTests(unittest.TestCase):
    """Dropping from the view must never mean dropping from the run."""

    def test_overflow_drops_from_the_view_and_counts_it(self):
        live = LiveMap()
        self.addCleanup(live.close)
        # `integrate` starts the worker, which would drain what we just put in.
        # Stalling the worker instead of stopping it: a closed map ignores
        # frames entirely, which is correct but not what is under test here.
        held = threading.Event()
        live._run = lambda: held.wait(5)
        live.start()
        for _ in range(QUEUE_DEPTH):
            live.queue.put_nowait(rgbd())
        before = live.snapshot()["dropped"]
        live.integrate(Frame())
        self.addCleanup(held.set)
        self.assertGreater(live.snapshot()["dropped"], before,
                           "a dropped frame was not counted")

    def test_the_queue_is_bounded(self):
        """Otherwise a map that cannot keep up grows until the laptop dies."""
        live = LiveMap()
        self.addCleanup(live.close)
        for _ in range(QUEUE_DEPTH * 4):
            live.integrate(Frame())
        self.assertLessEqual(live.queue.qsize(), QUEUE_DEPTH)


class IntegrationTests(unittest.TestCase):
    """It does actually build something."""

    def test_frames_become_points(self):
        live = LiveMap()
        self.addCleanup(live.close)
        for n in range(3):
            live.integrate(Frame(seed=1.0 + n * 0.2))
        deadline = time.monotonic() + 5.0
        while live.snapshot()["integrated"] < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        snapshot = live.snapshot()
        self.assertGreaterEqual(snapshot["integrated"], 1, snapshot["error"])
        self.assertTrue(live.cloud(), "integrated frames produced no points")

    def test_a_point_carries_a_position_and_a_temperature(self):
        """Three coordinates and one number: how far above its surroundings.

        The camera's own colour is not sent. The page has never drawn with it,
        and a map which carried colour could not also carry temperature —
        there is one set of channels and they now hold this.
        """
        live = LiveMap()
        self.addCleanup(live.close)
        live.integrate(Frame(thermal_frame=thermal(hot=9.0)))
        deadline = time.monotonic() + 5.0
        while not live.cloud() and time.monotonic() < deadline:
            time.sleep(0.05)
        point = live.cloud()[0]
        self.assertEqual(len(point), 4)
        for value in point[:3]:
            self.assertIsInstance(value, float)
        self.assertTrue(point[3] is None or isinstance(point[3], float))

    def test_a_map_with_no_thermal_frame_reports_no_temperature(self):
        """Rather than reading one out of whatever was in the colour channels.

        This is the bug the heat flag exists to prevent: the decoder cannot
        tell an encoded frame from a photograph by looking at it, so a map
        that has only ever been shown camera colour must refuse to be asked.
        """
        live = LiveMap()
        self.addCleanup(live.close)
        live.integrate(Frame())
        deadline = time.monotonic() + 5.0
        while not live.cloud() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(live.heat)
        self.assertIsNone(live.snapshot()["heat"])
        self.assertTrue(all(point[3] is None for point in live.cloud()))

    def test_what_the_browser_gets_is_capped(self):
        live = LiveMap(max_points=50)
        self.addCleanup(live.close)
        for _ in range(3):
            live.integrate(Frame())
        deadline = time.monotonic() + 5.0
        while live.snapshot()["integrated"] < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertLessEqual(len(live.cloud()), 60)

    def test_closing_is_safe_twice_and_without_a_worker(self):
        live = LiveMap()
        live.close()
        live.close()
        self.assertEqual(live.snapshot()["integrated"], 0)

    def test_a_closed_map_stays_closed(self):
        """A frame arriving late must not restart a run's map.

        `start` used to clear the closing flag, so a stray frame after `close`
        resurrected the worker and a finished run quietly resumed building.
        """
        live = LiveMap()
        live.integrate(Frame())
        live.close()
        live.integrate(Frame())
        live.integrate(Frame())
        time.sleep(0.3)
        self.assertTrue(live.closing.is_set())
        self.assertTrue(live.thread is None or not live.thread.is_alive(),
                        "a closed live map restarted its worker")


class HeatTests(unittest.TestCase):
    """Temperature riding in a channel that was built for colour."""

    def test_the_encoding_round_trips_to_about_a_level_of_the_byte(self):
        span = heat_span("celsius")
        frame = Frame(thermal_frame=thermal(hot=7.0))
        carried = heat_rgbd(frame.rgbd, frame.thermal, span)
        middle = carried.rgb[12, 16]
        self.assertEqual(int(middle[1]), 255, "the warm pixel was not covered")
        self.assertAlmostEqual(read_heat(middle[0], middle[1], span), 7.0,
                               delta=span / 255)

    def test_a_point_colder_than_its_surroundings_reads_as_zero(self):
        """Not as a negative, and not as warmth. The detector is one-sided."""
        span = heat_span("celsius")
        frame = Frame(thermal_frame=thermal(hot=-8.0))
        carried = heat_rgbd(frame.rgbd, frame.thermal, span)
        self.assertEqual(read_heat(carried.rgb[12, 16][0],
                                   carried.rgb[12, 16][1], span), 0.0)

    def test_what_the_thermal_camera_did_not_cover_has_no_temperature(self):
        """The IR camera sees less than the depth camera, and says so.

        A pixel outside its field of view must come back as nothing known,
        never as zero: zero is a measurement, and nothing measured it.
        """
        span = heat_span("celsius")
        frame = Frame(thermal_frame=thermal(hot=7.0, width=8, height=8, fx=60.0))
        carried = heat_rgbd(frame.rgbd, frame.thermal, span)
        self.assertIsNone(read_heat(carried.rgb[0, 0][0], carried.rgb[0, 0][1], span),
                          "a corner outside the IR view was given a temperature")
        self.assertIsNotNone(read_heat(carried.rgb[12, 16][0],
                                       carried.rgb[12, 16][1], span))

    def test_seeing_a_surface_twice_once_without_thermal_keeps_its_temperature(self):
        """The reason coverage travels in its own channel.

        A voxel is the mean of everything pointed at it. Walk past a warm pipe
        twice, once with it inside the IR field of view and once outside, and
        a single-channel encoding would average the real reading with a zero
        and report it half as warm. Dividing by the coverage instead gives the
        mean over the samples that actually measured something.
        """
        live = LiveMap()
        self.addCleanup(live.close)
        warm = Frame(thermal_frame=thermal(hot=9.0))
        live.integrate(warm)
        blind = Frame(thermal_frame=None)
        blind.rgbd = replace(warm.rgbd, timestamp_s=1.0, depth_timestamp_s=1.0,
                             frame_id="f2")
        live.integrate(blind)
        deadline = time.monotonic() + 5.0
        while live.snapshot()["integrated"] < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(live.snapshot()["integrated"], 2, live.snapshot()["error"])
        hottest = max((point[3] or 0.0) for point in live.cloud())
        self.assertAlmostEqual(hottest, 9.0, delta=0.4)

    def test_the_scale_is_fixed_at_the_first_frame(self):
        """The voxel sums are already in those units; changing it rewrites them."""
        live = LiveMap(delta=6.0)
        self.addCleanup(live.close)
        live.integrate(Frame(thermal_frame=thermal(hot=4.0)))
        first = live.heat_span
        live.delta = 30.0
        live.integrate(Frame(thermal_frame=thermal(hot=4.0)))
        self.assertEqual(live.heat_span, first)
        self.assertEqual(first, 6.0 * HEAT_SPAN_FACTOR)

    def test_the_scale_follows_the_threshold_in_force(self):
        self.assertEqual(heat_span("celsius", 10.0), 10.0 * HEAT_SPAN_FACTOR)
        self.assertEqual(heat_span("relative", 10.0), 0.40 * HEAT_SPAN_FACTOR,
                         "a Celsius threshold was applied to a colourised stream")


if __name__ == "__main__":
    unittest.main()
