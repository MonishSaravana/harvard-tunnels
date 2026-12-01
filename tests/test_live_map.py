"""The live map, and the three promises it makes.

The map is a view. The run folder is the record. These tests are mostly about
keeping those two apart, because the tempting bug is to let the view slow the
capture down or to let a dropped frame look like a captured one.

What is deliberately not tested here is whether the map is correct — that is the
pipeline's map, tested elsewhere. What is tested is that a map which cannot keep
up says so instead of showing a room that quietly stopped being current.
"""

import threading
import time
import unittest

import numpy as np

from scope.data import Intrinsics, RgbdFrame
from thermal.livemap import QUEUE_DEPTH, LiveMap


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


class Frame:
    """What the capture loop hands over."""

    def __init__(self, seed=1.0):
        self.rgbd = rgbd(seed)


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

    def test_a_point_carries_a_position_and_a_colour(self):
        live = LiveMap()
        self.addCleanup(live.close)
        live.integrate(Frame())
        deadline = time.monotonic() + 5.0
        while not live.cloud() and time.monotonic() < deadline:
            time.sleep(0.05)
        point = live.cloud()[0]
        self.assertEqual(len(point), 6)
        for value in point[3:]:
            self.assertIsInstance(value, int)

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


if __name__ == "__main__":
    unittest.main()
