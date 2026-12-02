"""The chunked findings check, and the four promises it makes.

The check is a view. The run folder is the record, written by the full pass
that runs the moment capture ends. These tests are about keeping those apart,
because every tempting bug here is a way of letting the view win: the capture
loop waiting on a pass, a backlog of answers that were out of date when they
were computed, a preview landing on top of the final record, or a pass that
raises and takes the run down with it.

What is deliberately not tested here is whether the detector is right. That is
tested where the detector is. What is tested is the threading around it.
"""

import threading
import time
import unittest

from thermal.livefindings import LiveFindings


class Recorder:
    """A stand-in for the pass: slow on demand, and says what it was given."""

    def __init__(self, seconds: float = 0.0):
        self.seconds = seconds
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.inspected: list[list] = []
        self.delivered: list[list] = []
        self.lock = threading.Lock()

    def inspect(self, frames):
        self.started.set()
        if self.seconds:
            time.sleep(self.seconds)
        self.release.wait(timeout=5.0)
        with self.lock:
            self.inspected.append(list(frames))
        return list(frames)

    def deliver(self, run):
        with self.lock:
            self.delivered.append(list(run))

    def hold(self):
        """Make the next pass block inside `inspect` until `let_go` is called."""
        self.release.clear()

    def let_go(self):
        self.release.set()


def settle(predicate, timeout: float = 5.0) -> bool:
    """Wait for something the worker does, without pinning a duration to it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class HandOverTests(unittest.TestCase):
    """What the capture loop gets back, and how fast."""

    def test_a_pass_runs_and_is_delivered(self):
        work = Recorder()
        checks = LiveFindings(work.inspect, work.deliver)
        self.addCleanup(checks.close)
        self.assertTrue(checks.consider(["a", "b"]))
        self.assertTrue(settle(lambda: work.delivered))
        self.assertEqual(work.delivered, [["a", "b"]])
        self.assertEqual(checks.snapshot()["passes"], 1)

    def test_the_capture_loop_does_not_wait_for_the_pass(self):
        """The whole point. A pass of a second must not cost the caller one."""
        work = Recorder(seconds=0.6)
        checks = LiveFindings(work.inspect, work.deliver)
        self.addCleanup(checks.close)
        started = time.monotonic()
        checks.consider(["a", "b"])
        handed_over = time.monotonic() - started
        self.assertLess(handed_over, 0.2)
        self.assertTrue(settle(lambda: work.delivered))

    def test_a_single_frame_is_not_worth_a_pass(self):
        work = Recorder()
        checks = LiveFindings(work.inspect, work.deliver)
        self.addCleanup(checks.close)
        self.assertFalse(checks.consider(["a"]))
        self.assertFalse(checks.consider([]))
        self.assertFalse(work.started.wait(timeout=0.3))

    def test_the_frames_are_copied_as_they_were_handed_over(self):
        """The capture loop keeps appending to its list while the pass runs."""
        work = Recorder()
        work.hold()
        checks = LiveFindings(work.inspect, work.deliver)
        self.addCleanup(checks.close)
        captured = ["a", "b"]
        checks.consider(captured)
        self.assertTrue(work.started.wait(timeout=5.0))
        captured.append("c")
        work.let_go()
        self.assertTrue(settle(lambda: work.delivered))
        self.assertEqual(work.delivered, [["a", "b"]])


class LatestWinsTests(unittest.TestCase):
    """One snapshot waiting, never a queue of them."""

    def test_a_waiting_snapshot_is_replaced_not_queued(self):
        work = Recorder()
        work.hold()
        checks = LiveFindings(work.inspect, work.deliver)
        self.addCleanup(checks.close)
        checks.consider(["a", "b"])
        self.assertTrue(work.started.wait(timeout=5.0))
        checks.consider(["a", "b", "c"])
        checks.consider(["a", "b", "c", "d"])
        checks.consider(["a", "b", "c", "d", "e"])
        work.let_go()
        self.assertTrue(settle(lambda: len(work.delivered) == 2))
        time.sleep(0.2)
        # The one running, then the newest. The two in between never ran:
        # their answers are contained in the newest one's.
        self.assertEqual(work.delivered,
                         [["a", "b"], ["a", "b", "c", "d", "e"]])

    def test_overtaken_checks_are_counted_and_said(self):
        work = Recorder()
        work.hold()
        checks = LiveFindings(work.inspect, work.deliver)
        self.addCleanup(checks.close)
        checks.consider(["a", "b"])
        self.assertTrue(work.started.wait(timeout=5.0))
        checks.consider(["a", "b", "c"])
        checks.consider(["a", "b", "c", "d"])
        work.let_go()
        self.assertTrue(settle(lambda: checks.snapshot()["superseded"] == 1))
        note = checks.snapshot()["note"]
        self.assertIn("overtaken", note)
        # It says the thing that stops the number being alarming.
        self.assertIn("every frame captured so far", note)
        self.assertIn("nothing is missed", note)

    def test_keeping_up_says_nothing(self):
        work = Recorder()
        checks = LiveFindings(work.inspect, work.deliver)
        self.addCleanup(checks.close)
        checks.consider(["a", "b"])
        self.assertTrue(settle(lambda: work.delivered))
        self.assertEqual(checks.snapshot()["note"], "")


class ClosingTests(unittest.TestCase):
    """What must not land after the run has ended."""

    def test_a_pass_finishing_after_close_is_not_delivered(self):
        """The full pass over every frame runs next. A preview of part of the
        run must not be written over the top of it."""
        work = Recorder()
        work.hold()
        checks = LiveFindings(work.inspect, work.deliver)
        checks.consider(["a", "b"])
        self.assertTrue(work.started.wait(timeout=5.0))
        checks.close()
        work.let_go()
        self.assertTrue(settle(lambda: work.inspected))
        time.sleep(0.2)
        self.assertEqual(work.inspected, [["a", "b"]])
        self.assertEqual(work.delivered, [])

    def test_close_does_not_wait_out_a_running_pass(self):
        work = Recorder()
        work.hold()
        checks = LiveFindings(work.inspect, work.deliver)
        checks.consider(["a", "b"])
        self.assertTrue(work.started.wait(timeout=5.0))
        started = time.monotonic()
        checks.close()
        self.assertLess(time.monotonic() - started, 1.0)
        work.let_go()

    def test_nothing_is_taken_once_closed(self):
        work = Recorder()
        checks = LiveFindings(work.inspect, work.deliver)
        checks.close()
        self.assertFalse(checks.consider(["a", "b"]))
        self.assertFalse(work.started.wait(timeout=0.3))

    def test_closing_twice_is_harmless(self):
        checks = LiveFindings(lambda frames: frames, lambda run: None)
        checks.close()
        checks.close()


class FailureTests(unittest.TestCase):
    """A view that raises never stops a run."""

    def test_a_failed_pass_is_reported_and_the_worker_lives(self):
        calls = {"n": 0}
        delivered = []

        def inspect(frames):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ValueError("no depth yet")
            return frames

        said = []
        checks = LiveFindings(inspect, delivered.append, on_error=said.append)
        self.addCleanup(checks.close)
        checks.consider(["a", "b"])
        self.assertTrue(settle(lambda: checks.snapshot()["failed"] == 1))
        self.assertIn("no depth yet", checks.snapshot()["error"])
        self.assertIn("The findings check stopped", checks.snapshot()["note"])
        self.assertEqual([str(e) for e in said], ["no depth yet"])

        # And the next one still runs.
        checks.consider(["a", "b", "c"])
        self.assertTrue(settle(lambda: delivered))
        self.assertEqual(checks.snapshot()["error"], "")

    def test_a_failing_deliver_does_not_kill_the_worker(self):
        boom = {"n": 0}

        def deliver(run):
            boom["n"] += 1
            raise RuntimeError("page is gone")

        checks = LiveFindings(lambda frames: frames, deliver)
        self.addCleanup(checks.close)
        checks.consider(["a", "b"])
        self.assertTrue(settle(lambda: boom["n"] == 1))
        checks.consider(["a", "b", "c"])
        self.assertTrue(settle(lambda: boom["n"] == 2))


class ReportingTests(unittest.TestCase):
    """What the page is told about the check itself."""

    def test_the_snapshot_says_how_long_the_last_pass_took(self):
        work = Recorder(seconds=0.3)
        checks = LiveFindings(work.inspect, work.deliver)
        self.addCleanup(checks.close)
        checks.consider(["a", "b", "c"])
        self.assertTrue(settle(lambda: checks.snapshot()["passes"] == 1))
        state = checks.snapshot()
        self.assertGreaterEqual(state["seconds"], 0.25)
        self.assertEqual(state["frames"], 3)
        self.assertFalse(state["running"])

    def test_a_running_pass_says_it_is_running(self):
        work = Recorder()
        work.hold()
        checks = LiveFindings(work.inspect, work.deliver)
        self.addCleanup(checks.close)
        checks.consider(["a", "b"])
        self.assertTrue(settle(lambda: checks.snapshot()["running"]))
        work.let_go()
        self.assertTrue(settle(lambda: not checks.snapshot()["running"]))


if __name__ == "__main__":
    unittest.main()
