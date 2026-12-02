"""The chunked look at what has been found, off the capture loop.

Every few captures the frames so far go through the whole detect-and-cluster
pass so the page can show places while the walk is still happening. That part
is right and stays. What was wrong is where it ran: on the capture thread,
between one frame and the next, so the robot stood still for the length of it.

The cost is not fixed, because the pass redoes every frame it has:

    capture  8     0.9 s
    capture 16     1.9 s
    capture 24     3.3 s
    capture 32     4.8 s
    capture 40     6.4 s

Those are measured on the offline demo's frames, in `docs/thermal-console.md`.
On a real walk each one of them is the robot waiting, and the pause grows the
longer you walk — the opposite of what a progress preview should do.

So this is the same shape as `livemap.LiveMap`, and for the same reason:

- **Capture never waits for the check.** The pass runs on its own thread. The
  capture loop hands over a snapshot of the frame list and carries on.
- **A check that cannot keep up says so.** The page is told, rather than shown
  a list that quietly stopped being current.
- **Nothing is missed by being late.** Each pass starts from every frame
  captured so far, so a skipped check leaves no gap: the next one covers what
  it would have.

One thing is deliberately unlike the map. The map queues frames, because each
frame carries geometry no other frame has. This queues nothing: the slot holds
one snapshot and a newer one replaces it. A waiting snapshot is strictly
contained in the one that would replace it, so running both would spend the
length of a whole pass computing an answer that was already out of date, and a
pass slower than the interval between checks would build a backlog that never
drains.

The preview is a view. The record is the full pass over every frame that runs
the moment capture ends, and nothing here touches it.
"""

from __future__ import annotations

import logging
import queue
import threading
import time

LOG = logging.getLogger("thermal.livefindings")

# How long the worker waits on an empty slot before looking at `closing`
# again. Short enough that closing is not noticeably slow, long enough that an
# idle worker costs nothing.
POLL_S = 0.2
# How long `close` waits for a pass that is already running. Short on purpose:
# its result is dropped anyway, and the full pass over every frame is waiting
# behind it. The thread is a daemon and ends on its own.
CLOSE_S = 0.2


class LiveFindings:
    """The chunked pass on a worker thread, and what is worth saying about it.

    `consider` is called from the capture loop and must stay cheap: it copies
    the frame list — references, not images — leaves it in a one-deep slot and
    returns. Everything expensive happens on the worker.

    Both callables run on the worker:

      inspect(frames) -> run    the detect-and-cluster pass
      deliver(run)              whatever is done with the result

    `deliver` is separate from `inspect` so that a result finished after the
    run has ended can be dropped without being published. That matters: the
    full pass over every frame runs the moment capture stops, and a preview of
    part of the run landing on top of it would replace the record with a
    summary of less than the record.
    """

    def __init__(self, inspect, deliver, on_error=None):
        self.inspect = inspect
        self.deliver = deliver
        self.on_error = on_error
        # One deep, latest wins. See the module docstring.
        self.slot: queue.Queue = queue.Queue(maxsize=1)
        self.lock = threading.Lock()
        self.closing = threading.Event()
        self.thread: threading.Thread | None = None

        self.passes = 0
        self.superseded = 0
        self.failed = 0
        self.running = False
        self.last_seconds = 0.0
        self.last_frames = 0
        self.last_error = ""

    # -- what the capture loop calls ------------------------------------------

    def start(self) -> None:
        """Start the worker if it is not already running.

        Does not clear `closing`: once closed, this stays closed. A check
        arriving after the run ended would publish a view of a run that is
        over, over the full pass that ended it.
        """
        if self.closing.is_set():
            return
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                return
            self.thread = threading.Thread(target=self._run, name="live-findings",
                                           daemon=True)
            self.thread.start()

    def consider(self, frames) -> bool:
        """Offer the frames so far. Never blocks, never raises, never waits.

        Returns whether anything was taken, which is for tests and for the
        caller's own counting; the capture loop does not care and should not
        branch on it.
        """
        if self.closing.is_set():
            return False
        try:
            snapshot = list(frames)
        except Exception:                      # noqa: BLE001 - a view never stops a run
            return False
        if len(snapshot) < 2:
            # One frame has no route and nothing to agree with it. The pass
            # would run and find nothing worth showing.
            return False
        self.start()
        try:
            self.slot.put_nowait(snapshot)
            return True
        except queue.Full:
            pass
        try:
            self.slot.get_nowait()
            self.slot.put_nowait(snapshot)
        except (queue.Empty, queue.Full):      # pragma: no cover - one writer
            return False
        with self.lock:
            self.superseded += 1
        return True

    def close(self, timeout: float = CLOSE_S) -> None:
        self.closing.set()
        thread = self.thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    # -- what the page reads --------------------------------------------------

    def snapshot(self) -> dict:
        """Where the check has got to, including whether it is keeping up."""
        with self.lock:
            return {"passes": self.passes,
                    "running": self.running,
                    "superseded": self.superseded,
                    "failed": self.failed,
                    "seconds": round(self.last_seconds, 2),
                    "frames": self.last_frames,
                    "error": self.last_error,
                    "note": self._note()}

    def _note(self) -> str:
        """One sentence for the page, said plainly or not said at all.

        Called with the lock already held, so it reads attributes and takes
        nothing.
        """
        if self.last_error:
            return (f"The findings check stopped: {self.last_error}. "
                    f"Capture and the written report are unaffected.")
        if self.superseded:
            return (f"Checking is slower than the gap between checks, so "
                    f"{self.superseded} "
                    f"{'was' if self.superseded == 1 else 'were'} overtaken. "
                    f"Each check covers every frame captured so far, so nothing "
                    f"is missed.")
        return ""

    # -- the worker -----------------------------------------------------------

    def _run(self) -> None:
        while not self.closing.is_set():
            try:
                frames = self.slot.get(timeout=POLL_S)
            except queue.Empty:
                continue
            self._once(frames)

    def _once(self, frames) -> None:
        with self.lock:
            self.running = True
        started = time.monotonic()
        try:
            run = self.inspect(frames)
            took = time.monotonic() - started
            if self.closing.is_set():
                # Finished after the run ended. Dropped rather than published:
                # see the class docstring.
                return
            self.deliver(run)
            with self.lock:
                self.passes += 1
                self.last_seconds = took
                self.last_frames = len(frames)
                self.last_error = ""
        except Exception as exc:               # noqa: BLE001 - a view never stops a run
            LOG.debug("findings check failed", exc_info=True)
            with self.lock:
                self.failed += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
            if self.on_error is not None:
                try:
                    self.on_error(exc)
                except Exception:              # noqa: BLE001
                    pass
        finally:
            with self.lock:
                self.running = False
