"""The room filling in while you walk, rather than appearing when you stop.

The pipeline builds its map after capture ends, which is right for the record
and wrong for watching. This integrates each frame as it arrives so the page can
show the room being discovered.

Whether that is affordable was measured before it was built, and the numbers are
in `docs/real-time-mapping.md`: about 150 ms a frame once the map has filled,
climbing from 75 ms over the first twenty and then holding. At a second per
capture that is roughly 15% of the interval. Below about 150 ms per capture it
would not keep up, and nothing has measured what the payload's capture cycle
actually is — so this is built so that being wrong about it is visible rather
than silent.

Three rules follow from that, and they are the whole design:

- **Capture never waits for the map.** Integration happens on its own thread,
  behind a queue. The capture loop hands a frame over and carries on.
- **A map that is behind says so.** The page is told the backlog, not shown a
  room that quietly stopped being current.
- **Nothing is dropped from the record.** When the queue is full the oldest
  frame is dropped *from the live view only*. Every captured frame still goes
  to disk and still goes through the full pipeline at the end, which is what
  the report and the recording are built from.

The live map is a view. A view may be approximate as long as it admits it; the
record may not be either.
"""

from __future__ import annotations

import logging
import queue
import threading

LOG = logging.getLogger("thermal.livemap")

# Deep enough to absorb the spike measured at one frame in ten, shallow enough
# that a map which has genuinely fallen behind says so rather than hiding it in
# a backlog nobody sees.
QUEUE_DEPTH = 8
# What the browser is handed. The pipeline's own map is not thinned; this is.
MAX_POINTS = 24_000
VOXEL_M = 0.10


class LiveMap:
    """A voxel map built on a worker thread, and what it is worth saying about it.

    `integrate` is called from the capture loop and must stay cheap: it puts the
    frame on a queue and returns. Everything expensive happens on the worker.
    """

    def __init__(self, voxel_m: float = VOXEL_M, max_points: int = MAX_POINTS):
        self.voxel_m = voxel_m
        self.max_points = max_points
        self.queue: queue.Queue = queue.Queue(maxsize=QUEUE_DEPTH)
        self.lock = threading.Lock()
        self.closing = threading.Event()
        self.thread: threading.Thread | None = None

        self.map = None
        self.points: list = []
        self.integrated = 0
        self.dropped = 0
        self.failed = 0
        self.last_error = ""

    # -- what the capture loop calls ------------------------------------------

    def start(self) -> None:
        """Start the worker if it is not already running.

        Deliberately does not clear `closing`. It used to, which meant a frame
        arriving after `close()` restarted the worker — a run that had ended
        would quietly resume building its map. Once closed, this stays closed.
        """
        if self.closing.is_set():
            return
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                return
            self.thread = threading.Thread(target=self._run, name="live-map", daemon=True)
            self.thread.start()

    def integrate(self, frame) -> None:
        """Hand a frame over. Never blocks, never raises, never waits."""
        if frame is None or getattr(frame, "rgbd", None) is None:
            return
        if self.closing.is_set():
            return
        self.start()
        try:
            self.queue.put_nowait(frame.rgbd)
        except queue.Full:
            # The live view falls behind. The record does not: this frame is
            # already captured and still goes through the full pipeline.
            try:
                self.queue.get_nowait()
                self.queue.put_nowait(frame.rgbd)
            except (queue.Empty, queue.Full):
                pass
            with self.lock:
                self.dropped += 1

    def close(self) -> None:
        self.closing.set()
        thread = self.thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    # -- what the page reads --------------------------------------------------

    def snapshot(self) -> dict:
        """Where the map has got to, including how far behind it is."""
        with self.lock:
            behind = self.queue.qsize()
            return {"integrated": self.integrated,
                    "behind": behind,
                    "dropped": self.dropped,
                    "points": len(self.points),
                    "error": self.last_error,
                    "note": self._note(behind)}

    def cloud(self) -> list:
        with self.lock:
            return list(self.points)

    def _note(self, behind: int) -> str:
        """One sentence for the page. Said plainly, or not said at all."""
        if self.last_error:
            return f"The live map stopped: {self.last_error}. The run is unaffected."
        if self.dropped:
            return (f"The map is skipping frames to keep up — {self.dropped} so far. "
                    f"Every frame is still captured and still goes into the report; "
                    f"only this picture is missing them.")
        if behind > 2:
            return f"The map is {behind} frames behind and catching up."
        return ""

    # -- the worker -----------------------------------------------------------

    def _run(self) -> None:
        from scope.mapping import MapConfig, VoxelMap
        while not self.closing.is_set():
            try:
                rgbd = self.queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                with self.lock:
                    mapping = self.map
                if mapping is None:
                    mapping = VoxelMap(MapConfig.around_frames([rgbd], self.voxel_m))
                    with self.lock:
                        self.map = mapping
                mapping.integrate(rgbd)
                points, colours, _ = mapping.cloud()
                thinned = self._thin(points, colours)
                with self.lock:
                    self.points = thinned
                    self.integrated += 1
                    self.last_error = ""
            except Exception as exc:           # noqa: BLE001 - a view never stops a run
                LOG.debug("live map integrate failed", exc_info=True)
                with self.lock:
                    self.failed += 1
                    self.last_error = f"{type(exc).__name__}: {exc}"
            finally:
                self.queue.task_done()

    def _thin(self, points, colours) -> list:
        """What the browser gets: the map, sampled down to something drawable."""
        import numpy as np
        if points is None or not len(points):
            return []
        # Ceiling, then a hard slice. Integer division alone undershoots: 88
        # points with a cap of 50 gives a step of 1 and returns all 88, so the
        # cap was not a cap. A test now holds it to the number.
        step = max(1, -(-len(points) // self.max_points))
        points = points[::step][:self.max_points]
        colours = (colours[::step][:self.max_points]
                   if colours is not None and len(colours) else None)
        out = []
        for index, (x, y, z) in enumerate(np.asarray(points)[:, :3]):
            if colours is not None and index < len(colours):
                r, g, b = (int(v) for v in colours[index][:3])
            else:
                r = g = b = 150
            out.append([round(float(x), 2), round(float(y), 2), round(float(z), 2), r, g, b])
        return out
