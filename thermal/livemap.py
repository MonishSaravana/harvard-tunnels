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

What the map draws with is temperature rather than camera colour, because a
thermal inspection's picture of a room should show where the heat is. A voxel
map carries one colour per cell and nothing else, so the difference above
local background rides in those channels and is read back out for the page.
`heat_rgbd` below is where that happens, and says how.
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

# How much hotter than its surroundings a point can be before the encoding
# below stops distinguishing it. A multiple of the detector's own threshold
# rather than a temperature, so it means the same thing in a radiometric
# stream and a colourised one. Everything above it draws as the top of the
# ramp, which loses the difference between very hot and extremely hot and
# keeps the difference that matters, between ordinary and hot.
HEAT_SPAN_FACTOR = 2.5
# A voxel averages whatever was pointed at it. Below this fraction of its
# samples carrying a temperature, the mean is too thin to divide back out: a
# single pixel caught on the edge of the IR field of view would be amplified
# nearly sevenfold, and one stray warm pixel would paint a whole voxel.
HEAT_COVERAGE_FLOOR = 0.15


def heat_span(units: str, delta: float | None = None) -> float:
    """The range the encoding below covers, in the thermal frame's own units."""
    from .detect import DetectorConfig
    from .frames import CELSIUS
    config = DetectorConfig()
    threshold = float(delta) if delta and units == CELSIUS else config.threshold(units)
    return threshold * HEAT_SPAN_FACTOR


def heat_rgbd(rgbd, thermal, span: float):
    """The depth frame with temperature where its camera colour used to be.

    A voxel map accumulates one colour per cell and nothing else, so a
    temperature that is going to survive the map has to travel in the colour
    channels. This is not a picture and is never shown as one:

      channel 0  how far above its local background this pixel reads, scaled
                 into 0-255 over `span` and clamped at both ends
      channel 1  255 where the thermal camera covered this depth pixel, 0
                 where it did not
      channel 2  unused

    Both channels are summed per voxel and divided by the same sample count,
    so dividing one mean by the other recovers the mean difference over the
    covered samples alone. That is the point of carrying coverage separately:
    the IR camera sees a narrower field than the depth camera, so a surface is
    routinely walked past once in thermal view and once outside it, and
    averaging a real temperature with a zero would cool it for no reason.

    The difference is against the local background, never an absolute reading.
    The payload is uncalibrated and a warm pocket lifts a whole frame at once;
    a difference measured inside one frame survives both. Cold is clamped
    away: the detector is one-sided and so is this.

    Returns None when there is no thermal image to read or no scale to read it
    against, which is the caller's signal that this map holds camera colour
    and not temperature.
    """
    from dataclasses import replace
    import numpy as np
    from .detect import DetectorConfig, background_map
    from .findings import thermal_to_depth_index

    if rgbd is None or thermal is None or span <= 0:
        return None
    values = np.asarray(thermal.values, dtype=float)
    background, _coarse = background_map(
        values, DetectorConfig().scaled_for(thermal))
    delta = np.clip(values - background, 0.0, span)

    u, v, inside = thermal_to_depth_index(thermal.intrinsics, rgbd.intrinsics)
    scaled = np.rint(delta[v, u] / span * 255.0).astype(np.uint8)
    encoded = np.zeros_like(rgbd.rgb)
    encoded[..., 0] = np.where(inside, scaled, 0)
    encoded[..., 1] = np.where(inside, 255, 0)
    return replace(rgbd, rgb=encoded)


def read_heat(red: float, green: float, span: float) -> float | None:
    """Back out the difference a point was shown, or None where nothing looked.

    The map stores the colour mean as a byte, so this reads to about span/255 —
    a twentieth of a degree at the default threshold — divided by the coverage.
    """
    coverage = float(green) / 255.0
    if coverage < HEAT_COVERAGE_FLOOR:
        return None
    return min(float(red) / 255.0 / coverage, 1.0) * span


class LiveMap:
    """A voxel map built on a worker thread, and what it is worth saying about it.

    `integrate` is called from the capture loop and must stay cheap: it puts the
    frame on a queue and returns. Everything expensive happens on the worker.
    """

    def __init__(self, voxel_m: float = VOXEL_M, max_points: int = MAX_POINTS,
                 delta: float | None = None):
        self.voxel_m = voxel_m
        self.max_points = max_points
        # The detector threshold in force when the run started, which sets the
        # range the heat encoding covers. Fixed for the map's life: the voxel
        # sums are in those units already, so changing it halfway would make
        # the cells integrated before the change mean something else.
        self.delta = delta
        self.heat_span = 0.0
        self.heat_units = ""
        # None until the first frame says which this map is. A map that has
        # ever held camera colour must not have a temperature read out of it.
        self.heat = None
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
        """Hand a frame over. Never blocks, never raises, never waits.

        The thermal image goes on the queue beside the depth one, as a
        reference and nothing more. Turning it into something the map can
        carry costs a background estimate over the whole frame, which is the
        same work the detector does, and it happens on the worker where it
        cannot delay a capture.
        """
        if frame is None or getattr(frame, "rgbd", None) is None:
            return
        if self.closing.is_set():
            return
        thermal = getattr(frame, "thermal", None)
        if thermal is not None and not self.heat_span:
            with self.lock:
                self.heat_units = thermal.units
                self.heat_span = heat_span(thermal.units, self.delta)
        self.start()
        item = (frame.rgbd, thermal)
        try:
            self.queue.put_nowait(item)
        except queue.Full:
            # The live view falls behind. The record does not: this frame is
            # already captured and still goes through the full pipeline.
            try:
                self.queue.get_nowait()
                self.queue.put_nowait(item)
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
                    "heat": self.heat_scale(),
                    "error": self.last_error,
                    "note": self._note(behind)}

    def heat_scale(self) -> dict | None:
        """What the numbers on each point mean, or None if they are not there."""
        if not self.heat or self.heat_span <= 0:
            return None
        return {"units": self.heat_units,
                "span": round(self.heat_span, 2),
                "threshold": round(self.heat_span / HEAT_SPAN_FACTOR, 2)}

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
        from dataclasses import replace
        from scope.mapping import MapConfig, VoxelMap
        while not self.closing.is_set():
            try:
                rgbd, thermal = self.queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                with self.lock:
                    mapping, span = self.map, self.heat_span
                carried = heat_rgbd(rgbd, thermal, span)
                if self.heat is None:
                    with self.lock:
                        self.heat = carried is not None
                if self.heat:
                    # A frame that arrives without a usable thermal image still
                    # contributes its geometry, with every pixel marked as
                    # uncovered. Letting its camera colour through instead
                    # would put a temperature on points nothing measured.
                    import numpy as np
                    rgbd = carried if carried is not None else replace(
                        rgbd, rgb=np.zeros_like(rgbd.rgb))
                if mapping is None:
                    mapping = VoxelMap(MapConfig.around_frames([rgbd], self.voxel_m))
                    with self.lock:
                        self.map = mapping
                mapping.integrate(rgbd)
                points, colours, _ = mapping.cloud()
                thinned = self._thin(points, colours, span if self.heat else 0.0)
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

    def _thin(self, points, colours, span: float = 0.0) -> list:
        """What the browser gets: the map, sampled down to something drawable.

        Four numbers a point: where it is, and how far above its surroundings
        it read. The fourth is null where the thermal camera never covered it,
        which the page draws as structure rather than as cold. The camera's own
        colour is not sent — the page has never drawn with it, and at this
        point density photographic colour is confetti.
        """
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
            heat = None
            if span > 0 and colours is not None and index < len(colours):
                heat = read_heat(colours[index][0], colours[index][1], span)
            out.append([round(float(x), 2), round(float(y), 2), round(float(z), 2),
                        None if heat is None else round(heat, 2)])
        return out
