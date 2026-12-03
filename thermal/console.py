"""A browser console for a thermal run: start it, set it, watch it.

The run already printed everything worth knowing. It printed it as a scrolling
transcript, which is the wrong shape for watching: seconds per capture, percent
with depth and the payload temperature each arrive once and scroll away. This
puts those in a fixed place, puts the knobs behind labelled controls, and shows
the frames as they arrive.

Nothing here moves the robot, and that is checked rather than claimed:
`tests/test_thermal_live.py` walks every import in this package, including this
module, and fails on a lease or a command client. Driving stays elsewhere. See
`docs/thermal-console.md` for why driving is not here and for what the lease
does and does not stop.

The console can hold an E-stop, and holds none until asked. That is not a
contradiction of the paragraph above: an E-stop endpoint can only ever stop the
robot, never move it, which is why it is the one piece of robot authority this
package is allowed to take. It exists because the tablet is not always
connected, and the alternative was a second terminal window nobody watches.

Two buttons on the page, and they are not the same button.

  End recording  stops capturing and writes the report. It is what Ctrl-C does
                 in a terminal. It does nothing to the robot.
  STOP           cuts motor power, and only appears once this console holds an
                 E-stop. While it does, closing this window also stops the
                 robot, because the endpoint stops answering.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import urlsplit
import webbrowser

from .bringup import Watch
from .estop_hold import EstopHold, EstopHoldError

WEB = Path(__file__).parent / "web"
# About this many columns of temperatures go to the page for the readout. Finer
# than a pointer resolves over a panel, coarser than the sensor, small enough
# to fetch once a frame.
READING_GRID_WIDTH = 160
# A run is long; the browser polls slowly and the numbers still look live.
POLL_HINT_MS = 700
# The live point cloud is a sketch of the room, not the map. These keep it one.
CLOUD_STRIDE = 10
CLOUD_PER_FRAME = 420
CLOUD_MAX = 24_000
# Nobody should be able to ask this for an unbounded number of frames.
LIMITS = {"frames": (1, 500), "period": (0.0, 60.0), "chunk": (0, 100),
          "delta": (0.5, 40.0), "max_payload_c": (20.0, 60.0),
          "max_battery_c": (20.0, 70.0), "max_motor_c": (40.0, 110.0),
          "stride": (1, 200)}
# Where the run happens. Two of these contact a robot and two of them do not,
# and the difference decides what the page is allowed to claim.
PLACES = ("room", "tunnel", "demo", "footage")
OFFLINE = ("demo", "footage")
# A TUM RGB-D sequence is three index files beside two directories of PNGs.
# Nothing else in the directory is opened.
FOOTAGE_INDEX = ("rgb.txt", "depth.txt", "groundtruth.txt")


def footage_root(raw: str) -> Path:
    """The footage directory, checked before anything is started from it.

    The page can name any directory on this machine, so the refusal happens
    here, before the run thread exists, and says which file was missing. The
    alternative was a traceback half a minute into a render, by which time the
    page has already said a run is going.
    """
    text = (raw or "").strip()
    if not text:
        raise ValueError(
            "Name the footage directory first: the one holding rgb.txt. "
            "docs/footage.md has the download.")
    root = Path(text).expanduser()
    if not root.is_dir():
        raise ValueError(f"No such directory: {root}")
    missing = [name for name in FOOTAGE_INDEX if not (root / name).is_file()]
    if missing:
        raise ValueError(
            f"{root} does not look like a TUM RGB-D sequence: "
            f"{', '.join(missing)} missing. docs/footage.md has the download.")
    return root


def _clamp(name: str, value: float) -> float:
    low, high = LIMITS[name]
    return max(low, min(high, value))


@dataclass
class Settings:
    """What the form sends. Every field has the CLI's default and the CLI's meaning."""

    place: str = "room"                 # room | tunnel | demo | footage
    host: str = "192.168.80.3"
    user: str = "user"
    frames: int = 24
    period: float = 0.0
    chunk: int = 8
    delta: float | None = None
    mode: str = "auto"
    max_payload_c: float = 42.0
    max_battery_c: float = 52.0
    max_motor_c: float = 85.0
    realistic: bool = False
    # Only read when place is "footage": the sequence directory, and how much
    # of the 30 Hz recording to keep. 24 turns it into a walk of about 1.25 Hz,
    # which is the Spot CAM+IR decimated the way a real run decimates it.
    footage_path: str = ""
    stride: int = 24
    route: str = ""
    previous: str = ""

    @classmethod
    def from_request(cls, data: dict) -> "Settings":
        """Build from the browser, trusting nothing it sent."""
        def text(key, default, allowed=None):
            value = data.get(key, default)
            if not isinstance(value, str) or len(value) > 200:
                return default
            if allowed is not None and value not in allowed:
                return default
            return value

        def directory(key):
            # Longer than the other strings are allowed to be: a sequence can
            # sit deep in somebody's home. Still bounded, and `footage_root` is
            # what actually decides whether it can be run from.
            value = data.get(key, "")
            if not isinstance(value, str) or len(value) > 1000:
                return ""
            return value.strip()

        def number(key, default, cast):
            value = data.get(key, default)
            if value in (None, ""):
                return default
            try:
                return cast(_clamp(key, float(value)))
            except (TypeError, ValueError):
                return default

        # route and previous reach no working code: `bringup` has no --route or
        # --previous and `run_bringup` reads neither, so anything sent here
        # would be accepted and then silently ignored. Refusing is the honest
        # answer until a repeat visit is actually startable from the page.
        for unsupported in ("route", "previous"):
            if data.get(unsupported):
                raise ValueError(
                    f"{unsupported} is not supported yet: a repeat visit cannot be "
                    f"started from this page. Use the launcher's third choice.")

        return cls(
            place=text("place", "room", set(PLACES)),
            host=text("host", "192.168.80.3"),
            user=text("user", "user"),
            frames=number("frames", 24, int),
            period=number("period", 0.0, float),
            chunk=number("chunk", 8, int),
            delta=number("delta", None, float) if data.get("delta") not in (None, "") else None,
            mode=text("mode", "auto", {"auto", "radiometric", "colourised"}),
            max_payload_c=number("max_payload_c", 42.0, float),
            max_battery_c=number("max_battery_c", 52.0, float),
            max_motor_c=number("max_motor_c", 85.0, float),
            realistic=bool(data.get("realistic")),
            footage_path=directory("footage_path"),
            stride=number("stride", 24, int),
            route=text("route", ""),
            previous=text("previous", ""),
        )

    def remembered(self) -> dict:
        """What is worth carrying to the next run. Never the password."""
        return {"place": self.place, "host": self.host, "user": self.user,
                "frames": self.frames, "period": self.period, "chunk": self.chunk,
                "delta": self.delta, "mode": self.mode,
                "max_payload_c": self.max_payload_c,
                "max_battery_c": self.max_battery_c,
                "max_motor_c": self.max_motor_c,
                "realistic": self.realistic,
                "footage_path": self.footage_path, "stride": self.stride}

    def as_namespace(self, output: Path) -> argparse.Namespace:
        """The same namespace the CLI builds, so the run path is the one already tested."""
        return argparse.Namespace(
            host=None if self.place in OFFLINE else self.host,
            user=self.user, password=None, output=str(output),
            frames=self.frames, period=self.period, chunk=self.chunk,
            delta=self.delta, mode=self.mode,
            max_payload_c=self.max_payload_c, max_battery_c=self.max_battery_c,
            max_motor_c=self.max_motor_c,
            tunnel=self.place == "tunnel", room=self.place == "room",
            no_height_band=False, no_open=True, no_recording=False,
            # Carried for the live path; `bringup` has no --route/--previous and
            # ignores both, so a repeat visit is not startable from here yet.
            route=self.route or None, previous=self.previous or None,
            expected_pan=None, expected_tilt=None, visual=None, depth=None,
            duration=None, place="room", realistic=self.realistic)


class RunState:
    """Everything the page shows, behind one lock.

    Readers take a copy. The run thread is the only writer. Images are kept as
    the latest frame rather than as encoded bytes, because encoding every frame
    would cost more than the capture does and nobody looks at most of them.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self, settings: Settings | None = None, output: Path | None = None):
        with self.lock:
            self.settings = settings
            self.output = output
            self.running = False
            self.started_at = None
            self.finished_at = None
            self.phase = None
            self.phase_name = ""
            self.stages = []
            self.transcript = []
            self.captures = 0
            self.wanted = settings.frames if settings else 0
            self.mode = ""
            self.cycle_s = 0.0
            self.depth_percent = None
            self.payload_c = None
            self.battery_c = None
            self.findings = 0
            self.hottest = None
            self.sightings = 0
            self.unplaced = {}
            self.mispointed = 0
            self.route_points = []
            self.finding_marks = []
            # The walk's surfaces, thinned hard. This is a live view, not the
            # map: the real one is built by the pipeline and written to the
            # recording. Capped so a long run cannot grow it without bound.
            self.cloud = []
            # The room filling in as it is walked, integrated on its own worker.
            # Replaced per run so one run never shows another's map.
            if getattr(self, "livemap", None) is not None:
                self.livemap.close()
            from .livemap import LiveMap
            self.livemap = LiveMap(delta=getattr(settings, "delta", None)
                                   if settings else None)
            # What the numbers on the sketch's points mean, until the built
            # map takes over and answers for itself.
            self.cloud_heat = None
            # A picture of each place, by its number on the list. Replaced
            # whenever a better sighting arrives, and dropped with the run.
            self.finding_shots = {}
            # The worker running the chunked findings check, once the run has
            # started one. Here only so the page can say whether it is keeping
            # up; nothing reads a finding out of it.
            if getattr(self, "checks", None) is not None:
                self.checks.close()
            self.checks = None
            self.units = "celsius"
            self.frame = None
            self.frame_id = ""
            self.stop_requested = False
            self.error = ""
            self.result = None

    def snapshot(self) -> dict:
        with self.lock:
            settings = self.settings
            elapsed = (time.monotonic() - self.started_at) if self.started_at else 0.0
            return {
                "running": self.running,
                "place": settings.place if settings else None,
                "demo": bool(settings and settings.place == "demo"),
                # Whether a robot is involved at all, which is what decides
                # whether the four robot readings staying empty is correct or
                # is a fault. "demo" alone stopped being that question once a
                # second offline place existed.
                "offline": bool(settings and settings.place in OFFLINE),
                "output": str(self.output) if self.output else None,
                "elapsed_s": round(elapsed, 1),
                "phase": self.phase,
                "phase_name": self.phase_name,
                "stages": list(self.stages),
                "transcript": list(self.transcript[-400:]),
                "captures": self.captures,
                "wanted": self.wanted,
                "mode": self.mode,
                "cycle_s": round(self.cycle_s, 2) if self.cycle_s else None,
                "depth_percent": self.depth_percent,
                "payload_c": self.payload_c,
                "battery_c": self.battery_c,
                "limits": {"payload": settings.max_payload_c if settings else None,
                           "battery": settings.max_battery_c if settings else None,
                           "motor": settings.max_motor_c if settings else None},
                "findings": self.findings,
                "hottest": self.hottest,
                "sightings": self.sightings,
                "unplaced": dict(self.unplaced),
                "mispointed": self.mispointed,
                "units": self.units,
                "route": list(self.route_points),
                "marks": list(self.finding_marks),
                "frame_id": self.frame_id,
                "cloud_points": len(self.cloud),
                "map": self.livemap.snapshot() if self.livemap else None,
                "checks": self.checks.snapshot() if self.checks else None,
                "has_frame": self.frame is not None,
                "has_visual": self.frame is not None and self.frame.rgbd is not None,
                "stopping": self.stop_requested,
                "error": self.error,
                "result": self.result,
            }


class ConsoleWatch(Watch):
    """The run talking to the page. Every method here must be cheap and must not raise."""

    def __init__(self, state: RunState):
        self.state = state

    def line(self, text: str) -> None:
        with self.state.lock:
            self.state.transcript.append(text)
            if len(self.state.transcript) > 2000:
                del self.state.transcript[:1000]

    def stage(self, stage) -> None:
        with self.state.lock:
            self.state.stages.append(stage.summary())
        self._read_stage_numbers(stage)

    def _read_stage_numbers(self, stage) -> None:
        """Pull the two numbers worth watching out of the payload checks.

        The detail strings are written for a person, so this reads them
        defensively: anything it cannot parse is left as None rather than
        guessed at, and a missing number shows as a dash on the page.
        """
        detail = (stage.detail or "")
        if not stage.ok:
            return
        if "with depth" in detail:
            for token in detail.replace("%", " % ").split():
                try:
                    value = float(token)
                except ValueError:
                    continue
                if 0.0 <= value <= 100.0:
                    with self.state.lock:
                        self.state.depth_percent = round(value, 1)
                    return

    def phase(self, number: int, name: str) -> None:
        with self.state.lock:
            self.state.phase, self.state.phase_name = number, name

    def capture(self, taken: int, wanted: int, mode: str, cycle_s: float, frame) -> None:
        temperatures = (frame.truth or {}).get("temperatures", {}) if frame.truth else {}
        payload = temperatures.get("payload_c") or {}
        battery = temperatures.get("battery_c")
        with self.state.lock:
            self.state.captures = taken
            self.state.wanted = wanted
            self.state.mode = mode
            self.state.cycle_s = cycle_s
            self.state.frame = frame
            self.state.frame_id = frame.frame_id
            self.state.units = frame.thermal.units
            if payload:
                self.state.payload_c = round(max(payload.values()), 1)
            if isinstance(battery, (int, float)):
                self.state.battery_c = round(float(battery), 1)
            position = frame.thermal.T_world_camera[:3, 3]
            self.state.route_points.append([round(float(position[0]), 3),
                                            round(float(position[1]), 3)])
        self._add_to_cloud(frame)
        # Hands the frame over and returns; the integrate happens elsewhere, so
        # a slow map never delays a capture.
        try:
            self.state.livemap.integrate(frame)
        except Exception:                      # noqa: BLE001 - a view never stops a run
            pass

    def _add_to_cloud(self, frame) -> None:
        """A thinned sample of this frame's surfaces, in world coordinates.

        Every frame contributes a few hundred points at most and the total is
        capped, so the browser is drawing a sketch of the room rather than the
        map. The map itself is the pipeline's, and is written to the recording.

        Each point carries how far above its local background the thermal
        camera read it, by the same encoding the built map uses, so the two
        sources draw identically and the picture does not change character
        when the worker catches up. Here the encoding is exact: there is no
        voxel averaging to divide back out.
        """
        if frame.rgbd is None:
            return
        try:
            import numpy as np
            from scope.data import camera_to_world, project_depth
            from .livemap import HEAT_SPAN_FACTOR, heat_rgbd, heat_span, read_heat
            with self.state.lock:
                settings = self.state.settings
            span = heat_span(frame.thermal.units,
                             getattr(settings, "delta", None) if settings else None)
            carried = heat_rgbd(frame.rgbd, frame.thermal, span)
            points, colours, _z = project_depth(carried or frame.rgbd,
                                                stride=CLOUD_STRIDE)
            if not len(points):
                return
            if len(points) > CLOUD_PER_FRAME:
                keep = np.linspace(0, len(points) - 1, CLOUD_PER_FRAME).astype(int)
                points, colours = points[keep], colours[keep]
            world = camera_to_world(points, frame.rgbd.T_world_camera)
            if carried is None:
                fresh = [[round(float(x), 2), round(float(y), 2), round(float(z), 2),
                          None] for x, y, z in world]
                scale = None
            else:
                fresh = []
                for (x, y, z), (red, green, _b) in zip(world, colours):
                    heat = read_heat(red, green, span)
                    fresh.append([round(float(x), 2), round(float(y), 2),
                                  round(float(z), 2),
                                  None if heat is None else round(heat, 2)])
                scale = {"units": frame.thermal.units, "span": round(span, 2),
                         "threshold": round(span / HEAT_SPAN_FACTOR, 2)}
        except Exception:                      # noqa: BLE001 - a sketch never stops a run
            return
        with self.state.lock:
            self.state.cloud_heat = scale
            self.state.cloud.extend(fresh)
            if len(self.state.cloud) > CLOUD_MAX:
                # Thin the whole thing rather than dropping the start, so the
                # room does not lose the part that was walked first.
                self.state.cloud = self.state.cloud[::2]

    def _keep_shots(self, run, marks) -> None:
        """A picture of each place, kept for the page to ask for.

        Rendered here rather than on request because the frames are in hand
        here and nowhere else: the console keeps the latest frame and the run
        folder, not the stack. The cost is two small JPEGs per finding per
        chunk, against the whole detect-and-cluster pass that has just run,
        and a finding whose best sighting has not changed is skipped.

        A failure drops the picture, never the finding. A place found is the
        thing that matters; a photograph of it is a convenience.
        """
        frames = {f.frame_id: f for f in getattr(run, "frames", None) or []}
        findings = sorted(run.findings, key=lambda f: f.finding_id)
        fresh: dict[int, dict] = {}
        with self.state.lock:
            had = dict(self.state.finding_shots)
        for mark, finding in zip(marks, findings):
            best = max(finding.observations, key=lambda o: o.peak_delta,
                       default=None)
            frame = frames.get(best.frame_id) if best is not None else None
            if frame is None:
                continue
            known = had.get(mark["n"])
            if known and known.get("id") == best.observation_id:
                fresh[mark["n"]] = known
                mark["shots"] = list(known["shots"])
                continue
            shots = {}
            for kind in ("thermal", "visual"):
                if kind == "visual" and frame.rgbd is None:
                    continue
                try:
                    shots[kind] = finding_shot(frame, best, kind)
                except Exception:              # noqa: BLE001 - a picture never stops a run
                    continue
            if not shots:
                continue
            fresh[mark["n"]] = {"id": best.observation_id, "shots": sorted(shots),
                                "bytes": shots}
            mark["shots"] = sorted(shots)
        with self.state.lock:
            self.state.finding_shots = fresh

    def checking(self, checks) -> None:
        with self.state.lock:
            self.state.checks = checks

    def findings(self, run) -> None:  # noqa: C901 - one record, read in one place
        """The whole finding record, not a count and a dot.

        The page had the number of findings and a mark on the map for each, so
        it could say how many and roughly where and nothing about what: not the
        difference, not the address you would walk to, not how many frames
        agreed, not why one was set aside. All of that is already on the
        finding and on `run.finding_routes`. It only had nowhere to go.

        Anything a partial run has not worked out yet is left out of the dict
        rather than sent as a zero, because the page draws what it is given and
        a zero would read as a measurement.
        """
        routes = getattr(run, "finding_routes", {}) or {}
        marks = []
        for number, finding in enumerate(sorted(run.findings, key=lambda f: f.finding_id), 1):
            centre = getattr(finding, "position", None)
            if centre is None or len(centre) < 2:
                continue
            mark = {"n": number,
                    "x": round(float(centre[0]), 3),
                    "y": round(float(centre[1]), 3),
                    "delta": round(float(finding.peak_delta), 1),
                    "reported": bool(finding.reported)}
            where = routes.get(finding.finding_id)
            if where is not None:
                mark["where"] = where.describe()
            for key, value in (("height_m", getattr(finding, "height_m", None)),
                               ("sigma_m", getattr(finding, "position_sigma_m", None)),
                               ("range_m", getattr(finding, "closest_range_m", None)),
                               ("spread_m", getattr(finding, "viewpoint_spread_m", None))):
                if isinstance(value, (int, float)):
                    mark[key] = round(float(value), 3)
            sightings = getattr(finding, "sightings", None)
            if isinstance(sightings, int):
                mark["sightings"] = sightings
            mark.update(best_sighting(finding))
            if not finding.reported:
                mark["set_aside"] = finding.suppressed_short or finding.suppressed or ""
                mark["why"] = finding.suppressed_note or ""
            marks.append(mark)
        # Hot regions the run saw and could not place, counted by the reason.
        # These are the gap between "the detector fired" and "a finding came
        # out", and the only record of them was a file nobody opens mid-run.
        # The run counts them for its own summary already, so this takes that
        # rather than counting them a second way that could disagree with it.
        unplaced = dict(getattr(run, "unplaced_reasons", None) or {})

        self._keep_shots(run, marks)

        with self.state.lock:
            self.state.unplaced = unplaced
            self.state.mispointed = int(getattr(run, "mispointed_frames", 0) or 0)
            self.state.findings = len(run.findings)
            self.state.sightings = run.frame_detections
            self.state.units = run.units
            self.state.finding_marks = marks
            hottest = max((f.peak_delta for f in run.findings), default=None)
            self.state.hottest = round(float(hottest), 1) if hottest is not None else None

    def stopping(self) -> bool:
        with self.state.lock:
            return self.state.stop_requested


def _jpeg(array) -> bytes:
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(array).convert("RGB").save(buffer, format="JPEG", quality=82)
    return buffer.getvalue()


def render_view(frame, kind: str) -> bytes | None:
    """One of the three pictures, drawn from the latest frame.

    Drawn on request rather than per capture: most frames are never looked at,
    and the encode costs more than the capture it would be competing with.
    """
    import numpy as np
    from .viewer import false_colour, thermal_over_visual

    thermal = frame.thermal
    values = thermal.values
    low, high = float(np.percentile(values, 1)), float(np.percentile(values, 99))
    high = max(high, low + 1e-3)
    if kind == "thermal":
        return _jpeg(false_colour(values, low, high))
    if frame.rgbd is None:
        return None
    if kind == "visual":
        return _jpeg(frame.rgbd.rgb)
    if kind == "depth":
        # Near is bright. Pixels with no depth stay black, which is the thing
        # worth seeing: they are where a finding cannot be placed.
        depth = frame.rgbd.depth_m
        usable = np.isfinite(depth) & (depth > 0)
        if not usable.any():
            return _jpeg(np.zeros(depth.shape + (3,), dtype=np.uint8))
        near, far = float(np.percentile(depth[usable], 2)), float(np.percentile(depth[usable], 98))
        scaled = np.clip((depth - near) / max(far - near, 1e-6), 0.0, 1.0)
        import matplotlib
        painted = matplotlib.colormaps["viridis"](1.0 - scaled)[..., :3]
        painted[~usable] = 0.0
        return _jpeg((painted * 255).astype(np.uint8))
    if kind == "overlay":
        blended, _box = thermal_over_visual(values, thermal.intrinsics,
                                            frame.rgbd.rgb, frame.rgbd.intrinsics,
                                            low=low, high=high)
        return _jpeg(blended)
    return None


# How much room around a finding its picture shows. A crop tight to the hot
# region is a picture of the hot region and says nothing about where it is;
# the point of this picture is what the thing is attached to.
SHOT_MARGIN = 1.8
SHOT_MAX_PX = 320
# And a floor under that, as a fraction of the thermal frame. The smallest
# region the detector will report is about six pixels across, and six pixels
# grown by the margin is a sixteen-pixel picture of a hot spot — which is a
# picture of the hot spot and nothing of what it is attached to. Taken in
# thermal pixels and scaled with everything else, so both crops still cover
# the same angle.
SHOT_FLOOR = 0.06


def best_sighting(finding) -> dict:
    """The numbers from the frame that saw this place most clearly.

    A finding is several sightings fused, and the fused position is the right
    answer for *where*. For *what*, one sighting has to be picked, because an
    average of two bounding boxes seen from different angles is a box that
    was never measured. The hottest one is picked: it is the sighting the
    reported difference already comes from, so the picture and the number
    agree about which frame they are talking about.

    Everything here is from that one sighting and is labelled as such on the
    page. The size is the extent of the projected points in metres, which is
    the size of the warm patch and not the size of whatever is behind it.
    """
    observations = list(getattr(finding, "observations", None) or [])
    if not observations:
        return {}
    best = max(observations, key=lambda o: o.peak_delta)
    span = [float(high - low) for low, high in zip(best.low, best.high)]
    out = {
        "frame": best.frame_id,
        "background": round(float(best.background), 1),
        "area_px": int(best.area_px),
        "depth_px": int(best.support_pixels),
        "depth_fraction": round(float(best.valid_depth_fraction), 2),
        "size_m": [round(value, 2) for value in span],
        # The longest side, which is the one number worth reading at a glance.
        "across_m": round(max(span), 2),
        "seen_from_m": round(float(best.range_m), 2),
        "median_delta": round(float(finding.median_delta), 1),
    }
    return out


def finding_shot(frame, observation, kind: str, margin: float = SHOT_MARGIN) -> bytes:
    """A picture of one place: what the camera saw there, cropped.

    `kind` is "visual" for the colour camera and "thermal" for the false
    colour. Both are cropped to the same part of the world, so they can be
    read against each other — the thermal says which patch is warm, the
    visual says what that patch is attached to.

    They are not the same lens and this does not pretend otherwise: the box
    is measured in thermal pixels and carried into the colour frame through
    the same shared-centre assumption the rest of the placement uses, so a
    near object is offset between the two. The page says so.
    """
    import numpy as np
    from PIL import Image

    from .findings import thermal_to_depth_index
    from .viewer import false_colour

    thermal = frame.thermal
    x0, y0, x1, y1 = observation.box_xyxy
    # Grown around its own centre, and square, so the two crops line up and a
    # long thin region is not shown as a sliver.
    half = max((x1 - x0, y1 - y0)) * margin / 2.0
    half = max(half, thermal.intrinsics.width * SHOT_FLOOR)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

    if kind == "thermal":
        values = np.asarray(thermal.values, dtype=float)
        low, high = float(np.percentile(values, 1)), float(np.percentile(values, 99))
        picture = false_colour(values, low, max(high, low + 1e-3))
        box = _square(cx, cy, half, picture.shape[1], picture.shape[0])
    else:
        rgbd = frame.require_rgbd()
        picture = np.asarray(rgbd.rgb)
        # Thermal pixel -> depth pixel is the inverse of the map used for
        # placement, so it is derived from that map rather than written again.
        u, v, _inside = thermal_to_depth_index(thermal.intrinsics, rgbd.intrinsics)
        here = (u == int(round(cx))) & (v == int(round(cy)))
        if here.any():
            yy, xx = np.nonzero(here)
            dcx, dcy = float(xx.mean()), float(yy.mean())
        else:
            dcx = cx * rgbd.intrinsics.width / thermal.intrinsics.width
            dcy = cy * rgbd.intrinsics.height / thermal.intrinsics.height
        scale = rgbd.intrinsics.fx / max(thermal.intrinsics.fx, 1e-6)
        box = _square(dcx, dcy, half * scale, picture.shape[1], picture.shape[0])

    left, top, right, bottom = box
    crop = Image.fromarray(picture[top:bottom, left:right])
    if crop.width > SHOT_MAX_PX:
        crop = crop.resize((SHOT_MAX_PX, SHOT_MAX_PX), Image.LANCZOS)
    buffer = io.BytesIO()
    crop.convert("RGB").save(buffer, format="JPEG", quality=82)
    return buffer.getvalue()


def _square(cx: float, cy: float, half: float, width: int, height: int):
    """A square window around a point, pushed inside the frame rather than clipped.

    Clipping gave a crop whose centre was not the thing it was a crop of,
    which is worse than showing a little less of one side.

    The side is worked out once and the far corner derived from it. Rounding
    each of the four edges separately gave windows a pixel off square — 25 by
    24 — whenever the centre's two halves rounded in different directions,
    and two crops that are not the same shape cannot be read against each
    other, which is the whole reason there are two.
    """
    half = max(8.0, min(half, width / 2.0, height / 2.0))
    side = min(max(1, int(round(half * 2))), width, height)
    left = min(max(int(round(cx - side / 2)), 0), width - side)
    top = min(max(int(round(cy - side / 2)), 0), height - side)
    return (left, top, left + side, top + side)


def frame_readings(frame, delta_c: float | None = None) -> dict:
    """The frame's own numbers, thinned enough to send and to point at.

    A false-colour JPEG carries no temperatures. The ramp is not invertible
    once it has been written to a lossy image, and the low and high it was
    scaled against are not in the file either, so a page that has only the
    picture cannot say what anything reads. The numbers travel separately.

    Both the reading and the local background go, because the difference
    between them is the only quantity this system claims: the payload's
    absolute offset is uncalibrated and a hot pocket lifts a whole frame at
    once, while a difference inside one frame survives both. The absolute
    figure is sent too, for the page to show beside it with that said.

    The grid is thinned to about 160 across, which is finer than a pointer
    resolves over a panel this size and keeps the payload small enough to
    fetch once per frame.
    """
    import numpy as np
    from .detect import DetectorConfig, background_map

    values = np.asarray(frame.thermal.values, dtype=float)
    height, width = values.shape
    config = DetectorConfig()
    if delta_c:
        from dataclasses import replace
        config = replace(config, delta_celsius=float(delta_c))
    background, _coarse = background_map(values, config.scaled_for(frame.thermal))

    step = max(1, int(np.ceil(width / READING_GRID_WIDTH)))
    thinned = values[::step, ::step]
    base = background[::step, ::step]
    low, high = float(np.percentile(values, 1)), float(np.percentile(values, 99))
    return {
        "frame_id": frame.frame_id,
        "units": frame.thermal.units,
        "width": int(thinned.shape[1]),
        "height": int(thinned.shape[0]),
        "full_width": int(width),
        "full_height": int(height),
        "low": round(low, 2),
        "high": round(max(high, low + 1e-3), 2),
        "threshold": round(float(config.threshold(frame.thermal.units)), 2),
        "values": [round(float(v), 1) for v in thinned.ravel()],
        "background": [round(float(v), 1) for v in base.ravel()],
    }


class Console:
    """One run at a time, started and stopped from the page."""

    def __init__(self, runs_dir: Path | None = None):
        self.token = secrets.token_urlsafe(24)
        self.state = RunState()
        self.runs = Path(runs_dir) if runs_dir else Path("runs")
        self.thread = None
        self.guard = threading.Lock()
        # The console can hold an E-stop, and holds none until asked. Taking one
        # at startup would put this window into the safety chain of a robot
        # nobody has said they are driving yet, and quitting it would then stop
        # a robot somebody else was using.
        self.estop = EstopHold()
        self.estop_thread = None
        self.estop_pending = False
        # Beside the runs rather than in the project: it is this machine's
        # preference, not something to commit. Never holds a password.
        self.settings_path = self.runs / ".console-settings.json"

    def remembered(self) -> dict:
        """The last settings used, or an empty dict if there are none to read.

        A broken or hand-edited file is treated as absent. Losing a preference
        is a shrug; refusing to start the console over it is not.
        """
        try:
            saved = json.loads(self.settings_path.read_text())
        except (OSError, ValueError):
            return {}
        return saved if isinstance(saved, dict) else {}

    def remember(self, settings: Settings) -> None:
        """Keep the settings for next time. Failing to is never fatal."""
        try:
            self.runs.mkdir(parents=True, exist_ok=True)
            self.settings_path.write_text(
                json.dumps(settings.remembered(), indent=2) + "\n")
        except OSError:
            pass

    def start(self, settings: Settings) -> dict:
        with self.guard:
            if self.thread is not None and self.thread.is_alive():
                raise ValueError("A run is already going. End it before starting another.")
            if settings.place == "footage":
                # Checked before the thread exists, so a path that cannot be
                # run from is an error on the button rather than a traceback
                # arriving after the page has said a run is going.
                footage_root(settings.footage_path)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            label = settings.place if settings.place in OFFLINE else "bringup"
            output = self.runs / f"{label}-{stamp}"
            self.remember(settings)
            self.state.reset(settings, output)
            with self.state.lock:
                self.state.running = True
                self.state.started_at = time.monotonic()
            self.thread = threading.Thread(target=self._run, args=(settings, output),
                                           name="thermal-console-run", daemon=True)
            self.thread.start()
        return {"output": str(output)}

    def stop(self) -> None:
        with self.state.lock:
            if self.state.running:
                self.state.stop_requested = True

    # -- the E-stop -----------------------------------------------------------

    def hold_estop(self, host: str, user: str) -> dict:
        """Register this console as an E-stop endpoint, in the background.

        Logging in and agreeing a configuration with the robot takes seconds,
        and the page must stay answerable throughout: a page that freezes while
        acquiring an E-stop is the opposite of the point.
        """
        with self.guard:
            if self.estop.attached or self.estop_pending:
                return self.estop_snapshot()
            self.estop_pending = True
            self.estop.error = ""
            self.estop_thread = threading.Thread(
                target=self._hold_estop, args=(host, user),
                name="thermal-console-estop", daemon=True)
            self.estop_thread.start()
        return self.estop_snapshot()

    def _hold_estop(self, host: str, user: str) -> None:
        try:
            from bosdyn.client import create_standard_sdk
            from scope.robot_login import saved_password

            password = saved_password(user)
            if password is None:
                raise EstopHoldError(
                    "No saved password for Spot. Run the launcher once so it can be "
                    "stored in the Keychain, then ask for the E-stop again.")
            robot = create_standard_sdk("harvard-tunnels-estop").create_robot(host)
            robot.authenticate(user, password)
            robot.time_sync.wait_for_sync()
            self.estop.attach(robot)
        except Exception as exc:                       # noqa: BLE001 - shown on the page
            self.estop.error = (str(exc) if isinstance(exc, EstopHoldError)
                                else f"{type(exc).__name__}: {exc}")
        finally:
            with self.guard:
                self.estop_pending = False

    def estop_snapshot(self) -> dict:
        with self.guard:
            pending = self.estop_pending
        return {**self.estop.snapshot(), "acquiring": pending}

    def release_estop(self) -> dict:
        """Deregister, so quitting this window stops meaning 'stop the robot'."""
        self.estop.close()
        return self.estop_snapshot()

    def _run(self, settings: Settings, output: Path) -> None:
        watch = ConsoleWatch(self.state)
        try:
            if settings.place == "demo":
                self._run_demo(settings, output, watch)
            elif settings.place == "footage":
                self._run_footage(settings, output, watch)
            else:
                from .bringup import run_bringup
                run_bringup(settings.as_namespace(output), watch=watch)
        except Exception as exc:               # noqa: BLE001 - the page is the report
            import traceback
            with self.state.lock:
                self.state.error = f"{type(exc).__name__}: {exc}"
                self.state.transcript.append(traceback.format_exc())
        finally:
            with self.state.lock:
                self.state.running = False
                self.state.finished_at = time.monotonic()
                self.state.result = self._artifacts(output)

    def _artifacts(self, output: Path) -> dict:
        """What the run left behind, so the page can link to it."""
        wanted = ("thermal-frame.png", "pipeline.png", "map-3d.png",
                  "overview.png", "report.md",
                  "findings.json", "route.json", "console.txt", "diagnostics.json",
                  "inspection.rrd")
        found = {}
        for name in wanted:
            path = output / name
            if path.exists():
                found[name] = str(path)
        return {"output": str(output), "files": found}

    def _run_demo(self, settings: Settings, output: Path, watch: ConsoleWatch) -> None:
        """The offline demo, rendered frame by frame so the page has something to show.

        The CLI's demo renders the whole walk and then prints. That is right for
        a terminal and wrong here: a page that sits blank for half a minute and
        then fills looks broken. Same scene, same pipeline, same files; the only
        difference is that the frames arrive one at a time.
        """
        from .bringup import SEPARATOR, StopRequested, Transcript
        from .detect import DetectorConfig
        from .findings import PlausibleHeightBand
        from .livefindings import LiveFindings
        from .pipeline import inspect_frames
        from .scene import classroom_scene
        from .sensor import SensorModel
        from .viewer import record_inspection, save_map_view, save_overview, save_thermal_frame
        from dataclasses import replace

        output.mkdir(parents=True, exist_ok=True)
        say = Transcript(output / "console.txt", watch)
        try:
            say(SEPARATOR)
            say("Offline demo: a simulated room. No robot is involved and nothing here")
            say("was captured anywhere. This is what the output looks like.")
            say("Nothing is named or classified: the output is warm regions and where")
            say("they are, never what they are.")
            say(SEPARATOR)
            sensor = (SensorModel(blur_px=2.0, noise_c=0.35, nonuniformity_c=1.2)
                      if settings.realistic else SensorModel())
            scene = classroom_scene(frames=settings.frames, sensor=sensor)
            say(scene.describe())
            watch.phase(3, "rendering")
            say("")
            say(f"3. rendering {settings.frames} frames")

            config = DetectorConfig()
            if settings.delta is not None:
                config = replace(config, delta_celsius=settings.delta,
                                 delta_relative=settings.delta)
            frames = []
            checks = None
            if settings.chunk:
                checks = LiveFindings(
                    lambda taken: inspect_frames(taken, "so far", config),
                    watch.findings)
                watch.checking(checks)
            try:
                for frame in scene:
                    frames.append(frame)
                    cycle = float((frame.truth or {}).get("capture_cycle_s", 0.0) or 0.0)
                    watch.capture(len(frames), settings.frames, "simulated", cycle, frame)
                    if watch.stopping():
                        raise StopRequested()
                    if checks is not None and len(frames) % settings.chunk == 0:
                        # Hands the frames over and returns, as the real
                        # capture loop does. The demo renders faster than a
                        # robot walks, so without this the preview would be
                        # most of what the demo spends its time on.
                        checks.consider(frames)
            except StopRequested:
                say("   ending the demo as asked; writing what has been rendered")
            finally:
                if checks is not None:
                    checks.close()
            if len(frames) < 2:
                say("   fewer than two frames, so there is no walk to build a map from.")
                return
            say(f"   {len(frames)} frames rendered")
            watch.phase(4, "building the map")
            say("")
            say("4. building the map")
            run = inspect_frames(frames, scene.name, config, route=scene.true_route(),
                                 height_band=PlausibleHeightBand(enabled=False))
            watch.findings(run)
            save_thermal_frame(run.frames[0].thermal, output / "thermal-frame.png")
            save_map_view(run, output / "map-3d.png")
            save_overview(run, output / "overview.png")
            record_inspection(run, output)
            say("")
            say(f"{run.frame_detections} sightings became {len(run.findings)} places.")
            say(f"everything is in {output}")
            say("the same files a real run writes, drawn the same way.")
            say(SEPARATOR)
        finally:
            say.close()

    def _run_footage(self, settings: Settings, output: Path, watch: ConsoleWatch) -> None:
        """Real RGB-D footage, with the thermal channel invented over it.

        The offline demo above renders its room from flat boxes: exact planes,
        exact depth, nothing missing. This runs the same detector, the same
        clustering and the same pictures over geometry a camera really
        recorded, which brings back the dropouts behind every shiny surface,
        range noise that grows with distance, and the occlusion that hides a
        warm thing at the moment you wanted to see it.

        The temperatures are still invented, and so is every warm place.
        `thermal/footage.py` sets out which half is measured; everything
        written here and everything said on the page repeats it, because a
        picture of a real room with temperatures on it is the single easiest
        thing in this project to mistake for a measurement.
        """
        from dataclasses import replace

        from .bringup import SEPARATOR, StopRequested, Transcript
        from .detect import DetectorConfig
        from .findings import PlausibleHeightBand
        from .footage import Footage, FootageSource, plant_sources, score_planted
        from .livefindings import LiveFindings
        from .pipeline import inspect_frames
        from .route import route_from_frames
        from .viewer import (record_inspection, save_map_view, save_overview,
                             save_pipeline_strip, save_thermal_frame)

        root = footage_root(settings.footage_path)
        output.mkdir(parents=True, exist_ok=True)
        say = Transcript(output / "console.txt", watch)
        try:
            say(SEPARATOR)
            say("Footage run. Half of this was measured and half of it was invented:")
            say("  measured  the camera's motion, the shape of the space, the depth")
            say("            and its dropouts, and the pose a motion capture rig recorded")
            say("  invented  every temperature, every emissivity, every warm place, and")
            say("            the sensor bias, drift and noise laid over them")
            say("No thermal camera recorded this footage and none of these degrees is a")
            say("measurement of anything. No robot is involved and nothing here was")
            say("captured by one. What is being shown is the detector working against")
            say("real geometry, not a thermal survey of a real room.")
            say("Nothing is named or classified: the output is warm regions and where")
            say("they are, never what they are.")
            say(SEPARATOR)

            watch.phase(2, "reading the footage")
            footage = Footage.load(root, stride=settings.stride)
            source = FootageSource(footage, plant_sources(footage),
                                   frames=settings.frames)
            say(source.describe())

            config = DetectorConfig()
            if settings.delta is not None:
                config = replace(config, delta_celsius=settings.delta,
                                 delta_relative=settings.delta)
            # The height band is a prior about where steam pipework hangs in a
            # tunnel. This footage is a hall walked at knee height, so leaving
            # it on would set findings aside for being at the wrong height in a
            # building that has no pipework at any height. Off in the running
            # preview as well as the final pass, so the two never disagree
            # about which places count.
            band = PlausibleHeightBand(enabled=False)

            watch.phase(3, "rendering")
            say("")
            say(f"3. rendering {len(source)} frames")
            frames = []
            checks = None
            if settings.chunk:
                checks = LiveFindings(
                    lambda taken: inspect_frames(taken, "so far", config,
                                                 height_band=band),
                    watch.findings)
                watch.checking(checks)
            try:
                for index, frame in enumerate(source, 1):
                    frames.append(frame)
                    # The cycle time is left empty rather than filled with how
                    # long a frame took to render. That number is this laptop's
                    # speed, not a capture rate, and the page reads the tile as
                    # seconds per capture.
                    watch.capture(index, len(source), source.active_mode, 0.0, frame)
                    if watch.stopping():
                        raise StopRequested()
                    if checks is not None and index % settings.chunk == 0:
                        checks.consider(frames)
            except StopRequested:
                say("   ending as asked; writing what has been rendered")
            finally:
                if checks is not None:
                    checks.close()
            if len(frames) < 2:
                say("   fewer than two frames, so there is no walk to build a map from.")
                return
            say(f"   {len(frames)} frames rendered")

            watch.phase(4, "building the map")
            say("")
            say("4. building the map")
            run = inspect_frames(frames, source.name, config,
                                 route=route_from_frames(output.name, frames),
                                 height_band=band)
            watch.findings(run)
            save_thermal_frame(run.frames[0].thermal, output / "thermal-frame.png",
                               title="thermal invented over recorded footage  ({w}x{h})")
            # Neither stock caption fits: "simulated room" is wrong about the
            # room and "what the camera saw" is wrong about the thermal.
            mixed = "real room, invented thermal"
            save_map_view(run, output / "map-3d.png", provenance=mixed)
            save_overview(run, output / "overview.png", provenance=mixed)
            if run.detections:
                busiest = max(run.detections, key=len)
                shown = next(f for f in run.frames if f.frame_id == busiest.frame_id)
                save_pipeline_strip(
                    shown, busiest, output / "pipeline.png",
                    note=f"{footage.name}, frame "
                         f"{busiest.frame_id.rsplit('-', 1)[-1]}. Colour and depth "
                         f"were recorded; the thermal field and everything drawn "
                         f"from it were computed.")
            record_inspection(run, output)

            say("")
            say(f"{run.frame_detections} sightings across {len(run.frames)} frames "
                f"became {len(run.findings)} places.")
            if run.unplaced:
                say(f"{len(run.unplaced)} sightings had nowhere to go: " + ", ".join(
                    f"{count} {reason}" for reason, count in run.unplaced_reasons.items()))
            say("")
            # The planted positions are the only reason any of this can be
            # checked rather than admired, so the comparison is written into
            # the transcript and not left for two lists to be eyeballed.
            for line in score_planted(source.sources, run.findings):
                say(line)
            say("")
            say(f"everything is in {output}")
            say("the same files a real run writes, drawn the same way.")
            say(SEPARATOR)
        finally:
            say.close()


class Handler(BaseHTTPRequestHandler):
    server_version = "ThermalConsole/0.1"

    @property
    def console(self) -> Console:
        return self.server.console

    def log_message(self, format, *args):
        # No robot address, no run path, no camera request in a log file.
        pass

    def _send(self, status, content_type, data, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; script-src 'self'; "
            "style-src 'self'; connect-src 'self'; frame-ancestors 'none'")
        for name, value in (extra or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status, payload):
        self._send(status, "application/json; charset=utf-8",
                   json.dumps(payload).encode())

    def _valid_host(self) -> bool:
        host = self.headers.get("Host", "")
        return host in (f"127.0.0.1:{self.server.server_port}",
                        f"localhost:{self.server.server_port}")

    def do_GET(self):
        if not self._valid_host():
            return self._json(403, {"error": "Invalid host"})
        path = urlsplit(self.path).path
        if path == "/":
            page = (WEB / "index.html").read_text()
            page = page.replace("__CONSOLE_TOKEN__", self.console.token)
            page = page.replace("__POLL_MS__", str(POLL_HINT_MS))
            return self._send(200, "text/html; charset=utf-8", page.encode())
        if path in ("/console.css", "/console.js"):
            kind = "text/css" if path.endswith(".css") else "text/javascript"
            return self._send(200, kind + "; charset=utf-8", (WEB / path[1:]).read_bytes())
        if path == "/favicon.svg":
            return self._send(200, "image/svg+xml", (WEB / "favicon.svg").read_bytes())
        if path == "/favicon.ico":
            return self._send(204, "image/x-icon", b"")
        if self.headers.get("X-Thermal-Token") != self.console.token:
            return self._json(403, {"error": "Invalid local session"})
        if path == "/api/state":
            return self._json(200, self.console.state.snapshot())
        if path == "/api/settings":
            return self._json(200, {"saved": self.console.remembered()})
        if path == "/api/estop":
            return self._json(200, self.console.estop_snapshot())
        if path == "/api/cloud":
            # Fetched only while the panel is open, and separately from the
            # state poll, because it is much the largest thing served here.
            with self.console.state.lock:
                livemap = self.console.state.livemap
                sketch = list(self.console.state.cloud)
                sketch_heat = self.console.state.cloud_heat
                route = list(self.console.state.route_points)
            # The integrated map when there is one, the raw sketch until then,
            # so the panel is never empty while the first frames are processing.
            built = livemap.cloud() if livemap else []
            # The scale belongs to whichever of the two is being sent, because
            # the map freezes its range at its first frame and the sketch does
            # not. Sending the wrong one would mislabel every colour.
            heat = (livemap.heat_scale() if built and livemap else sketch_heat)
            return self._json(200, {"points": built or sketch, "route": route,
                                    "built": bool(built), "heat": heat,
                                    "map": livemap.snapshot() if livemap else None})
        if path == "/api/frame/values":
            # Fetched once per frame, and only while the thermal panel is on
            # screen. Rendering it costs a background estimate over the frame,
            # which is the same work the detector does and is not worth doing
            # for a frame nobody is pointing at.
            with self.console.state.lock:
                frame = self.console.state.frame
                settings = self.console.state.settings
            if frame is None:
                return self._json(404, {"error": "No frame yet"})
            try:
                return self._json(200, frame_readings(
                    frame, getattr(settings, "delta", None)))
            except Exception as exc:       # noqa: BLE001 - a readout never stops a run
                return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
        if path.startswith("/api/finding/"):
            # A picture of one place, by its number on the list. Rendered when
            # the finding was last updated, not now: the frames are gone by
            # the time anyone clicks.
            rest = path[len("/api/finding/"):]
            number, _, kind = rest.partition("/")
            kind = kind.removesuffix(".jpg")
            if kind not in ("visual", "thermal") or not number.isdigit():
                return self._json(404, {"error": "Not found"})
            with self.console.state.lock:
                kept = self.console.state.finding_shots.get(int(number))
            data = (kept or {}).get("bytes", {}).get(kind)
            if data is None:
                return self._json(404, {"error": "No picture of that place"})
            return self._send(200, "image/jpeg", data)
        if path.startswith("/api/view/"):
            kind = path.rsplit("/", 1)[-1].removesuffix(".jpg")
            if kind not in ("visual", "thermal", "overlay", "depth"):
                return self._json(404, {"error": "Not found"})
            with self.console.state.lock:
                frame = self.console.state.frame
            if frame is None:
                return self._json(404, {"error": "No frame yet"})
            try:
                data = render_view(frame, kind)
            except Exception as exc:           # noqa: BLE001 - a picture never stops a run
                return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
            if data is None:
                return self._json(404, {"error": "This frame carries no visual image"})
            return self._send(200, "image/jpeg", data)
        if path.startswith("/api/output/"):
            # The page listed what a finished run wrote and stopped there,
            # naming map-3d.png and leaving the reader to go and find it. The
            # name must be one the run itself recorded, so nothing served here
            # is built from what was asked for and there is no path to walk.
            name = path.rsplit("/", 1)[-1]
            with self.console.state.lock:
                result = self.console.state.result
            recorded = ((result or {}).get("files") or {}).get(name)
            if recorded is None or not name.endswith(".png"):
                return self._json(404, {"error": "Not found"})
            try:
                data = Path(recorded).read_bytes()
            except OSError as exc:
                return self._json(404, {"error": f"{type(exc).__name__}: {exc}"})
            return self._send(200, "image/png", data)
        return self._json(404, {"error": "Not found"})

    def do_POST(self):
        if (not self._valid_host()
                or self.headers.get("Origin") != f'http://{self.headers.get("Host")}'
                or self.headers.get("X-Thermal-Token") != self.console.token):
            return self._json(403, {"error": "Invalid local session"})
        path = urlsplit(self.path).path
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self._json(400, {"error": "Bad request"})
        if length > 64_000:
            return self._json(413, {"error": "Too much"})
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return self._json(400, {"error": "Bad request"})
        if not isinstance(data, dict):
            return self._json(400, {"error": "Bad request"})
        try:
            if path == "/api/start":
                return self._json(200, self.console.start(Settings.from_request(data)))
            if path == "/api/stop":
                self.console.stop()
                return self._json(200, {"stopping": True})
            if path == "/api/settings":
                self.console.remember(Settings.from_request(data))
                return self._json(200, {"saved": self.console.remembered()})
            # The E-stop routes. `stop` is deliberately the simplest path in
            # this file: no arguments to get wrong, no state to be in, and it
            # answers the same way whether or not anything is held, because the
            # page must never leave somebody pressing a button that silently
            # does nothing.
            if path == "/api/estop/stop":
                return self._json(200, {**self.console.estop_snapshot(),
                                        "sent": self.console.estop.stop()})
            if path == "/api/estop/allow":
                return self._json(200, {**self.console.estop_snapshot(),
                                        "sent": self.console.estop.allow()})
            if path == "/api/estop/hold":
                host = str(data.get("host") or "192.168.80.3")[:64]
                user = str(data.get("user") or "user")[:64]
                return self._json(200, self.console.hold_estop(host, user))
            if path == "/api/estop/release":
                return self._json(200, self.console.release_estop())
        except ValueError as exc:
            return self._json(409, {"error": str(exc)})
        return self._json(404, {"error": "Not found"})


def make_server(port: int = 0, runs_dir: Path | None = None) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.console = Console(runs_dir=runs_dir)
    server.daemon_threads = True
    return server


def run_console(args) -> int:
    server = make_server(port=args.port, runs_dir=getattr(args, "runs_dir", None))
    url = f"http://127.0.0.1:{server.server_port}/"
    print("Thermal console. It records and it can hold an E-stop. It takes no lease")
    print("and sends no movement command, so it never moves the robot.")
    print("  Power on and stand the robot from the tablet, or from the operator")
    print("  console. You drive; this watches.")
    print(f"\n  {url}\n")
    print("  Ctrl-C here closes the console. Whether that stops the robot depends on")
    print("  one thing, and the page says which at the top:")
    print("    not holding an E-stop  closing this changes nothing for the robot.")
    print("    holding an E-stop      closing this stops the robot, because the")
    print("                           endpoint stops answering and Spot cuts power.")
    print("                           Cutting power drops a standing Spot, so sit")
    print("                           it down from the tablet first.")
    if not getattr(args, "no_browser", False):
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.console.stop()
        # Deregister rather than just exiting. Walking away from a registered
        # endpoint stops the robot too, by timeout, but it stops it several
        # seconds later and for a reason nobody watching can see. Quitting the
        # console on purpose should not look like a fault.
        server.console.estop.close()
        server.server_close()
    return 0
