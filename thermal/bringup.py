"""One command for the first time this code meets a robot.

The pieces this runs already existed and were already tested; what did not
exist was a way to run them in the right order, on a robot nobody has pointed
this code at before, without someone remembering what to type next and what to
look at. That is all this is.

Three things shape it:

- **Everything is written down.** The console is teed to a file, every stage
  records what it proved or how it failed, the first raw IR buffer is kept
  undecoded, and an unhandled exception still lands in the folder with its
  traceback. On Spot's Wi-Fi there is no internet, so nothing can be sent
  anywhere while it happens; the folder is the thing to carry back.

- **The byte order is settled before anything is measured.** It is the one
  property of this payload that cannot be recovered afterwards from a
  recording, and it is decided here from a frame rather than assumed.

- **It degrades instead of stopping.** A room with no fiducial still gets a
  map and a heat overlay, just with distances along the walk instead of named
  anchors. No depth at all still gets a thermal image and the numbers from it.
  A failed stage is recorded and the next one runs anyway, because the point of
  a first session is to find out how much works, not to stop at the first thing
  that does not.

Nothing here commands the robot. See `spot_source` for what that means.
"""

from dataclasses import dataclass, field, replace
from datetime import datetime
import json
from pathlib import Path
import platform
import subprocess
import sys
import threading
import traceback

import numpy as np

SEPARATOR = "-" * 72


@dataclass
class Stage:
    """One thing that either works or does not, and what it meant either way."""

    name: str
    ok: bool
    detail: str = ""
    # Printed under a failure: what it stops you doing, and what to try.
    consequence: str = ""
    error: str = ""
    # Some things are absent rather than broken. No AprilTag in a classroom is
    # the ordinary case, not a fault, and a session that exits non-zero over it
    # teaches whoever is watching to ignore the exit code.
    optional: bool = False

    def summary(self) -> dict:
        return {"name": self.name, "ok": self.ok, "detail": self.detail,
                "consequence": self.consequence, "error": self.error,
                "optional": self.optional}


class StopRequested(Exception):
    """Raised inside the capture loop when a watcher asks the run to end early.

    Caught where KeyboardInterrupt is caught, and means the same thing: stop
    capturing, keep what is captured, write everything.
    """


class Watch:
    """Somewhere for a live view to listen, with a do-nothing default.

    The terminal path builds one of these and never calls anything on it. The
    console subclasses it. The point of the default is that every call site
    below is unconditional: a run behaves the same whether anyone is watching,
    and a watcher that raises cannot take the run down with it.
    """

    def line(self, text: str) -> None:
        """One line of the transcript, as it is printed."""

    def stage(self, stage: "Stage") -> None:
        """One checklist item, as it is decided."""

    def phase(self, number: int, name: str) -> None:
        """One of the numbered steps starting."""

    def capture(self, taken: int, wanted: int, mode: str, cycle_s: float, frame) -> None:
        """One frame captured. Called for every frame, so it must stay cheap."""

    def findings(self, run) -> None:
        """The chunked look at what has been found so far."""

    def checking(self, checks) -> None:
        """The worker running that chunked look, once there is one.

        Handed over so the page can say whether the check is keeping up. The
        run itself never asks it anything.
        """

    def stopping(self) -> bool:
        """True once something outside has asked the run to stop early."""
        return False


class Transcript:
    """Everything printed, kept on disk as well as on screen.

    Tomorrow's failure is diagnosed from what the console said, and a terminal
    window scrolls away. This is deliberately dumber than the logging module:
    one file, written through, no configuration to get wrong.
    """

    def __init__(self, path: Path, watch: "Watch | None" = None):
        self.path = path
        self.handle = path.open("w", encoding="utf-8")
        self.watch = watch or Watch()
        # The chunked findings check says its line from its own thread, so
        # two threads can reach this at once. One line at a time, so a line
        # cannot land inside another one.
        self.lock = threading.Lock()

    def __call__(self, line: str = "") -> None:
        with self.lock:
            print(line, flush=True)
            self.handle.write(line + "\n")
            self.handle.flush()
        try:
            self.watch.line(line)
        except Exception:                      # noqa: BLE001 - a watcher never stops a run
            pass

    def close(self) -> None:
        self.handle.close()


@dataclass
class BringUp:
    """The session: where it writes, what it found, and what it could not."""

    output: Path
    say: Transcript
    stages: list[Stage] = field(default_factory=list)
    notes: dict = field(default_factory=dict)
    watch: Watch = field(default_factory=Watch)

    def record(self, name: str, step, *, consequence: str = "",
               optional: bool = False) -> Stage:
        """Run one step, print a line for it, and keep the result either way."""
        try:
            detail = step() or ""
        except Exception as exc:               # noqa: BLE001 - a stage reports, it does not raise
            stage = Stage(name, False, consequence=consequence,
                          error=f"{type(exc).__name__}: {exc}", optional=optional)
            self.say(f"  {'--  ' if optional else 'FAIL'}  {name}: {stage.error}")
            if consequence:
                self.say(f"        {consequence}")
            self.notes.setdefault("tracebacks", {})[name] = traceback.format_exc()
        else:
            stage = Stage(name, True, str(detail), optional=optional)
            self.say(f"  ok    {name}" + (f": {detail}" if detail else ""))
        self.stages.append(stage)
        try:
            self.watch.stage(stage)
        except Exception:                      # noqa: BLE001 - a watcher never stops a run
            pass
        return stage

    @property
    def failures(self) -> list[Stage]:
        """Only the things that were meant to work. See `Stage.optional`."""
        return [stage for stage in self.stages if not stage.ok and not stage.optional]

    @property
    def absences(self) -> list[Stage]:
        return [stage for stage in self.stages if not stage.ok and stage.optional]

    def write_diagnostics(self) -> Path:
        path = self.output / "diagnostics.json"
        path.write_text(json.dumps({
            "written": datetime.now().isoformat(timespec="seconds"),
            "machine": {"platform": platform.platform(), "python": sys.version,
                        "executable": sys.executable},
            "stages": [stage.summary() for stage in self.stages],
            **self.notes}, indent=2, default=str) + "\n")
        return path


# -- the laptop ---------------------------------------------------------------


def check_this_machine(session: BringUp) -> None:
    """What has to be true before a robot is worth connecting to."""
    from .pipeline import run_inspection
    from .scene import TunnelScene
    from .sensor import SensorModel

    session.watch.phase(1, "this laptop")
    session.say("1. this laptop")

    def packages():
        import importlib
        found = []
        for name in ("numpy", "scipy", "PIL", "rerun", "matplotlib", "bosdyn.client"):
            module = importlib.import_module(name)
            found.append(f"{name} {getattr(module, '__version__', '')}".strip())
        return ", ".join(found)
    session.record("the packages this needs", packages,
                   consequence="install them with: "
                               ".venv/bin/python -m pip install -r requirements.txt")

    def pipeline():
        scene = TunnelScene(frames=4, sensor=SensorModel(width=192, height=152),
                            depth_width=128, depth_height=96)
        run = run_inspection(scene, route=scene.true_route())
        if not run.findings:
            raise RuntimeError("a synthetic run found nothing, which should not happen")
        return (f"{run.frame_detections} detections became {len(run.findings)} places; "
                f"the maths downstream of the camera works")
    session.record("detect, place and address, on synthetic data", pipeline,
                   consequence="the problem is in this checkout, not in the robot. "
                               "Run: .venv/bin/python -m unittest discover -s tests -v")


# -- the robot ----------------------------------------------------------------


def connect(session: BringUp, host: str, user: str, password: str, mode: str,
            limits=None):
    """Authenticate and open the read-only clients. Returns the source or None."""
    from .spot_source import SpotThermalSource, ThermalCalibration, ThermalLimits

    session.say("")
    session.watch.phase(2, "the robot")
    session.say(f"2. the robot at {host}")
    session.say("   reading only: no lease is taken, no E-stop is claimed, and no command,")
    session.say("   power or motion service is even imported. Drive with the tablet.")
    source = {}

    def open_clients():
        source["it"] = SpotThermalSource.connect(
            host, user, password, mode=mode, calibration=ThermalCalibration(),
            limits=limits or ThermalLimits())
        return "authenticated, clock synced, read-only clients open"
    stage = session.record("connect", open_clients,
                           consequence="join Spot's Wi-Fi and check the address. "
                                       "An InvalidLoginError means the saved password is "
                                       "wrong: security delete-generic-password "
                                       "-s 'SCOPE Spot' -a user")
    return source.get("it") if stage.ok else None


def settle_byte_order(session: BringUp, source) -> bool:
    """Decide how the raw IR buffer is read, and keep the evidence.

    The raw bytes are saved whatever happens. They are a few tens of kilobytes,
    they are the one input that cannot be reconstructed later, and with them the
    decode can be argued about at a desk instead of in front of the robot.
    """
    probe = {}

    def decide():
        data, width, height, image_format = source.raw_ir_frame()
        (session.output / "raw-ir-sample.bin").write_bytes(data)
        session.notes["raw_ir_sample"] = {
            "bytes": len(data), "width": width, "height": height,
            "format": int(image_format),
            "first_16_bytes_hex": data[:16].hex(" "),
            "note": "undecoded, straight from retrieve_raw_data. Keep this: the byte "
                    "order argument can be settled from it afterwards."}
        probe["it"] = source.probe_byte_order()
        return probe["it"].describe()
    stage = session.record("which way round the raw IR bytes are", decide,
                           consequence="without this the temperatures may be fiction. The "
                                       "run can still go ahead in relative units, which "
                                       "show where the hot things are but not how hot.")
    if "it" in probe:
        session.notes["byte_order"] = probe["it"].summary()
        if not probe["it"].decided:
            session.say("        both orders looked possible. Point the camera at a kettle")
            session.say("        or a radiator and run this again; one of them will stop")
            session.say("        looking like a room.")
    return stage.ok


def check_the_payload(session: BringUp, source) -> None:
    """The rest of the hardware questions, each one a thing that can go wrong."""

    def capture():
        values, units, cycle = source.capture_thermal()
        session.notes["first_capture"] = {
            "width": int(values.shape[1]), "height": int(values.shape[0]), "units": units,
            "cycle_s": cycle, "median": float(np.median(values)),
            "min": float(values.min()), "max": float(values.max())}
        pace = ("fast enough to capture while walking" if cycle < 1.0 else
                "slow: stop at inspection points and capture there, rather than walking")
        return (f"{values.shape[1]}x{values.shape[0]} in {units}, "
                f"median {np.median(values):.1f}, hottest {values.max():.1f}, "
                f"{cycle:.2f} s per capture ({pace})")
    session.record("a thermal capture", capture,
                   consequence="nothing else can work without this. Check the payload is "
                               "powered and that Spot CAM is on this robot.")

    session.record("capture mode", lambda: (
        "per-pixel temperature from the log point, so findings are in Celsius"
        if source.active_mode == "radiometric" else
        "colourised only. Hot spots still show; the numbers are relative, not Celsius"))

    def pointing():
        pan, tilt = source.ir_pointing()
        if pan is None and tilt is None:
            raise RuntimeError("not readable")
        session.notes["ir_pointing"] = {"pan_deg": pan, "tilt_deg": tilt}
        return f"pan {pan}, tilt {tilt}"
    session.record("the IR pointing angle", pointing, optional=True,
                   consequence="not fatal. The run assumes the camera has not moved, which "
                               "holds if nobody pans it; if it is panned mid-run, "
                               "placements go in the wrong direction and nothing catches it.")

    def temperatures():
        reading = source.temperatures()
        if not (reading.payload or reading.battery or reading.motors):
            raise RuntimeError("nothing reported a temperature, so the heat limits are "
                               "not being enforced")
        session.notes["temperatures"] = reading.summary()
        payload, motor = reading.hottest_payload, reading.hottest_motor
        return ((f"payload {payload[0]} {payload[1]:.1f} C" if payload else "no payload reading")
                + (f", battery {max(reading.battery):.1f} C" if reading.battery else "")
                + (f", hottest motor {motor[0]} {motor[1]:.1f} C" if motor else ""))
    session.record("temperatures, for the heat abort", temperatures,
                   consequence="the run will not stop itself if the payload overheats. "
                               "Watch it yourself, and keep the session short.")

    def images():
        source.rgbd_source.poll()
        frame = source.rgbd_source.rgbd(source.visual_source, source.depth_source)
        valid = float((frame.depth_m > 0).mean())
        session.notes["depth"] = {"width": frame.intrinsics.width,
                                  "height": frame.intrinsics.height, "valid_fraction": valid}
        if valid < 0.05:
            raise RuntimeError(f"only {valid:.0%} of pixels have depth, which is not enough "
                               f"to place anything")
        return f"{frame.intrinsics.width}x{frame.intrinsics.height}, {valid:.0%} has depth"
    session.record("visual and depth images", images,
                   consequence="hot spots cannot be put on a 3D map without depth. Point "
                               "Spot at a matte wall a couple of metres away: glass, dark "
                               "and shiny surfaces return nothing.")

    def fiducials():
        sighting = source.fiducial(np.zeros(3))
        if sighting is None:
            raise RuntimeError("none in view")
        return f"{sighting.name} at {sighting.range_m:.1f} m"
    session.record("an AprilTag in view", fiducials, optional=True,
                   consequence="expected in a room, and not a problem. Findings are then "
                               "addressed as a distance along the walk instead of 'past "
                               "the door'. Everything else is unchanged.")


# -- the run ------------------------------------------------------------------


def record_camera_geometry(session: BringUp, source) -> None:
    """Ask the payload where its cameras are, and write down the answer.

    This is the only stage here that exists for later rather than for today.
    Two numbers the pipeline currently assumes - the IR field of view, and the
    offset between the thermal and depth cameras - are things the payload may
    simply report. If it does, the biggest caveat on every finding's position
    stops being a caveat. Nothing downstream uses it yet; a first session is
    the wrong moment to start trusting a transform nobody has checked.

    So: read it, keep it, change nothing.
    """
    from .spot_source import camera_geometry

    def read():
        cameras = camera_geometry(source.media_log)
        session.notes["camera_geometry"] = cameras
        named = [c["name"] for c in cameras]
        with_pose = [c["name"] for c in cameras if c["base_tform_sensor"]]
        with_lens = [c["name"] for c in cameras if c["intrinsics"]]
        if not cameras:
            raise RuntimeError("the payload listed no cameras")
        detail = f"{len(cameras)} cameras ({', '.join(named)})"
        if with_pose:
            detail += f"; {len(with_pose)} report where they sit"
        if with_lens:
            detail += f"; {len(with_lens)} report their lens"
        if not with_pose:
            detail += "; none report a position, so the camera offset stays assumed"
        return detail
    session.record("what the payload says about its cameras", read,
                   consequence="nothing today depends on it. It would have told us "
                               "whether the thermal-to-depth offset can be measured "
                               "instead of assumed.",
                   optional=True)


def capture_run(session: BringUp, source, frames: int, period: float, chunk: int = 0,
                args=None):
    """Capture a short run, printing as it goes so a stall is obvious.

    With `chunk` set, the frames so far are run through the detector every few
    captures and the count is printed. Half a minute of walking with nothing on
    screen is half a minute of not knowing whether any of this works, and the
    answer is already there in the frames by then.

    That pass runs on its own thread, so capture never waits for it. It used to
    run here, between one frame and the next, and it grows with the run: around
    a second at eight frames and six at forty, every one of them the robot
    standing still. `livefindings` holds the rest of the reasoning.
    """
    from .spot_source import HeatAbort

    session.say("")
    session.watch.phase(3, "capturing")
    session.say(f"3. capturing {frames} frames")
    session.say("   walk the robot slowly, or pan the camera if it is standing still.")
    session.say("   Ctrl-C stops early and still writes everything below.")
    if chunk:
        session.say(f"   checking what has been found every {chunk} frames,")
        session.say("   on its own thread, so capture never waits for it.")
    captured: list = []
    reported = {"places": 0}

    from .detect import DetectorConfig
    config = DetectorConfig()
    if args is not None and getattr(args, "delta", None) is not None:
        config = replace(config, delta_celsius=args.delta, delta_relative=args.delta)

    def look(taken):
        """The pass itself. Runs on the worker, not on the capture loop.

        `taken` is the frames captured so far, as they were when the capture
        loop handed them over. `frames` in this scope is how many were asked
        for, which is a different thing entirely.
        """
        from .pipeline import inspect_frames
        from .route import route_from_frames
        route = route_from_frames("so far", taken) if len(taken) > 1 else None
        return inspect_frames(taken, "so far", config, route=route)

    def tell(run):
        """What a finished pass amounts to, said once. Also on the worker.

        `reported` is read and written here and nowhere else, so the count of
        what is new needs no lock: one thread owns it.
        """
        from .frames import unit_suffix
        found = len(run.findings)
        fresh = found - reported["places"]
        reported["places"] = found
        hottest = max((f.peak_delta for f in run.findings), default=None)
        session.watch.findings(run)
        line = (f"   so far: {run.frame_detections} sightings, {found} "
                f"place{'' if found == 1 else 's'}")
        if fresh > 0:
            line += f" ({fresh} new)"
        if hottest is not None:
            line += f", hottest +{hottest:.0f} {unit_suffix(run.units).strip()}"
        session.say(line)

    def could_not(exc):
        session.say(f"   (could not summarise yet: {type(exc).__name__}: {exc})")

    checks = None
    if chunk:
        from .livefindings import LiveFindings
        checks = LiveFindings(look, tell, on_error=could_not)
        session.watch.checking(checks)

    def progress(frame):
        session.watch.capture(len(captured), frames, source.active_mode,
                              float(frame.truth["capture_cycle_s"]), frame)
        if session.watch.stopping():
            raise StopRequested()
        if len(captured) % 5 == 1 or len(captured) <= 2:
            session.say(f"   {len(captured):3d}/{frames}  "
                        f"{source.active_mode}  "
                        f"{frame.truth['capture_cycle_s']:.2f} s")
        if checks is not None and len(captured) % chunk == 0 and len(captured) > 1:
            # Hands the frames over and returns. The pass happens elsewhere,
            # so a slow check never delays a capture.
            checks.consider(captured)
    try:
        captured = source.run(max_frames=frames, min_period_s=period,
                              on_frame=lambda frame: (captured.append(frame),
                                                      progress(frame))[0])
    except StopRequested:
        session.say("   ending the run as asked; writing what has been captured")
    except KeyboardInterrupt:
        session.say("   stopped on Ctrl-C")
    except HeatAbort as abort:
        session.say(f"   stopped: {abort}")
        session.notes["heat_abort"] = str(abort)
    except Exception as exc:                   # noqa: BLE001 - keep what was captured
        session.say(f"   capture stopped early: {type(exc).__name__}: {exc}")
        session.notes.setdefault("tracebacks", {})["capture"] = traceback.format_exc()
    if checks is not None:
        # Stops here. Whatever pass is in flight is abandoned rather than
        # published: the full pass over every frame runs next, and it is
        # better in every way than a preview of part of the run.
        checks.close()
    session.say(f"   {len(captured)} frames captured")
    return captured


def save_thermal_preview(session: BringUp, frames) -> None:
    """A PNG of the first thermal frame, whatever else succeeds or fails.

    This is the picture that answers "does the camera work at all", and it does
    not depend on depth, pointing, fiducials or the map. If every other stage
    fails, this one still shows what the payload sees.
    """
    def write():
        from .viewer import save_thermal_frame
        path, low, high, celsius = save_thermal_frame(
            frames[0].thermal, session.output / "thermal-frame.png")
        return (f"{path.name}: {low:.1f} to {high:.1f} "
                f"{'C' if celsius else 'relative'} across the frame")
    session.record("a picture of what the camera sees", write,
                   consequence="the frames are still in the recording; only the preview "
                               "image failed.")


def build_the_map(session: BringUp, frames, source, args):
    """Run the captured frames through the same pipeline synthetic runs use."""
    from .detect import DetectorConfig
    from .findings import PlausibleHeightBand
    from .pipeline import inspect_frames
    from .route import route_from_frames

    config = DetectorConfig()
    if args.delta is not None:
        from dataclasses import replace
        config = replace(config, delta_celsius=args.delta, delta_relative=args.delta)
    band = PlausibleHeightBand(enabled=not args.room and not args.no_height_band)
    run = {}

    def build():
        route = route_from_frames(session.output.name, frames)
        run["it"] = inspect_frames(frames, source.name, config, route=route,
                                   height_band=band)
        route.save(session.output / "route.json")
        built = run["it"]
        anchors = len(route.anchors)
        line = (f"{built.frame_detections} detections became {len(built.findings)} places "
                f"over {route.length_m:.1f} m"
                + (f", anchored to {anchors} tag(s)" if anchors
                   else ", addressed by distance along the walk (no tag was seen)"))
        if built.frame_detections and not built.findings:
            # Hot things were seen and none could be put on the map. That is a
            # different problem from seeing nothing, and the reason is already
            # counted, so say it here rather than leaving it in the JSON.
            why = ", ".join(f"{count} {reason}"
                            for reason, count in built.unplaced_reasons.items())
            line += (f". Nothing was placed: {why}. Hot spots further than 6 m, or on "
                     f"glass, dark or shiny surfaces, have no depth to stand on")
        return line
    session.record("the 3D map and the findings", build,
                   consequence="the frames are captured and saved; only the placement "
                               "failed. Most often this is depth: see the depth stage above.")
    return run.get("it")


def write_everything(session: BringUp, run, source, args) -> Path | None:
    """Findings, report, overview image and the Rerun recording."""
    from .report import write_report

    status = source.status()
    session.notes["source_status"] = status
    (session.output / "findings.json").write_text(json.dumps(
        {"run": run.summary(), "source": status,
         "findings": [finding.summary() for finding in run.findings],
         "note": "Captured from a real Spot. Absolute temperatures carry the payload's "
                 "offset; the differences do not."}, indent=2, default=str) + "\n")

    session.record("the written report", lambda: write_report(
        run, session.output, title="Thermal bring-up", simulated=False,
        source_note=f"Captured from a Spot CAM+IR in {status['mode']} mode. The thermal "
                    f"camera's position relative to the depth camera is assumed, not "
                    f"calibrated.").name)

    # The map as a picture, before the recording. Rerun is the better way to
    # look at this, but it needs Rerun open and someone driving it, and a still
    # can go straight into a slide or a message. It is written first so that a
    # recording that fails still leaves a picture of the map behind.
    def still():
        from .viewer import save_map_view
        return save_map_view(run, session.output / "map-3d.png", simulated=False).name
    session.record("a picture of the 3D map", still,
                   consequence="the recording below still holds the map; only the "
                               "still image failed.")

    recording = {}

    def record():
        from .viewer import record_inspection, save_overview
        recording["path"] = record_inspection(run, session.output)
        save_overview(run, session.output / "overview.png", simulated=False)
        return f"{recording['path'].name} and overview.png"
    session.record("the 3D recording", record,
                   consequence="findings.json, the report and map-3d.png are still written.")
    return recording.get("path")


def ask_for_password(session: BringUp, username: str) -> str | None:
    """Ask here, rather than sending someone off to run a different file.

    The launcher saves the password to the Keychain once, but this command gets
    typed directly too, and "go and run the other thing first" is exactly the
    detour that gets taken standing next to a robot instead of the night
    before. Nothing is written down: the value is used for this session, and
    the one command that would save it properly is printed instead.
    """
    import getpass
    if not sys.stdin.isatty():
        return None
    session.say("")
    session.say(f"No password saved for '{username}'.")
    try:
        typed = getpass.getpass(f"  Spot password for '{username}' "
                                f"(not shown, not written down): ")
    except (EOFError, KeyboardInterrupt):
        session.say("")
        return None
    if not typed:
        return None
    session.say("  using it for this session only. To stop being asked every time:")
    session.say(f'    security add-generic-password -s "SCOPE Spot" -a {username} -w')
    return typed


def open_viewer(session: BringUp, recording: Path) -> None:
    """Launch Rerun on the recording, and say the command if that does not work."""
    viewer = Path(sys.executable).with_name("rerun")
    command = f"{viewer} {recording}"
    if not viewer.exists():
        session.say(f"   open the 3D view with:  {command}")
        return
    try:
        subprocess.Popen([str(viewer), str(recording)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        session.say(f"   opening the 3D view. If no window appears, run:  {command}")
    except Exception as exc:                   # noqa: BLE001 - the file is written either way
        session.say(f"   could not launch the viewer ({exc}). Run:  {command}")


# -- the whole thing ----------------------------------------------------------


def closing_summary(session: BringUp, frames, run, recording) -> None:
    """What was proved, what was not, and the one folder that holds all of it."""
    session.say("")
    session.say(SEPARATOR)
    failures = session.failures
    if frames:
        session.say(f"{len(frames)} frames captured. Everything is in:")
    else:
        session.say("No frames were captured. What there is, is in:")
    session.say(f"  {session.output}")
    session.say("")
    if recording:
        session.say("to show someone:")
        session.say(f"  the 3D view        {Path(sys.executable).with_name('rerun')} {recording}")
        session.say(f"  one still image    {session.output / 'overview.png'}")
    if (session.output / "thermal-frame.png").exists():
        session.say(f"  what the camera saw {session.output / 'thermal-frame.png'}")
    if run is not None and run.findings:
        session.say("")
        session.say("what it found:")
        for finding in run.findings[:8]:
            address = run.finding_routes.get(finding.finding_id)
            session.say(f"  {finding.finding_id:12s} "
                        f"{(address.describe() if address else 'not placed'):46s} "
                        f"{finding.peak_delta:+6.1f} above local background")
    if session.absences:
        session.say("")
        session.say("absent, but not a problem:")
        for stage in session.absences:
            session.say(f"  {stage.name}: {stage.error}")
    if failures:
        session.say("")
        session.say(f"{len(failures)} thing(s) that were meant to work did not:")
        for stage in failures:
            session.say(f"  {stage.name}: {stage.error}")
            if stage.consequence:
                session.say(f"    -> {stage.consequence}")
    elif frames:
        session.say("")
        session.say("everything that had to work, worked.")
    session.say("")
    session.say("if something needs fixing, this one folder has all of it: the console")
    session.say("transcript, every error with its traceback, the undecoded IR bytes, the")
    session.say("telemetry and the frames. Zip it and hand it over; nothing else is needed.")
    session.say(f"  cd {session.output.parent} && zip -r {session.output.name}.zip "
                f"{session.output.name}")
    session.say(SEPARATOR)


def run_bringup(args, watch: Watch | None = None) -> int:
    """The whole first session, in order, writing as it goes.

    `watch` is how the console follows along. The terminal passes nothing and
    the default does nothing, so this path is unchanged by its presence.
    """
    watch = watch or Watch()
    output = Path(args.output) if args.output else (
        Path("runs") / f"bringup-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    output.mkdir(parents=True, exist_ok=True)
    session = BringUp(output, Transcript(output / "console.txt", watch), watch=watch)
    session.notes["arguments"] = {key: value for key, value in vars(args).items()
                                  if key not in ("password", "handler")}
    frames: list = []
    run = recording = None
    try:
        session.say(SEPARATOR)
        session.say("Thermal bring-up. Nothing here commands the robot.")
        session.say(f"writing to {output}")
        session.say(SEPARATOR)
        check_this_machine(session)

        if not args.host:
            session.say("")
            session.say("No --host, so the robot was not touched. To do the rest:")
            session.say("  .venv/bin/python -m thermal bringup --host 192.168.80.3")
            return 0 if not session.failures else 1

        password = args.password
        if password is None:
            from scope.robot_login import saved_password
            password = saved_password(args.user)
        if password is None:
            password = ask_for_password(session, args.user)
        if password is None:
            session.say("")
            session.say("No password, and nothing to type into. Either run")
            session.say("\"Start Thermal Inspection.command\", which saves it in the "
                        "Keychain once,")
            session.say("or pass --password.")
            return 1

        from .spot_source import ThermalLimits
        limits = ThermalLimits(payload_c=args.max_payload_c,
                               battery_c=args.max_battery_c,
                               motor_c=args.max_motor_c)
        source = connect(session, args.host, args.user, password, args.mode, limits)
        if source is None:
            return 1
        settle_byte_order(session, source)
        check_the_payload(session, source)
        record_camera_geometry(session, source)

        frames = capture_run(session, source, args.frames, args.period,
                             chunk=getattr(args, "chunk", 0), args=args)
        if frames:
            save_thermal_preview(session, frames)
        if len(frames) < 2:
            session.say("   fewer than two frames, so there is no walk to build a map from.")
        else:
            session.say("")
            session.watch.phase(4, "building the map")
            session.say("4. building the map")
            run = build_the_map(session, frames, source, args)
            if run is not None:
                recording = write_everything(session, run, source, args)
                if recording and not args.no_open:
                    open_viewer(session, recording)
        for warning in source.status()["warnings"]:
            session.say(f"   note: {warning}")
    except Exception:                          # noqa: BLE001 - the folder is the deliverable
        session.notes.setdefault("tracebacks", {})["bringup"] = traceback.format_exc()
        session.say("")
        session.say("the bring-up stopped on an unexpected error. It is written to")
        session.say(f"  {output / 'diagnostics.json'}")
        session.say(traceback.format_exc())
    finally:
        closing_summary(session, frames, run, recording)
        session.write_diagnostics()
        session.say.close()
    return 0 if not session.failures else 1
