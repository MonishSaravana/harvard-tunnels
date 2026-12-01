"""The live Spot path, exercised with stub clients instead of a robot.

Nothing here talks to a robot. The point is that the code which will talk to one
is run end to end before it ever does: the raw IR decode, the fallback when the
format is not what the protocol describes, log-point cleanup, the heat abort,
the pointing check and the fiducial conversion. The protobuf messages are the
real ones from the SDK, so a field that moves breaks a test here rather than in
a tunnel.
"""

from dataclasses import replace
import unittest

import numpy as np

from scope.data import Intrinsics, RgbdFrame

try:
    from bosdyn.api import image_pb2, robot_state_pb2
    from bosdyn.api.spot_cam import health_pb2, logging_pb2
    HAVE_SDK = True
except Exception:                                    # pragma: no cover - SDK not installed
    HAVE_SDK = False

from thermal.frames import CELSIUS, RELATIVE
from thermal.spot_source import (HeatAbort, SpotThermalSource, Temperatures,
                                 ThermalCalibration, ThermalLimits, ThermalSourceError,
                                 decode_colourised_ir, decode_raw_ir)

WIDTH, HEIGHT = 64, 48


def raw_ir_bytes(celsius: np.ndarray) -> bytes:
    """The inverse of the decode: Celsius to the counts the payload sends."""
    return ((np.asarray(celsius) + 273.15) / 0.1).astype(">u2").tobytes()


def jpeg_bytes(values: np.ndarray) -> bytes:
    import io
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(values.astype(np.uint8)).convert("RGB").save(buffer, format="JPEG")
    return buffer.getvalue()


class StubMediaLog:
    def __init__(self, scene_c=None, fmt=None, width=WIDTH, height=HEIGHT):
        self.scene_c = scene_c if scene_c is not None else np.full((height, width), 37.0)
        self.scene_c[10:20, 10:20] = 70.0
        self.format = fmt if fmt is not None else image_pb2.Image.PIXEL_FORMAT_GREYSCALE_U16
        self.width, self.height = width, height
        self.byte_order = ">"
        self.stored, self.deleted, self.polls = 0, [], 0


    def _point(self, status=None):
        return logging_pb2.Logpoint(
            name=f"point-{self.stored}",
            status=status if status is not None else logging_pb2.Logpoint.COMPLETE,
            image_params=logging_pb2.Logpoint.ImageParams(
                width=self.width, height=self.height, format=self.format))

    def store(self, camera, record_type, tag=None):
        self.stored += 1
        return self._point(logging_pb2.Logpoint.QUEUED)

    def get_status(self, point):
        self.polls += 1
        return self._point()

    def retrieve_raw_data(self, point):
        if self.format != image_pb2.Image.PIXEL_FORMAT_GREYSCALE_U16:
            return point, jpeg_bytes(np.clip((self.scene_c - 30) * 4, 0, 255))
        if self.byte_order == "<":
            # The payload sending the other byte order, which is the thing the
            # proto does not pin down.
            return point, ((self.scene_c + 273.15) / 0.1).astype("<u2").tobytes()
        return point, raw_ir_bytes(self.scene_c)


    def retrieve(self, point):
        return point, jpeg_bytes(np.clip((self.scene_c - 30) * 4, 0, 255))

    def delete(self, point):
        self.deleted.append(point.name)


class StubHealth:
    def __init__(self, payload_c=38.0):
        self.payload_c = payload_c

    def get_temperature(self):
        return [health_pb2.Temperature(channel_name="ir",
                                       temperature=int(self.payload_c * 1000))]


class StubState:
    def __init__(self, battery_c=34.0, motor_c=55.0):
        self.battery_c, self.motor_c = battery_c, motor_c

    def get_robot_state(self, timeout=None):
        state = robot_state_pb2.RobotState()
        battery = state.battery_states.add()
        battery.temperatures.append(self.battery_c)
        motor = state.system_state.motor_temperatures.add()
        motor.name, motor.temperature = "fl.hx", self.motor_c
        return state


class StubPtz:
    def __init__(self, pan=0.0, tilt=20.0, fail=False):
        self.pan, self.tilt, self.fail = pan, tilt, fail

    def get_ptz_position(self, description):
        if self.fail:
            raise RuntimeError("no ptz")
        class Position:
            pass
        position = Position()
        position.pan = type("V", (), {"value": self.pan})()
        position.tilt = type("V", (), {"value": self.tilt})()
        return position


class StubRgbd:
    root_frame = "odom"

    def __init__(self):
        self.polls = 0
        self.index = 0

    def poll(self):
        self.polls += 1

    def rgbd(self, visual, depth):
        K = Intrinsics(32, 24, 24.0, 24.0, 15.5, 11.5)
        pose = np.eye(4)
        pose[1, 3] = self.index * 0.4
        self.index += 1
        return RgbdFrame(np.zeros((24, 32, 3), dtype=np.uint8),
                         np.full((24, 32), 2.0, dtype=np.float32), K, pose,
                         self.index * 0.5, self.index * 0.5, "SPOT", f"rgbd-{self.index:04d}")


def make_source(**options):
    defaults = dict(calibration=ThermalCalibration(width=WIDTH, height=HEIGHT))
    defaults.update(options)
    media = defaults.pop("media", None) or StubMediaLog()
    return SpotThermalSource(StubRgbd(), media, StubHealth(), StubPtz(), None,
                             StubState(), **defaults), media


@unittest.skipUnless(HAVE_SDK, "the Spot SDK is not installed")
class RawDecodeTests(unittest.TestCase):
    def test_counts_decode_to_celsius(self):
        scene = np.array([[0.0, 100.0], [-20.0, 45.0]])
        decoded = decode_raw_ir(raw_ir_bytes(scene), 2, 2)
        np.testing.assert_allclose(decoded, scene, atol=0.05)

    def test_a_frame_of_the_wrong_size_is_refused(self):
        with self.assertRaises(ThermalSourceError):
            decode_raw_ir(raw_ir_bytes(np.zeros((2, 2))), 8, 8)

    def test_a_colourised_frame_comes_back_relative(self):
        values = decode_colourised_ir(jpeg_bytes(np.linspace(0, 255, 64 * 48).reshape(48, 64)))
        self.assertGreaterEqual(values.min(), 0.0)
        self.assertLessEqual(values.max(), 1.0)

    def test_the_wrong_byte_order_is_caught_and_named(self):
        """The byteswap is an assumption the proto does not state.

        A wrong one produces a full frame of plausible-looking numbers that are
        not temperatures, and nothing downstream can tell. It has to be caught
        here or not at all.
        """
        scene = np.full((8, 8), 37.0)
        scene[2:4, 2:4] = 70.0               # a real frame has something warm in it
        little_endian = ((scene + 273.15) / 0.1).astype("<u2").tobytes()
        with self.assertRaises(ThermalSourceError) as caught:
            decode_raw_ir(little_endian, 8, 8)
        message = str(caught.exception)
        self.assertIn("byte order", message)
        self.assertIn("37 C", message)       # names what the other order would give


    def test_a_frame_that_is_absurd_either_way_blames_the_scale(self):
        data = np.full(64, 62000, dtype=">u2").tobytes()
        with self.assertRaises(ThermalSourceError) as caught:
            decode_raw_ir(data, 8, 8)
        self.assertIn("scale or the pixel format", str(caught.exception))

    def test_a_tunnel_hot_enough_to_matter_still_decodes(self):
        scene = np.full((8, 8), 204.0)       # steam leaves the plant at 400 F
        np.testing.assert_allclose(decode_raw_ir(raw_ir_bytes(scene), 8, 8), scene, atol=0.05)

    def test_the_check_can_be_turned_off_for_a_deliberate_decode(self):
        little_endian = ((np.full((8, 8), 37.0) + 273.15) / 0.1).astype("<u2").tobytes()
        self.assertEqual(decode_raw_ir(little_endian, 8, 8, check=False).shape, (8, 8))

    def test_a_flat_frame_can_slip_through_the_check(self):
        """What the check does not do, written down rather than left to be discovered.

        A perfectly uniform 37 C scene byteswaps to a uniform 496 C, which is
        inside the sensor's own range, so nothing about it is impossible. Real
        frames are not uniform, which is why the hot-end test exists, but this
        is the gap and it is the reason the byte order still has to be settled
        at the robot rather than inferred here.
        """
        flat = ((np.full((8, 8), 37.0) + 273.15) / 0.1).astype("<u2").tobytes()
        decoded = decode_raw_ir(flat, 8, 8)
        self.assertGreater(float(np.median(decoded)), 400.0)




@unittest.skipUnless(HAVE_SDK, "the Spot SDK is not installed")
class CaptureTests(unittest.TestCase):
    def test_a_radiometric_capture_gives_celsius_and_cleans_up(self):
        source, media = make_source()
        frame = source.capture()
        frame.validate()
        self.assertEqual(frame.thermal.units, CELSIUS)
        self.assertEqual(source.active_mode, "radiometric")
        self.assertAlmostEqual(float(frame.thermal.values.max()), 70.0, delta=0.1)
        self.assertEqual(len(media.deleted), 1, "log points must not pile up on the payload")

    def test_an_unexpected_format_falls_back_to_relative_units_and_says_so(self):
        media = StubMediaLog(fmt=image_pb2.Image.PIXEL_FORMAT_RGB_U8)
        source, _ = make_source(media=media)
        frame = source.capture()
        self.assertEqual(frame.thermal.units, RELATIVE)
        self.assertEqual(source.active_mode, "colourised")
        self.assertTrue(any("relative units" in warning for warning in source.warnings))

    def test_asking_for_radiometric_refuses_to_guess(self):
        media = StubMediaLog(fmt=image_pb2.Image.PIXEL_FORMAT_RGB_U8)
        source, _ = make_source(media=media, mode="radiometric")
        with self.assertRaises(ThermalSourceError):
            source.capture()

    def test_the_colourised_mode_uses_the_video_path(self):
        source, media = make_source(mode="colourised")
        frame = source.capture()
        self.assertEqual(frame.thermal.units, RELATIVE)
        self.assertEqual(len(media.deleted), 1)

    def test_the_frame_carries_the_mode_and_the_cycle_time(self):
        source, _ = make_source()
        frame = source.capture()
        self.assertEqual(frame.truth["mode"], "radiometric")
        self.assertGreaterEqual(frame.truth["capture_cycle_s"], 0.0)
        self.assertTrue(frame.truth["pointing_ok"])
        self.assertIsNotNone(frame.rgbd)

    def test_an_image_of_an_unexpected_size_updates_the_calibration(self):
        media = StubMediaLog(width=32, height=24)
        source, _ = make_source(media=media,
                                calibration=ThermalCalibration(width=640, height=512))
        frame = source.capture()
        self.assertEqual(frame.thermal.values.shape, (24, 32))
        self.assertEqual(frame.thermal.intrinsics.width, 32)

    def test_the_run_reports_the_cadence_it_actually_achieved(self):
        source, _ = make_source()
        frames = source.run(max_frames=3)
        self.assertEqual(len(frames), 3)
        status = source.status()
        self.assertEqual(status["captures"], 3)
        self.assertIsNotNone(status["achieved_hz"])
        self.assertFalse(status["calibrated_extrinsic"])


@unittest.skipUnless(HAVE_SDK, "the Spot SDK is not installed")
class PointingTests(unittest.TestCase):
    def test_a_camera_that_has_moved_is_flagged_and_not_trusted(self):
        source, _ = make_source(calibration=ThermalCalibration(
            width=WIDTH, height=HEIGHT, expected_pan_deg=0.0, expected_tilt_deg=20.0))
        source.ptz = StubPtz(pan=40.0, tilt=20.0)
        frame = source.capture()
        self.assertFalse(frame.truth["pointing_ok"])
        self.assertTrue(any("pointing" in warning for warning in source.warnings))

    def test_a_missing_angle_is_not_fatal(self):
        source, _ = make_source()
        source.ptz = StubPtz(fail=True)
        frame = source.capture()
        self.assertTrue(frame.truth["pointing_ok"])
        self.assertIsNone(frame.truth["ir_pan_deg"])

    def test_nothing_from_a_mispointed_frame_is_placed(self):
        """The warning has to be true, not just printed.

        A camera off its aim puts every finding from that frame in the wrong
        direction, and nothing downstream recovers it. The regions are still
        detected and counted; they are simply not given a position.
        """
        from thermal.findings import MISPOINTED
        from thermal.pipeline import inspect_frames
        source, _ = make_source(calibration=ThermalCalibration(
            width=WIDTH, height=HEIGHT, expected_pan_deg=0.0, expected_tilt_deg=20.0))
        source.ptz = StubPtz(pan=40.0, tilt=20.0)
        frames = source.run(max_frames=3)
        run = inspect_frames(frames, "mispointed")
        self.assertEqual(run.mispointed_frames, 3)
        self.assertGreater(run.frame_detections, 0)
        self.assertEqual(run.observations, [])
        self.assertEqual(run.findings, [])
        self.assertEqual(run.unplaced_reasons.get(MISPOINTED), run.frame_detections)
        self.assertEqual(run.summary()["mispointed_frames"], 3)

    def test_an_aimed_frame_is_placed_as_before(self):
        from thermal.pipeline import inspect_frames
        source, _ = make_source()
        from thermal.findings import MISPOINTED
        run = inspect_frames(source.run(max_frames=3), "aimed")
        self.assertEqual(run.mispointed_frames, 0)
        self.assertGreater(run.frame_detections, 0)
        self.assertNotIn(MISPOINTED, run.unplaced_reasons)




@unittest.skipUnless(HAVE_SDK, "the Spot SDK is not installed")
class ByteOrderFallbackTests(unittest.TestCase):
    """A wrong guess about byte order should cost the run its units, not the run."""

    def test_an_implausible_raw_frame_drops_to_the_colourised_path(self):
        media = StubMediaLog()
        media.byte_order = "<"
        source, _ = make_source(media=media)
        frame = source.capture()
        self.assertEqual(frame.thermal.units, RELATIVE)
        self.assertEqual(source.active_mode, "colourised")
        self.assertTrue(any("byte order" in warning for warning in source.warnings))

    def test_a_run_pinned_to_radiometric_fails_loudly_instead(self):
        media = StubMediaLog()
        media.byte_order = "<"
        source, _ = make_source(media=media, mode="radiometric")
        with self.assertRaises(ThermalSourceError):
            source.capture()


@unittest.skipUnless(HAVE_SDK, "the Spot SDK is not installed")
class HeatTests(unittest.TestCase):

    def test_temperatures_come_from_the_payload_and_the_robot(self):
        source, _ = make_source()
        reading = source.temperatures()
        self.assertAlmostEqual(reading.payload["ir"], 38.0, places=3)
        self.assertEqual(reading.battery, [34.0])
        self.assertAlmostEqual(reading.motors["fl.hx"], 55.0, places=3)

    def test_a_hot_payload_stops_the_run(self):
        source, _ = make_source()
        source.health = StubHealth(payload_c=46.0)
        with self.assertRaises(HeatAbort) as caught:
            source.capture()
        self.assertIn("payload thermometer ir", str(caught.exception))
        self.assertIn("walk it out", str(caught.exception))
        self.assertIsNotNone(source.abort_reason)

    def test_a_hot_battery_stops_the_run(self):
        source, _ = make_source()
        source.state_client = StubState(battery_c=60.0)
        with self.assertRaises(HeatAbort):
            source.capture()

    def test_the_limits_are_below_the_published_ratings(self):
        limits = ThermalLimits()
        self.assertLess(limits.payload_c, 45.0)
        self.assertLess(limits.battery_c, 55.0)

    def test_nothing_is_over_a_limit_when_everything_is_cool(self):
        self.assertEqual(Temperatures(payload={"ir": 30.0}, battery=[20.0],
                                      motors={"fl.hx": 40.0}).exceeded(ThermalLimits()), [])


class FailingHealth:
    def get_temperature(self):
        raise RuntimeError("the health service stopped answering")


@unittest.skipUnless(HAVE_SDK, "the Spot SDK is not installed")
class BlindHeatCheckTests(unittest.TestCase):
    """Not being able to read a temperature is not the same as reading a safe one.

    An empty reading exceeds no limit, so a health service that stops answering
    used to turn the only safety behaviour in this application off without
    saying anything.
    """

    def test_an_empty_reading_exceeds_nothing(self):
        self.assertEqual(Temperatures().exceeded(ThermalLimits()), [])

    def test_a_reading_that_failed_is_marked_blind(self):
        source, _ = make_source()
        source.health = FailingHealth()
        reading = source.temperatures()
        self.assertTrue(reading.blind)
        self.assertIn("the payload thermometers", reading.failed)
        self.assertIn("the robot's own state", reading.asked)

    def test_a_complete_reading_is_not_blind(self):
        self.assertFalse(make_source()[0].temperatures().blind)

    def test_repeated_failures_stop_the_run(self):
        source, _ = make_source(blind_checks_before_abort=3)
        source.health = FailingHealth()
        source.check_heat()
        source.check_heat()
        self.assertEqual(source.blind_checks, 2)
        with self.assertRaises(HeatAbort) as caught:
            source.check_heat()
        message = str(caught.exception)
        self.assertIn("no reading at all", message)
        self.assertIn("the payload thermometers", message)
        self.assertIn("walk it out", message)

    def test_one_dropped_call_does_not_stop_the_run(self):
        source, _ = make_source(blind_checks_before_abort=3)
        working, source.health = source.health, FailingHealth()
        source.check_heat()
        source.health = working
        source.check_heat()
        self.assertEqual(source.blind_checks, 0)

    def test_too_hot_is_reported_differently_from_cannot_tell(self):
        hot, _ = make_source()
        hot.health = StubHealth(payload_c=46.0)
        with self.assertRaises(HeatAbort) as over:
            hot.check_heat()
        self.assertIn("over the 42 C limit", str(over.exception))
        self.assertNotIn("no reading at all", str(over.exception))

    def test_a_source_with_no_thermometer_at_all_says_so(self):
        source = SpotThermalSource(StubRgbd(), StubMediaLog(), None, None, None, None)
        self.assertTrue(any("heat limits are not enforced" in w for w in source.warnings))



@unittest.skipUnless(HAVE_SDK, "the Spot SDK is not installed")
class PipelineOnLiveFramesTests(unittest.TestCase):
    def test_captured_frames_run_through_the_same_pipeline(self):
        from thermal.pipeline import inspect_frames
        source, _ = make_source()
        frames = source.run(max_frames=4)
        run = inspect_frames(frames, "stub-robot")
        self.assertEqual(len(run.frames), 4)
        self.assertEqual(run.units, CELSIUS)
        self.assertEqual(len(run.ambient), 4)

    def test_no_module_imports_a_command_or_lease_service(self):
        """The promise that this package never moves the robot, checked.

        Prose in a docstring is not evidence. This walks every import in the
        package and fails if any of them could move Spot.

        `estop` used to be on this list and is not any more. The console now
        holds an E-stop endpoint, because the tablet is not always connected and
        the operator needs something that stops the robot from the page they are
        already looking at. That is a real widening of what this package may do,
        so it is written down rather than quietly dropped: an endpoint can only
        ever stop the robot, never move it, which is why it is the one piece of
        robot authority allowed through here. The lease and the command clients
        are still forbidden, and the next test pins which E-stop names may be
        imported so that nothing else arrives under the same banner.
        """
        import ast
        import pathlib
        forbidden = ("lease", "robot_command", "power", "docking",
                     "autowalk", "graph_nav", "arm")
        offenders = []
        for path in sorted(pathlib.Path("thermal").glob("*.py")):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""] + [alias.name for alias in node.names]
                for name in names:
                    lowered = name.lower()
                    if any(word in lowered.split(".") or word in lowered.replace(".", "_").split("_")
                           for word in forbidden):
                        offenders.append(f"{path.name}: {name}")
        self.assertEqual(offenders, [], "a read-only application imported a command service")

    def test_only_the_stopping_half_of_the_estop_api_is_imported(self):
        """Dropping `estop` from the list above opened a door. This is the width of it.

        The E-stop module of the SDK is not only endpoints and keepalives; it is
        also the place somebody would reach for while adding something this
        package should not have. So the names are allowlisted rather than the
        module, and anything new has to be added here on purpose, by someone
        reading the sentence above about what an endpoint can and cannot do.
        """
        import ast
        import pathlib
        allowed = {"EstopClient", "EstopEndpoint", "EstopKeepAlive", "estop_pb2"}
        offenders = []
        for path in sorted(pathlib.Path("thermal").glob("*.py")):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                module = (node.module or "").lower()
                # Only the SDK's surface is policed here. This package's own
                # estop_hold module is the thing doing the policing, and an
                # earlier version of this test flagged it for importing itself.
                if not module.startswith("bosdyn"):
                    continue
                from_estop = "estop" in module.replace(".", "_").split("_")
                for alias in node.names:
                    # Either the module is the E-stop one, or the name itself is
                    # an E-stop name reached from somewhere else, which is how
                    # estop_pb2 arrives (from bosdyn.api, not bosdyn.client.estop).
                    if not from_estop and "estop" not in alias.name.lower():
                        continue
                    if alias.name not in allowed:
                        offenders.append(f"{path.name}: {node.module}.{alias.name}")
        self.assertEqual(offenders, [],
                         "an E-stop import outside the stopping half of the API")


if __name__ == "__main__":
    unittest.main()
