"""Reading a real Spot and its thermal payload. Nothing here commands the robot.

This application observes. It takes no lease, owns no E-stop, and imports no
command, power or lease service. The operator drives with the tablet, which
keeps the E-stop where it already is. If this program stops mid-run, nothing
about the robot changes.

Two capture paths exist on the payload, and they are not equivalent:

- the log-point path gives per-pixel temperature. `spot_cam/logging.proto:134`
  states that for IR each pixel is `0.1 * the int value in Kelvin`, so
  `celsius = raw * 0.1 - 273.15`. It is store-then-retrieve, not a stream.
- the video path gives a colourised image. `spot_cam/compositor.proto:106`
  describes the colormap as a mapping of radiometric data to colour to make
  images easier for people. Measuring from it is not possible: the colour map
  and the auto-gain throw the scale away.

So the log-point path is the one to use, and the colourised path is the
fallback that keeps a run going in relative units when the raw format is not
what is expected. Which one is live is reported in the code, on the console and
in the written report; nothing downstream has to guess.

The cycle time of the log-point path is unmeasured. It may not keep up with the
7.5 Hz the spec sheet quotes for video. This source therefore makes no promise
about cadence: it captures as fast as the robot answers, stamps every frame, and
reports the rate it actually achieved. Stopping at an inspection point and
capturing a burst works through the same interface as walking and capturing
continuously.

Everything here is written against the SDK's protocol definitions in the local
`spot-sdk` checkout. None of it has been run against a robot.
"""

from dataclasses import dataclass, field
import io
import time

import numpy as np

from scope.data import Intrinsics

from .frames import CELSIUS, RELATIVE, FiducialSighting, InspectionFrame, ThermalFrame
from .sensor import (SPOT_CAM_IR_HEIGHT, SPOT_CAM_IR_HFOV_DEG,
                     SPOT_CAM_IR_SCENE_C, SPOT_CAM_IR_WIDTH)

IR_CAMERA = "ir"
IR_PTZ = "ir"
RADIOMETRIC, COLOURISED = "radiometric", "colourised"
KELVIN_PER_COUNT = 0.1          # spot_cam/logging.proto:134
ZERO_C_K = 273.15
# A decoded radiometric frame that sits outside this is not a thermal image of
# anything. Steam leaving the plant is 400 F, about 204 C, and the widest tunnel
# scene still has to have a median well inside this band.
PLAUSIBLE_FRAME_C = (-40.0, 500.0)

DEFAULT_VISUAL = "frontleft_fisheye_image"
DEFAULT_DEPTH = "frontleft_depth_in_visual_frame"


class HeatAbort(RuntimeError):
    """Raised when the robot or the payload is too hot to keep going."""


class ThermalSourceError(RuntimeError):
    """Something about the payload is not what this code was written against."""


@dataclass(frozen=True)
class ThermalLimits:
    """Where a run stops. Below the ratings, not at them.

    The payload is rated lower than the robot, so it is usually what stops a
    run. These defaults come from the published ratings and have not been
    checked against a robot; `--max-payload-c` and its siblings exist because
    the right numbers are the ones measured in the tunnel.
    """

    # The datasheet gives the payload an operating range of -20 to 45 C, so 42
    # leaves three degrees of margin. It is usually what stops a run.
    payload_c: float = 42.0
    battery_c: float = 52.0       # Spot is rated to 45 or 55 C depending on the source
    motor_c: float = 85.0
    ambient_c: float = 44.0       # measured by the payload's own thermometers


@dataclass
class Temperatures:
    """What the robot and the payload say about their own heat."""

    payload: dict[str, float] = field(default_factory=dict)
    battery: list[float] = field(default_factory=list)
    motors: dict[str, float] = field(default_factory=dict)
    at_s: float = 0.0
    # Which configured sources were asked, and which of them did not answer.
    # An empty reading from a service that failed looks exactly like an empty
    # reading from a cool robot, and only one of those is safe.
    asked: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()

    @property
    def blind(self) -> bool:
        """True when a source this run relies on could not be read at all."""
        return bool(self.failed)


    @property
    def hottest_payload(self) -> tuple[str, float] | None:
        return max(self.payload.items(), key=lambda item: item[1]) if self.payload else None

    @property
    def hottest_motor(self) -> tuple[str, float] | None:
        return max(self.motors.items(), key=lambda item: item[1]) if self.motors else None

    def exceeded(self, limits: ThermalLimits) -> list[str]:
        """Every limit that has been passed, named so the report can say why."""
        over = []
        payload = self.hottest_payload
        if payload and payload[1] > limits.payload_c:
            over.append(f"payload thermometer {payload[0]} at {payload[1]:.1f} C, "
                        f"over the {limits.payload_c:.0f} C limit")
        if self.battery and max(self.battery) > limits.battery_c:
            over.append(f"battery at {max(self.battery):.1f} C, over the "
                        f"{limits.battery_c:.0f} C limit")
        motor = self.hottest_motor
        if motor and motor[1] > limits.motor_c:
            over.append(f"motor {motor[0]} at {motor[1]:.1f} C, over the "
                        f"{limits.motor_c:.0f} C limit")
        return over

    def summary(self) -> dict:
        return {"payload_c": self.payload, "battery_c": self.battery,
                "motors_c": self.motors, "at_s": self.at_s,
                "asked": list(self.asked), "failed": list(self.failed)}



@dataclass(frozen=True)
class ThermalCalibration:
    """Where the thermal camera is and what it sees.

    Both parts are assumptions until someone calibrates them.

    The field of view is taken from the published lens description and has not
    been checked. The pose is worse: this treats the thermal camera as sharing
    an optical centre with the depth camera, which is false. On the robot they
    sit apart, and the offset between them is the extrinsic this project has no
    calibration method for yet, because a printed checkerboard is invisible in
    thermal. Until that is measured, a finding's 3D position carries an unknown
    offset of the order of the distance between the two cameras, and the
    route-relative address is the one to trust.
    """

    width: int = SPOT_CAM_IR_WIDTH
    height: int = SPOT_CAM_IR_HEIGHT
    hfov_deg: float = SPOT_CAM_IR_HFOV_DEG
    expected_pan_deg: float | None = None
    expected_tilt_deg: float | None = None
    pointing_tolerance_deg: float = 5.0
    calibrated: bool = False

    def intrinsics(self) -> Intrinsics:
        fx = (self.width / 2.0) / np.tan(np.radians(self.hfov_deg) / 2.0)
        return Intrinsics(self.width, self.height, fx, fx,
                          (self.width - 1) / 2.0, (self.height - 1) / 2.0)

    def pointing_ok(self, pan_deg: float | None, tilt_deg: float | None) -> bool:
        """True when the camera is still pointing where the run assumes it is.

        The IR camera has its own tilt range, separate from the PTZ
        (`spot_cam/ptz.proto:39`), so its angle is read on its own. This code
        never commands it: the operator aims it once, and a run that finds it
        has moved says so rather than quietly placing findings in the wrong
        direction.
        """
        for expected, actual in ((self.expected_pan_deg, pan_deg),
                                 (self.expected_tilt_deg, tilt_deg)):
            if expected is None or actual is None:
                continue
            if abs(float(actual) - float(expected)) > self.pointing_tolerance_deg:
                return False
        return True


def _counts_to_celsius(counts: np.ndarray) -> np.ndarray:
    return (counts.astype(np.float32) * KELVIN_PER_COUNT - ZERO_C_K).astype(np.float32)


def decode_raw_ir(data: bytes, width: int, height: int, *, check: bool = True,
                  swap: bool = True) -> np.ndarray:
    """Raw IR counts to Celsius, per `spot_cam/logging.proto:134`.

    The proto gives the scale and says nothing about byte order, so the swap
    below is an assumption, not a documented fact. A wrong assumption does not
    fail loudly on its own: it produces a full frame of numbers that look like
    temperatures and are not, which would run all the way through to a report.
    So the decoded frame is checked for being physically possible, and when it
    is not, the error names byte order first and says what the other order
    would have given. That is the one diagnosis impossible to make afterwards
    from a recording, and it takes one frame at the robot to settle.

    `swap` is that assumption made explicit. `probe_byte_order` decides it once
    against a real frame and pins it for the run, so the guess only stands where
    nobody has looked.
    """
    counts = np.frombuffer(data, dtype=np.uint16)
    if counts.size != width * height:
        raise ThermalSourceError(
            f"IR frame was {counts.size} samples, expected {width * height}")
    ordered = counts.byteswap() if swap else counts
    values = _counts_to_celsius(ordered.reshape(height, width))
    if not check:
        return values
    wrong = _implausible(values)
    if wrong is None:
        return values
    other = _counts_to_celsius((counts if swap else counts.byteswap()).reshape(height, width))
    other_median = float(np.median(other))
    hint = (f"the other byte order gives a median of {other_median:.0f} C and is plausible "
            f"throughout, so this frame is almost certainly being read in the wrong byte "
            f"order. Run `python -m thermal bringup`, which settles this from a frame"
            if _implausible(other) is None else
            f"the other byte order gives a median of {other_median:.0f} C and is no better, "
            f"so the scale or the pixel format is wrong rather than the byte order")
    low, high = PLAUSIBLE_FRAME_C
    raise ThermalSourceError(
        f"the decoded IR frame is not a thermal image of anything: {wrong}, outside the "
        f"plausible {low:.0f} to {high:.0f} C. The likeliest cause is byte order: "
        f"spot_cam/logging.proto gives the 0.1 K scale but not the endianness. {hint}.")


def _implausible(values: np.ndarray) -> str | None:
    """What is wrong with this frame, or None if nothing is.

    Both the middle of the frame and its hot end are checked. A swapped frame
    whose background happens to land inside the band still puts its hot pixels
    thousands of degrees out, and a frame that is uniformly absurd fails on the
    median. Neither test alone catches both.
    """
    low, high = PLAUSIBLE_FRAME_C
    median = float(np.median(values))
    if not low <= median <= high:
        return f"its median is {median:.0f} C"
    hot = float(np.percentile(values, 99.0))
    if not low <= hot <= high:
        return f"its hottest percent reads {hot:.0f} C"
    return None




def decode_colourised_ir(data: bytes) -> np.ndarray:
    """A colourised JPEG to relative brightness, which is all it can give.

    The colour map is not inverted: that would invent precision the image does
    not carry. Luminance, scaled per frame, is honest about being an ordering
    and not a temperature.
    """
    from PIL import Image
    image = np.asarray(Image.open(io.BytesIO(data)).convert("L"), dtype=np.float32)
    low, high = np.percentile(image, [1.0, 99.0])
    span = float(high - low)
    if span <= 0:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip((image - low) / span, 0.0, 1.0).astype(np.float32)


@dataclass(frozen=True)
class ByteOrderProbe:
    """What one real frame says about the byte order of the raw IR buffer.

    `spot_cam/logging.proto:134` gives the 0.1 K scale and not the endianness,
    and reading it the wrong way round produces a full frame of plausible-looking
    numbers that are not temperatures. That is the one thing about this payload
    that cannot be diagnosed afterwards from a recording, so it is settled here,
    from a frame, before anything is measured.

    Both orders are decoded and compared. A real scene has a median somewhere
    near room temperature and a spread of tens of degrees, not hundreds; a frame
    read the wrong way round scrambles the high and low bytes of every pixel and
    looks nothing like that. When only one order looks like a thermal image of a
    room, that is the answer. When both do, this says so rather than guessing,
    and the run keeps the documented assumption.
    """

    swap: bool                      # the order this probe chose
    decided: bool                   # False when both orders looked alike
    swapped_median_c: float
    swapped_spread_c: float
    plain_median_c: float
    plain_spread_c: float
    width: int
    height: int

    @property
    def chosen_median_c(self) -> float:
        return self.swapped_median_c if self.swap else self.plain_median_c

    def describe(self) -> str:
        order = "byteswapped" if self.swap else "as it arrives"
        if not self.decided:
            return (f"both byte orders look possible ({self.swapped_median_c:.0f} C swapped, "
                    f"{self.plain_median_c:.0f} C not). Keeping the documented assumption "
                    f"({order}). Point the camera at something you know is hot and run this "
                    f"again to settle it")
        other = (f"the other order gives {self.plain_median_c:.0f} C" if self.swap
                 else f"the other order gives {self.swapped_median_c:.0f} C")
        return (f"reading the buffer {order}: median {self.chosen_median_c:.0f} C, "
                f"spread {self.swapped_spread_c if self.swap else self.plain_spread_c:.0f} C "
                f"({other}, which is not a picture of a room)")

    def summary(self) -> dict:
        return {"swap": self.swap, "decided": self.decided,
                "swapped_median_c": self.swapped_median_c,
                "swapped_spread_c": self.swapped_spread_c,
                "plain_median_c": self.plain_median_c,
                "plain_spread_c": self.plain_spread_c,
                "width": self.width, "height": self.height}


# A frame of a room, a tunnel or a plant sits in here. Wider than the merely
# physically possible band, because this one has to tell a real scene from a
# scrambled one, not just reject the absurd.
ROOM_LIKE_MEDIAN_C = (-20.0, 80.0)
ROOM_LIKE_SPREAD_C = 400.0
# What fraction of a frame may fall outside the camera's own stated scene range
# before the decode is impossible rather than merely odd. A few pixels can sit
# out there from noise at the extremes; a tenth of the frame cannot.
OUT_OF_RANGE_FRACTION = 0.10


def _within_sensor_range(values: np.ndarray) -> bool:
    """Whether these numbers are ones this camera could have produced at all.

    The datasheet gives the IR scene temperature range as -40 to +160 C in high
    gain and -40 to +550 C in low gain. Nothing outside the wider of those is a
    reading; it is a misinterpreted buffer. This is a harder test than looking
    room-like, because it rests on the camera's own published limits rather than
    on an assumption about what is in front of it, and it is what separates a
    byte order that is wrong from one that is merely unusual.
    """
    low, high = SPOT_CAM_IR_SCENE_C
    outside = float(np.mean((values < low) | (values > high)))
    return outside <= OUT_OF_RANGE_FRACTION


def _room_like(values: np.ndarray) -> bool:
    """Whether this could be a thermal image of a room someone is standing in."""
    if not _within_sensor_range(values):
        return False
    low, high = ROOM_LIKE_MEDIAN_C
    median = float(np.median(values))
    spread = float(np.percentile(values, 99.0) - np.percentile(values, 1.0))
    return low <= median <= high and spread <= ROOM_LIKE_SPREAD_C


def _spread(values: np.ndarray) -> float:
    return float(np.percentile(values, 99.0) - np.percentile(values, 1.0))


class SpotThermalSource:
    """One capture at a time from a real Spot, behind the synthetic source's interface.

    `capture()` returns an `InspectionFrame` exactly like the synthetic scene
    yields, so every stage downstream runs unchanged. Iterating captures until
    `stop()` is called, a limit is reached, or the heat abort fires.
    """

    name = "spot-cam-ir"

    def __init__(self, rgbd_source, media_log, health=None, ptz=None, world_objects=None,
                 state_client=None, *, calibration: ThermalCalibration | None = None,
                 limits: ThermalLimits = ThermalLimits(), mode: str = "auto",
                 visual_source: str = DEFAULT_VISUAL, depth_source: str = DEFAULT_DEPTH,
                 keep_logpoints: bool = False, timeout_s: float = 12.0,
                 blind_checks_before_abort: int = 3, swap_bytes: bool = True):

        self.rgbd_source = rgbd_source
        self.media_log = media_log
        self.health = health
        self.ptz = ptz
        self.world_objects = world_objects
        self.state_client = state_client
        self.calibration = calibration or ThermalCalibration()
        self.limits = limits
        self.mode = mode
        self.visual_source, self.depth_source = visual_source, depth_source
        self.keep_logpoints = keep_logpoints
        self.timeout_s = timeout_s
        # The byte order of the raw IR buffer. True is the assumption the proto
        # does not state; `probe_byte_order` replaces it with a measurement.
        self.swap_bytes = bool(swap_bytes)
        self.byte_order_probe: ByteOrderProbe | None = None
        # Not being able to read a temperature is not the same as reading a
        # safe one. A few failures in a row stop the run on their own.
        self.blind_checks_before_abort = max(1, int(blind_checks_before_abort))
        self.blind_checks = 0
        self.captures = 0

        self.cycle_times_s: list[float] = []
        self.warnings: list[str] = []
        self.last_temperatures = Temperatures()
        self.abort_reason: str | None = None
        self._stop = False
        self._started_s = time.monotonic()
        if self.health is None and self.state_client is None:
            self.warnings.append(
                "no payload health service and no robot state service, so no temperature "
                "can be read and the heat limits are not enforced on this run")


    # -- connection -------------------------------------------------------

    @classmethod
    def connect(cls, hostname: str, username: str | None = None, password: str | None = None,
                *, root_frame: str = "odom", **options) -> "SpotThermalSource":
        """Authenticate and open only the read-only services this needs.

        No lease client, no E-stop client, no robot-command client is created
        here, and none is imported.
        """
        import bosdyn.client
        import bosdyn.client.util
        from bosdyn.client.image import ImageClient
        from bosdyn.client.robot_state import RobotStateClient
        from bosdyn.client.spot_cam.health import HealthClient
        from bosdyn.client.spot_cam.media_log import MediaLogClient
        from bosdyn.client.spot_cam.ptz import PtzClient
        from bosdyn.client.world_object import WorldObjectClient

        from scope.spot_live_source import SpotReadOnlySource

        sdk = bosdyn.client.create_standard_sdk("thermal-inspection-read-only")
        bosdyn.client.spot_cam.register_all_service_clients(sdk)
        robot = sdk.create_robot(hostname)
        if username is not None and password is not None:
            robot.authenticate(username, password)
        else:
            bosdyn.client.util.authenticate(robot)
        robot.time_sync.wait_for_sync(timeout_sec=5.0)
        image_client = robot.ensure_client(ImageClient.default_service_name)
        state_client = robot.ensure_client(RobotStateClient.default_service_name)
        rgbd = SpotReadOnlySource(image_client, state_client, robot, root_frame=root_frame)
        def optional(client_class):
            try:
                return robot.ensure_client(client_class.default_service_name)
            except Exception:
                return None
        return cls(rgbd, robot.ensure_client(MediaLogClient.default_service_name),
                   optional(HealthClient), optional(PtzClient), optional(WorldObjectClient),
                   state_client, **options)

    # -- the thermal image ------------------------------------------------

    def capture_thermal(self) -> tuple[np.ndarray, str, float]:
        """One store-and-retrieve cycle. Returns values, units and the cycle time."""
        from bosdyn.api import image_pb2
        from bosdyn.api.spot_cam import camera_pb2, logging_pb2

        started = time.monotonic()
        point = self.media_log.store(camera_pb2.Camera(name=IR_CAMERA),
                                     logging_pb2.Logpoint.STILLIMAGE)
        deadline = started + self.timeout_s
        while point.status != logging_pb2.Logpoint.COMPLETE:
            if time.monotonic() > deadline:
                raise ThermalSourceError(
                    f"the payload did not finish a capture within {self.timeout_s:.0f} s")
            point = self.media_log.get_status(point)
        try:
            if self.mode == COLOURISED:
                point, data = self.media_log.retrieve(point)
                values, units = decode_colourised_ir(data), RELATIVE
            else:
                point, data = self.media_log.retrieve_raw_data(point)
                if point.image_params.format == image_pb2.Image.PIXEL_FORMAT_GREYSCALE_U16:
                    try:
                        values = decode_raw_ir(data, point.image_params.width,
                                               point.image_params.height,
                                               swap=self.swap_bytes)
                    except ThermalSourceError as exc:
                        if self.mode != "auto":
                            raise
                        # The format was right and the numbers are not. Rather
                        # than end the run in a tunnel, drop to the colourised
                        # path and carry the reason through to the report.
                        self._settle(COLOURISED, f"the raw IR frame did not decode to "
                                                 f"plausible temperatures, so this run is in "
                                                 f"relative units. {exc}")
                        point, data = self.media_log.retrieve(point)
                        values, units = decode_colourised_ir(data), RELATIVE
                    else:
                        units = CELSIUS
                        self._settle(RADIOMETRIC)
                elif self.mode == "auto":

                    # Not the 16-bit format the protocol describes. Rather than
                    # guess at a scale, drop to relative units and say so.
                    self._settle(COLOURISED, f"the payload returned image format "
                                             f"{point.image_params.format} instead of 16-bit "
                                             f"greyscale, so this run is in relative units")
                    values, units = decode_colourised_ir(data), RELATIVE
                else:
                    raise ThermalSourceError(
                        f"IR returned format {point.image_params.format}, not 16-bit greyscale")
        finally:
            if not self.keep_logpoints:
                try:
                    self.media_log.delete(point)
                except Exception as exc:       # noqa: BLE001 - storage cleanup is best effort
                    self.warnings.append(f"could not delete a log point: {exc}")
        cycle = time.monotonic() - started
        self.cycle_times_s.append(cycle)
        return values, units, cycle

    def raw_ir_frame(self) -> tuple[bytes, int, int, int]:
        """One raw IR buffer, undecoded, with the shape and format the payload gave it.

        Kept separate from `capture_thermal` because the byte-order probe and
        the saved diagnostic sample both need the bytes before anything has
        interpreted them.
        """
        from bosdyn.api.spot_cam import camera_pb2, logging_pb2

        point = self.media_log.store(camera_pb2.Camera(name=IR_CAMERA),
                                     logging_pb2.Logpoint.STILLIMAGE)
        deadline = time.monotonic() + self.timeout_s
        while point.status != logging_pb2.Logpoint.COMPLETE:
            if time.monotonic() > deadline:
                raise ThermalSourceError(
                    f"the payload did not finish a capture within {self.timeout_s:.0f} s")
            point = self.media_log.get_status(point)
        try:
            point, data = self.media_log.retrieve_raw_data(point)
            return (data, point.image_params.width, point.image_params.height,
                    point.image_params.format)
        finally:
            if not self.keep_logpoints:
                try:
                    self.media_log.delete(point)
                except Exception as exc:   # noqa: BLE001 - storage cleanup is best effort
                    self.warnings.append(f"could not delete a log point: {exc}")

    def probe_byte_order(self) -> ByteOrderProbe:
        """Settle the byte order against a real frame, and pin it for this run.

        Returns the comparison as well as the verdict, so the run can print what
        it saw rather than asking anyone to trust it.
        """
        from bosdyn.api import image_pb2

        data, width, height, image_format = self.raw_ir_frame()
        if image_format != image_pb2.Image.PIXEL_FORMAT_GREYSCALE_U16:
            raise ThermalSourceError(
                f"the payload returned image format {image_format}, not the 16-bit greyscale "
                f"the protocol describes, so there is no byte order to settle. This run can "
                f"only go ahead in relative units.")
        swapped = decode_raw_ir(data, width, height, check=False, swap=True)
        plain = decode_raw_ir(data, width, height, check=False, swap=False)
        swapped_ok, plain_ok = _room_like(swapped), _room_like(plain)
        if swapped_ok != plain_ok:
            swap, decided = swapped_ok, True
        else:
            swap, decided = self.swap_bytes, False
        probe = ByteOrderProbe(swap, decided,
                               float(np.median(swapped)), _spread(swapped),
                               float(np.median(plain)), _spread(plain), width, height)
        self.swap_bytes = probe.swap
        self.byte_order_probe = probe
        if not decided:
            self.warnings.append(
                f"the byte order of the raw IR buffer could not be settled from a frame: "
                f"{probe.describe()}")
        return probe

    def _settle(self, mode: str, warning: str | None = None) -> None:
        if self.mode in ("auto", mode):
            self.mode = mode
        if warning and warning not in self.warnings:
            self.warnings.append(warning)

    @property
    def active_mode(self) -> str:
        return RADIOMETRIC if self.mode in ("auto", RADIOMETRIC) else COLOURISED

    # -- pointing, fiducials, heat ---------------------------------------

    def ir_pointing(self) -> tuple[float | None, float | None]:
        """Pan and tilt of the IR camera, read and never commanded."""
        if self.ptz is None:
            return None, None
        try:
            from bosdyn.api.spot_cam import ptz_pb2
            position = self.ptz.get_ptz_position(ptz_pb2.PtzDescription(name=IR_PTZ))
            return float(position.pan.value), float(position.tilt.value)
        except Exception as exc:               # noqa: BLE001 - a missing angle is not fatal
            self.warnings.append(f"could not read the IR pointing angle: {exc}")
            return None, None

    def fiducial(self, camera_position: np.ndarray) -> FiducialSighting | None:
        """The nearest AprilTag Spot reports, as an offset from the camera.

        The tag's heading is reported alongside the offset. A robot cannot
        measure its own odometry drift, so it reports what it can measure, and
        the route turns it into a drift by comparing it with the heading
        recorded for the same tag when the route was walked. The transform is
        already being read for the position, so this costs nothing extra.
        """

        if self.world_objects is None:
            return None
        try:
            from bosdyn.api import world_object_pb2
            from bosdyn.client.frame_helpers import get_a_tform_b
            objects = self.world_objects.list_world_objects(
                object_type=[world_object_pb2.WORLD_OBJECT_APRILTAG]).world_objects
        except Exception as exc:               # noqa: BLE001 - tags are optional
            self.warnings.append(f"could not read fiducials: {exc}")
            return None
        best = None
        for item in objects:
            tag = item.apriltag_properties
            transform = get_a_tform_b(item.transforms_snapshot,
                                      self.rgbd_source.root_frame, tag.frame_name_fiducial)
            if transform is None:
                continue
            matrix = np.asarray(transform.to_matrix(), dtype=float)
            position = matrix[:3, 3]
            offset = position - np.asarray(camera_position, dtype=float)
            distance = float(np.linalg.norm(offset))
            if best is None or distance < best.range_m:
                yaw = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
                best = FiducialSighting(int(tag.tag_id), item.name or f"tag {tag.tag_id}",
                                        offset, 0.0, distance, yaw)
        return best


    def temperatures(self) -> Temperatures:
        """Payload thermometers and the robot's own battery and motor readings."""
        reading = Temperatures(at_s=time.monotonic() - self._started_s)
        asked, failed = [], []
        if self.health is not None:
            asked.append("the payload thermometers")
            try:
                for thermometer in self.health.get_temperature():
                    reading.payload[thermometer.channel_name] = \
                        float(thermometer.temperature) / 1000.0
            except Exception as exc:           # noqa: BLE001
                failed.append("the payload thermometers")
                self.warnings.append(f"could not read payload temperatures: {exc}")
        if self.state_client is not None:
            asked.append("the robot's own state")
            try:

                state = self.state_client.get_robot_state(timeout=1.0)
                for battery in state.battery_states:
                    reading.battery += [float(t) for t in battery.temperatures]
                # robot_state.proto:405 and :492: system_state.motor_temperatures,
                # each a name and a temperature in Celsius.
                for motor in state.system_state.motor_temperatures:
                    reading.motors[motor.name] = float(motor.temperature)
            except Exception as exc:           # noqa: BLE001
                failed.append("the robot's own state")
                self.warnings.append(f"could not read robot temperatures: {exc}")
        reading.asked, reading.failed = tuple(asked), tuple(failed)
        self.last_temperatures = reading
        return reading


    def check_heat(self) -> None:
        """Stop the run if anything is over its limit, or if the limits cannot be read.

        Two different reasons to walk out, reported as two different things.
        Too hot is the obvious one. Not being able to tell how hot is the one
        that used to pass silently: a service that stops answering returned an
        empty reading, an empty reading exceeded nothing, and the only safety
        behaviour this application has switched itself off without saying so.
        A single dropped call is normal, so it takes a few in a row.
        """
        reading = self.temperatures()
        over = reading.exceeded(self.limits)
        if over:
            self.abort_reason = "; ".join(over)
            raise HeatAbort(
                f"Stopping the run: {self.abort_reason}. Nothing was sent to the robot; "
                f"walk it out of the hot section with the tablet.")
        if not reading.blind:
            self.blind_checks = 0
            return
        self.blind_checks += 1
        if self.blind_checks < self.blind_checks_before_abort:
            return
        self.abort_reason = (f"could not read {' and '.join(reading.failed)} on "
                             f"{self.blind_checks} checks in a row, so the heat limits are "
                             f"not being enforced")
        raise HeatAbort(
            f"Stopping the run: {self.abort_reason}. This is not a reading over a limit, "
            f"it is no reading at all, which in a hot section is a reason to walk out too. "
            f"Nothing was sent to the robot; walk it out with the tablet.")


    # -- frames -----------------------------------------------------------

    def capture(self) -> InspectionFrame:
        """One inspection frame: thermal, RGB-D, pose, and a fiducial if one is in view."""
        self.check_heat()
        self.rgbd_source.poll()
        rgbd = self.rgbd_source.rgbd(self.visual_source, self.depth_source)
        values, units, cycle = self.capture_thermal()
        calibration = self.calibration
        if values.shape != (calibration.height, calibration.width):
            calibration = ThermalCalibration(
                width=values.shape[1], height=values.shape[0], hfov_deg=calibration.hfov_deg,
                expected_pan_deg=calibration.expected_pan_deg,
                expected_tilt_deg=calibration.expected_tilt_deg,
                pointing_tolerance_deg=calibration.pointing_tolerance_deg,
                calibrated=calibration.calibrated)
            self.calibration = calibration
        pan, tilt = self.ir_pointing()
        pointing_ok = calibration.pointing_ok(pan, tilt)
        if not pointing_ok:
            self.warnings.append(
                f"the IR camera is pointing at pan {pan}, tilt {tilt}, away from where this "
                f"run assumes it is. Hot regions in these frames are still detected and "
                f"logged, but none are placed in 3D, and the run counts them as unplaced: "
                f"a camera off its aim puts every placement in the wrong direction.")

        self.captures += 1
        frame_id = f"{self.name}-{self.captures:05d}"
        # The thermal camera is given the depth camera's pose. See
        # ThermalCalibration: this is the uncalibrated extrinsic, not a fact.
        thermal = ThermalFrame(values, units, calibration.intrinsics(),
                               rgbd.T_world_camera.copy(), rgbd.timestamp_s,
                               "SPOT_CAM_IR", frame_id)
        return InspectionFrame(thermal, rgbd, None, {
            "capture_cycle_s": cycle,
            "mode": self.active_mode,
            "ir_pan_deg": pan, "ir_tilt_deg": tilt,
            "pointing_ok": pointing_ok,
            "temperatures": self.last_temperatures.summary(),
        }, self.fiducial(rgbd.T_world_camera[:3, 3]))

    def stop(self) -> None:
        self._stop = True

    def __iter__(self):
        while not self._stop:
            yield self.capture()

    def run(self, *, max_frames: int | None = None, duration_s: float | None = None,
            min_period_s: float = 0.0, on_frame=None):
        """Capture until told to stop, a limit is reached, or the heat abort fires."""
        started = time.monotonic()
        frames = []
        while not self._stop:
            if max_frames is not None and len(frames) >= max_frames:
                break
            if duration_s is not None and time.monotonic() - started >= duration_s:
                break
            frame = self.capture()
            frames.append(frame)
            if on_frame is not None:
                on_frame(frame)
            if min_period_s:
                time.sleep(max(0.0, min_period_s - frame.truth["capture_cycle_s"]))
        return frames

    def status(self) -> dict:
        cycles = np.array(self.cycle_times_s) if self.cycle_times_s else np.zeros(0)
        return {"mode": self.active_mode, "captures": self.captures,
                "byte_order": (self.byte_order_probe.summary()
                               if self.byte_order_probe else
                               {"swap": self.swap_bytes, "decided": False,
                                "note": "assumed, never probed against a frame"}),
                "median_cycle_s": float(np.median(cycles)) if len(cycles) else None,
                "achieved_hz": float(1.0 / np.median(cycles))
                if len(cycles) and np.median(cycles) > 0 else None,
                "calibrated_extrinsic": self.calibration.calibrated,
                "heat_sources": list(self.last_temperatures.asked),
                "blind_heat_checks": self.blind_checks,
                "abort_reason": self.abort_reason,

                "warnings": list(dict.fromkeys(self.warnings))}


def _pose_dict(pose) -> dict:
    """An SE3Pose as plain numbers, for writing down."""
    return {"position_m": {"x": pose.position.x, "y": pose.position.y, "z": pose.position.z},
            "rotation": {"w": pose.rotation.w, "x": pose.rotation.x,
                         "y": pose.rotation.y, "z": pose.rotation.z}}


def camera_geometry(media_log) -> list[dict]:
    """What the payload says about where its cameras are and what they see.

    `spot_cam/camera.proto` gives, per camera, a resolution, a parent frame that
    appears in the payload registration service's frame tree, the transform from
    that frame to the sensor, and pinhole intrinsics with four radial distortion
    terms.

    Both of this project's standing assumptions about the IR camera are
    answerable from that message. The field of view is currently taken from the
    published lens description; `focal_length` is the measured version. The
    position relative to the depth camera is currently assumed to be zero, which
    is why a finding's 3D position carries an unknown offset; `base_frame_name`
    with `base_tform_sensor`, chained through the robot's frame tree, is the
    measured version.

    Whether this payload populates those fields is a question about firmware,
    not about the proto, and it has never been checked against hardware. So this
    reads them, writes down whatever comes back, and leaves the pipeline alone.
    Using them is a change worth making deliberately, against a recording, not
    on the day.
    """
    cameras = []
    for camera in media_log.list_cameras():
        entry = {"name": camera.name,
                 "resolution": {"width": int(camera.resolution.x),
                                "height": int(camera.resolution.y)},
                 "base_frame_name": camera.base_frame_name or None,
                 "base_tform_sensor": None,
                 "intrinsics": None}
        if camera.HasField("base_tform_sensor"):
            entry["base_tform_sensor"] = _pose_dict(camera.base_tform_sensor)
        if camera.WhichOneof("intrinsics") == "pinhole":
            pinhole = camera.pinhole
            entry["intrinsics"] = {
                "focal_length_px": {"x": pinhole.focal_length.x, "y": pinhole.focal_length.y},
                "center_point_px": {"x": pinhole.center_point.x, "y": pinhole.center_point.y},
                "radial_distortion": [pinhole.k1, pinhole.k2, pinhole.k3, pinhole.k4]}
        elif camera.WhichOneof("intrinsics") == "spherical":
            entry["intrinsics"] = {"spherical": True}
        cameras.append(entry)
    return cameras
