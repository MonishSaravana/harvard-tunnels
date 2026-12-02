"""The one-command first session, driven against stub clients instead of a robot.

The point of `thermal bringup` is that it works the first time, in a room, with
someone watching, and that when it does not it leaves behind enough to say why.
Neither of those can be checked by reading it. So the whole command runs here
end to end against the same stubs the live tests use: the folder it promises is
the folder it writes, a stage that fails does not take the rest down with it,
and an unhandled error still lands on disk with its traceback.

The byte-order tests are the ones that matter most. That decision cannot be
revisited from a recording, so it is made from a frame, and both answers are
exercised here against a payload that sends each order in turn.
"""

from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    from bosdyn.api import image_pb2
    HAVE_SDK = True
except Exception:                                   # pragma: no cover - SDK not installed
    HAVE_SDK = False

if HAVE_SDK:
    from tests.test_thermal_live import (StubHealth, StubMediaLog, StubPtz, StubRgbd,
                                         StubState, HEIGHT, WIDTH)
    from thermal.cli import main
    from thermal.spot_source import SpotThermalSource, ThermalCalibration


class RoomRgbd(StubRgbd):
    """A depth image the size Spot actually returns, walking across a room.

    `StubRgbd` is 32x24, which is small enough that a hot region projects onto
    fewer than the twelve depth pixels a placement needs, so a session built on
    it never places anything and never exercises the map. These numbers are the
    right order for Spot's depth: about 87 degrees across, a couple of hundred
    pixels wide, and a wall two metres off.
    """

    def __init__(self, width=212, height=120, wall_m=2.0, step_m=0.4):
        super().__init__()
        self.width, self.height, self.wall_m, self.step_m = width, height, wall_m, step_m

    def rgbd(self, visual, depth):
        from scope.data import Intrinsics, RgbdFrame
        focal = self.width / 2 / np.tan(np.radians(87.0 / 2))
        K = Intrinsics(self.width, self.height, focal, focal,
                       (self.width - 1) / 2, (self.height - 1) / 2)
        pose = np.eye(4)
        pose[1, 3] = self.index * self.step_m
        self.index += 1
        return RgbdFrame(np.zeros((self.height, self.width, 3), dtype=np.uint8),
                         np.full((self.height, self.width), self.wall_m, dtype=np.float32),
                         K, pose, self.index * 0.5, self.index * 0.5, "SPOT",
                         f"rgbd-{self.index:04d}")


def _source(media=None, rgbd=None, **options):
    """A source built on stubs, with no world-object client, so no tag is ever seen.

    That is the case to default to: a room with nothing printed and taped to the
    wall is what a first session actually looks like.
    """
    return SpotThermalSource(rgbd or RoomRgbd(), media or StubMediaLog(), StubHealth(),
                             StubPtz(), None, StubState(),
                             calibration=ThermalCalibration(width=WIDTH, height=HEIGHT),
                             **options)


@unittest.skipUnless(HAVE_SDK, "the Spot SDK is not installed")
class BringUpTests(unittest.TestCase):
    def _run(self, source=None, extra=(), expect=None):
        """Run the real CLI with the robot replaced, and hand back the folder."""
        source = source if source is not None else _source()
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with patch.object(SpotThermalSource, "connect",
                          lambda *args, **options: source):
            code = main(["bringup", "--host", "10.0.0.1", "--password", "x",
                         "--frames", "4", "--no-open", "--output", str(folder),
                         *extra])
        if expect is not None:
            self.assertEqual(code, expect)
        return folder, source

    def _diagnostics(self, folder: Path) -> dict:
        return json.loads((folder / "diagnostics.json").read_text())

    def _console(self, folder: Path) -> str:
        return (folder / "console.txt").read_text()

    # -- what it leaves behind -------------------------------------------

    def test_a_whole_session_writes_everything_it_promises(self):
        folder, _ = self._run(expect=0)
        for name in ("console.txt", "diagnostics.json", "thermal-frame.png",
                     "findings.json", "route.json", "raw-ir-sample.bin"):
            self.assertTrue((folder / name).exists(), f"{name} was not written")

    def test_the_map_is_written_as_a_picture_too(self):
        """Rerun is the better way to look at the map, but it needs Rerun.

        A still goes into a slide, a message or a printout, and someone being
        shown the result on a laptop that has nothing installed is the ordinary
        case rather than the exception.
        """
        from PIL import Image
        folder, _ = self._run()
        with Image.open(folder / "map-3d.png") as image:
            self.assertGreater(image.size[0], 900)

    def test_the_console_is_on_disk_as_well_as_on_screen(self):
        """A terminal window scrolls away; this is what gets carried back."""
        folder, _ = self._run()
        console = self._console(folder)
        self.assertIn("1. this laptop", console)
        self.assertIn("3. capturing 4 frames", console)
        self.assertIn("zip -r", console)

    def test_the_undecoded_bytes_are_kept(self):
        """The one input that cannot be reconstructed afterwards."""
        folder, _ = self._run()
        raw = (folder / "raw-ir-sample.bin").read_bytes()
        self.assertEqual(len(raw), WIDTH * HEIGHT * 2)
        sample = self._diagnostics(folder)["raw_ir_sample"]
        self.assertEqual(sample["width"], WIDTH)
        self.assertIn("first_16_bytes_hex", sample)

    def test_a_picture_of_the_frame_is_written_before_anything_can_fail(self):
        """The image that answers 'does the camera work' needs nothing else to work.

        It does not need depth, pointing, a tag or a map, so it is written
        straight after the capture rather than at the end with the rest.
        """
        from PIL import Image
        folder, _ = self._run()
        with Image.open(folder / "thermal-frame.png") as image:
            self.assertGreater(image.size[0], 400)
        self.assertIn("C across the frame", self._console(folder))

    def test_the_picture_says_when_it_is_not_in_degrees(self):
        """A colourised run must not look like it is showing temperatures."""
        media = StubMediaLog(fmt=image_pb2.Image.PIXEL_FORMAT_RGB_U8)
        folder, _ = self._run(source=_source(media))
        self.assertIn("relative across the frame", self._console(folder))

    # -- the byte order --------------------------------------------------

    def test_the_byte_order_is_settled_from_a_frame_not_assumed(self):
        folder, source = self._run()
        probe = self._diagnostics(folder)["byte_order"]
        self.assertTrue(probe["decided"])
        self.assertTrue(probe["swap"])
        self.assertAlmostEqual(probe["swapped_median_c"], 37.0, delta=1.0)
        self.assertTrue(source.swap_bytes)

    def test_a_payload_sending_the_other_order_is_detected_and_followed(self):
        """The failure the proto leaves open, corrected rather than reported."""
        media = StubMediaLog()
        media.byte_order = "<"
        folder, source = self._run(source=_source(media))
        probe = self._diagnostics(folder)["byte_order"]
        self.assertTrue(probe["decided"])
        self.assertFalse(probe["swap"], "the probe kept swapping a buffer that is not swapped")
        self.assertFalse(source.swap_bytes)
        self.assertAlmostEqual(probe["plain_median_c"], 37.0, delta=1.0)
        # And the run that follows is in Celsius, not relative units: the whole
        # point of settling it first is that the fallback is never reached.
        self.assertEqual(json.loads((folder / "findings.json").read_text())
                         ["source"]["mode"], "radiometric")

    def test_an_order_that_cannot_be_told_apart_keeps_the_assumption_and_says_so(self):
        """A flat frame reads the same either way. Saying so beats guessing."""
        flat = np.full((HEIGHT, WIDTH), 0.0)      # 0 C: both orders land in range
        media = StubMediaLog(scene_c=flat)
        media.scene_c = flat                      # undo the hot patch the stub adds
        folder, source = self._run(source=_source(media))
        probe = self._diagnostics(folder)["byte_order"]
        if not probe["decided"]:
            self.assertIn("both byte orders look possible", self._console(folder))
            self.assertTrue(source.swap_bytes, "an undecided probe changed the assumption")

    # -- what the datasheet settles --------------------------------------

    def test_the_field_of_view_is_the_published_one(self):
        """A guard, because this was wrong by more than a factor of two.

        It was carried as a flagged assumption of 32 degrees until the Spot
        CAM+IR datasheet was read, which states 69 x 56 for the IR camera. The
        number sets the focal length every projection uses, so getting it wrong
        pulled everything off-centre towards the middle of the frame: a region
        at the edge, 5 m out, was placed 1.4 m off-axis instead of 3.4 m.

        The vertical check is the one that confirms the pair is self-consistent:
        square pixels at 640x512 turn 69 across into 57.6 down, against the 56
        the datasheet states.
        """
        from thermal.sensor import (SPOT_CAM_IR_HEIGHT, SPOT_CAM_IR_HFOV_DEG,
                                    SPOT_CAM_IR_VFOV_DEG, SPOT_CAM_IR_WIDTH)
        self.assertEqual(SPOT_CAM_IR_HFOV_DEG, 69.0)
        implied = np.degrees(2 * np.arctan(
            np.tan(np.radians(SPOT_CAM_IR_HFOV_DEG) / 2)
            * SPOT_CAM_IR_HEIGHT / SPOT_CAM_IR_WIDTH))
        self.assertAlmostEqual(implied, SPOT_CAM_IR_VFOV_DEG, delta=2.0)

    def test_a_decode_outside_the_cameras_own_range_is_refused(self):
        """The hard half of the byte-order test, from the camera's own limits.

        Looking like a room is a judgement about what is in front of the lens.
        Falling inside -40 to +550 C is a fact about the camera, and a buffer
        read the wrong way round leaves it immediately.
        """
        from thermal.spot_source import _room_like, _within_sensor_range
        room = np.full((64, 64), 21.0)
        self.assertTrue(_within_sensor_range(room))
        self.assertTrue(_room_like(room))

        # A median that still reads as room temperature cannot rescue a frame
        # whose tails are nowhere the sensor can reach.
        scrambled = room.copy()
        scrambled[:, :32] = -3000.0
        scrambled[:, 32:] = 3040.0
        self.assertAlmostEqual(float(np.median(scrambled)), 20.0, delta=40.0)
        self.assertFalse(_within_sensor_range(scrambled))
        self.assertFalse(_room_like(scrambled))

    # -- degrading instead of stopping -----------------------------------

    def test_a_room_with_no_tag_still_gets_a_map_with_findings_on_it(self):
        """The case tomorrow actually is: no fiducial printed, no tunnel.

        The assertion that matters is the last one. Without a tag the addresses
        lose their anchor names, and that is all they lose: the hot spot is
        still found, still placed in 3D and still on the recording someone is
        going to be shown.
        """
        folder, _ = self._run()
        console = self._console(folder)
        self.assertIn("no tag was seen", console)
        self.assertIn("addressed by distance along the walk", console)
        findings = json.loads((folder / "findings.json").read_text())
        self.assertTrue(findings["findings"],
                        "a room walk with a hot patch in view placed nothing on the map")
        address = findings["run"]["finding_routes"]
        self.assertTrue(any("along the walk" in item["description"]
                            for item in address.values()),
                        "an unanchored finding should be addressed along the walk")

    def test_a_stage_that_is_absent_rather_than_broken_does_not_fail_the_session(self):
        """No tag and no readable PTZ angle is an ordinary classroom, not a fault.

        A session that exits non-zero over those teaches whoever is watching to
        ignore the exit code, which is the one thing it has to mean something.
        """
        broken = _source()
        broken.ptz = StubPtz(fail=True)
        folder, _ = self._run(source=broken, expect=0)
        self.assertIn("absent, but not a problem", self._console(folder))
        self.assertIn("everything that had to work, worked", self._console(folder))
        self.assertTrue((folder / "findings.json").exists(),
                        "an unreadable pointing angle stopped the rest of the session")

    def test_a_failure_is_recorded_with_its_traceback_and_what_it_costs(self):
        broken = _source()
        broken.ptz = StubPtz(fail=True)
        folder, _ = self._run(source=broken)
        diagnostics = self._diagnostics(folder)
        failed = [stage for stage in diagnostics["stages"] if not stage["ok"]]
        self.assertTrue(failed)
        self.assertTrue(all(stage["consequence"] for stage in failed),
                        "a failure was recorded without saying what it costs")
        self.assertIn("the IR pointing angle", diagnostics["tracebacks"])

    def test_an_unexpected_error_still_lands_on_disk(self):
        """The folder is the deliverable, including when nothing else worked."""
        class Exploding(RoomRgbd):
            def rgbd(self, visual, depth):
                raise RuntimeError("the depth camera fell off")
        broken = _source(rgbd=Exploding())
        folder, _ = self._run(source=broken, expect=1)
        self.assertTrue((folder / "diagnostics.json").exists())
        self.assertTrue((folder / "console.txt").exists())
        diagnostics = self._diagnostics(folder)
        self.assertTrue(any("fell off" in text
                            for text in diagnostics.get("tracebacks", {}).values()))

    # -- the knobs that matter in a room ---------------------------------

    def test_a_room_reports_findings_at_every_height_by_default(self):
        """The tunnel height band would set aside a hot laptop on a desk."""
        folder, _ = self._run()
        findings = json.loads((folder / "findings.json").read_text())
        self.assertFalse(any(item.get("suppressed_note") for item in findings["findings"]),
                         "the tunnel height band was applied to a room")

    def test_the_tunnel_band_can_be_asked_for(self):
        folder, _ = self._run(extra=["--tunnel"])
        self.assertEqual(self._diagnostics(folder)["arguments"]["room"], False)

    # -- the geometry the payload may already know -----------------------

    def test_what_the_payload_says_about_its_cameras_is_written_down(self):
        """The one stage that exists for later rather than for today.

        `spot_cam/camera.proto` can report a camera's parent frame, its
        transform from that frame, and its real focal length. Those are the
        measured versions of the two numbers this pipeline assumes. Whether a
        given payload fills them in is a firmware question nobody has answered,
        so the session reads them and keeps them.
        """
        from bosdyn.api.spot_cam import camera_pb2

        class Listing(StubMediaLog):
            def list_cameras(self):
                camera = camera_pb2.Camera(name="ir", base_frame_name="spot_cam")
                camera.resolution.x, camera.resolution.y = 640, 512
                camera.base_tform_sensor.position.x = 0.04
                camera.base_tform_sensor.rotation.w = 1.0
                camera.pinhole.focal_length.x = 1114.0
                camera.pinhole.focal_length.y = 1114.0
                return [camera]

        folder, _ = self._run(source=_source(Listing()), expect=0)
        cameras = self._diagnostics(folder)["camera_geometry"]
        self.assertEqual(cameras[0]["name"], "ir")
        self.assertEqual(cameras[0]["base_frame_name"], "spot_cam")
        self.assertAlmostEqual(cameras[0]["base_tform_sensor"]["position_m"]["x"], 0.04)
        self.assertAlmostEqual(cameras[0]["intrinsics"]["focal_length_px"]["x"], 1114.0)
        self.assertIn("report where they sit", self._console(folder))

    def test_a_payload_that_will_not_list_its_cameras_is_not_a_failure(self):
        """Firmware that does not answer is the expected case, not a fault."""
        folder, _ = self._run(expect=0)
        console = self._console(folder)
        self.assertIn("what the payload says about its cameras", console)
        self.assertIn("absent, but not a problem", console)

    def test_chunks_report_what_is_found_while_the_run_is_still_going(self):
        """Half a minute of walking with nothing on screen is half a minute of
        not knowing whether any of this works, and the frames already know.

        Captured at 0.8 s a frame rather than as fast as the stubs will go,
        because the check runs on its own thread now and a run that finishes
        before the first pass does would say nothing — which is honest, and
        not what this is here to pin. A pass over two of these frames takes
        about 0.9 s, so the first one has a second of margin.
        """
        folder, _ = self._run(extra=["--frames", "4", "--chunk", "2",
                                     "--period", "0.8"], expect=0)
        console = self._console(folder)
        self.assertIn("checking what has been found every 2 frames", console)
        self.assertIn("on its own thread, so capture never waits for it", console)
        self.assertIn("so far:", console)

    def test_a_slow_check_does_not_hold_up_the_next_capture(self):
        """The reason the check is on a worker at all.

        A pass used to happen between one frame and the next, so its whole
        length was the robot standing still, and it grew with the run. Here
        the gaps between captures are measured directly: on the capture loop
        the one at the chunk boundary would be a second wide.
        """
        import time
        from thermal import pipeline

        slow = pipeline.inspect_frames

        def wait_first(*args, **options):
            time.sleep(1.0)
            return slow(*args, **options)

        stamps = []
        source = _source()
        capture = source.run

        def timed(max_frames, min_period_s, on_frame):
            def note(frame):
                stamps.append(time.monotonic())
                return on_frame(frame)
            return capture(max_frames=max_frames, min_period_s=min_period_s,
                           on_frame=note)

        source.run = timed
        with patch.object(pipeline, "inspect_frames", wait_first):
            self._run(source=source, extra=["--frames", "4", "--chunk", "2"])
        self.assertEqual(len(stamps), 4)
        gaps = [late - early for early, late in zip(stamps, stamps[1:])]
        self.assertLess(max(gaps), 0.5, f"capture waited for the check: {gaps}")

    def test_a_chunk_that_cannot_be_summarised_does_not_stop_the_capture(self):
        """A preview is a convenience. Losing the run over one would be absurd."""
        source = _source()
        with patch("thermal.pipeline.inspect_frames",
                   side_effect=RuntimeError("not yet")):
            folder, _ = self._run(source=source,
                                  extra=["--frames", "4", "--chunk", "2"])
        self.assertIn("could not summarise yet", self._console(folder))
        self.assertIn("4. building the map", self._console(folder))

    def test_the_heat_limits_can_be_moved_from_the_command_line(self):
        """The abort temperature decides whether a demo finishes.

        42 C leaves a margin under the payload's 45 C rating, which is right
        when nobody is watching the number. In a warm room with someone
        standing over it, being able to raise it beats losing the run.
        """
        folder, _ = self._run(extra=["--max-payload-c", "44"])
        self.assertEqual(self._diagnostics(folder)["arguments"]["max_payload_c"], 44.0)

    def test_the_password_is_never_written_down(self):
        folder, _ = self._run()
        self.assertNotIn("password", self._diagnostics(folder)["arguments"])
        self.assertNotIn("x", self._diagnostics(folder)["arguments"].get("user", "user"))

    def test_this_machine_alone_needs_no_robot(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.assertEqual(main(["bringup", "--output", str(folder), "--no-open"]), 0)
        self.assertIn("No --host", self._console(folder))


if __name__ == "__main__":
    unittest.main()
