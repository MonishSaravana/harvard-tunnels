"""The browser console, exercised without a browser and without a robot.

Three things are worth holding still here. The console must not become a way to
command the robot, which the import walk in `test_thermal_live.py` already
covers and which the wording test below covers from the other side. Anything
the browser sends must be treated as untrusted, because the page is the one
part of this that takes input from outside the process. And the observer the
run reports through must never be able to stop the run, which is what the
default `Watch` is for.
"""

from pathlib import Path
import json
import tempfile
import unittest

from thermal.bringup import BringUp, Stage, Transcript, Watch
from thermal.console import LIMITS, Console, ConsoleWatch, RunState, Settings


class SettingsTests(unittest.TestCase):
    """The form is the only untrusted input this has. Nothing it sends is believed."""

    def test_defaults_match_the_command_line(self):
        settings = Settings.from_request({})
        self.assertEqual(settings.frames, 24)
        self.assertEqual(settings.chunk, 8)
        self.assertEqual(settings.period, 0.0)
        self.assertEqual(settings.mode, "auto")
        self.assertEqual(settings.max_payload_c, 42.0)
        self.assertEqual(settings.max_battery_c, 52.0)
        self.assertEqual(settings.max_motor_c, 85.0)
        self.assertIsNone(settings.delta)

    def test_numbers_are_clamped_rather_than_trusted(self):
        settings = Settings.from_request({"frames": 10_000, "delta": -5,
                                          "max_payload_c": 300})
        self.assertEqual(settings.frames, LIMITS["frames"][1])
        self.assertEqual(settings.delta, LIMITS["delta"][0])
        self.assertEqual(settings.max_payload_c, LIMITS["max_payload_c"][1])

    def test_junk_falls_back_to_the_default(self):
        settings = Settings.from_request({"frames": "lots", "mode": "whatever",
                                          "place": "the moon", "user": 7})
        self.assertEqual(settings.frames, 24)
        self.assertEqual(settings.mode, "auto")
        self.assertEqual(settings.place, "room")
        self.assertEqual(settings.user, "user")

    def test_an_overlong_string_is_refused(self):
        settings = Settings.from_request({"host": "h" * 5_000})
        self.assertEqual(settings.host, "192.168.80.3")

    def test_the_place_decides_the_height_band(self):
        """The one choice that changes the result has to survive the round trip."""
        output = Path("runs/whatever")
        room = Settings.from_request({"place": "room"}).as_namespace(output)
        tunnel = Settings.from_request({"place": "tunnel"}).as_namespace(output)
        self.assertTrue(room.room)
        self.assertFalse(room.tunnel)
        self.assertTrue(tunnel.tunnel)
        self.assertFalse(tunnel.room)

    def test_the_demo_carries_no_robot_address(self):
        """A demo that could reach a robot would not be a demo."""
        namespace = Settings.from_request(
            {"place": "demo", "host": "192.168.80.3"}).as_namespace(Path("runs/x"))
        self.assertIsNone(namespace.host)


class WatchTests(unittest.TestCase):
    def test_the_default_watch_does_nothing_and_never_stops_a_run(self):
        """The terminal path builds one of these and must be unaffected by it."""
        watch = Watch()
        self.assertIsNone(watch.line("anything"))
        self.assertIsNone(watch.phase(1, "this laptop"))
        self.assertFalse(watch.stopping())

    def test_a_watcher_that_raises_does_not_take_the_run_down(self):
        """A live view is a convenience. It may not be able to end a session."""
        class Angry(Watch):
            def line(self, text):
                raise RuntimeError("no")

            def stage(self, stage):
                raise RuntimeError("still no")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            say = Transcript(output / "console.txt", Angry())
            session = BringUp(output, say, watch=Angry())
            say("a line that the watcher will choke on")
            stage = session.record("a stage", lambda: "fine")
            say.close()
        self.assertTrue(stage.ok)
        self.assertEqual((output / "console.txt").name, "console.txt")

    def test_the_console_watch_collects_what_the_page_shows(self):
        state = RunState()
        state.reset(Settings(), Path("runs/x"))
        watch = ConsoleWatch(state)
        watch.phase(3, "capturing")
        watch.stage(Stage("a thermal capture", True, "640x512, 12% with depth"))
        snapshot = state.snapshot()
        self.assertEqual(snapshot["phase"], 3)
        self.assertEqual(snapshot["phase_name"], "capturing")
        self.assertEqual(len(snapshot["stages"]), 1)
        self.assertTrue(snapshot["stages"][0]["ok"])

    def test_a_stop_request_is_seen_by_the_capture_loop(self):
        state = RunState()
        state.reset(Settings(), Path("runs/x"))
        watch = ConsoleWatch(state)
        self.assertFalse(watch.stopping())
        with state.lock:
            state.running = True
        console = Console()
        console.state = state
        console.stop()
        self.assertTrue(watch.stopping())


class WordingTests(unittest.TestCase):
    """The page may not imply it can stop the robot, because it cannot.

    This is the one piece of copy on the page that someone could act on in a
    room with a walking robot, so it is pinned here rather than left to a
    reviewer to notice if it drifts.
    """

    def setUp(self):
        self.page = Path("thermal/web/index.html").read_text()
        # The toggle's explanation is written by the script, so the copy that
        # reaches the operator is spread across both files.
        self.copy = self.page + Path("thermal/web/console.js").read_text()

    def test_no_control_on_the_page_is_labelled_an_estop(self):
        """What matters is what a *control* claims, not how often the word appears.

        An earlier version of this test kept a list of approved sentences and
        asserted the word "E-stop" appeared nowhere else. That punished adding
        honest safety wording: it failed the first time a line was added saying
        the E-stop is the launcher's window. The question worth asking is
        narrower and does not rot — does anything clickable call itself one?
        """
        import re
        labels = re.findall(r"<button[^>]*>(.*?)</button>", self.page, re.S | re.I)
        self.assertTrue(labels, "no buttons found; the parse is wrong")
        for label in labels:
            text = re.sub(r"<[^>]+>", "", label).strip().lower()
            self.assertNotIn("e-stop", text, f"a control calls itself an E-stop: {text!r}")
            self.assertNotEqual(text, "stop", "a bare Stop button reads as an E-stop")
        self.assertIn("End recording", self.page)

    def test_every_mention_of_the_estop_puts_it_somewhere_else(self):
        """The page may name the E-stop, but only to say where it actually is."""
        import re
        for sentence in re.findall(r"[^.>]*e-stop[^.<]*", self.page, re.I):
            lowered = sentence.lower()
            self.assertTrue(
                any(where in lowered for where in
                    ("tablet", "launcher", "no lease", "not this page")),
                f"a mention of the E-stop that does not say where it is: {sentence!r}")

    def test_the_buttons_say_recording_rather_than_running(self):
        """"Start the run" can be read as "start moving", next to a robot.

        The application records while somebody else drives. Both buttons name
        that, so neither can be mistaken for a motion control by someone
        glancing at the screen with their other hand on a tablet.
        """
        self.assertIn(">Start recording<", self.page)
        self.assertIn(">End recording<", self.page)
        self.assertNotIn(">Start the run<", self.page)

    def test_the_page_says_who_is_driving(self):
        """The header alone is not enough: it is also said beside the button."""
        self.assertIn("you drive from the tablet", self.page)
        self.assertIn("records while you drive from the tablet", self.page)

    def test_the_page_says_it_never_moves_the_robot(self):
        self.assertIn("it never moves it", self.page)

    def test_the_page_says_where_the_estop_actually_is(self):
        self.assertIn("This page cannot stop the robot", self.page)
        self.assertIn("The E-stop is on the tablet", self.page)

    def test_the_page_says_it_only_reads(self):
        self.assertIn("No lease, no E-stop, no movement commands", self.page)

    def test_the_height_band_is_given_in_units(self):
        """A toggle that does not say what it changes is a toggle nobody trusts."""
        self.assertIn("1.00 to 2.10 m off the floor", self.copy)

    def test_the_tunnel_toggle_says_findings_are_set_aside_not_deleted(self):
        """Suppressed is not deleted, and the page may not suggest otherwise."""
        self.assertIn("set aside", self.copy)
        self.assertIn("not deleted", self.copy)


class ServerTests(unittest.TestCase):
    """The endpoints, over a real socket on the loopback interface."""

    @classmethod
    def setUpClass(cls):
        import threading
        from thermal.console import make_server
        try:
            cls.server = make_server(port=0)
        except PermissionError as exc:         # pragma: no cover - sandboxed CI
            raise unittest.SkipTest(f"cannot bind a local port here: {exc}")
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      kwargs={"poll_interval": 0.05}, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        cls.token = cls.server.console.token

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def get(self, path, token=True, host=None):
        import urllib.error
        import urllib.request
        request = urllib.request.Request(self.base + path)
        if token:
            request.add_header("X-Thermal-Token", self.token)
        if host:
            request.add_header("Host", host)
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    def test_the_page_is_served_without_a_token(self):
        status, body = self.get("/", token=False)
        self.assertEqual(status, 200)
        self.assertIn(b"Thermal inspection", body)

    def test_the_token_is_not_left_in_the_page_as_a_placeholder(self):
        _status, body = self.get("/", token=False)
        self.assertNotIn(b"__CONSOLE_TOKEN__", body)
        self.assertIn(self.token.encode(), body)

    def test_state_needs_the_token(self):
        self.assertEqual(self.get("/api/state", token=False)[0], 403)
        self.assertEqual(self.get("/api/state")[0], 200)

    def test_another_host_header_is_refused(self):
        """A page on another origin may not reach this through a browser."""
        status, _body = self.get("/api/state", host="somewhere.example")
        self.assertEqual(status, 403)

    def test_a_view_before_any_frame_is_a_clean_404(self):
        status, _body = self.get("/api/view/thermal.jpg")
        self.assertEqual(status, 404)

    def test_an_unknown_view_is_refused(self):
        self.assertEqual(self.get("/api/view/everything.jpg")[0], 404)

    def test_every_panel_on_the_page_has_an_endpoint(self):
        """A panel the server cannot fill is a panel that renders as broken."""
        page = Path("thermal/web/index.html").read_text()
        for kind in ("visual", "thermal", "overlay", "depth"):
            self.assertIn(f'data-view="{kind}"', page)
            # 404 because no frame has been captured, not 400 for an unknown view.
            self.assertEqual(self.get(f"/api/view/{kind}.jpg")[0], 404)

    def test_the_cloud_starts_empty_and_still_answers(self):
        status, body = self.get("/api/cloud")
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload["points"], [])
        self.assertEqual(payload["route"], [])

    def test_the_cloud_needs_the_token(self):
        self.assertEqual(self.get("/api/cloud", token=False)[0], 403)

    def test_state_starts_empty_and_says_so(self):
        _status, body = self.get("/api/state")
        state = json.loads(body)
        self.assertFalse(state["running"])
        self.assertEqual(state["captures"], 0)
        self.assertIsNone(state["result"])

    def test_starting_needs_the_token_and_an_origin(self):
        import urllib.error
        import urllib.request
        request = urllib.request.Request(
            self.base + "/api/start", data=b"{}", method="POST")
        request.add_header("Content-Type", "application/json")
        request.add_header("X-Thermal-Token", self.token)
        # No Origin header, so this is refused whatever the token says.
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request, timeout=5)
        self.assertEqual(caught.exception.code, 403)


if __name__ == "__main__":
    unittest.main()
