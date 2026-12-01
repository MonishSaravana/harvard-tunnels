"""Driving, exercised with stub clients instead of a robot.

Nothing here talks to a robot. What is checked is the part that cannot be
inspected afterwards: the order of the safety checks, and that every way of
losing the operator's attention ends with the robot being told to stop.

A test that only proved "a held key sends a command" would pass against a
version with none of the guards in it. So most of this is about the cases where
a command must *not* go out.
"""

import re
import threading
import time
import unittest

from drive import (COMMAND_DURATION_S, DEFAULT_SPEED_MS, MAX_SPEED_MS, MIN_SPEED_MS,
                   DriveSession, EstopNotHeld, NotStanding, clamp_speed, velocity_for)
from drive.session import PRESENCE_TIMEOUT_S


class StubCommandClient:
    """Records what would have been sent, and can be made to fail."""

    def __init__(self, fail=False):
        self.sent = []
        self.fail = fail

    def robot_command(self, command=None, end_time_secs=None, timeout=None):
        if self.fail:
            raise RuntimeError("the robot said no")
        self.sent.append({"end_time_secs": end_time_secs, "timeout": timeout})

    @property
    def moves(self):
        """Commands that asked for motion, as (forward, left) pairs."""
        return [m for m in self.sent]


class StubEstop:
    def __init__(self, live=True, raises=False):
        self.live, self.raises, self.asked = live, raises, 0

    def get_status(self, timeout=None):
        self.asked += 1
        if self.raises:
            raise RuntimeError("no estop service")
        return self.live


class StubState:
    def __init__(self, moving=False, raises=False):
        self.moving, self.raises, self.asked = moving, raises, 0

    def get_robot_state(self, timeout=None):
        self.asked += 1
        if self.raises:
            raise RuntimeError("no state")
        speed = 1.0 if self.moving else 0.0

        class Vector:
            x = speed
            y = 0.0
            z = 0.0

        class Velocity:
            linear = Vector()
            angular = Vector()

        class Kinematic:
            velocity_of_body_in_odom = Velocity()

        class State:
            kinematic_state = Kinematic()

        return State()


def session(estop_live=True, moving=False, fail=False):
    """A session wired to stubs, with the real estop_active patched past.

    `estop_active` reads a protobuf in the real thing; the stub returns a bool,
    so the gate is pointed at the stub's answer directly.
    """
    sess = DriveSession(StubCommandClient(fail=fail), StubEstop(live=estop_live),
                        StubState(moving=moving))
    sess.estop_is_live = lambda: bool(sess.estop_client.get_status())
    return sess


class VelocityTests(unittest.TestCase):
    """Pure arithmetic, so it can be checked exactly."""

    def test_nothing_held_is_nothing_commanded(self):
        self.assertEqual(velocity_for(set(), 0.2), (0.0, 0.0))

    def test_forward_is_the_speed_limit(self):
        self.assertEqual(velocity_for({"w"}, 0.2), (0.2, 0.0))

    def test_the_arrow_keys_do_what_the_letters_do(self):
        self.assertEqual(velocity_for({"up"}, 0.2), velocity_for({"w"}, 0.2))
        self.assertEqual(velocity_for({"left"}, 0.2), velocity_for({"a"}, 0.2))

    def test_opposite_keys_cancel(self):
        """A hand resting across the keyboard must not drive."""
        self.assertEqual(velocity_for({"w", "s"}, 0.2), (0.0, 0.0))
        self.assertEqual(velocity_for({"a", "d"}, 0.2), (0.0, 0.0))

    def test_a_diagonal_does_not_exceed_the_limit(self):
        forward, left = velocity_for({"w", "a"}, 0.3)
        self.assertAlmostEqual((forward ** 2 + left ** 2) ** 0.5, 0.3, places=6)

    def test_keys_that_are_not_driving_keys_are_ignored(self):
        self.assertEqual(velocity_for({"q", "escape", "w"}, 0.2), (0.2, 0.0))

    def test_the_speed_is_clamped_however_it_arrives(self):
        self.assertEqual(clamp_speed(99.0), MAX_SPEED_MS)
        self.assertEqual(clamp_speed(0.0), MIN_SPEED_MS)
        self.assertEqual(clamp_speed(-5.0), MIN_SPEED_MS)
        self.assertEqual(clamp_speed("fast"), DEFAULT_SPEED_MS)
        self.assertEqual(clamp_speed(float("nan")), DEFAULT_SPEED_MS)

    def test_a_clamped_speed_is_what_actually_gets_used(self):
        """Clamping the setting and then ignoring it would be worse than neither."""
        forward, _ = velocity_for({"w"}, 99.0)
        self.assertEqual(forward, MAX_SPEED_MS)


class ArmingTests(unittest.TestCase):
    """Nothing moves until the robot has said, just now, that it is ready."""

    def test_no_estop_means_no_driving(self):
        sess = session(estop_live=False)
        with self.assertRaises(EstopNotHeld):
            sess.arm()
        self.assertFalse(sess.armed)

    def test_the_estop_message_says_what_to_do_about_it(self):
        sess = session(estop_live=False)
        try:
            sess.arm()
        except EstopNotHeld as exc:
            self.assertIn("E-stop window", str(exc))

    def test_a_moving_robot_is_not_armed(self):
        sess = session(moving=True)
        with self.assertRaises(NotStanding):
            sess.arm()
        self.assertFalse(sess.armed)

    def test_the_estop_is_checked_before_the_body(self):
        """No point reading the body if nothing may be commanded anyway."""
        sess = session(estop_live=False, moving=True)
        with self.assertRaises(EstopNotHeld):
            sess.arm()
        self.assertEqual(sess.state_client.asked, 0)

    def test_a_standing_robot_with_a_live_estop_arms(self):
        sess = session()
        sess.arm()
        self.addCleanup(sess.close)
        self.assertTrue(sess.armed)

    def test_the_estop_is_read_again_every_time_rather_than_remembered(self):
        sess = session()
        sess.arm()
        self.addCleanup(sess.close)
        first = sess.estop_client.asked
        sess.disarm()
        sess.estop_client.live = False
        with self.assertRaises(EstopNotHeld):
            sess.arm()
        self.assertGreater(sess.estop_client.asked, first)

    def test_an_unreadable_state_is_not_treated_as_standing(self):
        sess = DriveSession(StubCommandClient(), StubEstop(), StubState(raises=True))
        sess.estop_is_live = lambda: True
        self.assertFalse(sess.is_standing_and_still())


class KeyTests(unittest.TestCase):
    def test_keys_are_ignored_until_armed(self):
        sess = session()
        sess.set_keys({"w"})
        self.assertEqual(sess.snapshot()["keys"], [])

    def test_keys_are_taken_once_armed(self):
        sess = session()
        sess.arm()
        self.addCleanup(sess.close)
        sess.set_keys({"w", "a"})
        self.assertEqual(sess.snapshot()["keys"], ["a", "w"])

    def test_released_clears_the_keys_whatever_was_sent(self):
        """The browser says released on blur, so this must win over the set."""
        sess = session()
        sess.arm()
        self.addCleanup(sess.close)
        sess.set_keys({"w"})
        sess.set_keys({"w"}, released=True)
        self.assertEqual(sess.snapshot()["keys"], [])

    def test_a_key_that_is_not_a_driving_key_never_lands(self):
        sess = session()
        sess.arm()
        self.addCleanup(sess.close)
        sess.set_keys({"w", "shift", "f1"})
        self.assertEqual(sess.snapshot()["keys"], ["w"])


class StoppingTests(unittest.TestCase):
    """Every way of losing the operator ends with the robot being told to stop."""

    def armed_session(self):
        sess = session()
        sess.arm()
        self.addCleanup(sess.close)
        return sess

    def test_a_held_key_sends_commands(self):
        sess = self.armed_session()
        sess.set_keys({"w"})
        deadline = time.monotonic() + 2.0
        while not sess.command_client.sent and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(sess.command_client.sent, "a held key sent nothing")

    def test_every_command_carries_the_short_expiry(self):
        """If this program dies, the robot stops on its own. That is the guarantee."""
        sess = self.armed_session()
        sess.set_keys({"w"})
        deadline = time.monotonic() + 2.0
        while not sess.command_client.sent and time.monotonic() < deadline:
            time.sleep(0.02)
        for command in sess.command_client.sent:
            self.assertLessEqual(command["end_time_secs"] - time.time(),
                                 COMMAND_DURATION_S + 0.05)

    def test_disarming_zeroes_and_locks(self):
        sess = self.armed_session()
        sess.set_keys({"w"})
        sess.disarm("Stop")
        self.assertFalse(sess.armed)
        self.assertEqual(sess.snapshot()["keys"], [])

    def test_a_browser_that_goes_quiet_is_disarmed(self):
        """A tab that stops reporting is a tab nobody is watching."""
        sess = self.armed_session()
        sess.set_keys({"w"})
        with sess.lock:
            sess.last_presence = time.monotonic() - (PRESENCE_TIMEOUT_S + 1.0)
        deadline = time.monotonic() + 2.0
        while sess.armed and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(sess.armed, "a silent browser kept its lease on movement")

    def test_a_failing_command_client_stops_and_locks(self):
        sess = DriveSession(StubCommandClient(fail=True), StubEstop(), StubState())
        sess.estop_is_live = lambda: True
        sess.arm()
        self.addCleanup(sess.close)
        sess.set_keys({"w"})
        deadline = time.monotonic() + 2.0
        while sess.armed and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(sess.armed)
        self.assertIn("Driving stopped", sess.snapshot()["error"])

    def test_closing_is_safe_twice(self):
        sess = session()
        sess.arm()
        sess.close()
        sess.close()
        self.assertFalse(sess.armed)

    def test_closing_returns_the_lease(self):
        class Keepalive:
            def __init__(self):
                self.shut = False

            def shutdown(self):
                self.shut = True

        keepalive = Keepalive()
        sess = DriveSession(StubCommandClient(), StubEstop(), StubState(),
                            lease_keepalive=keepalive)
        sess.estop_is_live = lambda: True
        sess.arm()
        sess.close()
        self.assertTrue(keepalive.shut, "the lease was not given back")

    def test_keys_sent_after_closing_do_nothing(self):
        sess = session()
        sess.arm()
        sess.close()
        sess.set_keys({"w"})
        self.assertEqual(sess.snapshot()["keys"], [])


class OperatorRoutesTests(unittest.TestCase):
    """The driving endpoints, over a real socket, with no robot behind them."""

    @classmethod
    def setUpClass(cls):
        from drive.console import make_server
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
        cls.server.console.close()
        cls.server.server_close()

    def call(self, path, payload=None, token=True, origin=True):
        import json as _json
        import urllib.error
        import urllib.request
        data = None if payload is None else _json.dumps(payload).encode()
        request = urllib.request.Request(self.base + path, data=data,
                                         method="POST" if data is not None else "GET")
        if data is not None:
            request.add_header("Content-Type", "application/json")
            if origin:
                request.add_header("Origin", self.base)
        if token:
            request.add_header("X-Thermal-Token", self.token)
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, _json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as error:
            body = error.read()
            try:
                return error.code, _json.loads(body or b"{}")
            except ValueError:
                return error.code, {}

    def test_the_drive_state_needs_the_token(self):
        self.assertEqual(self.call("/api/drive", token=False)[0], 403)

    def test_the_drive_state_starts_disconnected(self):
        status, body = self.call("/api/drive")
        self.assertEqual(status, 200)
        self.assertFalse(body["connected"])
        self.assertFalse(body["armed"])

    def test_sending_keys_before_connecting_is_refused(self):
        """No silent acceptance: there is nothing to send them to."""
        status, body = self.call("/api/drive/keys", {"keys": ["w"]})
        self.assertEqual(status, 409)
        self.assertIn("not connected", body["error"])

    def test_a_key_that_is_not_a_driving_key_is_refused(self):
        status, _ = self.call("/api/drive/keys", {"keys": ["w", "escape"]})
        self.assertEqual(status, 400)

    def test_an_absurd_number_of_keys_is_refused(self):
        status, _ = self.call("/api/drive/keys", {"keys": ["w"] * 50})
        self.assertEqual(status, 400)

    def test_keys_must_be_a_list(self):
        status, _ = self.call("/api/drive/keys", {"keys": "wasd"})
        self.assertEqual(status, 400)

    def test_driving_needs_an_origin_header(self):
        """A page on another origin may not drive the robot through this."""
        status, _ = self.call("/api/drive/keys", {"keys": ["w"]}, origin=False)
        self.assertEqual(status, 403)

    def test_arming_without_a_robot_fails_without_a_traceback(self):
        """It will fail here; what matters is that it fails in words."""
        status, body = self.call("/api/drive/arm", {})
        self.assertIn(status, (409, 500))
        self.assertTrue(body.get("error"))
        self.assertNotIn("Traceback", body["error"])

    def test_disarming_is_safe_with_nothing_connected(self):
        status, _ = self.call("/api/drive/disarm", {})
        self.assertEqual(status, 200)

    def test_the_recording_routes_still_work_on_this_entry_point(self):
        """The operator console is the recording console plus driving."""
        status, body = self.call("/api/state")
        self.assertEqual(status, 200)
        self.assertFalse(body["running"])


class LauncherTests(unittest.TestCase):
    """The only choice that can move the robot is the only one holding an E-stop."""

    def setUp(self):
        import pathlib
        self.launcher = pathlib.Path("Start Thermal Inspection.command").read_text()

    def test_the_driving_choice_says_it_moves_the_robot(self):
        self.assertIn("THIS ONE MOVES THE ROBOT", self.launcher)

    def test_the_driving_choice_runs_the_estop_in_this_window(self):
        """The window is the E-stop; the page is not and never claims to be."""
        self.assertIn("estop_nogui.py", self.launcher)
        self.assertIn("THIS WINDOW IS THE E-STOP", self.launcher)

    def test_driving_refuses_without_an_estop_to_offer(self):
        """No SDK checkout means no E-stop, and no E-stop means no driving."""
        self.assertIn("without an E-stop it will", self.launcher)

    def test_the_recording_choice_still_takes_no_estop(self):
        """Choice 5 must not have acquired an E-stop by being next to choice 6."""
        import re
        five = re.search(r'if \[\[ "\$choice" == "5" \]\]; then(.*?)\nfi\n',
                         self.launcher, re.S)
        self.assertIsNotNone(five, "choice 5 not found")
        self.assertNotIn("estop", five.group(1).lower())
        self.assertIn("-m thermal console", five.group(1))

    def test_the_driving_choice_starts_the_drive_entry_point(self):
        self.assertIn("-m drive", self.launcher)

    def test_no_document_claims_the_whole_project_cannot_move_the_robot(self):
        """That claim was true until driving landed, and then it was dangerous.

        It survived in the launcher's own header, in AGENTS.md and in the crib
        sheet after `drive/` existed — a file offering to drive the robot said
        the application never sends it anywhere. Anything that says the
        application reads only must now say which half.
        """
        # Written first as `application (reads only|never commands|...)`, which
        # matched one subject noun. Probed afterwards against the phrasings a
        # person would actually write, and seven of eight slipped through —
        # including "Nothing here commands the robot", which is within a word
        # of what the crib sheet really said. That instance was found by
        # reading, not by this.
        #
        # So the claim is matched by its predicate, whoever the subject is, and
        # a line may carry one only if it also says which half it is about.
        claim = re.compile(
            r"(reads only|read-only"
            r"|never (commands|moves|sends|touches)"
            r"|cannot move the robot"
            r"|takes no lease|no lease, no e-stop"
            r"|nothing (here|in this file) commands)",
            re.I)
        scoped = re.compile(
            r"(`?thermal/`?|recording half|choices? 1 to 5|`?drive/`?"
            r"|which half|driving half|read-only half)", re.I)
        # Scope is often a line or two above the claim — a table row naming the
        # choice, a heading, or a note declaring what a whole section is about.
        # Checking the claim's line alone flags correct prose, and a guard that
        # flags correct prose is one the next person deletes.
        window = 8
        offenders = []
        for path in self.prose_files():
            lines = path.read_text().splitlines()
            declared = any(scoped.search(line) for line in lines[:40])
            for number, line in enumerate(lines, 1):
                if not claim.search(line):
                    continue
                nearby = lines[max(0, number - 1 - window):number + 1]
                if declared or any(scoped.search(near) for near in nearby):
                    continue
                offenders.append(f"{path}:{number}: {line.strip()[:70]}")
        self.assertEqual(offenders, [],
                         "a document claims the whole project cannot move the robot")

    def test_no_document_says_closing_the_window_only_stops_recording(self):
        """True of the recording windows; false of the driving one, which is the E-stop.

        The README said it flatly even after driving landed, in the same
        paragraph that correctly described `drive/`. The dangerous reading is
        an operator deciding a window is safe to close.
        """
        import pathlib
        for path in self.prose_files():
            text = path.read_text()
            for phrase in ("Closing the launcher window stops the recording and nothing else",
                           "Closing it, or closing the terminal window"):
                if phrase in text:
                    self.assertIn("driv", text.lower(),
                                  f"{path} says closing a window is harmless without "
                                  f"excepting the driving window")

    @staticmethod
    def prose_files():
        """Everything an operator reads, including the file they double-click.

        This scanned only docs/ and the README when it was written, because the
        offence that prompted it was in the README. The worse one was in the
        launcher, which is the file someone reads standing at the robot, and it
        was not covered. A guard over the prose that skips the most-read prose
        is the same mistake one level up.
        """
        import pathlib
        candidates = (list(pathlib.Path("docs").glob("*.md"))
                      + [pathlib.Path("README.md"),
                         pathlib.Path("AGENTS.md"),
                         pathlib.Path("Start Thermal Inspection.command")])
        return [path for path in candidates if path.exists()]

    @staticmethod
    def console_banner():
        """The lines `run_console` prints, which no guard here used to read.

        `prose_files` covers what an operator reads in a file. It does not
        cover what they read in the terminal the moment the console starts,
        because those sentences are string literals in Python rather than
        prose on disk. That gap is not theoretical: the banner explained both
        E-stop states carefully and then stopped one sentence short of the
        consequence, and nothing failed.

        Pulled out by walking the AST rather than grepping the file, so that a
        sentence moved into a helper or split across a parenthesised string is
        still seen.
        """
        import ast
        import pathlib
        tree = ast.parse(pathlib.Path("thermal/console.py").read_text())
        function = next((node for node in ast.walk(tree)
                         if isinstance(node, ast.FunctionDef) and node.name == "run_console"),
                        None)
        assert function is not None, "run_console is gone; this guard is reading nothing"
        said = []
        for node in ast.walk(function):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                said.append(node.value)
        return "\n".join(said)

    def test_the_console_banner_is_read_by_something(self):
        """A guard that silently matches an empty string is worse than none.

        If `run_console` is renamed or the banner moves, the helper above
        returns nothing and every check over it passes vacuously. So the
        banner's existence is asserted separately from its contents.
        """
        banner = self.console_banner()
        self.assertGreater(len(banner), 200,
                           "the console banner is missing or no longer where this looks")
        self.assertIn("E-stop", banner)

    def test_everywhere_the_estop_is_offered_says_what_holding_it_costs(self):
        """AGENTS.md requires this in every place, so every place is checked.

        The rule was written before it was true: it said the page, the launcher
        and the docs all say what holding an E-stop costs, and none of them did.
        Making a rule true once is not the same as keeping it true, which is
        what this is for. Cutting motor power drops a standing robot, so an
        operator who is told they can stop Spot from a browser tab and not told
        what that does to a standing robot has been told the comfortable half.
        """
        import pathlib
        surfaces = {
            "the page": pathlib.Path("thermal/web/index.html"),
            "the script": pathlib.Path("thermal/web/console.js"),
            "the launcher": pathlib.Path("Start Thermal Inspection.command"),
            "the console doc": pathlib.Path("docs/thermal-console.md"),
        }
        # Any wording that gets the consequence across. Deliberately a claim and
        # not a sentence: pinning the exact words is how the launcher came to
        # say the same false thing as the README in its own phrasing and walk
        # past the guard watching for the README's version.
        says_it = ("drops a standing", "falls", "on the floor", "fall over",
                   "sit it down", "drop a standing")
        missing = [name for name, path in surfaces.items()
                   if path.exists() and not any(w in path.read_text().lower() for w in says_it)]
        banner = self.console_banner().lower()
        if not any(word in banner for word in says_it):
            missing.append("the startup banner")
        self.assertEqual(missing, [],
                         "offers the E-stop without saying it drops a standing robot")

    def test_the_console_banner_does_not_describe_only_the_smaller_half(self):
        """The same offence the launcher committed, in the place nothing watched.

        A line about closing the window that mentions the recording and not the
        robot is true while nothing is held and dangerously incomplete once
        something is. The launcher said exactly that for most of a day.
        """
        banner = self.console_banner()
        for line in banner.splitlines():
            stripped = line.strip()
            lowered = stripped.lower()
            mentions_closing = any(word in lowered for word in
                                   ("closing", "ctrl-c", "quitting", "closes the console"))
            if not mentions_closing or "recording" not in lowered:
                continue
            if not any(word in lowered for word in ("robot", "spot", "power", "e-stop")):
                self.fail(f"the banner describes closing the console without saying "
                          f"what it does to the robot: {stripped!r}")

    def test_no_document_says_quitting_only_writes_the_report(self):
        """Quitting the driving window stops the robot as well, and that is the half
        a skimmer needs. An unscoped sentence about quitting sat three lines under
        the paragraph that said so, describing only the smaller half."""
        for path in self.prose_files():
            text = path.read_text()
            for line in text.splitlines():
                stripped = line.lstrip("# ").strip()
                if stripped.startswith("Quitting") and "finishes the recording" in stripped:
                    self.fail(f"{path} describes quitting without saying which choice: "
                              f"{stripped!r}")


class SeparationTests(unittest.TestCase):
    """The recording half must stay unable to reach this one."""

    def test_nothing_in_thermal_imports_the_drive_package(self):
        """Otherwise the read-only import test passes while the property is gone.

        `tests/test_thermal_live.py` checks that `thermal/` imports no command,
        lease or E-stop service. Importing this package would reach all three
        at one remove, and that walk would not see it.
        """
        import ast
        import pathlib
        offenders = []
        for path in sorted(pathlib.Path("thermal").glob("*.py")):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                for name in names:
                    if name.split(".")[0] == "drive":
                        offenders.append(f"{path.name}: {name}")
        self.assertEqual(offenders, [],
                         "a read-only module reached the driving package")

    def test_this_package_does_not_claim_the_estop(self):
        """It requires one. Claiming or releasing it is the operator's alone."""
        import pathlib
        source = pathlib.Path("drive/session.py").read_text()
        for forbidden in ("EstopEndpoint", "EstopKeepAlive", "allow(", "register("):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
