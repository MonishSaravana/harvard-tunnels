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
from thermal.console import (LIMITS, Console, ConsoleWatch, RunState, Settings,
                             footage_root)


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


class SketchTests(unittest.TestCase):
    """The points drawn before the integrated map has caught up.

    They are a different piece of code from the live map's, reaching the same
    panel, and the panel must not change character when one hands over to the
    other. So they carry the same four numbers and mean the same thing by
    them: here the encoding is exact, because there is no voxel averaging to
    divide back out.
    """

    def frame(self):
        from thermal.scene import classroom_scene
        return next(iter(classroom_scene()))

    def test_a_sketch_point_carries_a_position_and_a_temperature(self):
        state = RunState()
        state.reset(Settings(), Path("runs/x"))
        ConsoleWatch(state)._add_to_cloud(self.frame())
        with state.lock:
            cloud, scale = list(state.cloud), state.cloud_heat
        self.assertTrue(cloud, "the sketch produced no points")
        self.assertTrue(all(len(point) == 4 for point in cloud))
        self.assertEqual(scale["units"], "celsius")
        self.assertGreater(scale["span"], scale["threshold"])

    def test_the_sketch_finds_the_warm_things_the_findings_list_reports(self):
        """Not a claim about placement, which the pipeline tests cover. A
        claim that the colour on the panel comes from the same measurement
        the numbers beside it do."""
        state = RunState()
        state.reset(Settings(), Path("runs/x"))
        ConsoleWatch(state)._add_to_cloud(self.frame())
        with state.lock:
            cloud, scale = list(state.cloud), state.cloud_heat
        hot = [point for point in cloud
               if point[3] is not None and point[3] >= scale["threshold"]]
        self.assertTrue(hot, "nothing in a frame with four warm targets read warm")
        self.assertLess(len(hot), len(cloud) * 0.5,
                        "half the room read as hot, so the difference is not local")


class WrittenRecordTests(unittest.TestCase):
    """A watched run must write the same folder an unwatched one writes.

    Spot's Wi-Fi has no internet, so the folder is the only record that leaves
    the room. Whether anyone is watching the page is not allowed to change what
    survives: the console is a window onto the run, never a different run.
    """

    def bringup_args(self, output):
        # No host, so this is the check-this-machine path and no robot is touched.
        import argparse
        return argparse.Namespace(
            host=None, user="user", password=None, output=str(output),
            frames=4, period=0.0, chunk=0, delta=None, mode="auto",
            max_payload_c=42.0, max_battery_c=52.0, max_motor_c=85.0,
            room=True, tunnel=False, no_height_band=False, no_open=True,
            no_recording=False, route=None, previous=None, expected_pan=None,
            expected_tilt=None, visual=None, depth=None, duration=None)

    def test_a_watched_run_writes_what_an_unwatched_run_writes(self):
        import tempfile
        from thermal.bringup import run_bringup

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            alone, watched = base / "alone", base / "watched"
            run_bringup(self.bringup_args(alone))

            state = RunState()
            state.reset(Settings(), watched)
            watcher = ConsoleWatch(state)
            run_bringup(self.bringup_args(watched), watch=watcher)

            self.assertEqual(sorted(p.name for p in alone.iterdir()),
                             sorted(p.name for p in watched.iterdir()))
            # The transcript on disk is the deliverable; the page only mirrors it.
            on_disk = (watched / "console.txt").read_text().splitlines()
            self.assertEqual(len((alone / "console.txt").read_text().splitlines()),
                             len(on_disk))
            self.assertEqual(state.transcript, on_disk)
            self.assertTrue(state.stages, "the page saw no checklist at all")

    def test_the_diagnostics_file_is_still_written_for_a_watched_run(self):
        """The operator never opens this. It is what gets read afterwards."""
        import json
        import tempfile
        from thermal.bringup import run_bringup

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            state = RunState()
            state.reset(Settings(), output)
            run_bringup(self.bringup_args(output), watch=ConsoleWatch(state))
            written = json.loads((output / "diagnostics.json").read_text())
            self.assertIn("stages", written)
            self.assertIn("machine", written)

class UnsupportedFieldTests(unittest.TestCase):
    """A field that reaches no working code is refused, not accepted and dropped.

    `bringup` has no --route or --previous and `run_bringup` reads neither, so
    anything sent for them would be taken and silently ignored. A silent no-op
    that looks wired from the outside is worse than a missing feature.
    """

    def test_a_route_is_refused_rather_than_ignored(self):
        with self.assertRaises(ValueError) as caught:
            Settings.from_request({"place": "room", "route": "runs/old/route.json"})
        self.assertIn("repeat visit", str(caught.exception))

    def test_a_previous_run_is_refused_rather_than_ignored(self):
        with self.assertRaises(ValueError):
            Settings.from_request({"place": "room", "previous": "runs/old"})

    def test_an_empty_value_is_not_an_error(self):
        """The page sends neither; an empty string must not trip this."""
        settings = Settings.from_request({"place": "room", "route": "", "previous": ""})
        self.assertEqual(settings.place, "room")

    def test_the_page_offers_no_control_for_either(self):
        """If this ever fails, the refusal above has become reachable from the UI."""
        page = Path("thermal/web/index.html").read_text()
        self.assertNotIn('id="route"', page)
        self.assertNotIn('id="previous"', page)


class HiddenStaysHiddenTests(unittest.TestCase):
    """An element the page marks `hidden` must not be rendered by the CSS.

    `display` on a class beats the user agent's `[hidden] { display: none }`.
    The driving panel was rendering on the read-only console for exactly that
    reason: `.panel { display: flex }` with no `[hidden]` override, so a green
    "Arm driving" button sat under a card promising the page never moves the
    robot. The markup was correct and the attribute was set, so nothing that
    reads the markup could see it.
    """

    def setUp(self):
        self.page = Path("thermal/web/index.html").read_text()
        self.css = Path("thermal/web/console.css").read_text()

    def hidden_classes(self):
        """Classes on elements the markup ships with `hidden`."""
        import re
        found = set()
        # `(?<!-)hidden`: aria-hidden is not the hidden attribute, and matching
        # it put the keypad on this list as a false positive.
        for tag in re.findall(r"<[a-z]+[^>]*(?<![-\w])hidden(?![-\w=])[^>]*>", self.page):
            match = re.search(r'class="([^"]+)"', tag)
            if match:
                found.update(match.group(1).split())
        return found

    def hidden_ids(self):
        """Ids on elements the markup ships with `hidden`."""
        import re
        found = []
        for tag in re.findall(r"<[a-z]+[^>]*(?<![-\w])hidden(?![-\w=])[^>]*>", self.page):
            match = re.search(r'id="([^"]+)"', tag)
            if match:
                found.append(match.group(1))
        return found

    def test_every_hidden_id_survives_its_own_display_rule(self):
        """The class check was not enough: `#map` set display by id.

        An id selector beats a class one, so `.panel[hidden] { display: none }`
        does not save an element whose id sets display. That is how the plan
        canvas kept drawing underneath the point cloud with `hidden` set — the
        same trap one specificity level up, found an hour after it was written
        down.
        """
        import re
        offenders = []
        for name in self.hidden_ids():
            # A hyphen is an identifier character, so `#drive` must not be
            # matched by a rule for `#drive-state`.
            gives_display = re.search(
                r"#%s(?![-\w])[^{}]*\{[^{}]*display\s*:" % re.escape(name), self.css)
            if not gives_display:
                continue
            override = re.search(
                r"#%s\[hidden\][^{}]*\{[^{}]*display\s*:\s*none" % re.escape(name),
                self.css)
            if not override:
                offenders.append(name)
        self.assertEqual(
            offenders, [],
            "an id sets display and would render while the element is hidden")

    def test_every_hidden_class_survives_its_own_display_rule(self):
        import re
        offenders = []
        for name in sorted(self.hidden_classes()):
            # Does any rule give this class a display at all?
            gives_display = re.search(
                r"\.%s\b[^{}]*\{[^{}]*display\s*:" % re.escape(name), self.css)
            if not gives_display:
                continue
            # Then it needs an override for the hidden case.
            override = re.search(
                r"\.%s\[hidden\][^{}]*\{[^{}]*display\s*:\s*none" % re.escape(name),
                self.css)
            if not override:
                offenders.append(name)
        self.assertEqual(
            offenders, [],
            "a class sets display and would render while the element is hidden")

    def test_the_driving_controls_are_one_of_those_classes(self):
        """Named, so the specific regression cannot come back unnoticed.

        The driving block was a panel and is now part of the strip, so the
        class carrying it changed. Nothing else about the trap did: it still
        ships hidden, its class still sets display, and the read-only console
        must still never render it. The panel guard is asserted alongside,
        because the board hides panels at runtime even though none of them
        ships hidden in the markup.
        """
        self.assertIn("skeys", self.hidden_classes())
        self.assertIn(".skeys[hidden]", self.css)
        self.assertIn(".panel[hidden]", self.css)


class ScriptSelectorTests(unittest.TestCase):
    """Every selector the script binds must match something in the page.

    The redesign renamed the dock's layout buttons from `.chip` to `.chip-btn`
    and the listener kept the old selector, so "All four" and "One large" did
    nothing — silently, with the suite green, because nothing asserted that a
    listener was attached to anything. A class rename that strands a selector
    is the most likely way this page breaks, and it leaves no trace.
    """

    def setUp(self):
        self.page = Path("thermal/web/index.html").read_text()
        self.script = Path("thermal/web/console.js").read_text()

    def test_every_class_selector_in_the_script_exists_in_the_page(self):
        import re
        # Class selectors the script queries for, with any attribute filter
        # stripped: `.chip-btn[data-layout]` is satisfied by class `chip-btn`.
        selectors = set(re.findall(r"querySelector(?:All)?\('\.([a-z0-9-]+)", self.script))
        missing = [name for name in sorted(selectors)
                   if f'class="{name}"' not in self.page
                   and f'class="{name} ' not in self.page
                   and f' {name}"' not in self.page
                   and f' {name} ' not in self.page]
        self.assertEqual(missing, [],
                         "the script queries a class the page does not define")

    def test_every_id_the_script_uses_exists_in_the_page(self):
        import re
        ids = set(re.findall(r"\$\('([a-z0-9-]+)'\)", self.script))
        missing = [name for name in sorted(ids) if f'id="{name}"' not in self.page]
        self.assertEqual(missing, [],
                         "the script reaches for an id the page does not have")

    def test_the_view_cells_are_reachable(self):
        """The specific breakage above, named so it cannot come back quietly.

        The chips this used to pin are gone: choosing which view is large is
        done by clicking the view, so the picture is the control and `.cell`
        is the selector that has to keep matching. The chips that remain —
        the findings filter — are covered by the general check above.
        """
        self.assertIn('class="cell', self.page)
        self.assertIn("querySelectorAll('.cell')", self.script)
        self.assertIn('class="chip-btn', self.page)


class RememberedSettingsTests(unittest.TestCase):
    """Settings outlive a run, and a password never joins them."""

    def console_in(self, directory):
        from thermal.console import Console
        return Console(runs_dir=Path(directory) / "runs")

    def test_nothing_remembered_yet_is_not_an_error(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(self.console_in(directory).remembered(), {})

    def test_what_was_chosen_comes_back(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            console = self.console_in(directory)
            console.remember(Settings.from_request(
                {"place": "tunnel", "delta": 3, "frames": 60, "host": "10.0.0.4"}))
            saved = self.console_in(directory).remembered()
            self.assertEqual(saved["place"], "tunnel")
            self.assertEqual(saved["delta"], 3.0)
            self.assertEqual(saved["frames"], 60)
            self.assertEqual(saved["host"], "10.0.0.4")

    def test_a_password_is_never_written_to_disk(self):
        """The Keychain holds it. Nothing here may keep a copy."""
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            console = self.console_in(directory)
            console.remember(Settings.from_request({"place": "room"}))
            written = console.settings_path.read_text()
            self.assertNotIn("password", written.lower())
            self.assertNotIn("password", str(Settings().remembered()).lower())

    def test_a_corrupt_file_is_treated_as_absent(self):
        """Losing a preference is a shrug. Refusing to start over it is not."""
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            console = self.console_in(directory)
            console.runs.mkdir(parents=True, exist_ok=True)
            console.settings_path.write_text("{not json at all")
            self.assertEqual(console.remembered(), {})

    def test_a_json_file_that_is_not_an_object_is_refused(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            console = self.console_in(directory)
            console.runs.mkdir(parents=True, exist_ok=True)
            console.settings_path.write_text("[1, 2, 3]")
            self.assertEqual(console.remembered(), {})

    def test_what_is_remembered_survives_the_untrusted_reader(self):
        """A remembered file is read back through the same clamping as a form."""
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            console = self.console_in(directory)
            console.runs.mkdir(parents=True, exist_ok=True)
            console.settings_path.write_text('{"frames": 99999, "delta": -40}')
            restored = Settings.from_request(console.remembered())
            self.assertEqual(restored.frames, LIMITS["frames"][1])
            self.assertEqual(restored.delta, LIMITS["delta"][0])


class WordingTests(unittest.TestCase):
    """What the page claims about stopping the robot, pinned.

    This is the one piece of copy on the page that someone could act on in a
    room with a walking robot, so it is pinned here rather than left to a
    reviewer to notice if it drifts.

    These tests used to assert the page could not stop the robot, because it
    could not. It can now: the console registers its own E-stop endpoint when
    asked, so that an operator working without the tablet has something that
    stops Spot on the page they are already watching. That is a real change in
    what the page is, and the honest response was to re-aim these tests rather
    than loosen them. The forbidden-word scan below still runs over every
    control on the page; exactly one control is exempt, by id, and the test
    fails if that control stops existing.
    """

    # Wording that offers to stop the *robot* rather than the recording.
    # "e-stop" and a bare "Stop" were the first two; the others are here
    # because a reviewer asked whether a button called "Emergency stop"
    # would be caught, and it would not have been.
    STOPPING_WORDS = ("e-stop", "estop", "emergency", "kill", "halt", "abort")

    # The controls allowed to say "E-stop", identified by id rather than by
    # label, so that renaming a button cannot widen the exemption. Only the
    # first of these stops the robot; the other two take and give back the
    # authority, and are listed because the scan reads labels and cannot tell
    # "Hold the E-stop" from a button offering to stop Spot.
    ESTOP_CONTROL_IDS = ('id="estop-stop"', 'id="estop-hold"', 'id="estop-release"')

    @classmethod
    def offending_controls(cls, page):
        """Controls that offer to stop the robot and are not the E-stop itself.

        Shared by the guard and by the test that proves the guard still bites,
        so the two can never drift apart — which is how its predecessor quietly
        stopped catching anything.
        """
        import re
        found = []
        for attrs, label in re.findall(r"<button([^>]*)>(.*?)</button>", page,
                                       re.S | re.I):
            text = re.sub(r"<[^>]+>", "", label).strip().lower()
            if any(known in attrs for known in cls.ESTOP_CONTROL_IDS):
                continue
            if text == "stop" or any(word in text for word in cls.STOPPING_WORDS):
                found.append(text)
        return found

    def setUp(self):
        self.page = Path("thermal/web/index.html").read_text()
        # The toggle's explanation is written by the script, so the copy that
        # reaches the operator is spread across both files.
        self.copy = self.page + Path("thermal/web/console.js").read_text()

    def test_only_the_console_estop_may_offer_to_stop_the_robot(self):
        """What matters is what a *control* claims, not how often the word appears.

        An earlier version of this test kept a list of approved sentences and
        asserted the word "E-stop" appeared nowhere else. That punished adding
        honest safety wording: it failed the first time a line was added saying
        the E-stop is the launcher's window. The question worth asking is
        narrower and does not rot — does anything clickable offer to stop the
        robot without being the thing that actually can?
        """
        import re
        self.assertTrue(re.findall(r"<button[^>]*>", self.page),
                        "no buttons found; the parse is wrong")
        self.assertEqual(self.offending_controls(self.page), [],
                         "a control offers to stop the robot and is not the E-stop")
        self.assertIn("End recording", self.page)

    def test_the_exempt_control_exists_and_is_the_real_estop(self):
        """An exemption nobody uses would quietly become an exemption for anything.

        If the STOP control is ever removed, the ids in ESTOP_CONTROL_IDS stop
        matching anything and the scan above goes back to covering every button
        — which is correct — but the page would then hold an E-stop with no way
        to fire it. So their existence is pinned, and so is the wiring, because
        a button that looks like an E-stop and calls nothing is the worst
        object on this page.
        """
        for known in self.ESTOP_CONTROL_IDS:
            self.assertIn(known, self.page, f"the exempt control {known} is gone")
        script = Path("thermal/web/console.js").read_text()
        for route in ("/api/estop/stop", "/api/estop/hold", "/api/estop/release"):
            self.assertIn(route, script, f"nothing on the page calls {route}")

    def test_a_control_that_offered_to_stop_the_robot_would_fail_this(self):
        """The guard above is only worth having if it actually catches one.

        Checked against the real page with one label swapped, so the test
        cannot quietly stop catching anything the way its predecessor did.
        The swap targets "End recording", which carries no exempting id, so a
        pass here also proves the exemption is not leaking to other controls.
        """
        for pretend in ("Emergency stop", "E-STOP", "Kill", "Halt", "Abort", "Stop"):
            probe = self.page.replace(">End recording<", f">{pretend}<", 1)
            self.assertNotEqual(
                self.offending_controls(probe), [],
                f"a button called {pretend!r} would slip through")

    def test_every_mention_of_the_estop_says_where_the_authority_is(self):
        """The page may name the E-stop, but only to say who is holding it.

        The list of acceptable answers grew by one when the console became able
        to hold an endpoint itself. It is still a list, and still explicit: a
        sentence that mentions the E-stop without locating it is the shape of
        every stale safety claim this project has had to chase down.
        """
        import re
        for sentence in re.findall(r"[^.>]*e-stop[^.<]*", self.page, re.I):
            lowered = sentence.lower()
            self.assertTrue(
                any(where in lowered for where in
                    ("tablet", "launcher", "no lease", "not this page",
                     "held", "holding", "holds", "hold the e-stop", "console")),
                f"a mention of the E-stop that does not say where it is: {sentence!r}")

    def test_the_script_never_puts_the_old_label_back(self):
        """The markup is not the page. The script can overwrite a label.

        It did: the markup said "Start recording" and `choosePlace` set
        "Start the run" at runtime, so this file's other test passed while the
        live button said the thing the rename existed to remove. Anything that
        assigns to a button's text is checked here too.
        """
        import re
        script = Path("thermal/web/console.js").read_text()
        for assigned in re.findall(r"textContent\s*=\s*([^;]+);", script):
            for banned in ("Start the run", "End the run"):
                self.assertNotIn(banned, assigned,
                                 f"the script restores a retired label: {assigned.strip()!r}")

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
        """The claim that survived the change, and the reason the rest could.

        Stopping and moving are different powers. The console took the first
        and still refuses the second, which is what makes the E-stop hold
        defensible rather than a quiet widening of what this page does.
        """
        self.assertIn("never moves the robot", self.page)

    def test_the_page_distinguishes_ending_the_recording_from_stopping_spot(self):
        """Two buttons, two outcomes, and the page may not blur them.

        This is the replacement for the test that asserted the page could not
        stop the robot at all. The risk it guarded against has not gone away,
        it has moved: the danger now is an operator who presses the wrong one
        of two controls that both read as "stop".
        """
        self.assertIn("does nothing to the robot", self.page)
        self.assertIn("End recording", self.page)
        script = Path("thermal/web/console.js").read_text()
        # And the script says the same thing when the state changes under it.
        self.assertIn("is a different button and does nothing to the robot", script)

    def test_the_page_says_what_closing_it_does_to_the_robot(self):
        """The fail-safe is only a safety feature if the operator knows about it.

        Holding an endpoint means quitting the console stops the robot. That is
        the correct behaviour and a genuine surprise, so it is stated on the
        page rather than left in a docstring.

        This pinned the exact sentence "Closing this page stops the robot" and
        broke the moment that sentence was improved to say the robot falls —
        which is the failure mode of every wording pin in this file: it watches
        a string and calls it a claim. The claim is what matters, so the check
        is now that the script tells the operator closing the page does
        something to the robot, however it words it.
        """
        script = Path("thermal/web/console.js").read_text().lower()
        closing = [line for line in script.splitlines()
                   if "closing this page" in line or "closing the page" in line]
        self.assertTrue(closing, "the script never says what closing the page does")
        self.assertTrue(
            any(any(word in line for word in ("robot", "spot", "power"))
                for line in closing),
            "the script mentions closing the page without saying it reaches the robot")
        self.assertIn("seconds of silence", self.page)

    def test_the_page_says_it_takes_no_lease(self):
        self.assertIn("takes no lease and sends no movement command", self.page)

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

    def test_a_picture_of_a_place_nothing_found_is_a_clean_404(self):
        """Before a run there are no places, so there is nothing to show."""
        self.assertEqual(self.get("/api/finding/1/visual.jpg")[0], 404)

    def test_the_picture_route_refuses_what_it_does_not_serve(self):
        """Two kinds and a number. Anything else is a 404 rather than a
        traceback, because the path is reachable from a browser."""
        for path in ("/api/finding/1/everything.jpg", "/api/finding/x/visual.jpg",
                     "/api/finding//visual.jpg", "/api/finding/1"):
            self.assertEqual(self.get(path)[0], 404, path)

    def test_a_picture_of_a_place_needs_the_token(self):
        self.assertEqual(self.get("/api/finding/1/visual.jpg", token=False)[0], 403)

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


class FootagePathTests(unittest.TestCase):
    """The one setting that names a place on this disk, so it is checked early.

    The page can send any string here. Nothing is opened to decide this beyond
    the three index files a TUM sequence is defined by, and a refusal says
    which one was missing rather than "invalid path".
    """

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, self.tmp, ignore_errors=True)

    def test_nothing_chosen_asks_for_a_directory(self):
        with self.assertRaises(ValueError) as caught:
            footage_root("")
        self.assertIn("rgb.txt", str(caught.exception))

    def test_a_directory_that_is_not_there_says_so(self):
        with self.assertRaises(ValueError) as caught:
            footage_root(str(self.tmp / "nowhere"))
        self.assertIn("No such directory", str(caught.exception))

    def test_a_directory_that_is_not_a_sequence_names_what_is_missing(self):
        (self.tmp / "rgb.txt").write_text("# colour\n")
        with self.assertRaises(ValueError) as caught:
            footage_root(str(self.tmp))
        message = str(caught.exception)
        self.assertIn("depth.txt", message)
        self.assertIn("groundtruth.txt", message)
        # The one file that is there is not reported as missing.
        self.assertNotIn("rgb.txt,", message)

    def test_a_real_sequence_is_accepted(self):
        from tests.test_footage import SequenceOnDisk

        made = SequenceOnDisk(self.tmp, frames=2)
        self.assertEqual(footage_root(str(made.root)), made.root)

    def test_a_bad_path_is_refused_before_a_run_thread_exists(self):
        """A traceback thirty seconds in is worse than a message on the button."""
        console = Console(runs_dir=self.tmp / "runs")
        with self.assertRaises(ValueError):
            console.start(Settings.from_request(
                {"place": "footage", "footage_path": str(self.tmp / "nowhere")}))
        self.assertIsNone(console.thread)
        self.assertFalse(console.state.snapshot()["running"])


class FootageSettingsTests(unittest.TestCase):
    """What the form may say about a footage run, and what the page is told back."""

    def test_footage_is_a_place_the_form_may_ask_for(self):
        settings = Settings.from_request(
            {"place": "footage", "footage_path": "data/seq", "stride": 8})
        self.assertEqual(settings.place, "footage")
        self.assertEqual(settings.footage_path, "data/seq")
        self.assertEqual(settings.stride, 8)

    def test_the_stride_is_clamped_like_every_other_number(self):
        self.assertEqual(
            Settings.from_request({"place": "footage", "stride": 9999}).stride,
            LIMITS["stride"][1])

    def test_a_path_that_is_not_a_string_is_dropped_rather_than_used(self):
        settings = Settings.from_request({"place": "footage", "footage_path": 7})
        self.assertEqual(settings.footage_path, "")

    def test_footage_carries_no_robot_address(self):
        """Same property the demo has: no host reaches the run namespace."""
        namespace = Settings.from_request(
            {"place": "footage", "host": "192.168.80.3"}).as_namespace(Path("runs/x"))
        self.assertIsNone(namespace.host)

    def test_the_page_is_told_there_is_no_robot_without_being_told_it_is_the_demo(self):
        """Four readings only a robot can fill stay empty in both offline places.

        They are correct when empty and look identical to broken unless the
        page says why, and the page decides that from `offline`. `demo` has to
        stay its own answer, because the sentence it turns on names the
        simulated room.
        """
        state = RunState()
        state.reset(Settings.from_request({"place": "footage"}), Path("runs/x"))
        snapshot = state.snapshot()
        self.assertTrue(snapshot["offline"])
        self.assertFalse(snapshot["demo"])

        state.reset(Settings.from_request({"place": "demo"}), Path("runs/x"))
        self.assertTrue(state.snapshot()["offline"])
        self.assertTrue(state.snapshot()["demo"])

        state.reset(Settings.from_request({"place": "room"}), Path("runs/x"))
        self.assertFalse(state.snapshot()["offline"])

    def test_the_path_and_the_stride_come_back_next_time(self):
        remembered = Settings.from_request(
            {"place": "footage", "footage_path": "data/seq", "stride": 12}).remembered()
        self.assertEqual(remembered["footage_path"], "data/seq")
        self.assertEqual(remembered["stride"], 12)


class FootageRunTests(unittest.TestCase):
    """One short run through the console path, on a sequence this test writes.

    It never reaches for `data/`: that is a 1.2 GB download which is not in
    this repository and will not be on the machine running this.
    """

    def test_a_footage_run_writes_the_files_and_says_what_was_invented(self):
        from tests.test_footage import SequenceOnDisk

        with tempfile.TemporaryDirectory() as folder:
            made = SequenceOnDisk(Path(folder), frames=4, size=(128, 96))
            console = Console(runs_dir=Path(folder) / "runs")
            result = console.start(Settings.from_request(
                {"place": "footage", "footage_path": str(made.root),
                 "stride": 1, "frames": 4, "chunk": 0}))
            console.thread.join(timeout=180)
            self.assertFalse(console.thread.is_alive(), "the run never finished")

            snapshot = console.state.snapshot()
            self.assertEqual(snapshot["error"], "", snapshot["error"])
            output = Path(result["output"])
            # The folder says which of the three kinds of run wrote it, so a
            # footage run is never mistaken for a recording off a robot.
            self.assertTrue(output.name.startswith("footage-"), output.name)
            for name in ("thermal-frame.png", "pipeline.png", "map-3d.png",
                         "overview.png"):
                self.assertTrue((output / name).exists(), f"{name} was not written")
            # And the page can reach each of them, which is what `_artifacts`
            # is for: a file written and not listed is a file nobody sees.
            self.assertIn("pipeline.png", snapshot["result"]["files"])

            # The wording is the safety property. Degrees invented over someone
            # else's room must never read as a survey of it.
            transcript = (output / "console.txt").read_text()
            self.assertIn("No thermal camera recorded this footage", transcript)
            self.assertIn("No robot is involved", transcript)
            self.assertIn("measured", transcript)
            self.assertIn("invented", transcript)
            self.assertIn("what was planted", transcript)


class FootagePageTests(unittest.TestCase):
    """The page has to say it too. The transcript is not what anyone reads first."""

    def setUp(self) -> None:
        self.page = Path("thermal/web/index.html").read_text()
        self.script = Path("thermal/web/console.js").read_text()

    def test_the_page_offers_footage_as_a_place(self):
        self.assertIn('data-place="footage"', self.page)

    def test_the_page_says_the_temperatures_are_invented(self):
        explain = [line for line in self.page.splitlines()
                   if 'data-place="footage"' in line and "<p" in line]
        self.assertTrue(explain, "the footage choice explains nothing")
        joined = " ".join(explain).lower()
        self.assertIn("invent", joined)
        self.assertIn("no thermal camera recorded", joined)

    def test_the_page_says_no_robot_is_touched_by_a_footage_run(self):
        note = [line for line in self.page.splitlines()
                if 'data-place="footage"' in line and "robot" in line]
        self.assertTrue(note, "the footage choice never mentions the robot")
        self.assertTrue(any("no robot" in line.lower() or "contacts no robot" in line.lower()
                            for line in note))

    def test_the_footage_button_does_not_say_recording(self):
        """Nothing is being recorded: the frames were recorded years ago."""
        self.assertIn("'Run the footage'", self.script)


if __name__ == "__main__":
    unittest.main()
