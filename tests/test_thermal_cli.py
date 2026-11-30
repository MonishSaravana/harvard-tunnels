"""The command line itself: that each subcommand is wired to something that runs."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from thermal.cli import main


def run(argv):
    """Run a command, returning its exit code and what it printed."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(argv)
    return code, out.getvalue()


class CommandTests(unittest.TestCase):
    def test_check_passes_on_this_machine(self):
        code, text = run(["check"])
        self.assertEqual(code, 0, text)
        self.assertIn("detect, place, address and compare, end to end", text)
        self.assertNotIn("FAIL", text)
        self.assertIn("the robot was not checked", text)

    def test_evaluate_detector_reports_precision_and_recall(self):
        code, text = run(["evaluate-detector", "--frames", "3", "--no-sweep",
                          "--seeds", "0"])
        self.assertEqual(code, 0)
        self.assertIn("recall", text)
        self.assertIn("precision", text)

    def test_inspect_writes_a_run_a_report_and_a_route(self):
        with tempfile.TemporaryDirectory() as folder:
            code, text = run(["inspect", "--frames", "6", "--output", folder,
                              "--no-recording"])
            self.assertEqual(code, 0, text)
            for name in ("findings.json", "route.json", "report.md", "overview.png"):
                self.assertTrue((Path(folder) / name).exists(), f"{name} was not written")
            self.assertIn("along the walk", text)

    def test_a_second_run_can_be_compared_with_the_first(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            run(["inspect", "--frames", "6", "--output", first, "--no-recording"])
            code, text = run(["inspect", "--frames", "6", "--output", second,
                              "--no-recording", "--previous", first])
            self.assertEqual(code, 0, text)
            self.assertIn("places compared", text)

    def test_several_runs_can_be_stitched_into_one_map(self):
        with tempfile.TemporaryDirectory() as root:
            folders = []
            for index in range(3):
                folder = Path(root) / f"visit-{index}"
                run(["inspect", "--frames", "6", "--output", str(folder),
                     "--no-recording", "--seed", str(1000 + index)])
                folders.append(str(folder))
            out = Path(root) / "stitched"
            code, text = run(["stitch", *folders, "--output", str(out)])
            self.assertEqual(code, 0, text)
            self.assertIn("places across the series", text)
            for name in ("places.md", "places.json", "stitched-map.png"):
                self.assertTrue((out / name).exists(), f"{name} was not written")

    def test_stitch_needs_two_runs_or_a_demo(self):
        with self.assertRaises(SystemExit):
            run(["stitch"])

    def test_compare_needs_something_to_compare(self):
        with self.assertRaises(SystemExit):
            run(["compare"])

    def test_live_refuses_without_a_password_rather_than_guessing(self):
        """It must not reach the robot in a test; it stops at the password."""
        import thermal.cli as cli
        import scope.robot_login as login
        original = login.saved_password
        login.saved_password = lambda user: None
        try:
            with self.assertRaises(SystemExit) as caught:
                run(["live", "--host", "192.0.2.1"])
            self.assertIn("password", str(caught.exception).lower())
        finally:
            login.saved_password = original


if __name__ == "__main__":
    unittest.main()
