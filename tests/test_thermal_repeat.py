"""Comparing two visits, and the report a supervisor reads."""

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from thermal.pipeline import run_inspection
from thermal.frames import CELSIUS, RELATIVE
from thermal.repeat import (CHANGE_CELSIUS, CHANGE_RELATIVE, GONE, GROWN, NEW, SCENARIOS,
                            SHRUNK, UNCHANGED, Change, FindingRecord, VisitRecord,
                            change_threshold_for, compare_visits, format_changes,
                            scenario_scenes, score_changes)

from thermal.report import REPORT, thermal_box_to_depth, write_report
from thermal.route import Route, RoutePosition
from thermal.scene import TARGET, TunnelScene

from thermal.sensor import SensorModel


def record(finding_id, along, lateral=-0.9, height=1.8, peak=24.0, extent=0.4,
           units="celsius", suppressed=None, suppressed_note=""):
    return FindingRecord(finding_id, np.array([lateral * -1, along, height]), peak,
                         peak - 3.0, units, 4, extent,
                         RoutePosition(along, lateral, height, "door", along - 2.0),
                         suppressed, suppressed_note)


def visit(name, findings, units="celsius"):
    return VisitRecord(name, units, findings, None)



def small(**changes):
    options = dict(frames=8, sensor=SensorModel(width=224, height=180),
                   depth_width=212, depth_height=120)
    options.update(changes)
    return options


class ComparisonTests(unittest.TestCase):
    def test_a_place_in_both_visits_at_the_same_heat_is_unchanged(self):
        changes = compare_visits(visit("a", [record("f1", 8.0, peak=24.0)]),
                                 visit("b", [record("g1", 8.1, peak=25.5)]))
        self.assertEqual([c.kind for c in changes], [UNCHANGED])

    def test_a_place_that_got_hotter_is_grown(self):
        changes = compare_visits(visit("a", [record("f1", 8.0, peak=24.0)]),
                                 visit("b", [record("g1", 8.05, peak=41.0)]))
        self.assertEqual(changes[0].kind, GROWN)
        self.assertAlmostEqual(changes[0].delta_change, 17.0, places=3)
        self.assertIn("hotter", changes[0].description)

    def test_a_place_that_cooled_is_shrunk(self):
        changes = compare_visits(visit("a", [record("f1", 8.0, peak=30.0)]),
                                 visit("b", [record("g1", 8.0, peak=18.0)]))
        self.assertEqual(changes[0].kind, SHRUNK)

    def test_a_place_only_in_the_later_visit_is_new(self):
        changes = compare_visits(visit("a", []), visit("b", [record("g1", 8.0)]))
        self.assertEqual(changes[0].kind, NEW)
        self.assertIsNone(changes[0].before)

    def test_a_place_only_in_the_earlier_visit_is_gone(self):
        changes = compare_visits(visit("a", [record("f1", 8.0)]), visit("b", []))
        self.assertEqual(changes[0].kind, GONE)
        self.assertIsNone(changes[0].after)

    def test_places_far_apart_do_not_pair_up(self):
        changes = compare_visits(visit("a", [record("f1", 8.0)]),
                                 visit("b", [record("g1", 14.0)]))
        self.assertEqual(sorted(c.kind for c in changes), [GONE, NEW])

    def test_each_place_pairs_at_most_once(self):
        changes = compare_visits(
            visit("a", [record("f1", 8.0), record("f2", 8.3)]),
            visit("b", [record("g1", 8.1)]))
        self.assertEqual(sorted(c.kind for c in changes), [GONE, UNCHANGED])

    def test_visits_in_different_units_cannot_be_compared(self):
        other = VisitRecord("b", "relative", [record("g1", 8.0)], None)
        with self.assertRaises(ValueError):
            compare_visits(visit("a", [record("f1", 8.0)]), other)

    def test_the_report_says_the_differences_are_what_is_comparable(self):
        text = format_changes(compare_visits(visit("a", [record("f1", 8.0)]),
                                             visit("b", [record("g1", 8.0)])), "celsius")
        self.assertIn("own sensor offset", text)


class RelativeUnitsTests(unittest.TestCase):
    """The degraded path exists for the day the raw format does not work.

    A threshold in Celsius applied to a 0-1 fraction can never be reached, so
    every comparison in relative units would read as unchanged and the whole
    mode would be quietly useless.
    """

    def relative(self, before_peak, after_peak):
        return compare_visits(
            visit("a", [record("f1", 8.0, peak=before_peak, units=RELATIVE)], RELATIVE),
            visit("b", [record("g1", 8.0, peak=after_peak, units=RELATIVE)], RELATIVE))

    def test_a_peak_that_more_than_doubled_is_not_called_unchanged(self):
        changes = self.relative(0.40, 0.95)
        self.assertEqual(changes[0].kind, GROWN)

    def test_a_peak_that_collapsed_is_shrunk(self):
        self.assertEqual(self.relative(0.90, 0.30)[0].kind, SHRUNK)

    def test_a_small_move_in_relative_units_is_still_unchanged(self):
        self.assertEqual(self.relative(0.60, 0.68)[0].kind, UNCHANGED)

    def test_the_celsius_threshold_would_have_made_every_move_unchanged(self):
        # The bug this guards: one fixed number for both unit systems.
        self.assertGreater(CHANGE_CELSIUS, 1.0)
        self.assertLess(CHANGE_RELATIVE, 1.0)
        self.assertEqual(change_threshold_for(RELATIVE), CHANGE_RELATIVE)
        self.assertEqual(change_threshold_for(CELSIUS), CHANGE_CELSIUS)
        with self.assertRaises(ValueError):
            change_threshold_for("kelvin")

    def test_the_note_is_written_in_the_units_it_is_about(self):
        text = format_changes(self.relative(0.60, 0.68), RELATIVE)
        self.assertIn("0.33", text)          # not "within 0 of last visit"
        self.assertIn("+0.60", text)
        celsius = format_changes(compare_visits(visit("a", [record("f1", 8.0, peak=24.0)]),
                                                visit("b", [record("g1", 8.0, peak=25.0)])),
                                 CELSIUS)
        self.assertIn("within 5 of last visit", celsius)


class SuppressedInComparisonTests(unittest.TestCase):
    """Set aside is not deleted, and it is not an ordinary row either."""

    def changes(self):
        return compare_visits(
            visit("a", [record("f1", 8.0, peak=24.0),
                        record("f2", 12.0, peak=21.0, suppressed="height",
                               suppressed_note="2.30 m off the floor, above the band")]),
            visit("b", [record("g1", 8.0, peak=25.0),
                        record("g2", 12.0, peak=21.5, suppressed="height",
                               suppressed_note="2.30 m off the floor, above the band")]))

    def test_a_set_aside_place_is_still_compared(self):
        changes = self.changes()
        self.assertEqual(len(changes), 2)
        self.assertEqual([c.kind for c in changes], [UNCHANGED, UNCHANGED])

    def test_a_set_aside_place_is_marked_and_left_out_of_the_count(self):
        text = format_changes(self.changes(), CELSIUS)
        self.assertIn("1 places compared", text)
        self.assertIn("1 more were set aside", text)
        self.assertIn("set aside: 2.30 m off the floor, above the band", text)

    def test_suppression_survives_a_round_trip_through_a_record(self):
        before = record("f1", 8.0, suppressed="height", suppressed_note="above the band")
        self.assertFalse(before.reported)
        self.assertEqual(before.summary()["suppressed"], "height")
        self.assertTrue(record("f2", 8.0).reported)


class ScenarioTests(unittest.TestCase):

    def test_every_scenario_names_the_change_it_injects(self):
        for name in SCENARIOS:
            before, after, expected = scenario_scenes(name, **small())
            self.assertEqual(len(before.surfaces) > 0, True)
            kinds = set(expected.values())
            if name == "unchanged":
                self.assertEqual(kinds, {UNCHANGED})
            else:
                self.assertIn(len(kinds), (1, 2))
                self.assertTrue(any(kind != UNCHANGED for kind in expected.values()))

    def test_the_second_visit_has_its_own_sensor_offset(self):
        before, after, _ = scenario_scenes("unchanged", **small())
        self.assertNotAlmostEqual(before.sensor.bias_c, after.sensor.bias_c, places=3)

    def test_a_repair_removes_the_target_and_a_leak_adds_one(self):
        _, repaired, _ = scenario_scenes("repaired", **small())
        self.assertNotIn("bare_lagging_gap", {s.truth_id for s in repaired.surfaces})
        _, leaked, _ = scenario_scenes("new_leak", **small())
        self.assertIn("new_leak", {s.truth_id for s in leaked.surfaces})

    def test_only_the_real_targets_are_expected_to_be_reported(self):
        before, after, expected = scenario_scenes("unchanged", **small(frames=2))
        decoys = {s.truth_id for s in before.surfaces if s.truth_id and s.kind != TARGET}
        self.assertTrue(decoys, "the fixture is supposed to contain distractors")
        self.assertFalse(decoys & set(expected),
                         "expecting a known distractor to be reported pays for false positives")

    def test_setting_a_known_distractor_aside_is_not_scored_as_a_mistake(self):
        before, after, expected = scenario_scenes("unchanged", **small(frames=2))
        route = after.true_route()
        decoy = next(s for s in after.surfaces if s.truth_id == "light_a")
        place = route.locate(decoy.center_m)
        held = FindingRecord("c1", decoy.center_m.copy(), 20.0, 18.0, CELSIUS, 3, 0.3,
                             place, "height", "2.30 m off the floor, above the band")
        scored = score_changes([Change(UNCHANGED, held, held, 0.0, 0.0, "")],
                               expected, before, after)
        self.assertEqual(scored["distractors"]["light_a"], "set aside")
        self.assertEqual(scored["false_positives"], 0)
        self.assertNotIn("light_a", scored["wrong"])
        self.assertEqual(scored["of"], len(expected))

    def test_a_distractor_reported_as_an_ordinary_row_is_a_false_positive(self):
        before, after, expected = scenario_scenes("unchanged", **small(frames=2))
        decoy = next(s for s in after.surfaces if s.truth_id == "light_a")
        place = after.true_route().locate(decoy.center_m)
        loose = FindingRecord("c1", decoy.center_m.copy(), 20.0, 18.0, CELSIUS, 3, 0.3, place)
        scored = score_changes([Change(UNCHANGED, loose, loose, 0.0, 0.0, "")],
                               expected, before, after)
        self.assertEqual(scored["distractors"]["light_a"], f"reported as {UNCHANGED}")
        self.assertEqual(scored["false_positives"], 1)

    def test_an_unknown_scenario_is_refused(self):

        with self.assertRaises(ValueError):
            scenario_scenes("exploded")

    def test_a_known_change_is_classified_correctly(self):
        before, after, expected = scenario_scenes("grown", **small(frames=12))
        before_run = run_inspection(before, route=before.true_route())
        after_run = run_inspection(after, route=after.true_route())
        changes = compare_visits(VisitRecord.from_run(before_run),
                                 VisitRecord.from_run(after_run))
        scored = score_changes(changes, expected, before, after)
        self.assertEqual(scored["correct"], scored["of"], scored["wrong"])
        self.assertIn(GROWN, [c.kind for c in changes])


class VisitRecordTests(unittest.TestCase):
    def test_a_visit_round_trips_through_a_run_directory(self):
        scene = TunnelScene(**small(frames=6))
        run = run_inspection(scene, route=scene.true_route())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            run.route.save(path / "route.json")
            (path / "findings.json").write_text(json.dumps(
                {"run": run.summary(),
                 "findings": [f.summary() for f in run.findings]}, indent=2))
            loaded = VisitRecord.load(path)
        live = VisitRecord.from_run(run)
        self.assertEqual(len(loaded.findings), len(live.findings))
        for saved, original in zip(loaded.findings, live.findings):
            np.testing.assert_allclose(saved.position_m, original.position_m, atol=1e-3)
            self.assertAlmostEqual(saved.peak_delta, original.peak_delta, places=3)
            if original.route is not None:
                self.assertAlmostEqual(saved.route.along_m, original.route.along_m, places=3)
            self.assertEqual(saved.suppressed, original.suppressed)
            self.assertEqual(saved.suppressed_note, original.suppressed_note)
            self.assertEqual(saved.suppressed_short, original.suppressed_short)
        self.assertTrue(any(not f.reported for f in loaded.findings),
                        "the fixture is supposed to set something aside")



class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = TunnelScene(**small(frames=8))
        cls.inspection = run_inspection(cls.scene, route=cls.scene.true_route())

    def test_a_report_names_each_finding_and_how_to_walk_to_it(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write_report(self.inspection, Path(folder),
                                captured_at=datetime(2026, 11, 24, tzinfo=timezone.utc))
            text = path.read_text()
            self.assertEqual(path.name, REPORT)
            for finding in self.inspection.findings:
                self.assertIn(finding.finding_id, text)
            self.assertIn("m past", text)
            self.assertIn("2026-11-24", text)
            self.assertTrue((Path(folder) / "report.json").exists())
            self.assertTrue(list((Path(folder) / "crops").glob("*-thermal.png")))

    def test_a_report_says_what_the_numbers_are_and_are_not(self):
        with tempfile.TemporaryDirectory() as folder:
            text = write_report(self.inspection, Path(folder)).read_text()
        self.assertIn("not as an absolute temperature", text)
        self.assertIn("simulated run", text)
        self.assertIn("assumed, not", text)
        self.assertIn("not a diagnosis", text)

    def test_a_live_report_is_not_labelled_simulated(self):
        with tempfile.TemporaryDirectory() as folder:
            text = write_report(self.inspection, Path(folder), simulated=False,
                                source_note="Captured from a Spot CAM+IR.").read_text()
        self.assertNotIn("simulated run", text)
        self.assertIn("Captured from a Spot CAM+IR.", text)

    def test_a_report_carries_the_change_since_the_last_visit(self):
        changes = [Change(GROWN, record("old", 5.0, peak=20.0),
                          FindingRecord(self.inspection.findings[0].finding_id,
                                        self.inspection.findings[0].position, 38.0, 30.0,
                                        "celsius", 3, 0.4, None),
                          18.0, 0.1, "+18 hotter than last visit")]
        with tempfile.TemporaryDirectory() as folder:
            text = write_report(self.inspection, Path(folder), changes=changes).read_text()
        self.assertIn("+18 hotter than last visit", text)
        self.assertIn(GROWN, text)

    def test_a_patch_maps_between_the_two_cameras(self):
        frame = self.inspection.frames[0]
        box = thermal_box_to_depth((100, 80, 140, 120), frame.thermal.intrinsics,
                                   frame.rgbd.intrinsics)
        self.assertEqual(len(box), 4)
        self.assertLess(box[0], box[2])
        self.assertLess(box[1], box[3])
        self.assertLessEqual(box[2], frame.rgbd.intrinsics.width)


if __name__ == "__main__":
    unittest.main()
