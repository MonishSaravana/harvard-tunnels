"""Several visits to one route, read as one map, and what it refuses to claim."""

from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from thermal.pipeline import run_inspection
from thermal.repeat import FindingRecord, VisitRecord
from thermal.route import Route, RoutePosition
from thermal.scene import TARGET
from thermal.sensor import SensorModel
from thermal.stitch import (ALONG_BASE_M, ALONG_DRIFT_PER_M, APPEARED, INTERMITTENT,
                            IN_EVERY_VISIT, UNRESOLVED, WENT_AWAY, Uncertainty,
                            format_stitch, gate_distance, score_places, series_scenes,
                            stitch_visits, write_stitch)


def record(finding_id, along, lateral=-0.9, height=1.8, peak=24.0, anchor="door",
           from_anchor=None, units="celsius", suppressed=None):
    """A finding already addressed against a route, which is all the stitch reads."""
    position = RoutePosition(along, lateral, height, anchor,
                             along if from_anchor is None else from_anchor)
    return FindingRecord(finding_id, np.array([-lateral, along, height]), peak,
                         peak - 3.0, units, 4, 0.4, position, suppressed, "", "")


def visit(name, findings, units="celsius", route=None):
    return VisitRecord(name, units, findings, route)


def straight_route(name="tunnel-v1", length=22.0):
    return Route(name, np.array([[0.0, 0.0, 0.0], [0.0, length, 0.0]]))


class UncertaintyTests(unittest.TestCase):
    def test_an_address_taken_at_an_anchor_is_known_best(self):
        tight = Uncertainty.of(record("f1", 6.0, from_anchor=0.2))
        self.assertAlmostEqual(tight.along_m, ALONG_BASE_M + ALONG_DRIFT_PER_M * 0.2, 6)

    def test_the_gate_opens_with_distance_since_the_last_anchor(self):
        near = Uncertainty.of(record("f1", 6.0, from_anchor=1.0)).along_m
        far = Uncertainty.of(record("f2", 40.0, from_anchor=35.0)).along_m
        self.assertGreater(far, near + 0.5)

    def test_a_run_that_never_saw_an_anchor_has_drifted_the_whole_way(self):
        """With no reset, the distance that has drifted is the whole walk."""
        anchored = Uncertainty.of(record("f1", 30.0, anchor="door", from_anchor=2.0))
        adrift = Uncertainty.of(record("f2", 30.0, anchor=None))
        self.assertGreater(adrift.along_m, anchored.along_m)

    def test_the_same_pair_is_inside_the_gate_near_an_anchor_and_outside_it_far_away(self):
        """The point of the whole scheme: the gate is derived, not chosen."""
        gap = 0.9
        near, _ = gate_distance(record("a", 6.0, from_anchor=0.5),
                                record("b", 6.0 + gap, from_anchor=0.5))
        far, _ = gate_distance(record("c", 60.0, from_anchor=55.0),
                               record("d", 60.0 + gap, from_anchor=55.0))
        self.assertGreater(near, 1.0, "a 0.9 m gap at an anchor should not match")
        self.assertLessEqual(far, 1.0, "the same gap 55 m past one is within the drift")


class PlaceTests(unittest.TestCase):
    def visits_of(self, *per_visit):
        route = straight_route()
        return [visit(f"visit {n}", findings, route=route)
                for n, findings in enumerate(per_visit, start=1)]

    def test_a_place_in_all_three_visits_is_one_place(self):
        stitched = stitch_visits(self.visits_of(
            [record("a", 8.0, from_anchor=1.0)],
            [record("b", 8.15, from_anchor=1.0)],
            [record("c", 7.9, from_anchor=1.0)]))
        self.assertEqual(len(stitched.places), 1)
        self.assertEqual(stitched.places[0].status, IN_EVERY_VISIT)
        self.assertEqual(list(stitched.places[0].sightings), ["visit 1", "visit 2", "visit 3"])

    def test_a_place_only_in_the_later_visits_appeared(self):
        stitched = stitch_visits(self.visits_of(
            [], [record("b", 8.0, from_anchor=1.0)], [record("c", 8.1, from_anchor=1.0)]))
        self.assertEqual(stitched.places[0].status, APPEARED)

    def test_a_place_that_stops_being_seen_went_away(self):
        stitched = stitch_visits(self.visits_of(
            [record("a", 8.0, from_anchor=1.0)], [record("b", 8.1, from_anchor=1.0)], []))
        self.assertEqual(stitched.places[0].status, WENT_AWAY)

    def test_a_place_with_a_gap_in_the_middle_is_not_called_new_or_gone(self):
        """Seen, missed, seen again is neither appeared nor went away, and saying
        either would be picking one transition and ignoring the other."""
        stitched = stitch_visits(self.visits_of(
            [record("a", 8.0, from_anchor=1.0)], [], [record("c", 8.1, from_anchor=1.0)]))
        self.assertEqual(stitched.places[0].status, INTERMITTENT)

    def test_a_place_the_middle_visit_missed_does_not_split_in_two(self):
        """The reason the series is matched at once rather than visit by visit."""
        stitched = stitch_visits(self.visits_of(
            [record("a", 8.0, from_anchor=1.0)], [],
            [record("c", 8.1, from_anchor=1.0)]))
        self.assertEqual(len(stitched.places), 1)

    def test_two_places_a_long_way_apart_stay_two_places(self):
        stitched = stitch_visits(self.visits_of(
            [record("a", 4.0, from_anchor=1.0), record("b", 14.0, from_anchor=1.0)],
            [record("c", 4.1, from_anchor=1.0), record("d", 13.9, from_anchor=1.0)]))
        self.assertEqual(len(stitched.places), 2)
        self.assertEqual([p.status for p in stitched.places],
                         [IN_EVERY_VISIT, IN_EVERY_VISIT])

    def test_places_are_numbered_along_the_walk(self):
        stitched = stitch_visits(self.visits_of(
            [record("a", 14.0, from_anchor=1.0), record("b", 4.0, from_anchor=1.0)],
            [record("c", 14.1, from_anchor=1.0), record("d", 4.1, from_anchor=1.0)]))
        self.assertEqual([p.place_id for p in stitched.places], ["p01", "p02"])
        self.assertLess(stitched.places[0].address[0], stitched.places[1].address[0])

    def test_two_findings_on_opposite_walls_are_not_the_same_place(self):
        stitched = stitch_visits(self.visits_of(
            [record("a", 8.0, lateral=-1.0, from_anchor=1.0)],
            [record("b", 8.0, lateral=1.0, from_anchor=1.0)]))
        self.assertEqual(len(stitched.places), 2)

    def test_the_slack_a_match_used_is_reported(self):
        stitched = stitch_visits(self.visits_of(
            [record("a", 40.0, from_anchor=30.0)], [record("b", 40.4, from_anchor=30.0)]))
        self.assertEqual(stitched.places[0].status, IN_EVERY_VISIT)
        self.assertGreater(stitched.places[0].slack_m, 1.0)


class UnresolvedTests(unittest.TestCase):
    def visits_of(self, *per_visit):
        route = straight_route()
        return [visit(f"visit {n}", findings, route=route)
                for n, findings in enumerate(per_visit, start=1)]

    def test_two_candidates_in_one_visit_leave_the_place_unresolved(self):
        """Both sit inside the gate, so picking the nearer one would be arbitrary."""
        stitched = stitch_visits(self.visits_of(
            [record("a", 8.0, from_anchor=1.0)],
            [record("b", 8.1, from_anchor=1.0), record("c", 8.3, from_anchor=1.0)]))
        self.assertTrue(any(p.status == UNRESOLVED for p in stitched.places))
        unresolved = next(p for p in stitched.places if p.status == UNRESOLVED)
        self.assertEqual(unresolved.reason, "more than one candidate")
        self.assertTrue(any("visit 2" in note for note in unresolved.notes))

    def test_a_near_miss_is_not_called_gone(self):
        """Just outside the gate is not evidence of absence; it is a question."""
        stitched = stitch_visits(self.visits_of(
            [record("a", 8.0, from_anchor=1.0)], [record("b", 9.0, from_anchor=1.0)]))
        self.assertEqual({p.status for p in stitched.places}, {UNRESOLVED})
        self.assertEqual(stitched.places[0].reason, "a near miss")

    def test_a_near_miss_says_the_distance_and_the_slack_it_had(self):
        stitched = stitch_visits(self.visits_of(
            [record("a", 8.0, from_anchor=1.0)], [record("b", 9.0, from_anchor=1.0)]))
        note = stitched.places[0].notes[0]
        self.assertIn("1.0 m away", note)
        self.assertIn("good to", note)

    def test_a_candidate_several_visits_already_agree_on_is_not_a_rival(self):
        """Otherwise a place that genuinely appeared beside an established one
        would be called unresolved, and the map would hedge where it has an
        answer. The established place's own history is the evidence."""
        established = [record("e1", 8.0, from_anchor=1.0),
                       record("e2", 8.05, from_anchor=1.0),
                       record("e3", 8.1, from_anchor=1.0)]
        stitched = stitch_visits(self.visits_of(
            [established[0]],
            [established[1], record("n2", 9.0, from_anchor=1.0)],
            [established[2], record("n3", 9.05, from_anchor=1.0)]))
        statuses = {p.status for p in stitched.places}
        self.assertEqual(statuses, {IN_EVERY_VISIT, APPEARED})

    def test_an_unresolved_place_is_kept_out_of_the_appeared_count(self):
        stitched = stitch_visits(self.visits_of(
            [record("a", 8.0, from_anchor=1.0)], [record("b", 9.0, from_anchor=1.0)]))
        self.assertEqual(stitched.with_status(APPEARED), [])
        self.assertEqual(stitched.with_status(WENT_AWAY), [])


class RegistrationTests(unittest.TestCase):
    def test_a_visit_on_another_route_is_left_off_the_map_and_named(self):
        visits = [visit("visit 1", [record("a", 8.0)], route=straight_route("tunnel-v1")),
                  visit("visit 2", [record("b", 8.0)], route=straight_route("basement"))]
        stitched = stitch_visits(visits)
        self.assertEqual(stitched.visits, ["visit 1"])
        self.assertIn("visit 2", stitched.excluded)
        self.assertIn("basement", stitched.excluded["visit 2"])

    def test_a_visit_in_other_units_is_left_off_rather_than_converted(self):
        visits = [visit("visit 1", [record("a", 8.0)], route=straight_route()),
                  visit("visit 2", [record("b", 8.0, units="relative")],
                        units="relative", route=straight_route())]
        stitched = stitch_visits(visits)
        self.assertIn("visit 2", stitched.excluded)
        self.assertIn("not comparable", stitched.excluded["visit 2"])

    def test_a_route_of_a_different_length_is_not_the_same_walk(self):
        visits = [visit("visit 1", [record("a", 8.0)], route=straight_route(length=22.0)),
                  visit("visit 2", [record("b", 8.0)], route=straight_route(length=40.0))]
        self.assertIn("visit 2", stitch_visits(visits).excluded)

    def test_a_finding_with_no_address_is_counted_rather_than_dropped(self):
        unaddressed = FindingRecord("x", np.array([0.9, 8.0, 1.8]), 24.0, 21.0,
                                    "celsius", 4, 0.4, None)
        visits = [visit("visit 1", [record("a", 8.0)], route=straight_route()),
                  visit("visit 2", [record("b", 8.0), unaddressed],
                        route=straight_route())]
        stitched = stitch_visits(visits)
        self.assertEqual(stitched.unaddressed, {"visit 2": 1})
        self.assertEqual(len(stitched.places), 1)

    def test_stitching_nothing_is_refused(self):
        with self.assertRaises(ValueError):
            stitch_visits([])


class WrittenOutputTests(unittest.TestCase):
    def stitched(self):
        route = straight_route()
        return stitch_visits([
            visit("visit 1", [record("a", 8.0, from_anchor=1.0)], route=route),
            visit("visit 2", [record("b", 8.1, from_anchor=1.0),
                              record("c", 15.0, from_anchor=2.0)], route=route)])

    def test_the_summary_names_each_visit_and_what_each_made_of_each_place(self):
        text = format_stitch(self.stitched())
        self.assertIn("visit 1", text)
        self.assertIn("visit 2", text)
        self.assertIn(APPEARED, text)
        self.assertIn("places across the series", text)

    def test_the_summary_says_the_differences_are_what_is_comparable(self):
        text = format_stitch(self.stitched())
        self.assertIn("own sensor offset", text)
        self.assertIn("absolute readings are not", text)

    def test_a_visit_left_off_the_map_is_said_so_in_the_summary(self):
        stitched = stitch_visits([
            visit("visit 1", [record("a", 8.0)], route=straight_route("tunnel-v1")),
            visit("visit 2", [record("b", 8.0)], route=straight_route("basement"))])
        self.assertIn("is not on this map", format_stitch(stitched))

    def test_the_folder_holds_a_written_summary_and_a_machine_readable_one(self):
        stitched = self.stitched()
        with tempfile.TemporaryDirectory() as folder:
            written = write_stitch(stitched, Path(folder))
            self.assertTrue(written.exists())
            payload = json.loads((Path(folder) / "places.json").read_text())
            self.assertEqual(payload["visits"], ["visit 1", "visit 2"])
            self.assertEqual(len(payload["places"]), 2)
            self.assertIn("where", payload["places"][0])

    def test_the_map_is_drawn_from_the_addresses_alone(self):
        """No occupancy grid and no recording: a stitch reads run folders."""
        from thermal.viewer import save_stitched_map
        with tempfile.TemporaryDirectory() as folder:
            path = save_stitched_map(self.stitched(), Path(folder) / "stitched-map.png")
            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 10_000)


class SeriesTests(unittest.TestCase):
    """The scored end of it: walk the same route three times and check the matching."""

    @classmethod
    def setUpClass(cls):
        cls.scenes, cls.route, cls.expected = series_scenes(
            visits=3, frames=14, sensor=SensorModel(width=224, height=180),
            depth_width=212, depth_height=120)
        cls.visits = []
        for index, scene in enumerate(cls.scenes, start=1):
            run = run_inspection(scene, route=cls.route)
            cls.visits.append(VisitRecord.from_run(run, f"visit {index}"))
        cls.stitched = stitch_visits(cls.visits)
        cls.score = score_places(cls.stitched, cls.expected, cls.scenes)

    def test_each_visit_carries_its_own_drift_and_its_own_sensor_offset(self):
        seeds = {scene.sensor.seed for scene in self.scenes}
        self.assertEqual(len(seeds), 3)
        self.assertTrue(all(scene.has_drift for scene in self.scenes))

    def test_every_visit_is_addressed_against_the_one_saved_route(self):
        self.assertEqual(self.stitched.visits, ["visit 1", "visit 2", "visit 3"])
        self.assertEqual(self.stitched.excluded, {})

    def test_the_series_injects_one_thing_appearing_and_one_being_repaired(self):
        self.assertEqual(self.expected["new_leak"], APPEARED)
        self.assertEqual(self.expected["bare_lagging_gap"], WENT_AWAY)
        unchanged = [key for key, value in self.expected.items()
                     if value == IN_EVERY_VISIT]
        self.assertTrue(unchanged)

    def test_only_the_real_targets_are_scored_for_a_history(self):
        targets = {s.truth_id for s in self.scenes[0].surfaces
                   if s.truth_id and s.kind == TARGET}
        self.assertTrue(set(self.expected) >= targets)
        self.assertNotIn("light_a", self.expected)
        self.assertNotIn("reflective_panel", self.expected)

    def test_no_injected_region_is_split_across_two_places(self):
        self.assertEqual(self.score["split"], {},
                         "the same thing came out as more than one place")

    def test_the_known_series_is_read_correctly_across_three_walks(self):
        self.assertEqual(self.score["correct"], self.score["of"],
                         f"wrong: {self.score['wrong']}")

    def test_the_thing_that_appeared_is_absent_from_the_first_visit_only(self):
        place = next(p for p in self.stitched.places if p.status == APPEARED)
        self.assertEqual(list(place.sightings), ["visit 2", "visit 3"])

    def test_the_thing_that_was_repaired_is_absent_from_the_last_visit_only(self):
        place = next(p for p in self.stitched.places if p.status == WENT_AWAY)
        self.assertEqual(list(place.sightings), ["visit 1", "visit 2"])

    def test_the_matches_are_made_on_slack_the_anchors_justify(self):
        """Not a sanity check on the output so much as on the gate: if a match
        needed metres of slack on a 21 m route with three anchors, the model
        behind the gate is wrong even when the answer comes out right."""
        matched = [p for p in self.stitched.places if len(p.sightings) > 1]
        self.assertTrue(matched)
        self.assertLess(max(p.slack_m for p in matched), 1.5)

    def test_a_series_needs_at_least_two_visits(self):
        with self.assertRaises(ValueError):
            series_scenes(visits=1)


if __name__ == "__main__":
    unittest.main()
