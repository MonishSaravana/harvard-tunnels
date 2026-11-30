"""The same route twice, and what changed between them.

This is the argument for sending a robot at all. A person walking the tunnel
compares what they see against memory. A robot compares it against a recording,
and the comparison is the product: "the trap at junction B is 18 C hotter than
it was a fortnight ago" is a work order, where "the trap at junction B is warm"
is not.

Two runs are aligned by route address, not by matching point clouds. Each run
carries its own odometry drift, and its own anchors remove most of it, so two
visits land on the same scale without either one having to be right in world
coordinates. Delta-T is what makes the comparison meaningful: each run has its
own sensor bias somewhere inside the published +/-5 C, so absolute readings are
not comparable between visits, while a difference above the local background is.

Scenario pairs are generated with the change known, so the classifier can be
scored instead of demonstrated.
"""

from dataclasses import dataclass, field, replace
import json
from pathlib import Path

import numpy as np

from scope.synthetic import Box

from .route import Route, RoutePosition
from .scene import TARGET, Surface, TunnelScene, _pipe_run

SCENARIOS = ("unchanged", "new_leak", "repaired", "grown", "shrunk")
NEW, GONE, GROWN, SHRUNK, UNCHANGED = "new", "gone", "grown", "shrunk", "unchanged"
MATCH_GATE_M = 0.8

# How much the difference above background has to move between visits to count
# as a change. The number depends on the units the visits were measured in, the
# same way the detector's own threshold does, and for the same reason: five is
# a sensible number of degrees and a nonsensical fraction.
CHANGE_CELSIUS = 5.0
# A colourised run's delta is a 0-1 fraction of that frame's own span, not a
# temperature. 0.33 is the same share of the detector's relative threshold
# (0.40) that 5 C is of its 6 C one, so a move that counts as a change here is
# about as large as a move that would have been a detection on its own. It is
# coarse on purpose: the degraded path gives an ordering, not a measurement,
# and two visits normalise their frames separately.
CHANGE_RELATIVE = 0.33



def change_threshold_for(units: str) -> float:
    """The change threshold in the units the visits were actually measured in."""
    from .frames import CELSIUS, RELATIVE
    if units == CELSIUS:
        return CHANGE_CELSIUS
    if units == RELATIVE:
        return CHANGE_RELATIVE
    raise ValueError(f"Unknown thermal units {units!r}")


def format_delta(value: float, units: str) -> str:
    """A difference written with enough digits to mean something in its units."""
    from .frames import RELATIVE
    return f"{value:+.2f}" if units == RELATIVE else f"{value:+.0f}"



@dataclass
class FindingRecord:
    """What is kept about a finding so a later visit can be compared to it."""

    finding_id: str
    position_m: np.ndarray
    peak_delta: float
    median_delta: float
    units: str
    sightings: int
    extent_m: float
    route: RoutePosition | None = None
    # Carried across visits because set aside is not deleted, and because a
    # thing that was set aside and then changed is worth a second look. It is
    # kept out of the headline count instead of out of the record.
    suppressed: str | None = None
    suppressed_note: str = ""
    suppressed_short: str = ""


    @property
    def reported(self) -> bool:
        return self.suppressed is None

    @property
    def route_vector(self) -> np.ndarray | None:

        if self.route is None:
            return None
        return np.array([self.route.along_m, self.route.lateral_m, self.route.height_m])

    def summary(self) -> dict:
        return {"finding_id": self.finding_id, "position_m": list(map(float, self.position_m)),
                "peak_delta": self.peak_delta, "median_delta": self.median_delta,
                "units": self.units, "sightings": self.sightings, "extent_m": self.extent_m,
                "suppressed": self.suppressed, "suppressed_note": self.suppressed_note,
                "suppressed_short": self.suppressed_short,

                "route": self.route.summary() if self.route else None}



@dataclass
class VisitRecord:
    """One visit, reduced to what a comparison needs."""

    name: str
    units: str
    findings: list[FindingRecord] = field(default_factory=list)
    route: Route | None = None

    @classmethod
    def from_run(cls, run, name: str | None = None) -> "VisitRecord":
        record = cls(name or run.scene_name, run.units, [], run.route)
        for finding in run.findings:
            extent = float(np.linalg.norm(finding.extent_high - finding.extent_low))
            record.findings.append(FindingRecord(
                finding.finding_id, finding.position.copy(), finding.peak_delta,
                finding.median_delta, finding.units, finding.sightings, extent,
                run.finding_routes.get(finding.finding_id),
                finding.suppressed, finding.suppressed_note, finding.suppressed_short))


        return record

    @classmethod
    def load(cls, folder: Path) -> "VisitRecord":
        """Read a visit back from the findings.json a run wrote."""
        folder = Path(folder)
        data = json.loads((folder / "findings.json").read_text())
        route = Route.load(folder / "route.json") if (folder / "route.json").exists() else None
        addresses = data.get("run", {}).get("finding_routes", {})
        findings = []
        for item in data["findings"]:
            address = addresses.get(item["finding_id"])
            findings.append(FindingRecord(
                item["finding_id"], np.asarray(item["position_m"], dtype=float),
                item["peak_delta"], item["median_delta"], item["units"], item["sightings"],
                float(np.linalg.norm(np.asarray(item["extent_high_m"])
                                     - np.asarray(item["extent_low_m"]))),
                RoutePosition(address["along_m"], address["lateral_m"], address["height_m"],
                              address.get("anchor"), address.get("from_anchor_m", 0.0))
                if address else None,
                item.get("suppressed"), item.get("suppressed_note", ""),
                item.get("suppressed_short", "")))


        return cls(folder.name, data.get("run", {}).get("units", "celsius"), findings, route)

    def summary(self) -> dict:
        return {"name": self.name, "units": self.units,
                "findings": [f.summary() for f in self.findings]}


@dataclass
class Change:
    kind: str
    before: FindingRecord | None
    after: FindingRecord | None
    delta_change: float
    separation_m: float
    description: str

    @property
    def record(self) -> FindingRecord:
        return self.after or self.before

    @property
    def suppressed(self) -> bool:
        """Whether this place was set aside by the plausibility check in either visit."""
        return any(record is not None and not record.reported
                   for record in (self.before, self.after))


    def summary(self) -> dict:
        return {"kind": self.kind, "delta_change": self.delta_change,
                "separation_m": self.separation_m, "description": self.description,
                "suppressed": self.suppressed,

                "before": self.before.summary() if self.before else None,
                "after": self.after.summary() if self.after else None}


def _separation(a: FindingRecord, b: FindingRecord) -> float:
    """How far apart two findings are, in route terms when both have an address."""
    first, second = a.route_vector, b.route_vector
    if first is None or second is None:
        return float(np.linalg.norm(a.position_m - b.position_m))
    return float(np.linalg.norm(first - second))


def compare_visits(before: VisitRecord, after: VisitRecord, *, gate_m: float = MATCH_GATE_M,
                   change_threshold: float | None = None) -> list[Change]:
    """Pair findings between two visits and say what happened to each.

    The threshold comes from the visits' own units unless a caller names one.
    A fixed Celsius number applied to a colourised run can never be reached, so
    everything would read as unchanged and the degraded mode would silently
    stop detecting change at all.
    """
    if before.units != after.units:
        raise ValueError("Two visits in different units cannot be compared")
    units = after.units
    if change_threshold is None:
        change_threshold = change_threshold_for(units)

    pairs: list[tuple[float, FindingRecord, FindingRecord]] = []
    for new in after.findings:
        for old in before.findings:
            separation = _separation(old, new)
            if separation <= gate_m:
                pairs.append((separation, old, new))
    pairs.sort(key=lambda item: item[0])
    matched_before, matched_after = {}, {}
    for separation, old, new in pairs:
        if old.finding_id in matched_before or new.finding_id in matched_after:
            continue
        matched_before[old.finding_id] = (new, separation)
        matched_after[new.finding_id] = (old, separation)

    changes: list[Change] = []
    for new in after.findings:
        pair = matched_after.get(new.finding_id)
        if pair is None:
            changes.append(Change(NEW, None, new, new.peak_delta, float("nan"),
                                  f"new since the last visit, "
                                  f"{format_delta(new.peak_delta, units)} "
                                  f"over its surroundings"))
            continue
        old, separation = pair
        move = new.peak_delta - old.peak_delta
        if move >= change_threshold:
            kind, text = GROWN, f"{format_delta(move, units)} hotter than last visit"
        elif move <= -change_threshold:
            kind, text = SHRUNK, f"{format_delta(move, units)} cooler than last visit"
        else:
            kind, text = UNCHANGED, (f"within {format_delta(change_threshold, units).lstrip('+')}"
                                     f" of last visit")

        changes.append(Change(kind, old, new, move, separation, text))
    for old in before.findings:
        if old.finding_id not in matched_before:
            changes.append(Change(GONE, old, None, -old.peak_delta, float("nan"),
                                  "was here last visit, not found this time"))
    changes.sort(key=lambda change: (change.record.route.along_m
                                     if change.record.route else change.record.position_m[1]))
    return changes


def format_changes(changes: list[Change], units: str) -> str:
    from .frames import unit_suffix
    suffix = unit_suffix(units).strip()
    reported = [change for change in changes if not change.suppressed]
    set_aside = [change for change in changes if change.suppressed]
    counts: dict[str, int] = {}
    for change in reported:
        counts[change.kind] = counts.get(change.kind, 0) + 1
    tally = ", ".join(f"{count} {kind}" for kind, count in sorted(counts.items()))
    lines = [f"  {len(reported)} places compared: {tally}"]
    if set_aside:
        # Marked, not hidden. The same two ceiling lights the inspect report
        # sets aside should not quietly become ordinary rows here.
        lines.append(f"  {len(set_aside)} more were set aside by the plausibility check, "
                     f"marked with a dot below and left out of the count above.")
    lines += ["", f"  {'what':10s} {'where':62s} {'was':>8s} {'now':>8s}  note"]
    for change in changes:
        record = change.record
        where = record.route.describe() if record.route else \
            f"{record.position_m[1]:.1f} m along"
        was = format_delta(change.before.peak_delta, units) if change.before else "-"
        now = format_delta(change.after.peak_delta, units) if change.after else "-"
        mark = "." if change.suppressed else " "
        note = change.description
        if change.suppressed:
            # The short form, because this is a table. The full reason stays in
            # the findings record and in the written report.
            reason = next((r.suppressed_short or r.suppressed_note
                           for r in (change.after, change.before)
                           if r is not None and (r.suppressed_short or r.suppressed_note)),
                          "set aside")
            note = f"{note} (set aside: {reason})"
        lines.append(f" {mark}{change.kind:10s} {where:62s} {was:>8s} {now:>8s}  {note}")



    lines.append(f"\n  differences are in {suffix} above each frame's own background, which is "
                 f"what makes two visits comparable:")
    lines.append("  each visit has its own sensor offset, so absolute readings are not.")
    return "\n".join(lines)


def scenario_scenes(name: str, frames: int = 30, seed: int = 20261123,
                    **scene_options) -> tuple[TunnelScene, TunnelScene, dict[str, str]]:
    """Two visits to the same tunnel, with a known change between them.

    The second visit gets a different sensor seed, so it carries a different
    bias and a different odometry drift. Nothing is held constant that would not
    be held constant a fortnight later.
    """
    if name not in SCENARIOS:
        raise ValueError(f"Unknown repeat scenario {name!r}")
    from .sensor import SensorModel
    options = dict(frames=frames, render_rgbd=True, odometry_drift_m_per_m=0.02,
                   odometry_yaw_drift_deg_per_m=0.4, odometry_scale_error=-0.03)
    options.update(scene_options)
    sensor = options.pop("sensor", SensorModel())
    before = TunnelScene(sensor=replace(sensor, seed=seed), **options)
    after = TunnelScene(sensor=replace(sensor, seed=seed + 7331), **options)
    after.surfaces = _changed_surfaces(before.surfaces, name)
    after.boxes = tuple(surface.box for surface in after.surfaces)
    # Only the real targets are scored for change. The decoys and the mirror
    # carry truth ids too, but expecting them to be reported as "unchanged"
    # would pay the system for every false positive it keeps and fine it for
    # every one it sets aside. They are counted separately, as what they are.
    expected = {truth_id: UNCHANGED for truth_id in
                (s.truth_id for s in before.surfaces if s.truth_id and s.kind == TARGET)}

    if name == "new_leak":
        expected["new_leak"] = NEW
    elif name == "repaired":
        expected["bare_lagging_gap"] = GONE
    elif name == "grown":
        expected["failed_trap"] = GROWN
    elif name == "shrunk":
        expected["failed_trap"] = SHRUNK
    return before, after, expected


def _changed_surfaces(surfaces: tuple[Surface, ...], name: str) -> tuple[Surface, ...]:
    if name == "unchanged":
        return surfaces
    changed = []
    for surface in surfaces:
        if name == "repaired" and surface.truth_id == "bare_lagging_gap":
            # The lagging was put back: the gap is ordinary pipe again.
            changed.append(Surface(
                Box("steam main relagged", (-0.95, 6.00, 1.75), (-0.75, 6.70, 1.95),
                    (205, 201, 192)), 41.5, 0.95,
                note="the gap from the last visit, re-lagged"))
            continue
        if surface.truth_id == "failed_trap" and name in (GROWN, SHRUNK, "grown", "shrunk"):
            changed.append(replace(surface, temperature_c=98.0 if name == "grown" else 58.0))
            continue
        changed.append(surface)
    if name == "new_leak":
        # The lagging has to be opened for the bare pipe to be visible at all:
        # a bare section inside the jacket is hidden by the jacket.
        changed = [s for s in changed if not s.box.name.startswith("steam main")]
        for box in _pipe_run("steam main", -0.95, -0.75, 1.75, 1.95, (205, 201, 192), 41.5,
                             ((6.00, 6.70), (11.10, 11.70))):
            changed.append(Surface(box, 41.5, 0.95))
        changed.append(Surface(
            Box("new lagging failure", (-0.93, 11.12, 1.77), (-0.77, 11.68, 1.93),
                (212, 120, 70)), 92.0, 0.38, tracks_ambient=False, kind=TARGET,
            truth_id="new_leak", note="appeared between the two visits"))
    return tuple(changed)


def score_changes(changes: list[Change], expected: dict[str, str], before: TunnelScene,
                  after: TunnelScene) -> dict:
    """Score the change report against what was injected.

    A change is matched to an injected region by route distance, the same way
    the two visits were matched to each other.

    `expected` covers the targets, and that is the number the headline quotes.
    The decoys and the mirror are scored on a different question, because the
    right answer for them is not a change classification at all: a decoy that
    the plausibility check set aside is handled correctly, and one that comes
    through as an ordinary row is a false positive. Folding them into the same
    count would make suppressing a known distractor look like a mistake.
    """

    surfaces = {s.truth_id: s for s in after.surfaces if s.truth_id}
    surfaces |= {s.truth_id: s for s in before.surfaces if s.truth_id
                 and s.truth_id not in surfaces}
    route = after.true_route()
    truth_positions = {key: route.locate(s.center_m) for key, s in surfaces.items()}
    reported: dict[str, str] = {}
    set_aside: dict[str, bool] = {}
    unmatched: list[str] = []
    for change in changes:
        record = change.record
        vector = record.route_vector
        if vector is None:
            unmatched.append(change.kind)
            continue
        best, best_distance = None, np.inf
        for truth_id, position in truth_positions.items():
            distance = float(np.linalg.norm(
                vector - np.array([position.along_m, position.lateral_m, position.height_m])))
            if distance < best_distance:
                best, best_distance = truth_id, distance
        if best is None or best_distance > MATCH_GATE_M:
            unmatched.append(change.kind)
            continue
        reported[best] = change.kind
        set_aside[best] = change.suppressed
    # A target is scored on its change classification, and only when it was
    # reported: a target the plausibility check set aside is a recall failure,
    # not a correct answer, so it counts as wrong either way.
    correct = sum(1 for key, kind in expected.items()
                  if reported.get(key) == kind and not set_aside.get(key, False))
    wrong = {key: {"expected": kind,
                   "reported": ("set aside" if set_aside.get(key, False)
                                else reported.get(key, "not reported"))}
             for key, kind in expected.items()
             if reported.get(key) != kind or set_aside.get(key, False)}

    distractors: dict[str, str] = {}
    for truth_id, surface in surfaces.items():
        if truth_id in expected or surface.kind == TARGET:
            continue
        if truth_id not in reported:
            distractors[truth_id] = "not reported"
        elif set_aside.get(truth_id, False):
            distractors[truth_id] = "set aside"
        else:
            distractors[truth_id] = f"reported as {reported[truth_id]}"
    false_positives = sum(1 for verdict in distractors.values()
                          if verdict.startswith("reported"))
    return {"expected": expected, "reported": reported, "correct": correct,
            "of": len(expected), "wrong": wrong, "unmatched_changes": unmatched,
            "distractors": distractors, "false_positives": false_positives,
            "distractors_handled": len(distractors) - false_positives}

