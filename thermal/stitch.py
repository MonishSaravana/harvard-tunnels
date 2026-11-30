"""Several visits to one route, read as one map.

`repeat` compares two visits. This is the same question asked of a series: four
walks down the same tunnel over a term, where the useful output is a map of
places with a history each, not three separate change reports.

The whole difficulty is deciding when a hot spot in one walk and a hot spot in
another are the same hot spot. The route is walked by hand, so the second walk
is not the first walk: a different line down the corridor, a different gait, a
different accumulation of odometry slip. The same trap can land a metre apart in
two runs, and two different fittings can land closer together than that.

So the tolerance is not a constant. Each finding's address is only as good as
the distance the robot had walked since it last saw an anchor, and that number
is already in the record, so the gate is computed from it. Near a tag it closes
to about half a metre; far from one it opens to whatever the drift justifies,
and the slack used is reported.

Where the gate cannot settle a question the answer is "unresolved", with the
reason, rather than a merge nobody can check. `docs/cross-run-stitching.md` has
the argument in full.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

from .repeat import FindingRecord, VisitRecord, format_delta
from .route import Route

IN_EVERY_VISIT = "in every visit"
APPEARED = "appeared"
WENT_AWAY = "went away"
INTERMITTENT = "intermittent"
UNRESOLVED = "unresolved"

# How well one visit knows where a finding is, along the route. The fixed term
# is the placement scatter: the offset from the robot to the finding is measured
# now by the depth and thermal cameras, so it carries no accumulated error, only
# the noise of the measurement and of the clustering. The per-metre term is the
# slip that builds up between anchors, taken from the drift the synthetic scenes
# inject (2 %/m of wander and a 3 % scale error) and not measured on Spot.
ALONG_BASE_M = 0.35
ALONG_DRIFT_PER_M = 0.03
# Across and height do not accumulate: both come from the offset measured now.
ACROSS_BASE_M = 0.40
HEIGHT_BASE_M = 0.40

# A second candidate this close to the gate, in the same visit, means the pairing
# was a coin toss. One is picked for the map and the place is marked unresolved.
AMBIGUOUS_WITHIN = 1.0
# A visit with no finding for a place, whose nearest finding is further than the
# gate but inside this multiple of it, is a near miss: too far to match, too
# close to call the place gone.
NEAR_MISS_WITHIN = 2.0

# Each synthetic visit gets its own sensor seed, which gives it its own bias and
# its own odometry drift. The step is arbitrary; only that it differs matters.
VISIT_SEED_STEP = 7331


@dataclass(frozen=True)
class Uncertainty:
    """How far a single visit's address could be out, per axis."""

    along_m: float
    across_m: float
    height_m: float

    @classmethod
    def of(cls, record: FindingRecord) -> "Uncertainty":
        address = record.route
        # Without an anchor the whole distance along the walk has drifted, because
        # nothing has reset it since the run started.
        since_anchor = (address.from_anchor_m if address.anchor else address.along_m)
        return cls(ALONG_BASE_M + ALONG_DRIFT_PER_M * abs(float(since_anchor)),
                   ACROSS_BASE_M, HEIGHT_BASE_M)

    def combined(self, other: "Uncertainty") -> "Uncertainty":
        """The allowance for a pair: two independent errors, added in quadrature."""
        return Uncertainty(float(np.hypot(self.along_m, other.along_m)),
                           float(np.hypot(self.across_m, other.across_m)),
                           float(np.hypot(self.height_m, other.height_m)))

    @property
    def widest_m(self) -> float:
        return max(self.along_m, self.across_m, self.height_m)


def _vector(record: FindingRecord) -> np.ndarray:
    address = record.route
    return np.array([address.along_m, address.lateral_m, address.height_m])


def gate_distance(a: FindingRecord, b: FindingRecord) -> tuple[float, Uncertainty]:
    """How far apart two findings are, measured in units of their own uncertainty.

    One means "exactly as far apart as the addresses could be wrong by", so one
    is the gate. Returning the allowance too lets the caller say how many metres
    of slack a match actually used, which is the difference between a pairing
    made at a tag and one made forty metres past it.
    """
    allowance = Uncertainty.of(a).combined(Uncertainty.of(b))
    separation = np.abs(_vector(a) - _vector(b))
    scaled = separation / np.array([allowance.along_m, allowance.across_m,
                                    allowance.height_m])
    return float(np.linalg.norm(scaled)), allowance


@dataclass
class Place:
    """One spot on the route, and what each visit made of it."""

    place_id: str
    sightings: dict[str, FindingRecord]      # visit name -> that visit's finding
    status: str
    reason: str = ""
    notes: list[str] = field(default_factory=list)
    slack_m: float = 0.0                     # widest allowance any match here used

    @property
    def record(self) -> FindingRecord:
        """A representative finding, taken from the latest visit that saw this."""
        return list(self.sightings.values())[-1]

    @property
    def address(self) -> np.ndarray:
        """The consensus address: the median of the visits that saw it.

        A median because one visit whose mask caught the wall behind the pipe
        should not drag the place down the tunnel.
        """
        return np.median(np.array([_vector(r) for r in self.sightings.values()]), axis=0)

    @property
    def suppressed(self) -> bool:
        """Whether any visit's plausibility check set this place aside."""
        return any(not record.reported for record in self.sightings.values())

    def seen_in(self, visits: list[str]) -> list[bool]:
        return [visit in self.sightings for visit in visits]

    def describe(self) -> str:
        address = self.record.route
        return address.describe() if address else "no address"

    def summary(self) -> dict:
        along, across, height = (float(value) for value in self.address)
        return {"place_id": self.place_id, "status": self.status, "reason": self.reason,
                "notes": list(self.notes), "slack_m": round(self.slack_m, 2),
                "suppressed": self.suppressed,
                "along_m": round(along, 2), "lateral_m": round(across, 2),
                "height_m": round(height, 2), "where": self.describe(),
                "visits": {name: record.summary()
                           for name, record in self.sightings.items()}}


@dataclass
class StitchedRoute:
    """Every visit that shares a frame, and the places they add up to."""

    route: Route | None
    units: str
    visits: list[str]
    places: list[Place] = field(default_factory=list)
    # Visits left off the map, and why. A visit that cannot be registered is
    # named rather than bent to fit.
    excluded: dict[str, str] = field(default_factory=dict)
    # Findings with no route address, per visit. They cannot be placed on a map
    # addressed by route, so they are counted here instead of being dropped.
    unaddressed: dict[str, int] = field(default_factory=dict)

    def with_status(self, status: str) -> list[Place]:
        return [place for place in self.places if place.status == status]

    def summary(self) -> dict:
        counts: dict[str, int] = {}
        for place in self.places:
            counts[place.status] = counts.get(place.status, 0) + 1
        return {"route": self.route.name if self.route else None,
                "route_length_m": round(self.route.length_m, 2) if self.route else None,
                "units": self.units, "visits": list(self.visits),
                "excluded_visits": dict(self.excluded),
                "unaddressed_findings": dict(self.unaddressed),
                "counts": counts,
                "places": [place.summary() for place in self.places]}


def _registrable(visits: list[VisitRecord]) -> tuple[list[VisitRecord], dict[str, str],
                                                     Route | None]:
    """Keep the visits that share a frame, and say why the others do not.

    The shared frame is the saved route, so the test is that a visit names the
    same route and measures in the same units. Nothing is reprojected: a visit
    that fails this is left off the map.
    """
    reference = next((visit for visit in visits if visit.route is not None), None)
    route = reference.route if reference else None
    units = visits[0].units if visits else "celsius"
    kept, excluded = [], {}
    for visit in visits:
        if visit.units != units:
            excluded[visit.name] = (f"measured in {visit.units}, and the first visit in "
                                    f"{units}; the two scales are not comparable")
        elif route is not None and visit.route is None:
            excluded[visit.name] = "no route.json, so it shares no frame with the others"
        elif route is not None and visit.route.name != route.name:
            excluded[visit.name] = (f"addressed against route {visit.route.name!r}, not "
                                    f"{route.name!r}")
        elif (route is not None
              and abs(visit.route.length_m - route.length_m) > 1.0):
            excluded[visit.name] = (f"its route is {visit.route.length_m:.1f} m against "
                                    f"{route.length_m:.1f} m; not the same walk")
        else:
            kept.append(visit)
    return kept, excluded, route


def _group(visits: list[VisitRecord]) -> tuple[list[dict[str, FindingRecord]],
                                               dict[str, int], dict[tuple, float]]:
    """Merge findings across visits into groups, nearest pair first.

    Taking the pairs in order of gate distance, and refusing any pair that would
    put two findings from one visit in the same group, is the pairing `compare`
    does, carried across the whole series. Doing it across the series rather than
    visit by visit is what stops a place that the middle visit missed from
    splitting into two.
    """
    addressed: list[tuple[str, FindingRecord]] = []
    unaddressed: dict[str, int] = {}
    for visit in visits:
        for record in visit.findings:
            if record.route is None:
                unaddressed[visit.name] = unaddressed.get(visit.name, 0) + 1
            else:
                addressed.append((visit.name, record))

    groups = [{visit: record} for visit, record in addressed]
    candidates = []
    for i in range(len(addressed)):
        for j in range(i + 1, len(addressed)):
            if addressed[i][0] == addressed[j][0]:
                continue
            distance, allowance = gate_distance(addressed[i][1], addressed[j][1])
            if distance <= 1.0:
                candidates.append((distance, i, j, allowance.widest_m))
    candidates.sort(key=lambda item: item[0])

    owner = list(range(len(groups)))

    def root(index: int) -> int:
        while owner[index] != index:
            owner[index] = owner[owner[index]]
            index = owner[index]
        return index

    slack: dict[int, float] = {}
    for _, i, j, widest in candidates:
        a, b = root(i), root(j)
        if a == b or set(groups[a]) & set(groups[b]):
            continue
        groups[a].update(groups[b])
        owner[b] = a
        slack[a] = max(slack.get(a, 0.0), max(slack.pop(b, 0.0), widest))

    merged, slacks = [], {}
    for index in range(len(groups)):
        if root(index) == index:
            merged.append(groups[index])
            slacks[len(merged) - 1] = slack.get(index, 0.0)
    return merged, unaddressed, slacks


def _status(seen: list[bool]) -> str:
    """Appeared, went away, or neither, from the pattern of visits that saw it."""
    if all(seen):
        return IN_EVERY_VISIT
    first, last = seen.index(True), len(seen) - 1 - seen[::-1].index(True)
    if any(not value for value in seen[first:last + 1]):
        # A gap in the middle: seen, missed, seen again. Calling that new or gone
        # would be picking one of the two transitions and ignoring the other.
        return INTERMITTENT
    if last == len(seen) - 1:
        return APPEARED
    if first == 0:
        return WENT_AWAY
    return INTERMITTENT


def _ambiguity(group: dict[str, FindingRecord], visits: list[VisitRecord],
               settled: set[tuple[str, str]]) -> list[str]:
    """Whether some visit has more than one finding inside this place's gate.

    A finding that already belongs to a place several visits agree on is not a
    rival: it has its own corroborated history, and the story where it is really
    this place instead would have to break that one. Only loose findings count.
    """
    notes = []
    for visit in visits:
        matched = group.get(visit.name)
        rivals = []
        for record in visit.findings:
            if record.route is None or (matched is not None
                                        and record.finding_id == matched.finding_id):
                continue
            reference = matched or next(iter(group.values()))
            distance, allowance = gate_distance(reference, record)
            if distance <= AMBIGUOUS_WITHIN and (visit.name,
                                                  record.finding_id) not in settled:
                rivals.append((record, distance, allowance))
        if rivals and matched is not None:
            closest = min(rivals, key=lambda item: item[1])
            notes.append(f"{visit.name} has a second finding inside the "
                         f"{closest[2].widest_m:.1f} m this address is good for")
        elif rivals:
            # Nothing from this visit was paired here, yet something of its own is
            # within the gate. The pairing refused it, so saying the place is
            # missing from this visit would be overstating what is known.
            closest = min(rivals, key=lambda item: item[1])
            notes.append(f"{visit.name} has a finding inside the gate that was paired "
                         f"elsewhere, so this place's history there is not settled")
    return notes


def _near_misses(group: dict[str, FindingRecord], visits: list[VisitRecord],
                 settled: set[tuple[str, str]]) -> list[str]:
    """Visits whose nearest unsettled finding is just outside the gate.

    Too far to match and too close to call the place gone. This is the honest
    middle of the two runs disagreeing, and it is the case a fixed tolerance
    hides: the answer is the distance and the slack, not a verdict.

    Findings that already sit in a place several visits agree on are passed
    over, for the same reason as in the ambiguity check. Without that, every
    place that genuinely appeared next to a well-established one would be
    called unresolved, and the output would hedge where it has an answer.
    """
    notes = []
    reference = next(iter(group.values()))
    for visit in visits:
        if visit.name in group:
            continue
        nearest = None
        for record in visit.findings:
            if record.route is None or (visit.name, record.finding_id) in settled:
                continue
            distance, allowance = gate_distance(reference, record)
            if nearest is None or distance < nearest[1]:
                nearest = (record, distance, allowance)
        if nearest is None or nearest[1] > NEAR_MISS_WITHIN:
            continue
        gap = float(np.linalg.norm(_vector(reference) - _vector(nearest[0])))
        notes.append(f"{visit.name} has nothing here, but its nearest finding is "
                     f"{gap:.1f} m away and this address is only good to "
                     f"{nearest[2].widest_m:.1f} m")
    return notes


def stitch_visits(visits: list[VisitRecord]) -> StitchedRoute:
    """Read a series of visits to one route as a single map of places.

    Every visit keeps its own outputs; this only reads their findings and their
    addresses. Visits are kept in the order given, which is the order they were
    walked, because appeared and went away are statements about that order.
    """
    if not visits:
        raise ValueError("Stitching needs at least one visit")
    kept, excluded, route = _registrable(visits)
    units = kept[0].units if kept else visits[0].units
    stitched = StitchedRoute(route, units, [visit.name for visit in kept],
                             excluded=excluded)
    if not kept:
        return stitched

    groups, unaddressed, slacks = _group(kept)
    stitched.unaddressed = unaddressed
    # Findings that ended up in a place more than one visit agrees on. They are
    # accounted for, so they do not count against another place's history.
    settled = {(visit, record.finding_id) for group in groups if len(group) > 1
               for visit, record in group.items()}
    ordered = sorted(enumerate(groups),
                     key=lambda item: float(np.median(
                         [_vector(r).item(0) for r in item[1].values()])))
    for number, (index, group) in enumerate(ordered, start=1):
        in_order = {visit.name: group[visit.name] for visit in kept
                    if visit.name in group}
        place = Place(f"p{number:02d}", in_order, "", slack_m=slacks.get(index, 0.0))
        rivals = _ambiguity(group, kept, settled)
        misses = [] if rivals else _near_misses(group, kept, settled)
        if rivals:
            place.status, place.reason, place.notes = (UNRESOLVED,
                                                       "more than one candidate", rivals)
        elif misses:
            place.status, place.reason, place.notes = UNRESOLVED, "a near miss", misses
        else:
            place.status = _status(place.seen_in(stitched.visits))
        stitched.places.append(place)
    return stitched


def load_visits(folders: list[Path]) -> list[VisitRecord]:
    """Read run directories in the order given, which is the order they were walked."""
    return [VisitRecord.load(Path(folder)) for folder in folders]


def _history(place: Place, visits: list[str], units: str) -> str:
    """One visit per column: the peak over background, or a dash where unseen."""
    cells = []
    for visit in visits:
        record = place.sightings.get(visit)
        cells.append(format_delta(record.peak_delta, units) if record else "-")
    return " ".join(f"{cell:>7s}" for cell in cells)


def format_stitch(stitched: StitchedRoute) -> str:
    """The written summary: what is on the map, and what the map will not claim."""
    from .frames import unit_suffix
    suffix = unit_suffix(stitched.units).strip()
    visits = stitched.visits
    lines = []
    if stitched.route is not None:
        lines.append(f"  {len(visits)} visits to {stitched.route.name}, "
                     f"{stitched.route.length_m:.0f} m, "
                     f"{len(stitched.route.anchors)} anchors")
    else:
        lines.append(f"  {len(visits)} visits, with no saved route to address them against")
    lines.append(f"  walked in this order: {', '.join(visits)}")
    for name, why in stitched.excluded.items():
        lines.append(f"  {name} is not on this map: {why}")
    for name, count in stitched.unaddressed.items():
        lines.append(f"  {count} finding(s) in {name} had no route address and are not "
                     f"on the map")

    counts: dict[str, int] = {}
    for place in stitched.places:
        counts[place.status] = counts.get(place.status, 0) + 1
    tally = ", ".join(f"{counts[key]} {key}" for key in
                      (IN_EVERY_VISIT, APPEARED, WENT_AWAY, INTERMITTENT, UNRESOLVED)
                      if key in counts)
    lines.append("")
    lines.append(f"  {len(stitched.places)} places across the series: {tally or 'none'}")

    header = " ".join(f"{name[:7]:>7s}" for name in visits)
    lines += ["", f"  {'':3s} {'status':14s} {'where':54s} {header}"]
    for place in stitched.places:
        mark = "." if place.suppressed else " "
        lines.append(f" {mark}{place.place_id:3s} {place.status:14s} "
                     f"{place.describe():54s} {_history(place, visits, stitched.units)}")

    unresolved = stitched.with_status(UNRESOLVED)
    if unresolved:
        lines += ["", "  what could not be settled:"]
        for place in unresolved:
            lines.append(f"    {place.place_id} at {place.describe()}")
            for note in place.notes:
                lines.append(f"      {note}")
    set_aside = [p for p in stitched.places if p.suppressed]
    if set_aside:
        lines.append(f"\n  {len(set_aside)} place(s) marked with a dot were set aside by "
                     f"the plausibility check in at least one visit.")
    lines.append(f"\n  figures are {suffix} above each frame's own background, which is what "
                 f"makes visits comparable:")
    lines.append("  each visit carries its own sensor offset, so absolute readings are not.")
    lines.append("  a place is matched when the two addresses are closer than the drift "
                 "since their last")
    lines.append("  anchor allows them to be out by; where that cannot decide, it says so "
                 "instead of merging.")
    return "\n".join(lines)


def write_stitch(stitched: StitchedRoute, output: Path) -> Path:
    """The written summary and the machine-readable form, beside the runs."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "places.json").write_text(json.dumps(stitched.summary(), indent=2) + "\n")
    text = ["# Repeat visits to one route", "",
            f"{len(stitched.visits)} visits, read as one map. Each run keeps its own "
            f"findings, report and recording; this reads their addresses and says what "
            f"is in all of them, what appeared, what went away, and what could not be "
            f"matched.", "", "```", format_stitch(stitched), "```", ""]
    (output / "places.md").write_text("\n".join(text))
    return output / "places.md"


def series_scenes(visits: int = 3, frames: int = 30, seed: int = 20261123,
                  **scene_options):
    """A series of walks down the same tunnel, with the changes known.

    One thing appears partway through the series and stays, and one thing is
    repaired before the last visit. Every visit gets its own sensor seed, so it
    carries its own bias and its own odometry drift: nothing is held constant
    between visits that would not be held constant a fortnight later.

    Returns the scenes, the route they are all addressed against, and what each
    injected region should come out as.
    """
    from dataclasses import replace
    from .repeat import _changed_surfaces
    from .scene import TARGET, TunnelScene
    from .sensor import SensorModel

    if visits < 2:
        raise ValueError("A series needs at least two visits")
    options = dict(frames=frames, render_rgbd=True, odometry_drift_m_per_m=0.02,
                   odometry_yaw_drift_deg_per_m=0.4, odometry_scale_error=-0.03)
    options.update(scene_options)
    sensor = options.pop("sensor", SensorModel())
    base = TunnelScene(sensor=replace(sensor, seed=seed), **options)

    scenes = [base]
    for index in range(1, visits):
        surfaces = base.surfaces
        # The leak opens up on the second visit and is still there on every one
        # after it; the bare lagging is re-lagged in time for the last visit.
        surfaces = _changed_surfaces(surfaces, "new_leak")
        if index == visits - 1:
            surfaces = _changed_surfaces(surfaces, "repaired")
        scenes.append(TunnelScene(sensor=replace(sensor, seed=seed + VISIT_SEED_STEP * index),
                                  surfaces=surfaces, **options))

    expected = {surface.truth_id: IN_EVERY_VISIT for surface in base.surfaces
                if surface.truth_id and surface.kind == TARGET}
    expected["new_leak"] = APPEARED
    expected["bare_lagging_gap"] = WENT_AWAY
    return scenes, base.true_route(), expected


def score_places(stitched: StitchedRoute, expected: dict[str, str], scenes) -> dict:
    """Score the stitched map against the changes that were injected.

    A place is matched to an injected region the same way the visits were
    matched to each other: by route address. Two failures matter beyond getting
    a status wrong, and neither shows up in a per-status count, so both are
    counted here. A region that ended up as two places was split by the
    matching, and a place holding two regions merged them.
    """
    from .repeat import MATCH_GATE_M
    from .scene import TARGET

    surfaces: dict[str, object] = {}
    for scene in reversed(scenes):
        for surface in scene.surfaces:
            if surface.truth_id:
                surfaces.setdefault(surface.truth_id, surface)
    route = scenes[-1].true_route()
    truth = {key: route.locate(surface.center_m) for key, surface in surfaces.items()}

    claimed: dict[str, list[str]] = {}
    statuses: dict[str, str] = {}
    set_aside: dict[str, bool] = {}
    unmatched: list[str] = []
    for place in stitched.places:
        best, best_distance = None, np.inf
        for truth_id, position in truth.items():
            distance = float(np.linalg.norm(
                place.address - np.array([position.along_m, position.lateral_m,
                                          position.height_m])))
            if distance < best_distance:
                best, best_distance = truth_id, distance
        if best is None or best_distance > MATCH_GATE_M:
            unmatched.append(place.place_id)
            continue
        claimed.setdefault(best, []).append(place.place_id)
        statuses[best] = place.status
        set_aside[best] = place.suppressed

    split = {key: places for key, places in claimed.items() if len(places) > 1}
    correct = sum(1 for key, status in expected.items()
                  if statuses.get(key) == status and len(claimed.get(key, [])) == 1
                  and not set_aside.get(key, False))
    wrong = {key: {"expected": status,
                   "reported": ("split across " + ", ".join(split[key]) if key in split
                                else "set aside" if set_aside.get(key, False)
                                else statuses.get(key, "not on the map"))}
             for key, status in expected.items()
             if statuses.get(key) != status or len(claimed.get(key, [])) != 1
             or set_aside.get(key, False)}

    distractors = {}
    for truth_id, surface in surfaces.items():
        if truth_id in expected or getattr(surface, "kind", None) == TARGET:
            continue
        if truth_id not in statuses:
            distractors[truth_id] = "not on the map"
        elif set_aside.get(truth_id, False):
            distractors[truth_id] = "set aside"
        else:
            distractors[truth_id] = f"on the map as {statuses[truth_id]}"
    false_positives = sum(1 for verdict in distractors.values()
                          if verdict.startswith("on the map"))
    return {"expected": expected, "reported": statuses, "correct": correct,
            "of": len(expected), "wrong": wrong, "split": split,
            "unmatched_places": unmatched, "distractors": distractors,
            "false_positives": false_positives}
