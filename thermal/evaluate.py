"""Score a detector against the injected truth of a synthetic run.

What is counted, and why it is counted that way:

- A truth region is visible in a frame when enough of its pixels are the nearest
  surface along the ray. A target that is behind a pipe, or past the end of the
  corridor, is not counted against recall. Occlusion is a property of the walk,
  not of the detector, so the per-target table reports frames visible beside
  frames detected and they can be read apart.
- A detection matches a truth region when the overlap is at least a third of
  either one. A small hot core inside a large region counts, and so does one
  blob spanning a target and the pipe it sits on, which is what actually comes
  out of connected components.
- Precision counts a detection on the reflective panel or on a light fixture as
  wrong, because reporting either as a finding wastes a steamfitter's walk. Both
  are also broken out on their own, since the two failures have different
  remedies: the panel needs a second view, the fixture needs an exclusion.

The decoy is genuinely warm. A thermographer would see it too. It is scored as a
false positive because this application is meant to produce work orders, not
pictures, and that is the honest bar.
"""

from dataclasses import dataclass, field

import numpy as np

from .detect import DetectorConfig, FrameDetections, detect_absolute, detect_hot_regions
from .frames import InspectionFrame, unit_suffix
from .scene import DECOY, MIRROR, TARGET, TunnelScene

MATCH_FRACTION = 1.0 / 3.0
MIN_VISIBLE_PX = 40


@dataclass
class TargetScore:
    truth_id: str
    kind: str
    frames_visible: int = 0
    frames_detected: int = 0
    peak_deltas: list[float] = field(default_factory=list)
    distances_m: list[float] = field(default_factory=list)

    @property
    def recall(self) -> float:
        return self.frames_detected / self.frames_visible if self.frames_visible else float("nan")


@dataclass
class RunScore:
    name: str
    units: str
    frames: int
    targets: dict[str, TargetScore]
    detections: int = 0
    on_target: int = 0
    on_mirror: int = 0
    on_decoy: int = 0
    unmatched: int = 0
    frames_with_mirror: int = 0
    frames_with_decoy: int = 0
    target_frames_visible: int = 0
    target_frames_detected: int = 0
    ambient: list[float] = field(default_factory=list)
    ambient_truth: list[float] = field(default_factory=list)
    offsets: list[float] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.on_target / self.detections if self.detections else float("nan")

    @property
    def recall(self) -> float:
        return (self.target_frames_detected / self.target_frames_visible
                if self.target_frames_visible else float("nan"))

    def summary(self) -> dict:
        return {
            "name": self.name, "units": self.units, "frames": self.frames,
            "precision": self.precision, "recall": self.recall,
            "detections": self.detections, "on_target": self.on_target,
            "on_mirror": self.on_mirror, "on_decoy": self.on_decoy,
            "unmatched": self.unmatched,
            "target_frames_visible": self.target_frames_visible,
            "target_frames_detected": self.target_frames_detected,
            "targets": {key: {"frames_visible": t.frames_visible,
                              "frames_detected": t.frames_detected,
                              "recall": t.recall,
                              "median_peak_delta": float(np.median(t.peak_deltas))
                              if t.peak_deltas else None,
                              "median_distance_m": float(np.median(t.distances_m))
                              if t.distances_m else None}
                        for key, t in self.targets.items()},
        }


def _truth_masks(frame: InspectionFrame, scene: TunnelScene, min_visible_px: int
                 ) -> dict[str, np.ndarray]:
    ids = frame.surface_ids
    if ids is None:
        raise ValueError(f"{frame.frame_id}: scoring needs a synthetic frame with truth ids")
    present = {}
    for index, surface in enumerate(scene.surfaces):
        if surface.truth_id is None:
            continue
        mask = ids == index
        if int(mask.sum()) >= min_visible_px:
            present[surface.truth_id] = mask
    return present


def _match(region_mask: np.ndarray, truth: dict[str, np.ndarray]) -> str | None:
    best, best_score = None, 0.0
    area = float(region_mask.sum())
    for truth_id, mask in truth.items():
        overlap = float(np.logical_and(region_mask, mask).sum())
        if overlap <= 0:
            continue
        score = max(overlap / area, overlap / float(mask.sum()))
        if score > best_score:
            best, best_score = truth_id, score
    return best if best_score >= MATCH_FRACTION else None


def score_run(scene: TunnelScene, detections: str = "delta",
              config: DetectorConfig = DetectorConfig(),
              absolute_threshold_c: float | None = None,
              min_visible_px: int = MIN_VISIBLE_PX,
              collect: list[FrameDetections] | None = None,
              frames: list[InspectionFrame] | None = None) -> RunScore:
    """Walk the scene once, detect, and score against the injected truth.

    frames lets a caller render once and score several detector settings against
    the same run, which is what the threshold sweep needs.
    """
    kinds = {s.truth_id: s.kind for s in scene.surfaces if s.truth_id}
    centres = {s.truth_id: s.center_m for s in scene.surfaces if s.truth_id}
    pixels = scene.sensor.width * scene.sensor.height
    min_visible = max(8, int(round(min_visible_px * min(1.0, pixels / (640 * 512)))))
    score = RunScore(f"{scene.name}/{detections}", "", len(scene),
                     {key: TargetScore(key, kind) for key, kind in kinds.items()})
    for frame in (scene if frames is None else frames):
        if detections == "delta":
            found = detect_hot_regions(frame.thermal, config)
        elif detections == "absolute":
            if absolute_threshold_c is None:
                raise ValueError("The absolute baseline needs a threshold")
            found = detect_absolute(frame.thermal, absolute_threshold_c, config)
        else:
            raise ValueError(f"Unknown detector {detections!r}")
        if collect is not None:
            collect.append(found)
        score.units = found.units
        score.ambient.append(found.ambient)
        if frame.truth:
            score.ambient_truth.append(frame.truth["ambient_c"])
            score.offsets.append(frame.truth["sensor_offset_c"])
        truth = _truth_masks(frame, scene, min_visible)
        camera = frame.thermal.T_world_camera[:3, 3]
        for truth_id in truth:
            target = score.targets[truth_id]
            target.frames_visible += 1
            target.distances_m.append(float(np.linalg.norm(centres[truth_id] - camera)))
        matched_this_frame: set[str] = set()
        mirror_here = decoy_here = False
        for region in found.regions:
            score.detections += 1
            truth_id = _match(region.mask, truth)
            kind = kinds.get(truth_id)
            if truth_id is not None:
                target = score.targets[truth_id]
                target.peak_deltas.append(region.peak_delta)
                if truth_id not in matched_this_frame:
                    matched_this_frame.add(truth_id)
                    target.frames_detected += 1
            if kind == TARGET:
                score.on_target += 1
            elif kind == MIRROR:
                score.on_mirror += 1
                mirror_here = True
            elif kind == DECOY:
                score.on_decoy += 1
                decoy_here = True
            else:
                score.unmatched += 1
        score.frames_with_mirror += int(mirror_here)
        score.frames_with_decoy += int(decoy_here)
        score.target_frames_visible += sum(1 for key in truth if kinds[key] == TARGET)
        score.target_frames_detected += sum(1 for key in matched_this_frame
                                            if kinds[key] == TARGET)
    return score


def format_score(score: RunScore, scene: TunnelScene) -> str:
    suffix = unit_suffix(score.units).strip()
    lines = [f"{score.name}: {score.frames} frames, units {score.units}",
             f"  recall     {score.recall:.2f}  "
             f"({score.target_frames_detected}/{score.target_frames_visible} "
             f"target sightings reported)",
             f"  precision  {score.precision:.2f}  "
             f"({score.on_target}/{score.detections} detections were on a real target)",
             f"  reflective panel  {score.on_mirror:4d} detections in "
             f"{score.frames_with_mirror} frames",
             f"  light fixtures    {score.on_decoy:4d} detections in "
             f"{score.frames_with_decoy} frames",
             f"  nothing injected  {score.unmatched:4d} detections",
             "",
             f"  {'target':18s} {'kind':7s} {'visible':>7s} {'found':>6s} {'recall':>7s} "
             f"{'median peak':>12s} {'median range':>13s}"]
    for key, target in score.targets.items():
        peak = f"{np.median(target.peak_deltas):+.1f} {suffix}" if target.peak_deltas else "-"
        distance = f"{np.median(target.distances_m):.1f} m" if target.distances_m else "-"
        recall = f"{target.recall:.2f}" if target.frames_visible else "-"
        lines.append(f"  {key:18s} {target.kind:7s} {target.frames_visible:7d} "
                     f"{target.frames_detected:6d} {recall:>7s} {peak:>12s} {distance:>13s}")
    if score.ambient:
        ambient = np.array(score.ambient)
        lines += ["", f"  ambient along the route (frame median of the raw reading): "
                      f"{ambient.min():.1f} to {ambient.max():.1f} {suffix}"]
        if score.ambient_truth and score.units == "celsius":
            truth = np.array(score.ambient_truth)
            offsets = np.array(score.offsets)
            lines.append(f"  the sensor's common-mode offset ran {offsets.min():+.1f} to "
                         f"{offsets.max():+.1f} C, so that reading carries the same error; "
                         f"the detector's deltas do not")
            lines.append(f"  true local ambient at the robot ran {truth.min():.1f} to "
                         f"{truth.max():.1f} C, which a frame median does not measure anyway: "
                         f"the camera sees surfaces, not air")
    return "\n".join(lines)


def threshold_sweep(scene: TunnelScene, thresholds: tuple[float, ...],
                    config: DetectorConfig = DetectorConfig(),
                    frames: list[InspectionFrame] | None = None
                    ) -> list[tuple[float, RunScore]]:
    """Where the one tuning knob sits. Pass rendered frames to avoid re-rendering."""
    from dataclasses import replace
    results = []
    for threshold in thresholds:
        tuned = replace(config, delta_celsius=threshold, delta_relative=threshold)
        results.append((threshold, score_run(scene, "delta", tuned, frames=frames)))
    return results


def format_sweep(results: list[tuple[float, RunScore]], units: str) -> str:
    suffix = unit_suffix(units).strip()
    places = 1 if units == "celsius" else 2
    lines = [f"  {'threshold':>9s} {'recall':>7s} {'precision':>10s} {'panel':>6s} "
             f"{'lights':>7s} {'other':>6s}"]
    for threshold, score in results:
        lines.append(f"  {threshold:7.{places}f} {suffix:<3s} {score.recall:7.2f} "
                     f"{score.precision:10.2f} {score.on_mirror:6d} {score.on_decoy:7d} "
                     f"{score.unmatched:6d}")
    return "\n".join(lines)


def point_box_distance(point: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
    """Distance from a point to an axis-aligned box; zero inside it."""
    outside = np.maximum(np.maximum(np.asarray(low) - point, point - np.asarray(high)), 0.0)
    return float(np.linalg.norm(outside))


@dataclass
class FindingMatch:
    finding_id: str
    truth_id: str | None
    kind: str
    position_m: list[float]
    sightings: int
    error_to_box_m: float
    error_to_centre_m: float
    sigma_m: float
    peak_delta: float
    height_m: float
    viewpoint_spread_m: float
    suppressed: str | None = None
    suppressed_note: str = ""

    @property
    def reported(self) -> bool:
        return self.suppressed is None


@dataclass
class FindingScore:
    """Places found, against places injected.

    The headline number here is not the same as the detector's. The detector is
    scored on sightings, one per frame; this is scored on places, after repeated
    sightings of the same spot have been clustered. A light fixture seen twenty
    times is twenty wrong sightings and one wrong pin, and the pin is what a
    person would actually be handed.
    """

    matches: list[FindingMatch] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)
    frame_detections: int = 0
    unplaced: int = 0
    units: str = "celsius"
    injected_targets: int = 0
    height_band: str = ""

    def _subset(self, reported_only: bool) -> list[FindingMatch]:
        return [m for m in self.matches if m.reported or not reported_only]

    @property
    def on_target(self) -> list[FindingMatch]:
        return [m for m in self.matches if m.kind == TARGET]

    @property
    def distractors(self) -> list[FindingMatch]:
        return [m for m in self.matches if m.kind in (MIRROR, DECOY)]

    @property
    def spurious(self) -> list[FindingMatch]:
        return [m for m in self.matches if m.truth_id is None]

    @property
    def suppressed(self) -> list[FindingMatch]:
        return [m for m in self.matches if not m.reported]

    def precision(self, reported_only: bool = False) -> float:
        """Places that are real targets, over places reported."""
        subset = self._subset(reported_only)
        if not subset:
            return float("nan")
        return sum(1 for m in subset if m.kind == TARGET) / len(subset)

    def target_recall(self, reported_only: bool = False) -> float:
        """Injected targets found at all, over injected targets.

        This is the number that must not move when a plausibility layer is
        added. If it does, the layer is hiding leaks.
        """
        if not self.injected_targets:
            return float("nan")
        found = {m.truth_id for m in self._subset(reported_only) if m.kind == TARGET}
        return len(found) / self.injected_targets

    @property
    def position_errors(self) -> np.ndarray:
        """Distance to the centre of the injected box, for matched findings.

        The distance to the box itself is zero whenever the estimate lands
        inside it, which it does whenever the projection is working, so it
        answers a yes-or-no question rather than measuring anything.
        """
        return np.array([m.error_to_centre_m for m in self.matches if m.truth_id])

    @property
    def inside_box(self) -> int:
        return sum(1 for m in self.matches if m.truth_id and m.error_to_box_m <= 1e-9)

    def summary(self) -> dict:
        errors = self.position_errors
        return {"frame_detections": self.frame_detections,
                "unplaced_detections": self.unplaced,
                "findings": len(self.matches),
                "reported_findings": len(self._subset(True)),
                "suppressed_findings": len(self.suppressed),
                "height_band": self.height_band,
                "precision_all": self.precision(False),
                "precision_reported": self.precision(True),
                "target_recall_all": self.target_recall(False),
                "target_recall_reported": self.target_recall(True),
                "on_target": len(self.on_target),
                "on_distractor": len(self.distractors),
                "spurious": len(self.spurious),
                "missed": self.missed,
                "inside_injected_box": self.inside_box,
                "median_centre_error_m": float(np.median(errors)) if len(errors) else None,
                "max_centre_error_m": float(errors.max()) if len(errors) else None,
                "matches": [vars(m) for m in self.matches]}


def score_findings(run, scene: TunnelScene, gate_m: float = 0.6) -> FindingScore:
    """Match each found place to the nearest injected one within a gate."""
    truth = {s.truth_id: s for s in scene.surfaces if s.truth_id}
    score = FindingScore(frame_detections=run.frame_detections,
                         unplaced=len(run.unplaced), units=run.units,
                         injected_targets=sum(1 for s in truth.values() if s.kind == TARGET),
                         height_band=run.height_band.describe()
                         if getattr(run, "height_band", None) else "")
    claimed: set[str] = set()
    for finding in run.findings:
        best, best_distance = None, np.inf
        for truth_id, surface in truth.items():
            distance = point_box_distance(finding.position, np.asarray(surface.box.low),
                                          np.asarray(surface.box.high))
            if distance < best_distance:
                best, best_distance = truth_id, distance
        if best is None or best_distance > gate_m:
            best, best_distance = None, float("nan")
        else:
            claimed.add(best)
        centre_error = (float(np.linalg.norm(finding.position - truth[best].center_m))
                        if best else float("nan"))
        score.matches.append(FindingMatch(
            finding.finding_id, best, truth[best].kind if best else "spurious",
            [round(float(v), 3) for v in finding.position], finding.sightings,
            best_distance, centre_error, finding.position_sigma_m,
            finding.peak_delta, finding.height_m, finding.viewpoint_spread_m,
            finding.suppressed, finding.suppressed_note))
    score.missed = [key for key in truth if key not in claimed]
    return score


def format_findings(score: FindingScore, run) -> str:
    suffix = unit_suffix(score.units).strip()
    reasons = ", ".join(f"{count} {reason}" for reason, count in run.unplaced_reasons.items())
    lines = [f"{len(run.frames)} frames, {run.route_length_m:.0f} m of route",
             f"  {score.frame_detections} detections across the frames became "
             f"{len(score.matches)} distinct places",
             f"  {score.unplaced} detections could not be placed: {reasons}" if reasons else "",
             "",
             f"      {'finding':11s} {'matched':18s} {'kind':9s} {'seen':>4s} {'along':>7s} "
             f"{'to centre':>10s} {'sigma':>6s} {'height':>7s} {'to surface':>11s} "
             f"{'peak':>9s}",
             f"  (SET in the first column means set aside by a plausibility check, "
             f"not deleted)"]
    for match in sorted(score.matches, key=lambda m: m.position_m[1]):
        lines.append(
            f"  {'   ' if match.reported else 'SET'} {match.finding_id:11s} "
            f"{match.truth_id or '-':18s} {match.kind:9s} "
            f"{match.sightings:4d} {match.position_m[1]:6.1f}m "
            f"{(f'{match.error_to_centre_m:.2f} m' if match.truth_id else '-'):>10s} "
            f"{match.sigma_m:5.2f}m {match.height_m:6.2f}m "
            f"{run.surface_offset_m.get(match.finding_id, float('nan')):10.2f}m "
            f"{match.peak_delta:+6.1f} {suffix:<2s}")
    errors = score.position_errors
    matched = len(errors)
    if matched:
        lines += ["", f"  {score.inside_box} of {matched} placed findings landed inside the "
                      f"box that produced them; distance to the box centre ran "
                      f"{errors.min():.2f} to {errors.max():.2f} m (median "
                      f"{np.median(errors):.2f} m)",
                  "  part of that is the surface-versus-centre bias: a projected mask lands "
                  "on the face that was seen,",
                  "  not inside the object. The rest is odometry: these positions are in the "
                  "robot's own frame, so they",
                  "  carry whatever drift the run had. The route-relative error below does "
                  "not, which is the point of it."]
    if run.surface_offset_m:
        lines.append("  'to surface' is the distance to the nearest mapped surface, kept "
                     "because a plume in open air and")
        lines.append("  a hot spot on a pipe differ there. It cannot show that here: the "
                     "fixture's plume is an opaque box.")
    if score.missed:
        lines.append(f"  injected but never placed: {', '.join(score.missed)}")
    suppressed = score.suppressed
    if score.height_band:
        lines += ["", f"  plausible height band: {score.height_band}"]
        if suppressed:
            lines.append(f"  {len(suppressed)} set aside, kept in findings.json with the "
                         f"reason:")
            for match in suppressed:
                lines.append(f"    {match.finding_id} ({match.truth_id or 'unmatched'}): "
                             f"{match.suppressed_note}")
        else:
            lines.append("  nothing was set aside by it")
        lines += [f"  precision {score.precision(False):.2f} before the band, "
                  f"{score.precision(True):.2f} after",
                  f"  recall    {score.target_recall(False):.2f} before the band, "
                  f"{score.target_recall(True):.2f} after"
                  + ("" if score.target_recall(True) >= score.target_recall(False)
                     else "   <-- the band is hiding a real target")]
    real = sum(1 for m in score._subset(True) if m.kind == TARGET)
    wrong = len(score._subset(True)) - real
    lines += ["", f"  a person reading this gets {real} real "
                  f"{'place' if real == 1 else 'places'} and {wrong} wrong "
                  f"{'one' if wrong == 1 else 'ones'}, not {score.frame_detections} "
                  f"sightings to sort through"]
    return "\n".join(line for line in lines if line != "" or True)


@dataclass
class RouteMatch:
    finding_id: str
    truth_id: str
    truth_along_m: float
    anchored_along_m: float
    loose_along_m: float
    anchored_error_m: float
    loose_error_m: float
    lateral_error_m: float
    height_error_m: float
    anchor: str | None
    description: str


@dataclass
class RouteScore:
    """How well a finding's address holds up, with the anchors and without.

    Both columns come from the same run and the same findings. Only the resets
    differ, so the gap between them is what the fiducials are worth over this
    route. It grows with the distance walked since the last anchor, so a longer
    segment widens it and a tag at every door keeps it shut.
    """

    matches: list[RouteMatch] = field(default_factory=list)
    anchor_resets: int = 0
    odometry_error_m: float = 0.0
    scale_error: float = 0.0
    route_length_m: float = 0.0

    def _errors(self, anchored: bool) -> np.ndarray:
        return np.array([m.anchored_error_m if anchored else m.loose_error_m
                         for m in self.matches])

    def summary(self) -> dict:
        anchored, loose = self._errors(True), self._errors(False)
        return {"anchor_resets": self.anchor_resets,
                "odometry_error_m": self.odometry_error_m,
                "odometry_scale_error": self.scale_error,
                "route_length_m": self.route_length_m,
                "median_along_error_anchored_m": float(np.median(anchored)) if len(anchored) else None,
                "median_along_error_no_anchors_m": float(np.median(loose)) if len(loose) else None,
                "max_along_error_anchored_m": float(anchored.max()) if len(anchored) else None,
                "max_along_error_no_anchors_m": float(loose.max()) if len(loose) else None,
                "matches": [vars(m) for m in self.matches]}


def score_route(run, scene: TunnelScene, findings: FindingScore) -> RouteScore:
    """Compare each finding's route address against the injected position."""
    if run.route is None:
        raise ValueError("This run has no route attached")
    surfaces = {s.truth_id: s for s in scene.surfaces if s.truth_id}
    score = RouteScore(anchor_resets=run.anchor_resets, route_length_m=run.route.length_m,
                       scale_error=scene.odometry_scale_error)
    if scene.has_drift:
        score.odometry_error_m = float(np.linalg.norm(scene.drift_at(len(run.frames) - 1)[0]))
    for match in findings.matches:
        if not match.truth_id:
            continue
        truth = run.route.locate(surfaces[match.truth_id].center_m)
        anchored = run.finding_routes.get(match.finding_id)
        loose = run.finding_routes_no_anchors.get(match.finding_id)
        if anchored is None or loose is None:
            continue
        score.matches.append(RouteMatch(
            match.finding_id, match.truth_id, truth.along_m, anchored.along_m,
            loose.along_m, abs(anchored.along_m - truth.along_m),
            abs(loose.along_m - truth.along_m),
            abs(anchored.lateral_m - truth.lateral_m),
            abs(anchored.height_m - truth.height_m),
            anchored.anchor, anchored.describe()))
    score.matches.sort(key=lambda m: m.truth_along_m)
    return score


def format_route(score: RouteScore) -> str:
    if not score.matches:
        return "  no findings could be addressed against the route"
    anchored, loose = score._errors(True), score._errors(False)
    lines = [f"  route {score.route_length_m:.0f} m, {score.anchor_resets} fiducial fixes, "
             f"odometry off by {score.odometry_error_m:.2f} m at the end "
             f"(scale error {score.scale_error:+.1%})",
             "",
             f"  {'finding':11s} {'where it is':56s} {'along err':>10s} {'no anchors':>11s}"]
    for match in score.matches:
        lines.append(f"  {match.finding_id:11s} {match.description:56s} "
                     f"{match.anchored_error_m:8.2f} m {match.loose_error_m:9.2f} m")
    lines += ["",
              f"  distance along the route: median error {np.median(anchored):.2f} m with the "
              f"anchors, {np.median(loose):.2f} m without",
              f"  worst case {anchored.max():.2f} m with, {loose.max():.2f} m without",
              f"  across and height: median {np.median([m.lateral_error_m for m in score.matches]):.2f} m "
              f"and {np.median([m.height_error_m for m in score.matches]):.2f} m",
              "  the anchored error does not grow with distance walked; the unanchored one does,",
              "  because it carries every metre of odometry error since the start."]
    return "\n".join(lines)
