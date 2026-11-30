"""One pass of the inspection: detect, place, cluster, map, and keep the series.

This is what both the report and the recording read. It holds the run together
rather than doing anything itself: detection is in `detect`, placement and
clustering in `findings`, occupancy in `scope.mapping`.
"""

from dataclasses import dataclass, field

import numpy as np

from scope.mapping import MapConfig, VoxelMap

from .detect import DetectorConfig, FrameDetections, HotRegion, detect_hot_regions
from .findings import (MISPOINTED, Finding, MaskBridge, PlausibleHeightBand,
                       ThermalFieldMap, ThermalObservation, apply_height_band,
                       cluster_findings, project_detections)

from .frames import InspectionFrame
from .route import Route, RoutePosition, fuse_route_positions, track_observations
from .scene import TunnelScene


@dataclass
class InspectionRun:
    scene_name: str
    units: str
    frames: list[InspectionFrame]
    detections: list[FrameDetections]
    observations: list[ThermalObservation]
    unplaced: list[tuple[HotRegion, str]]
    findings: list[Finding]
    occupancy: VoxelMap
    field_map: ThermalFieldMap
    ambient: list[float] = field(default_factory=list)
    camera_positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    # Distance from each finding to the nearest mapped surface. A hot spot on a
    # pipe sits on one; a steam plume hangs in open air away from one. Recorded
    # from the start because telling a ceiling fixture from a pipe fault is a
    # question about position, and nothing here answers it yet.
    surface_offset_m: dict[str, float] = field(default_factory=dict)
    route: Route | None = None
    # The same findings addressed against the route twice: with the fiducial
    # resets, and without them. Keeping both is what makes the anchors' worth a
    # measurement rather than a claim.
    finding_routes: dict[str, RoutePosition] = field(default_factory=dict)
    finding_routes_no_anchors: dict[str, RoutePosition] = field(default_factory=dict)
    anchor_resets: int = 0
    height_band: PlausibleHeightBand | None = None
    height_band_note: str = ""
    # Frames whose IR camera had drifted off its expected aim. Nothing from
    # them is placed, because a knocked tilt puts every finding after it in the
    # wrong direction and no amount of later processing recovers that.
    mispointed_frames: int = 0


    @property
    def reported_findings(self) -> list[Finding]:
        """The findings a person is handed. Suppressed ones are still in the record."""
        return [finding for finding in self.findings if finding.reported]

    @property
    def suppressed_findings(self) -> list[Finding]:
        return [finding for finding in self.findings if not finding.reported]

    @property
    def frame_detections(self) -> int:
        """Per-frame sightings, which is not the number of places found."""
        return sum(len(found) for found in self.detections)

    @property
    def unplaced_reasons(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for _, reason in self.unplaced:
            counts[reason] = counts.get(reason, 0) + 1
        return dict(sorted(counts.items(), key=lambda item: -item[1]))

    @property
    def route_length_m(self) -> float:
        if len(self.camera_positions) < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(self.camera_positions, axis=0), axis=1).sum())

    def summary(self) -> dict:
        return {"scene": self.scene_name, "units": self.units,
                "frames": len(self.frames),
                "frame_detections": self.frame_detections,
                "placed_observations": len(self.observations),
                "unplaced_detections": len(self.unplaced),
                "unplaced_reasons": self.unplaced_reasons,
                "mispointed_frames": self.mispointed_frames,

                "findings": len(self.findings),
                "route_length_m": self.route_length_m,
                "surface_offset_m": self.surface_offset_m,
                "anchor_resets": self.anchor_resets,
                "reported_findings": len(self.reported_findings),
                "suppressed_findings": len(self.suppressed_findings),
                "height_band": self.height_band.summary() if self.height_band else None,
                "height_band_note": self.height_band_note,
                "route": self.route.summary() if self.route else None,
                "finding_routes": {key: value.summary()
                                   for key, value in self.finding_routes.items()},
                "ambient_min": min(self.ambient) if self.ambient else None,
                "ambient_max": max(self.ambient) if self.ambient else None}


def run_inspection(scene: TunnelScene, config: DetectorConfig = DetectorConfig(),
                   frames: list[InspectionFrame] | None = None, *,
                   max_depth_m: float = 6.0, voxel_m: float = 0.10,
                   gate_m: float | None = None,
                   route: Route | None = None,
                   height_band: PlausibleHeightBand | None = None) -> InspectionRun:
    """Walk a synthetic run and produce findings, maps and the ambient series."""
    return inspect_frames(list(scene) if frames is None else frames, scene.name, config,
                          max_depth_m=max_depth_m, voxel_m=voxel_m, gate_m=gate_m,
                          route=route, height_band=height_band)


def inspect_frames(frames: list[InspectionFrame], name: str,
                   config: DetectorConfig = DetectorConfig(), *,
                   max_depth_m: float = 6.0, voxel_m: float = 0.10,
                   gate_m: float | None = None,
                   route: Route | None = None,
                   height_band: PlausibleHeightBand | None = None) -> InspectionRun:
    """The pipeline itself. Frames from a scene and frames from a robot are the same here.

    Nothing below this line knows whether it is looking at a simulation or a
    tunnel, which is the point: every stage that was scored on synthetic data
    runs unchanged on real captures.
    """
    if not frames:
        raise ValueError("An inspection needs at least one frame")
    rgbd = [frame.require_rgbd() for frame in frames]
    map_config = MapConfig.around_frames(rgbd, voxel_m)
    occupancy = VoxelMap(map_config)
    field_map = ThermalFieldMap(map_config)
    bridge = MaskBridge(frames[0].thermal.intrinsics, rgbd[0].intrinsics)
    detections, observations, unplaced, ambient = [], [], [], []
    mispointed = 0
    for frame, depth_frame in zip(frames, rgbd):
        occupancy.integrate(depth_frame)
        found = detect_hot_regions(frame.thermal, config)
        detections.append(found)
        ambient.append(found.ambient)
        if not frame_aimed(frame):
            # The depth camera is still worth integrating: the map is built from
            # it and its pointing is not in question. The thermal regions are
            # not placed, and each one is counted so the run reports the loss.
            mispointed += 1
            unplaced += [(region, MISPOINTED) for region in found.regions]

            continue
        placed, missed = project_detections(frame, found, bridge, max_depth_m=max_depth_m)
        for observation in placed:
            field_map.integrate(observation.points_world, observation.peak_delta,
                                observation.units)
        observations += placed
        unplaced += missed

    kwargs = {} if gate_m is None else {"gate_m": gate_m}
    findings = cluster_findings(observations, **kwargs)
    run = InspectionRun(name, frames[0].thermal.units, frames, detections,
                        observations, unplaced, findings, occupancy, field_map, ambient,
                        np.array([f.thermal.T_world_camera[:3, 3] for f in frames]),
                        surface_offsets(findings, occupancy))
    run.mispointed_frames = mispointed

    if route is not None:
        attach_route(run, route)
    attach_height_band(run, PlausibleHeightBand() if height_band is None else height_band)
    return run


def frame_aimed(frame: InspectionFrame) -> bool:
    """Whether the thermal camera was pointing where the run assumes it was.

    The live source records this per frame after reading the IR camera's own
    angle. A synthetic frame has no such reading and is treated as aimed, which
    is right: the renderer and the pose come from the same place.
    """
    if not isinstance(frame.truth, dict):
        return True
    return frame.truth.get("pointing_ok", True) is not False


def attach_height_band(run: InspectionRun, band: PlausibleHeightBand) -> InspectionRun:

    """Judge each finding against the plausible height band, if a route says where the floor is.

    Without a route there is no floor to measure from, so the band is not
    applied and the run records why. Guessing that the odometry frame's zero is
    the floor would be wrong on a robot and silently wrong at that.
    """
    run.height_band = band
    if not band.enabled:
        run.height_band_note = "the height band was turned off for this run"
        return run
    if run.route is None:
        run.height_band_note = ("no route was given, so there is no floor to measure "
                                "heights from and the height band was not applied")
        return run
    heights = {key: position.height_m for key, position in run.finding_routes.items()}
    apply_height_band(run.findings, band, heights)
    run.height_band_note = (f"findings outside {band.describe()} were set aside, not removed")
    return run


def attach_route(run: InspectionRun, route: Route) -> InspectionRun:
    """Give every finding an address along the route, with anchors and without."""
    run.route = route
    anchored, tracker = track_observations(route, run.frames, run.observations,
                                           use_anchors=True)
    loose, _ = track_observations(route, run.frames, run.observations, use_anchors=False)
    run.anchor_resets = tracker.resets
    for finding in run.findings:
        ids = [o.observation_id for o in finding.observations]
        run.finding_routes[finding.finding_id] = fuse_route_positions(
            [anchored[key] for key in ids if key in anchored], route)
        run.finding_routes_no_anchors[finding.finding_id] = fuse_route_positions(
            [loose[key] for key in ids if key in loose], route)
    return run


def surface_offsets(findings: list[Finding], occupancy: VoxelMap) -> dict[str, float]:
    """Distance from each finding to the nearest occupied voxel in the map.

    Near zero means the finding sits on a mapped surface. A larger offset means
    it does not, which is what a steam plume in open air looks like, and also
    what a bad projection looks like, so it is a hint and not a verdict.
    """
    points, _, _ = occupancy.cloud()
    if not len(points) or not findings:
        return {}
    from scipy.spatial import cKDTree
    tree = cKDTree(points)
    distances, _ = tree.query([f.position for f in findings], workers=1)
    return {f.finding_id: float(d) for f, d in zip(findings, distances)}
