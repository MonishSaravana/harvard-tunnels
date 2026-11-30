"""From a hot region in a thermal image to a place in the map.

Three steps, each with an assumption worth stating.

1. The mask is in thermal pixels and the depth image is not. Both cameras are
   treated as sharing one optical centre, so a thermal pixel maps to a depth
   pixel by intrinsics alone, at any depth. That is true of the synthetic scene
   by construction and false on the robot, where the two cameras sit apart and
   the mapping needs the extrinsic and the depth itself. Calibrating that is the
   hardest piece of this project, and it is the reason route-relative
   localisation (stage 4) is not waiting on it.

2. The depth camera is far coarser than the thermal camera. At the field of view
   and sizes used here one depth pixel covers about eleven thermal pixels, so a
   small or distant hot region can be clearly visible in thermal and still have
   too little depth under it to place. Those detections are counted and reported
   rather than dropped quietly.

3. `scope.objects.project_object` does the projection, unchanged: a mask, depth,
   intrinsics and a pose in, a world-frame observation with a covariance out.
   The bounds it returns describe the surface that was seen, not the whole
   object, so a fused position sits on the face of a hot pipe rather than in the
   middle of it. That bias is real and is reported as part of the error.
"""

from dataclasses import dataclass, field

import numpy as np

from scope.data import Intrinsics
from scope.mapping import MapConfig
from scope.objects import ObjectObservation2D, project_object

from .detect import FrameDetections, HotRegion
from .frames import InspectionFrame

HOT_REGION = "hot_region"

# Why a real detection could not be given a position. A hot region beyond the
# depth camera's range is the common one, and it is not a detector failure: the
# thermal camera sees much further than the depth camera, which is the practical
# argument for reporting findings along the route before placing them in 3D.
NO_DEPTH = "beyond the depth camera's range"
TOO_FEW_DEPTH = "too few depth pixels under the region"
OUT_OF_VIEW = "outside the depth camera's view"
SCATTERED_DEPTH = "depth under the region was too scattered"
# Not a depth problem: the camera was not aimed where the run assumes. Every
# finding from such a frame would be placed in the wrong direction, so none are
# placed at all, and the count says how many were dropped.
MISPOINTED = "the IR camera was off its expected aim"

# Unmodelled error that the per-observation covariance does not contain: the
# thermal-to-depth extrinsic, the pose, and the surface-versus-centre bias. A
# floor keeps a long run of agreeing observations from reporting millimetres.
POSITION_SIGMA_FLOOR_M = 0.10
ASSOCIATION_GATE_M = 0.60

# Why a finding was set aside rather than reported. Suppression never deletes:
# a finding outside the band stays in the record with the reason and the
# measurement that triggered it, so that a band set wrongly can be caught by
# reading the output rather than by missing a leak.
HEIGHT = "height"


@dataclass(frozen=True)
class PlausibleHeightBand:
    """The heights at which steam pipework lives, as a prior rather than a measurement.

    Steam mains and condensate returns are hung below the crown with clearance
    for hangers and for a person to pass; lighting, cable tray and sensors are
    mounted at the crown itself. So a hot spot at the very top of the tunnel is
    far more likely to be a light fixture than a leak.

    The defaults span the heights the synthetic fixture's pipe runs occupy
    (1.50 to 1.95 m) with margin at both ends, and stop below the crown at
    2.40 m where its light fixtures are. That is where the numbers come from:
    the geometry of this fixture plus the reasoning above. Nothing here was
    measured in Harvard's tunnels, and the pipe heights there will be different.
    An operator should set this band from the actual pipe runs on the route
    before trusting it, which is why it is a parameter and not a constant
    buried in the detector.

    The band is deliberately wide enough that the reflective panel at 1.37 m
    survives it. A phantom hot spot on a wall panel sits exactly where real
    pipework does, so height cannot separate it and the band must not be
    narrowed until it does: that would be tuning the prior to the answer.
    Parallax between viewpoints is the approach for the panel, and it is not
    implemented.
    """

    floor_m: float = 1.00
    ceiling_m: float = 2.10
    enabled: bool = True

    def contains(self, height_m: float) -> bool:
        return not self.enabled or self.floor_m <= float(height_m) <= self.ceiling_m

    def describe(self) -> str:
        return (f"{self.floor_m:.2f} to {self.ceiling_m:.2f} m above the floor"
                if self.enabled else "off")

    def summary(self) -> dict:
        return {"floor_m": self.floor_m, "ceiling_m": self.ceiling_m,
                "enabled": self.enabled, "description": self.describe()}


@dataclass(frozen=True)
class ThermalObservation:
    """One hot region placed in the world, with where it was seen from."""

    observation_id: str
    frame_id: str
    timestamp_s: float
    camera_position: np.ndarray
    center: np.ndarray
    low: np.ndarray
    high: np.ndarray
    covariance: np.ndarray
    peak_delta: float
    median_delta: float
    units: str
    background: float
    area_px: int
    support_pixels: int
    valid_depth_fraction: float
    range_m: float
    box_xyxy: tuple[int, int, int, int]
    points_world: np.ndarray

    @property
    def height_m(self) -> float:
        return float(self.center[2])


@dataclass
class Finding:
    """Repeated observations of one place, fused into a single position.

    The observations are kept, with the camera position each was seen from.
    Parallax between those viewpoints is what will eventually tell a reflection
    from a hot surface, since a reflection slides across a surface as the camera
    moves and a hot spot does not. Nothing here uses that yet.
    """

    finding_id: str
    observations: list[ThermalObservation] = field(default_factory=list)
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    covariance: np.ndarray = field(default_factory=lambda: np.eye(3))
    # Set aside, not removed: the reason a plausibility layer declined to
    # report this one, and the measurement behind it. None means reported.
    suppressed: str | None = None
    suppressed_note: str = ""
    # The same reason in a few words, for a caption. The full note stays in the
    # record: a short form is for fitting on a picture, never for replacing it.
    suppressed_short: str = ""

    @property
    def reported(self) -> bool:
        return self.suppressed is None

    @property
    def sightings(self) -> int:
        return len(self.observations)

    @property
    def peak_delta(self) -> float:
        return max(o.peak_delta for o in self.observations)

    @property
    def median_delta(self) -> float:
        return float(np.median([o.median_delta for o in self.observations]))

    @property
    def units(self) -> str:
        return self.observations[0].units

    @property
    def height_m(self) -> float:
        return float(self.position[2])

    @property
    def first_seen_s(self) -> float:
        return min(o.timestamp_s for o in self.observations)

    @property
    def last_seen_s(self) -> float:
        return max(o.timestamp_s for o in self.observations)

    @property
    def closest_range_m(self) -> float:
        return min(o.range_m for o in self.observations)

    @property
    def position_sigma_m(self) -> float:
        """One standard deviation of the fused position, largest axis.

        This is a repeatability figure: how well the observations agree. It is
        not accuracy, because the errors they share do not show up in it.
        """
        return float(np.sqrt(np.linalg.eigvalsh(self.covariance).max()))

    @property
    def viewpoint_spread_m(self) -> float:
        """How far apart the cameras were. Small means no parallax to use."""
        positions = np.array([o.camera_position for o in self.observations])
        if len(positions) < 2:
            return 0.0
        return float(np.linalg.norm(positions.max(axis=0) - positions.min(axis=0)))

    @property
    def extent_low(self) -> np.ndarray:
        return np.min([o.low for o in self.observations], axis=0)

    @property
    def extent_high(self) -> np.ndarray:
        return np.max([o.high for o in self.observations], axis=0)

    def summary(self) -> dict:
        return {"finding_id": self.finding_id, "sightings": self.sightings,
                "suppressed": self.suppressed, "suppressed_note": self.suppressed_note,
                "suppressed_short": self.suppressed_short,
                "position_m": self.position.tolist(),
                "position_sigma_m": self.position_sigma_m,
                "height_m": self.height_m,
                "peak_delta": self.peak_delta, "median_delta": self.median_delta,
                "units": self.units,
                "first_seen_s": self.first_seen_s, "last_seen_s": self.last_seen_s,
                "closest_range_m": self.closest_range_m,
                "viewpoint_spread_m": self.viewpoint_spread_m,
                "extent_low_m": self.extent_low.tolist(),
                "extent_high_m": self.extent_high.tolist()}


def thermal_to_depth_index(thermal: Intrinsics, depth: Intrinsics
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Depth pixel -> thermal pixel, for two cameras sharing an optical centre.

    Depth cancels out under that assumption, so this is one fixed index map for
    a run. Out-of-view depth pixels are clamped and masked by the caller.
    """
    vv, uu = np.mgrid[:depth.height, :depth.width]
    x = (uu - depth.cx) / depth.fx
    y = (vv - depth.cy) / depth.fy
    u_thermal = np.rint(thermal.fx * x + thermal.cx).astype(np.int64)
    v_thermal = np.rint(thermal.fy * y + thermal.cy).astype(np.int64)
    inside = ((u_thermal >= 0) & (u_thermal < thermal.width)
              & (v_thermal >= 0) & (v_thermal < thermal.height))
    return np.where(inside, u_thermal, 0), np.where(inside, v_thermal, 0), inside


class MaskBridge:
    """Resamples thermal masks into the depth frame, once per camera pair."""

    def __init__(self, thermal: Intrinsics, depth: Intrinsics):
        self.thermal, self.depth = thermal, depth
        self.u, self.v, self.inside = thermal_to_depth_index(thermal, depth)

    def __call__(self, mask: np.ndarray) -> np.ndarray:
        if mask.shape != (self.thermal.height, self.thermal.width):
            raise ValueError("Mask does not match the thermal camera")
        return mask[self.v, self.u] & self.inside


def project_detections(frame: InspectionFrame, found: FrameDetections, bridge: MaskBridge,
                       *, max_depth_m: float = 6.0, min_support: int = 12
                       ) -> tuple[list[ThermalObservation], list[tuple[HotRegion, str]]]:
    """Place each hot region in the world.

    Returns what was placed, and what was not with the reason. A region that
    cannot be placed is still a real detection: it is reported, not dropped.
    """
    rgbd = frame.require_rgbd()
    placed, unplaced = [], []
    for index, region in enumerate(found.regions):
        mask = bridge(region.mask)
        if not mask.any():
            unplaced.append((region, OUT_OF_VIEW))
            continue
        depth_under = rgbd.depth_m[mask]
        measured = np.isfinite(depth_under) & (depth_under >= .15)
        usable = int((measured & (depth_under <= max_depth_m)).sum())
        if usable < min_support:
            unplaced.append((region, NO_DEPTH if not measured.any() else TOO_FEW_DEPTH))
            continue
        # One class with probability one is the container's shape, not a claim:
        # the detector reports a difference, and that difference travels in
        # peak_delta rather than being dressed up as a confidence.
        detection = ObjectObservation2D(
            f"{frame.frame_id}-h{index:02d}", rgbd.frame_id, mask,
            {HOT_REGION: 1.0}, 1.0, "thermal-delta")
        projected = project_object(rgbd, detection, max_depth_m=max_depth_m,
                                   min_support=min_support)
        if projected is None:
            unplaced.append((region, SCATTERED_DEPTH))
            continue
        camera = rgbd.T_world_camera[:3, 3].copy()
        placed.append(ThermalObservation(
            detection.observation_id, frame.frame_id, frame.timestamp_s, camera,
            projected.center.astype(np.float64), projected.low.astype(np.float64),
            projected.high.astype(np.float64), projected.covariance.astype(np.float64),
            region.peak_delta, region.median_delta, region.units, region.background,
            region.area_px, projected.support_pixels, projected.valid_depth_fraction,
            float(np.linalg.norm(projected.center - camera)), region.box_xyxy,
            projected.points_world))
    return placed, unplaced


def _inflated(covariance: np.ndarray, floor_m: float) -> np.ndarray:
    return covariance + np.eye(3) * floor_m ** 2


def cluster_findings(observations: list[ThermalObservation], *,
                     gate_m: float = ASSOCIATION_GATE_M,
                     sigma_floor_m: float = POSITION_SIGMA_FLOOR_M) -> list[Finding]:
    """Group observations of one place, in time order, by distance alone.

    A new observation joins the nearest finding within the gate, otherwise it
    starts one. The gate widens with the uncertainty of the pair, so a distant
    observation with a long covariance still associates. Nothing semantic is
    used: two hot spots closer together than the gate become one finding, which
    is a limit of a distance gate and not a judgement about the scene.
    """
    findings: list[Finding] = []
    for observation in sorted(observations, key=lambda o: (o.timestamp_s, o.observation_id)):
        best, best_distance = None, np.inf
        for finding in findings:
            distance = float(np.linalg.norm(observation.center - finding.position))
            spread = np.sqrt(np.linalg.eigvalsh(
                _inflated(observation.covariance, sigma_floor_m) + finding.covariance).max())
            if distance <= max(gate_m, 3.0 * spread) and distance < best_distance:
                best, best_distance = finding, distance
        if best is None:
            best = Finding(f"finding-{len(findings) + 1:02d}")
            findings.append(best)
        best.observations.append(observation)
        _fuse(best, sigma_floor_m)
    return findings


def _fuse(finding: Finding, sigma_floor_m: float) -> None:
    """Information-form mean of the observations in this finding."""
    information = np.zeros((3, 3))
    weighted = np.zeros(3)
    for observation in finding.observations:
        inverse = np.linalg.inv(_inflated(observation.covariance, sigma_floor_m))
        information += inverse
        weighted += inverse @ observation.center
    finding.covariance = np.linalg.inv(information)
    finding.position = finding.covariance @ weighted


class ThermalFieldMap:
    """Voxels annotated with the largest difference seen in them.

    It shares the occupancy map's grid so the two can be read together. A voxel
    carries the peak delta of the regions whose projected points fell in it, not
    a temperature: a difference is what the detector measures.
    """

    def __init__(self, config: MapConfig):
        self.config = config
        self.peak = np.zeros(config.shape, dtype=np.float32)
        self.count = np.zeros(config.shape, dtype=np.uint16)
        self.units = ""

    def integrate(self, points_world: np.ndarray, peak_delta: float, units: str) -> int:
        if self.units and units != self.units:
            raise ValueError("Thermal units changed within a run")
        self.units = units
        ijk = np.floor((points_world - self.config.origin) / self.config.voxel_m).astype(np.int32)
        valid = ((ijk >= 0) & (ijk < self.config.shape)).all(axis=1)
        ijk = ijk[valid]
        if not len(ijk):
            return 0
        flat = np.ravel_multi_index(ijk.T, self.config.shape)
        np.maximum.at(self.peak.ravel(), flat, np.float32(peak_delta))
        np.add.at(self.count.ravel(), flat, 1)
        return len(ijk)

    def hot_voxels(self) -> tuple[np.ndarray, np.ndarray]:
        """Centres of the voxels that carry a difference, and their peak deltas."""
        ijk = np.argwhere(self.count > 0)
        if not len(ijk):
            return np.zeros((0, 3)), np.zeros(0)
        centres = np.asarray(self.config.origin) + (ijk + 0.5) * self.config.voxel_m
        return centres, self.peak[tuple(ijk.T)]


def apply_height_band(findings: list[Finding], band: PlausibleHeightBand,
                      heights: dict[str, float]) -> list[Finding]:
    """Set aside findings outside the plausible height band. Nothing is removed.

    `heights` is each finding's height above the floor, measured against the
    route. Passing it in rather than reading the position keeps this honest
    about which height it is judging: a raw z is relative to wherever the
    odometry frame started, which is not the floor.
    """
    for finding in findings:
        height = heights.get(finding.finding_id)
        if height is None or band.contains(height):
            continue
        where = "above" if height > band.ceiling_m else "below"
        finding.suppressed = HEIGHT
        finding.suppressed_note = (
            f"{height:.2f} m above the floor, {where} the plausible band "
            f"({band.describe()})")
        finding.suppressed_short = f"{height:.2f} m off the floor, {where} the band"
    return findings
