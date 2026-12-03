"""Real RGB-D footage with a thermal channel simulated on top of it.

Nothing in the footage is thermal. A Kinect recorded colour and registered
depth; a motion capture rig recorded where it was. This module invents an
apparent-temperature field for each frame out of the geometry the footage does
contain, and hands the result to the same detector, mapper and report that a
Spot run goes through.

What is measured and what is invented, because the distinction is the whole
point of doing it this way:

    measured    camera motion, the shape of the space, depth noise, depth
                dropouts, specular holes, the pose the mocap recorded, the
                lighting and clutter of a real room
    invented    every temperature, every emissivity, every heat source, and
                the sensor terms laid over them by `sensor.SensorModel`

So this is not "thermal footage". It is a synthetic thermal scene with real
geometry under it, and that is worth more than either half alone. The offline
demo's tunnel is ray-cast from flat boxes: its surfaces are exactly planar, its
depth is exact, and a detector tuned against it is tuned against a cleanliness
no room has. Real depth brings back the things that actually break a frame -
dropouts behind every specular surface, range noise that grows with distance,
normals that wander on a textured wall, geometry that occludes the thing you
wanted to see at the moment you wanted to see it.

And because the heat sources are planted at world coordinates on surfaces the
footage really contains, two things follow. They stay put between frames, so
the clustering and the route have something consistent to agree about. And
their positions are known, so a run over this footage can be scored rather than
admired.

What is deliberately not claimed: that these temperatures are what that room
would read on an IR camera. Nobody measured it. The radiometry below is the
grey-body approximation used in `scene.py`, driven by an appearance heuristic
that guesses emissivity from how a surface looks in colour. A bright
desaturated surface is called metal. That is a guess about a pixel, not a
measurement of a material, and it is wrong often enough that the phantom hot
spots it produces are a feature of the fixture rather than a defect in it: a
real IR camera is fooled by polished steel in exactly this way.

Footage format
--------------
`Footage.load` reads a TUM RGB-D benchmark sequence, which is a directory of
PNGs plus three text files. See `docs/footage.md` for the download, the
licence and the attribution. The sequences are CC BY 4.0; none of the footage
is redistributed here, and `data/` is ignored by git.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from scope.data import Intrinsics, RgbdFrame

from .frames import InspectionFrame, ThermalFrame
from .sensor import SensorModel

LOG = logging.getLogger("thermal.footage")

ZERO_C_K = 273.15
TARGET = "target"

# Freiburg 2 colour camera, from the TUM benchmark's own calibration table.
# The published radial distortion (0.2312, -0.7849, -0.0033, -0.0001, 0.9172)
# is NOT inverted here, because the dataset's depth is registered to the colour
# frame by the OpenNI driver and undistorting one without the other would pull
# them apart. It is worth about 10 px at the corner of the frame and nothing at
# the centre, which at 3 m is a few centimetres on a finding's position. That
# is below the depth noise at the same range, so it is left alone and said out
# loud rather than silently corrected.
FREIBURG2 = Intrinsics(640, 480, 520.9, 521.0, 325.1, 249.7)
FREIBURG1 = Intrinsics(640, 480, 517.3, 516.5, 318.6, 255.3)
FREIBURG3 = Intrinsics(640, 480, 535.4, 539.2, 320.1, 247.6)
TUM_DEPTH_SCALE = 5000.0        # 16-bit PNG counts per metre

_CALIBRATIONS = {"freiburg1": FREIBURG1, "freiburg2": FREIBURG2, "freiburg3": FREIBURG3}


# --------------------------------------------------------------------------
# Reading a sequence off disk
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Pose:
    """One mocap sample: where the colour camera's optical centre was."""

    timestamp_s: float
    T_world_camera: np.ndarray


@dataclass(frozen=True)
class Shot:
    """One colour/depth pair with a pose close enough in time to use."""

    index: int
    timestamp_s: float
    rgb_path: Path
    depth_path: Path
    depth_timestamp_s: float
    T_world_camera: np.ndarray


def _read_index(path: Path) -> list[tuple[float, str]]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        stamp, name = line.split()
        rows.append((float(stamp), name))
    return rows


def _read_groundtruth(path: Path) -> list[Pose]:
    """timestamp tx ty tz qx qy qz qw, the colour camera's optical frame."""
    from scipy.spatial.transform import Rotation

    stamps, rows = [], []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [float(v) for v in line.split()]
        if len(parts) != 8:
            continue
        stamps.append(parts[0])
        rows.append(parts[1:])
    if not rows:
        raise ValueError(f"{path}: no poses")
    data = np.asarray(rows)
    R = Rotation.from_quat(data[:, 3:7]).as_matrix()      # qx qy qz qw order
    poses = []
    for stamp, rotation, translation in zip(stamps, R, data[:, 0:3]):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = rotation, translation
        poses.append(Pose(stamp, T))
    return poses


def _nearest(stamps: np.ndarray, want: float) -> int:
    i = int(np.searchsorted(stamps, want))
    if i == 0:
        return 0
    if i >= len(stamps):
        return len(stamps) - 1
    return i if (stamps[i] - want) < (want - stamps[i - 1]) else i - 1


def _upright(poses: list[Pose]) -> np.ndarray:
    """A rotation putting the footage's world frame Z-up, and how well it fits.

    The mocap world has whatever orientation the rig was set up with, while
    everything downstream - the height band, the route, the overview plot -
    reads height off world Z. Rather than hard-coding an axis per sequence,
    this takes it from the camera's own orientation: optical +Y points down out
    of a camera that is roughly level, so the mean of that axis over the whole
    trajectory is close to world down.

    Returns the rotation and the worst per-frame deviation from it in degrees,
    which is the evidence for whether the assumption held. A handheld sequence
    that was turned on its side would show it here instead of quietly placing
    every finding on the wrong wall.
    """
    down = np.array([pose.T_world_camera[:3, 1] for pose in poses])
    mean_down = down.mean(axis=0)
    mean_down /= np.linalg.norm(mean_down)
    spread = np.degrees(np.arccos(np.clip(down @ mean_down, -1.0, 1.0)))

    up = -mean_down
    # Any rotation taking `up` to +Z will do; pick the one that turns through
    # the smallest angle, so the horizontal axes stay as close as they can to
    # the footage's own.
    target = np.array([0.0, 0.0, 1.0])
    axis = np.cross(up, target)
    sine = np.linalg.norm(axis)
    if sine < 1e-9:
        R = np.eye(3) if up[2] > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        axis = axis / sine
        angle = float(np.arctan2(sine, float(up @ target)))
        K = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    return R, float(spread.max())


@dataclass
class Footage:
    """A TUM RGB-D sequence: paths, poses and the camera that recorded it."""

    root: Path
    name: str
    intrinsics: Intrinsics
    shots: list[Shot]
    depth_scale: float = TUM_DEPTH_SCALE
    tilt_deg: float = 0.0           # worst deviation from a level camera
    dropped: int = 0                # pairs with no pose close enough to use
    rescaled: bool = False          # images are not the size the table calibrates

    @classmethod
    def load(cls, root: str | Path, *, pair_tolerance_s: float = 0.02,
             pose_tolerance_s: float = 0.02, stride: int = 1,
             intrinsics: Intrinsics | None = None) -> "Footage":
        """Read the sequence, pairing colour with depth and both with a pose.

        A frame with no mocap sample within `pose_tolerance_s` is dropped
        rather than extrapolated. The mocap in a large hall loses the markers
        from time to time, and a guessed pose would put real findings in
        invented places; `dropped` says how many went.
        """
        root = Path(root)
        rgb_rows = _read_index(root / "rgb.txt")
        depth_rows = _read_index(root / "depth.txt")
        poses = _read_groundtruth(root / "groundtruth.txt")

        if intrinsics is None:
            match = next((k for k in _CALIBRATIONS if k in root.name), None)
            if match is None:
                raise ValueError(
                    f"{root.name}: cannot tell which Freiburg camera recorded this. "
                    f"Pass intrinsics= explicitly.")
            intrinsics = _CALIBRATIONS[match]

        # The published calibration is for the camera's full frame. A sequence
        # that has been resized still projects correctly, but only if the
        # calibration is resized with it, so take the size from an image rather
        # than trusting the table.
        from PIL import Image

        with Image.open(root / rgb_rows[0][1]) as first:
            width, height = first.size
        rescaled = (width, height) != (intrinsics.width, intrinsics.height)
        if rescaled:
            intrinsics = intrinsics.scaled(width, height)

        R_up, tilt = _upright(poses)
        lift = np.eye(4)
        lift[:3, :3] = R_up

        depth_stamps = np.array([s for s, _ in depth_rows])
        pose_stamps = np.array([p.timestamp_s for p in poses])

        shots, dropped = [], 0
        for stamp, name in rgb_rows[::stride]:
            d = _nearest(depth_stamps, stamp)
            if abs(depth_stamps[d] - stamp) > pair_tolerance_s:
                dropped += 1
                continue
            p = _nearest(pose_stamps, stamp)
            if abs(pose_stamps[p] - stamp) > pose_tolerance_s:
                dropped += 1
                continue
            shots.append(Shot(len(shots), stamp, root / name,
                              root / depth_rows[d][1], float(depth_stamps[d]),
                              lift @ poses[p].T_world_camera))
        if not shots:
            raise ValueError(f"{root.name}: no frame had both depth and a pose")
        return cls(root, root.name, intrinsics, shots, tilt_deg=tilt, dropped=dropped,
                   rescaled=rescaled)

    def __len__(self) -> int:
        return len(self.shots)

    def images(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Colour as uint8 HxWx3 and depth in metres, zero where unmeasured."""
        from PIL import Image

        shot = self.shots[index]
        rgb = np.asarray(Image.open(shot.rgb_path).convert("RGB"), dtype=np.uint8)
        raw = np.asarray(Image.open(shot.depth_path), dtype=np.float32)
        return rgb, raw / self.depth_scale

    @property
    def duration_s(self) -> float:
        return self.shots[-1].timestamp_s - self.shots[0].timestamp_s

    @property
    def travelled_m(self) -> float:
        positions = np.array([s.T_world_camera[:3, 3] for s in self.shots])
        return float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())

    def describe(self) -> str:
        return (f"{self.name}: {len(self)} usable frames over {self.duration_s:.0f} s, "
                f"{self.travelled_m:.1f} m travelled, "
                f"{self.intrinsics.width}x{self.intrinsics.height}, "
                f"{self.dropped} frames dropped for want of depth or a pose, "
                f"camera level to within {self.tilt_deg:.0f} deg"
                + (", calibration scaled to the images on disk" if self.rescaled else ""))


# --------------------------------------------------------------------------
# Inventing a temperature for each pixel
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class HeatSource:
    """A warm place on a real surface, in the footage's world frame.

    `rise_c` is above local ambient at the centre and falls off as a Gaussian
    of `radius_m`, which is a stand-in for conduction through whatever the
    thing is mounted on, not a model of it.
    """

    name: str
    position_m: np.ndarray
    radius_m: float
    rise_c: float
    kind: str = TARGET

    def __post_init__(self) -> None:
        if self.radius_m <= 0:
            raise ValueError(f"{self.name}: radius must be positive")


@dataclass(frozen=True)
class Radiometry:
    """The invented half, in one place so it can be argued with.

    Every number here is plausible for a service tunnel and none was measured.
    They are chosen to put the scene inside the band the detector is designed
    for: differences of a few degrees against a background that drifts.
    """

    ambient_c: float = 18.5
    # Warm air collects near the ceiling, which in a service tunnel is also
    # where the pipes are. This is the gradient that defeats an absolute
    # threshold: it lifts the top of every frame at once without anything
    # being wrong.
    lapse_c_per_m: float = 1.1
    # Transmission over the path, as exp(-k * range). Small indoors, but it
    # pulls distant surfaces toward ambient, which is why a region found at
    # five metres reads cooler than the same region at two.
    attenuation_per_m: float = 0.013
    # Emissivity falls away as the view angle leaves the normal. A first-order
    # stand-in for a real angular emissivity curve, which is flat out to maybe
    # 60 degrees for a dielectric and then drops.
    grazing_drop: float = 0.40
    # How much of a nearby heat source a reflective surface shows. Reflections
    # gather over a hemisphere, so the reflected field is computed with a
    # radius this many times wider: a mirror shows a hot pipe it is not
    # touching.
    reflection_gain: float = 0.60
    reflection_spread: float = 2.5
    # The appearance heuristic. Bright and desaturated reads as bare metal,
    # which is where the phantom hot spots come from; very dark reads as a
    # matt painted or rubber surface; everything else is fabric and concrete.
    metal_value: float = 0.64
    metal_saturation: float = 0.20
    metal_emissivity: float = 0.28
    dark_value: float = 0.20
    dark_emissivity: float = 0.95
    default_emissivity: float = 0.92
    # How far a pixel may borrow its depth before the heat stops following it,
    # as the scale of an exponential in pixels. See `_fill_depth`: the fill
    # keeps the thermal image continuous, and this keeps it from painting a
    # warm wall onto the tripod leg standing in front of it.
    fill_confidence_px: float = 3.0
    # A pixel is counted as part of a source's truth region once that source
    # lifts it this far. Below it the rise is real but not what anyone would
    # call the thing.
    truth_floor_c: float = 2.0

    def ambient_at(self, height_m: np.ndarray | float,
                   reference_m: float) -> np.ndarray | float:
        return self.ambient_c + self.lapse_c_per_m * (height_m - reference_m)


def _fill_depth(depth_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-valid fill, and how far each pixel had to reach to get it.

    Used only for rendering heat, never for mapping. An IR camera has no
    dropouts. The Kinect has a great many - behind every specular surface, past
    its range, and in the shadow of its own projector - and leaving them in the
    thermal render would draw cold holes in the shape of the depth sensor's
    blind spots, which is an artefact of the wrong camera. The holes stay in
    the RGB-D frame that goes to the mapper, so the map still shows honestly
    where nothing was measured.

    What this cannot catch is depth that was measured and is wrong. A
    structured-light sensor matching its pattern across a two-pixel-wide pole
    lands on the wall behind it and reports the wall's range with no hole and
    no warning, so a thin object in front of a warm surface comes out warm.
    `docs/footage.md` has the picture. Catching it would mean distrusting every
    depth discontinuity, and a finding on a pipe against a wall is a depth
    discontinuity.

    The distance is returned because the fill is a guess and the guess gets
    worse with reach. A pixel that borrowed its depth from two pixels away is
    on the same surface as its neighbour. A pixel in the middle of a ladder
    rung borrowed from the wall three metres behind it, and painting a heat
    source onto it would put the heat on something that is not there - which is
    exactly where a depth sensor drops out, so it is not a rare case.
    """
    from scipy import ndimage

    valid = depth_m > 0
    if valid.all():
        return depth_m, np.zeros_like(depth_m)
    if not valid.any():
        return (np.full_like(depth_m, 3.0),
                np.full_like(depth_m, float(max(depth_m.shape))))
    distance, indices = ndimage.distance_transform_edt(
        ~valid, return_distances=True, return_indices=True)
    return depth_m[tuple(indices)], distance.astype(depth_m.dtype)


def _camera_points(depth_m: np.ndarray, K: Intrinsics) -> np.ndarray:
    vv, uu = np.mgrid[:K.height, :K.width]
    return np.dstack(((uu - K.cx) * depth_m / K.fx,
                      (vv - K.cy) * depth_m / K.fy, depth_m))


def _normals(points_camera: np.ndarray, smooth_px: float = 2.0) -> np.ndarray:
    """Unit normals facing the camera, from the point grid rather than depth.

    Smoothed first: central differences on raw Kinect depth give normals that
    swing wildly on a textured wall, and the grazing-angle term would then
    paint that noise straight into the temperature field.
    """
    from scipy import ndimage

    smoothed = ndimage.gaussian_filter(points_camera, sigma=(smooth_px, smooth_px, 0))
    across = np.gradient(smoothed, axis=1)
    down = np.gradient(smoothed, axis=0)
    normals = -np.cross(across, down)
    length = np.linalg.norm(normals, axis=2, keepdims=True)
    return np.divide(normals, length, out=np.zeros_like(normals), where=length > 1e-9)


def _emissivity(rgb: np.ndarray, radiometry: Radiometry) -> np.ndarray:
    """Guess a material class from how the pixel looks. A guess, not a reading."""
    channels = rgb.astype(np.float32) / 255.0
    value = channels.max(axis=2)
    span = value - channels.min(axis=2)
    saturation = np.divide(span, value, out=np.zeros_like(value), where=value > 0)

    emissivity = np.full(value.shape, radiometry.default_emissivity, dtype=np.float32)
    emissivity[(value >= radiometry.metal_value)
               & (saturation <= radiometry.metal_saturation)] = radiometry.metal_emissivity
    emissivity[value <= radiometry.dark_value] = radiometry.dark_emissivity
    return emissivity


def _source_field(world_points: np.ndarray, sources: tuple[HeatSource, ...],
                  spread: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Total rise, the index of the source contributing most, and that much."""
    shape = world_points.shape[:2]
    total = np.zeros(shape, dtype=np.float32)
    best = np.zeros(shape, dtype=np.float32)
    owner = np.full(shape, -1, dtype=np.int16)
    for index, source in enumerate(sources):
        radius = source.radius_m * spread
        offset = world_points - source.position_m
        rise = source.rise_c * np.exp(-(offset * offset).sum(axis=2) / (2 * radius * radius))
        total += rise
        closer = rise > best
        best = np.where(closer, rise, best)
        owner = np.where(closer, index, owner)
    return total, owner, best


def render_apparent(rgb: np.ndarray, depth_m: np.ndarray, K: Intrinsics,
                    T_world_camera: np.ndarray, sources: tuple[HeatSource, ...],
                    radiometry: Radiometry, reference_height_m: float
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Apparent temperature in C, and which planted source owns each pixel.

    Grey-body, the same equation `scene.py` renders its boxes with:

        T_apparent = (e * Ts**4 + (1 - e) * Tr**4) ** 0.25

    in Kelvin, with e falling off at grazing angles, Tr raised near a heat
    source so reflective surfaces show it, and the whole thing pulled toward
    ambient with range. No atmospheric absorption band, no solid angle
    integral, no conduction: the point is to make the errors the detector was
    built for, not to be a radiometer.

    Heat is applied only where the depth behind the pixel was measured, or
    close to it. `_fill_depth` says why that matters more than it sounds.
    """
    filled, reach = _fill_depth(depth_m)
    points_camera = _camera_points(filled, K)
    normals = _normals(points_camera)
    world = points_camera @ T_world_camera[:3, :3].T + T_world_camera[:3, 3]

    ambient = np.asarray(radiometry.ambient_at(world[:, :, 2], reference_height_m),
                         dtype=np.float32)

    direct, owner, strongest = _source_field(world, sources)
    reflected_rise, _, _ = _source_field(world, sources, radiometry.reflection_spread)
    # Heat only follows depth that was measured, or nearly so.
    believable = np.exp(-reach / radiometry.fill_confidence_px).astype(np.float32)
    direct = direct * believable
    strongest = strongest * believable
    reflected_rise = reflected_rise * believable

    surface_c = ambient + direct
    reflected_c = ambient + radiometry.reflection_gain * reflected_rise

    emissivity = _emissivity(rgb, radiometry)
    rays = points_camera / np.maximum(
        np.linalg.norm(points_camera, axis=2, keepdims=True), 1e-9)
    facing = np.clip(-(normals * rays).sum(axis=2), 0.0, 1.0)
    effective = emissivity * (1.0 - radiometry.grazing_drop * (1.0 - facing) ** 2)

    surface_k = surface_c + ZERO_C_K
    reflected_k = reflected_c + ZERO_C_K
    apparent = (effective * surface_k ** 4
                + (1.0 - effective) * reflected_k ** 4) ** 0.25 - ZERO_C_K

    transmission = np.exp(-radiometry.attenuation_per_m * filled)
    path_c = float(radiometry.ambient_at(T_world_camera[2, 3], reference_height_m))
    apparent = transmission * apparent + (1.0 - transmission) * path_c

    owner = np.where(strongest >= radiometry.truth_floor_c, owner, -1).astype(np.int16)
    return apparent.astype(np.float32), owner


# --------------------------------------------------------------------------
# Planting the heat sources on surfaces the footage really has
# --------------------------------------------------------------------------

# Size and strength, spread so the run exercises both ends of what the
# detector can do: the first is near its 40-pixel floor at a few metres, the
# third is wide enough to start becoming its own background.
PLANTED = (
    ("tight joint", 0.10, 30.0, (0.30, 0.28)),
    ("pipe run", 0.28, 14.0, (0.70, 0.22)),
    ("broad warm patch", 0.55, 7.5, (0.45, 0.55)),
    ("fitting", 0.16, 20.0, (0.62, 0.40)),
)


def plant_sources(footage: Footage, count: int = 4, *,
                  near_m: float = 1.2, far_m: float = 5.0,
                  spacing: tuple[float, float] = (0.15, 0.85)) -> tuple[HeatSource, ...]:
    """Put heat sources on real surfaces, spread along the camera's path.

    Each one is placed by looking through a frame roughly that far into the
    walk, at a pixel hint, and taking whatever surface the depth map reports
    there. So a source is always on something the footage actually saw, at a
    believable range, and is occluded later by the same geometry that occluded
    the surface it sits on.
    """
    count = max(1, min(count, len(PLANTED)))
    sources = []
    for k, (name, radius, rise, (u_hint, v_hint)) in enumerate(PLANTED[:count]):
        fraction = spacing[0] + (spacing[1] - spacing[0]) * (
            k / max(count - 1, 1) if count > 1 else 0.5)
        index = int(round(fraction * (len(footage) - 1)))
        _, depth = footage.images(index)
        K, T = footage.intrinsics, footage.shots[index].T_world_camera

        usable = (depth >= near_m) & (depth <= far_m)
        if not usable.any():
            LOG.debug("frame %d has no surface in range; skipping %s", index, name)
            continue
        vv, uu = np.nonzero(usable)
        cost = ((uu - u_hint * K.width) ** 2 + (vv - v_hint * K.height) ** 2)
        v, u = vv[cost.argmin()], uu[cost.argmin()]
        z = float(depth[v, u])
        point = np.array([(u - K.cx) * z / K.fx, (v - K.cy) * z / K.fy, z])
        sources.append(HeatSource(name, T[:3, :3] @ point + T[:3, 3], radius, rise))
    if not sources:
        raise ValueError(f"{footage.name}: no frame had a surface between "
                         f"{near_m} and {far_m} m to put anything on")
    return tuple(sources)


# --------------------------------------------------------------------------
# The source the pipeline consumes
# --------------------------------------------------------------------------

@dataclass
class FootageSource:
    """Footage in, `InspectionFrame`s out, with the thermal channel invented.

    Shaped like `SpotThermalSource` where it has to be - `name`, `run`, a
    `status` saying plainly what this is - so the same capture loop and the
    same report can drive it. Nothing here talks to a robot and nothing here
    is a measurement of temperature.
    """

    footage: Footage
    sources: tuple[HeatSource, ...]
    radiometry: Radiometry = field(default_factory=Radiometry)
    sensor: SensorModel | None = None
    frames: int | None = None
    radiometric: bool = True
    name: str = ""

    def __post_init__(self) -> None:
        K = self.footage.intrinsics
        if self.sensor is None:
            # The footage's own camera geometry, not the Spot CAM+IR's. The
            # payload sees 69 degrees across and this Kinect sees about 62,
            # so rendering at the datasheet's field of view would mean
            # inventing pixels at the edges that the footage never recorded.
            # Keeping the recorded geometry keeps every projection honest and
            # costs only a slightly narrower frame.
            self.sensor = SensorModel(width=K.width, height=K.height,
                                      blur_px=1.4, noise_c=0.22,
                                      nonuniformity_c=0.9)
        if (self.sensor.width, self.sensor.height) != (K.width, K.height):
            raise ValueError("sensor array does not match the footage's camera")
        if not self.name:
            self.name = f"footage-{self.footage.name}"
        heights = [s.T_world_camera[2, 3] for s in self.footage.shots]
        self._reference_m = float(np.mean(heights))

    def __len__(self) -> int:
        return min(self.frames or len(self.footage), len(self.footage))

    @property
    def active_mode(self) -> str:
        return "radiometric" if self.radiometric else "colourised"

    def truth_regions(self) -> dict[str, dict]:
        return {source.name: {"position_m": source.position_m,
                              "radius_m": source.radius_m,
                              "rise_c": source.rise_c,
                              "kind": source.kind}
                for source in self.sources}

    def frame_at(self, index: int) -> InspectionFrame:
        shot = self.footage.shots[index]
        rgb, depth = self.footage.images(index)
        apparent, owner = render_apparent(rgb, depth, self.footage.intrinsics,
                                          shot.T_world_camera, self.sources,
                                          self.radiometry, self._reference_m)
        values, units = self.sensor.measure(apparent.astype(np.float64),
                                            shot.timestamp_s - self.footage.shots[0].timestamp_s,
                                            index, radiometric=self.radiometric)
        frame_id = f"{self.name}-{index:04d}"
        thermal = ThermalFrame(values, units, self.footage.intrinsics,
                               shot.T_world_camera, shot.timestamp_s,
                               "SIMULATED", frame_id)
        # The one measured half, labelled as what it is. The depth here keeps
        # its dropouts; only the thermal render saw a filled copy.
        rgbd = RgbdFrame(rgb, depth, self.footage.intrinsics, shot.T_world_camera,
                         shot.timestamp_s, shot.depth_timestamp_s,
                         f"TUM RGB-D {self.footage.name}", frame_id)
        return InspectionFrame(thermal, rgbd, owner, {
            "ambient_c": float(self.radiometry.ambient_at(shot.T_world_camera[2, 3],
                                                          self._reference_m)),
            "sensor_offset_c": self.sensor.bias_c + self.sensor.drift_at(shot.timestamp_s),
            "T_world_camera_true": shot.T_world_camera,
            "odometry_error_m": 0.0,
            "depth_measured_fraction": float((depth > 0).mean()),
        })

    def __iter__(self):
        for index in range(len(self)):
            yield self.frame_at(index)

    def run(self, *, max_frames: int | None = None, duration_s: float | None = None,
            min_period_s: float = 0.0, on_frame=None) -> list[InspectionFrame]:
        """Same shape as the live source's, so the same capture loop drives it."""
        import time

        frames: list[InspectionFrame] = []
        started = time.monotonic()
        for index in range(len(self)):
            if max_frames is not None and len(frames) >= max_frames:
                break
            if duration_s is not None and time.monotonic() - started >= duration_s:
                break
            began = time.monotonic()
            frame = self.frame_at(index)
            frames.append(frame)
            if on_frame is not None:
                on_frame(frame)
            if min_period_s:
                time.sleep(max(0.0, min_period_s - (time.monotonic() - began)))
        return frames

    def status(self) -> dict:
        return {
            "mode": self.active_mode,
            "footage": self.footage.name,
            "frames": len(self),
            "thermal": "SIMULATED - no thermal camera recorded this footage",
            "geometry": "measured - Kinect colour and depth, motion capture poses",
            "planted": [s.name for s in self.sources],
            "warnings": ["Temperatures here are invented. The geometry is not."],
        }

    def describe(self) -> str:
        planted = ", ".join(f"{s.name} +{s.rise_c:.0f} C" for s in self.sources)
        return (f"{self.footage.describe()}\n"
                f"  thermal invented over it: {planted}\n"
                f"  ambient {self.radiometry.ambient_c:.1f} C rising "
                f"{self.radiometry.lapse_c_per_m:.1f} C/m with height")


def source_from(root: str | Path, *, frames: int | None = None, stride: int = 1,
                sources: int = 4, radiometry: Radiometry | None = None,
                **overrides) -> FootageSource:
    """Load footage and plant heat on it, which is the whole setup in one call."""
    footage = Footage.load(root, stride=stride)
    return FootageSource(footage, plant_sources(footage, sources),
                         radiometry or Radiometry(), frames=frames, **overrides)


def score_planted(sources, findings, *, slack_m: float = 0.5) -> list[str]:
    """Each planted place beside what the run made of it, as lines to print.

    The planted positions are the only reason a footage run can be scored
    rather than admired, so the comparison is made here instead of leaving two
    lists side by side to be read off against each other. A match is within the
    source's own radius plus `slack_m`, which is about what the depth noise and
    the voxel grid cost at these ranges.

    Lines are returned rather than printed because two callers show them in two
    places - the terminal and the console's transcript - and a scoring rule
    written out twice would eventually disagree with itself.
    """
    lines = ["what was planted, and what the run made of it:"]
    matched = 0
    for planted in sources:
        nearest, gap = None, float("inf")
        for finding in findings:
            distance = float(np.linalg.norm(finding.position - planted.position_m))
            if distance < gap:
                nearest, gap = finding, distance
        hit = nearest is not None and gap <= planted.radius_m + slack_m
        matched += hit
        verdict = (f"found {gap:.2f} m away" if hit else
                   f"not found (nearest place is {gap:.2f} m off)"
                   if nearest is not None else "not found, and nothing was")
        lines.append(f"  {planted.name}: +{planted.rise_c:.0f} C over "
                     f"{planted.radius_m * 2:.2f} m at "
                     f"{np.round(planted.position_m, 2)} - {verdict}")
    extra = len(findings) - matched
    lines.append(f"  {matched} of {len(sources)} planted places recovered"
                 + (f", and {extra} found that nothing was planted at"
                    if extra > 0 else ""))
    return lines
