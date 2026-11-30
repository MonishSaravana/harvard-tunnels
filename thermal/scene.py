"""A synthetic tunnel with surface temperatures, rendered as thermal beside RGB-D.

Geometry and ray casting are SCOPE's (`scope.synthetic.Box`, `cast_boxes`,
`render`). What is added here is a temperature, an emissivity and a reflected
temperature on each surface, and an ambient profile along the corridor.

The apparent temperature of a surface is

    T_apparent = (e * Tk**4 + (1 - e) * Rk**4) ** 0.25

in Kelvin, where e is emissivity, Tk the surface temperature and Rk an
effective hemispherical reflected temperature. That is the grey-body
approximation with no atmospheric term, which is enough to reproduce the two
errors that matter:

- bare steel at 96 C with e = 0.35 reads near 62 C, so an absolute threshold set
  from the real pipe temperature misses it;
- a panel at ambient with e = 0.08 facing a hot source reads near 56 C, a
  phantom hot spot with nothing hot behind it.

Ambient rises in a pocket near the middle of the corridor, and the surfaces that
track ambient move with it. This is the second reason absolute thresholds fail:
the pocket lifts the whole frame, not one region in it.

Temperatures, emissivities and the hot pocket are invented for this fixture.
They are inside published ranges for the material class and consistent with what
was reported about the tunnels, and none of them was measured.
"""

from dataclasses import dataclass, field
from typing import Iterator
from zlib import crc32

import numpy as np

from scope.data import Intrinsics, RgbdFrame
from scope.synthetic import Box, cast_boxes, look_at, render

from .frames import FiducialSighting, InspectionFrame, ThermalFrame
from .sensor import SPOT_CAM_IR_HFOV_DEG, SPOT_CAM_IR_HZ, SensorModel

BACKGROUND, TARGET, DECOY, MIRROR = "background", "target", "decoy", "mirror"
ZERO_C_K = 273.15

# Fiducials at the doors and junctions of the fixture. Spot detects AprilTags
# natively through the world object service, so these stand in for tags a
# facilities team would put up once, at places they already have names for.
TUNNEL_FIDUCIALS = (
    (101, "Lamont access door", (-1.05, 2.0, 1.25)),
    (102, "junction B", (1.05, 11.5, 1.25)),
    (103, "pump room door", (-1.05, 20.5, 1.25)),
)


@dataclass(frozen=True)
class Surface:
    """One box with the thermal properties the renderer needs.

    tracks_ambient surfaces move with the local ambient profile: tunnel fabric
    does, a steam leak does not. reflected_c None means the surface reflects
    local ambient; a value stands in for a surface facing something hotter.
    """

    box: Box
    temperature_c: float
    emissivity: float = 0.94
    reflected_c: float | None = None
    flicker_c: float = 0.0
    flicker_hz: float = 0.0
    tracks_ambient: bool = True
    kind: str = BACKGROUND
    truth_id: str | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if not 0.01 <= self.emissivity <= 1.0:
            raise ValueError(f"{self.box.name}: emissivity must be in 0.01 to 1")
        if self.kind not in (BACKGROUND, TARGET, DECOY, MIRROR):
            raise ValueError(f"{self.box.name}: unknown surface kind {self.kind!r}")

    @property
    def center_m(self) -> np.ndarray:
        return (np.asarray(self.box.low) + np.asarray(self.box.high)) / 2.0

    def apparent_c(self, ambient_c: np.ndarray | float, timestamp_s: float,
                   base_c: float = None) -> np.ndarray:
        """Grey-body apparent temperature, elementwise over the pixels given."""
        ambient = np.asarray(ambient_c, dtype=np.float64)
        base = BASE_AMBIENT_C if base_c is None else base_c
        own = self.temperature_c + (ambient - base if self.tracks_ambient else 0.0)
        if self.flicker_c and self.flicker_hz:
            phase = flicker_phase(self.box.name)
            own = own + self.flicker_c * np.sin(2 * np.pi * self.flicker_hz * timestamp_s + phase)
        reflected = ambient if self.reflected_c is None else np.full_like(ambient, self.reflected_c)
        mixed = (self.emissivity * (own + ZERO_C_K) ** 4
                 + (1.0 - self.emissivity) * (reflected + ZERO_C_K) ** 4)
        return mixed ** 0.25 - ZERO_C_K


def flicker_phase(name: str) -> float:
    """A fixed phase offset for a named surface, so a seeded run repeats.

    `hash` of a string is salted differently in every Python process, so using
    it here made the rendered frames, and the deltas measured from them, move
    between runs that asked for the same seed. CRC32 is not a good hash; it only
    has to be the same one next time.
    """
    return (crc32(name.encode("utf-8")) % 1000) / 1000.0 * 2 * np.pi


BASE_AMBIENT_C = 37.0          # about 100 F, as reported for the tunnels
POCKET_CENTER_M = 13.5
POCKET_RISE_C = 7.0            # reported hot pockets reach 120-130 F
POCKET_WIDTH_M = 3.0
AMBIENT_SLOPE_C_PER_M = 0.08
TUNNEL_LENGTH_M = 24.0
TUNNEL_HALF_WIDTH_M = 1.10
TUNNEL_HEIGHT_M = 2.40


@dataclass(frozen=True)
class Ambient:
    """Air temperature along the walk.

    A steam tunnel runs hot and has pockets that lift a whole frame at once,
    which is the reason the detector works on a difference from the local
    background rather than an absolute threshold. A room is flat and cool. The
    same scene machinery renders both; only this profile changes.
    """

    base_c: float = BASE_AMBIENT_C
    slope_c_per_m: float = AMBIENT_SLOPE_C_PER_M
    pocket_rise_c: float = POCKET_RISE_C
    pocket_center_m: float = POCKET_CENTER_M
    pocket_width_m: float = POCKET_WIDTH_M

    def __call__(self, y_m: np.ndarray | float) -> np.ndarray:
        y = np.asarray(y_m, dtype=np.float64)
        if not self.pocket_rise_c:
            return self.base_c + self.slope_c_per_m * y
        pocket = self.pocket_rise_c * np.exp(
            -((y - self.pocket_center_m) / self.pocket_width_m) ** 2)
        return self.base_c + self.slope_c_per_m * y + pocket


TUNNEL_AMBIENT = Ambient()
# A room with the heating on, no gradient and no pocket.
ROOM_AMBIENT = Ambient(base_c=21.0, slope_c_per_m=0.0, pocket_rise_c=0.0)

ambient_c = TUNNEL_AMBIENT


def _pipe_run(name: str, x0: float, x1: float, z0: float, z1: float,
              color: tuple[int, int, int], temperature_c: float,
              gaps: tuple[tuple[float, float], ...]) -> list[Box]:
    """A pipe along the corridor, broken where a gap exposes something else."""
    edges = [0.0]
    for low, high in gaps:
        edges += [low, high]
    edges.append(TUNNEL_LENGTH_M)
    boxes = []
    for index in range(0, len(edges) - 1, 2):
        y0, y1 = edges[index], edges[index + 1]
        if y1 - y0 > 0.05:
            boxes.append(Box(f"{name} {index // 2}", (x0, y0, z0), (x1, y1, z1), color))
    return boxes


def tunnel_surfaces() -> tuple[Surface, ...]:
    """The fixture scene: corridor, two pipe runs, four targets, three distractors."""
    L, W, H = TUNNEL_LENGTH_M, TUNNEL_HALF_WIDTH_M, TUNNEL_HEIGHT_M
    surfaces = [
        Surface(Box("floor", (-W, 0, -0.10), (W, L, 0.0), (96, 98, 101)), 36.2, 0.93),
        Surface(Box("ceiling", (-W, 0, H), (W, L, H + 0.10), (118, 120, 124)), 39.2, 0.92,
                note="warmer than the floor; heat collects at the crown"),
        Surface(Box("left wall", (-W - 0.05, 0, 0), (-W, L, H), (134, 130, 124)), 37.4, 0.93),
        Surface(Box("right wall", (W, 0, 0), (W + 0.05, L, H), (134, 130, 124)), 37.4, 0.93),
        Surface(Box("end wall", (-W, L, 0), (W, L + 0.05, H), (120, 116, 110)), 37.0, 0.93),
    ]
    # Lagged steam main, left side, broken where the lagging is missing.
    for box in _pipe_run("steam main", -0.95, -0.75, 1.75, 1.95, (205, 201, 192), 41.5,
                         ((6.00, 6.70),)):
        surfaces.append(Surface(box, 41.5, 0.95,
                                note="lagged; a sound main runs a few C over ambient, "
                                     "below the detector threshold on purpose"))
    # Condensate return, right side, broken where the trap sits.
    for box in _pipe_run("condensate return", 0.75, 0.92, 1.50, 1.66, (176, 170, 158), 39.5,
                         ((13.10, 13.45),)):
        surfaces.append(Surface(box, 39.5, 0.95))
    surfaces += [
        Surface(Box("flange", (-0.99, 19.00, 1.71), (-0.71, 19.18, 1.99), (150, 146, 140)),
                43.0, 0.90),
        Surface(Box("bracket a", (-W, 3.00, 1.60), (-0.95, 3.14, 2.00), (128, 124, 118)), 38.0),
        Surface(Box("bracket b", (-W, 11.00, 1.60), (-0.95, 11.14, 2.00), (128, 124, 118)), 38.0),
        Surface(Box("bracket c", (0.92, 8.00, 1.40), (W, 8.14, 1.80), (128, 124, 118)), 38.0),
        Surface(Box("bracket d", (0.92, 17.00, 1.40), (W, 17.14, 1.80), (128, 124, 118)), 38.0),

        # Targets: what the run is supposed to find.
        Surface(Box("bare pipe section", (-0.93, 6.02, 1.77), (-0.77, 6.68, 1.93),
                    (212, 120, 70)), 96.0, 0.35, tracks_ambient=False, kind=TARGET,
                truth_id="bare_lagging_gap",
                note="lagging missing; bare steel, so it reads far below its real temperature"),
        Surface(Box("failed trap", (0.70, 13.08, 1.42), (0.97, 13.47, 1.74), (214, 138, 92)),
                78.0, 0.88, tracks_ambient=False, kind=TARGET, truth_id="failed_trap",
                note="trap passing steam; painted body, so it reads close to honest"),
        Surface(Box("leak plume", (-0.76, 19.20, 1.62), (-0.44, 19.62, 2.10), (222, 196, 180)),
                68.0, 0.97, flicker_c=6.0, flicker_hz=1.3, tracks_ambient=False, kind=TARGET,
                truth_id="leak_plume",
                note="flickers; the temporal test is what separates it. Rendered as an "
                     "opaque box, so unlike a real plume it has depth and a surface"),
        Surface(Box("warm wall patch", (-W + 0.01, 9.60, 1.20), (-W + 0.03, 10.20, 1.60),
                    (186, 150, 130)), 49.0, 0.93, tracks_ambient=False, kind=TARGET,
                truth_id="warm_patch", note="deliberately marginal, near the detector threshold"),

        # Distractors: things the detector will see that are not findings.
        Surface(Box("access panel", (W - 0.02, 5.90, 1.00), (W, 6.90, 1.80), (196, 198, 204)),
                37.2, 0.08, reflected_c=58.0, kind=MIRROR, truth_id="reflective_panel",
                note="galvanised sheet at ambient, facing the bare pipe; a phantom hot spot"),
        Surface(Box("light fixture a", (-0.25, 4.30, H - 0.12), (0.25, 4.62, H), (236, 228, 196)),
                62.0, 0.92, tracks_ambient=False, kind=DECOY, truth_id="light_a",
                note="genuinely warm and entirely harmless"),
        Surface(Box("light fixture b", (-0.25, 16.40, H - 0.12), (0.25, 16.72, H), (236, 228, 196)),
                62.0, 0.92, tracks_ambient=False, kind=DECOY, truth_id="light_b"),
    ]
    return tuple(surfaces)


ROOM_LENGTH_M = 8.0
ROOM_HALF_WIDTH_M = 2.5
ROOM_HEIGHT_M = 2.90


def classroom_surfaces() -> tuple[Surface, ...]:
    """A seminar room: desks, two laptops, a radiator, a window, a person.

    This exists to answer a question the tunnel fixture cannot: what a first
    session in an ordinary room looks like. Nothing here is a steam fitting, and
    the warm things are the warm things a room actually has. The temperatures
    are ordinary indoor values, not measurements of any particular room.

    Two of these are here to be awkward on purpose. The window is colder than
    everything else, so a colour scale that assumes hot-is-interesting has
    something to get wrong. The metal cabinet sits at room temperature with a
    low emissivity, facing the radiator, and so reads warm with nothing warm
    behind it - the same phantom the tunnel fixture builds out of galvanised
    sheet, in the form a classroom has it.
    """
    L, W, H = ROOM_LENGTH_M, ROOM_HALF_WIDTH_M, ROOM_HEIGHT_M
    desk = (142, 128, 108)
    surfaces = [
        Surface(Box("floor", (-W, 0, -0.10), (W, L, 0.0), (96, 98, 101)), 20.6, 0.93),
        Surface(Box("ceiling", (-W, 0, H), (W, L, H + 0.10), (118, 120, 124)), 22.2, 0.92,
                note="a little warmer than the floor; warm air collects"),
        Surface(Box("left wall", (-W - 0.05, 0, 0), (-W, L, H), (134, 130, 124)), 21.0, 0.93),
        Surface(Box("right wall", (W, 0, 0), (W + 0.05, L, H), (134, 130, 124)), 21.0, 0.93),
        Surface(Box("near wall", (-W, -0.05, 0), (W, 0, H), (134, 130, 124)), 21.0, 0.93),
        Surface(Box("front wall", (-W, L, 0), (W, L + 0.05, H), (120, 116, 110)), 21.0, 0.93),

        Surface(Box("desk front left", (-1.75, 4.05, 0.70), (-0.45, 4.75, 0.75), desk), 21.4),
        Surface(Box("desk front right", (0.45, 4.05, 0.70), (1.75, 4.75, 0.75), desk), 21.4),
        Surface(Box("desk back left", (-1.75, 5.55, 0.70), (-0.45, 6.25, 0.75), desk), 21.4),
        Surface(Box("desk back right", (0.45, 5.55, 0.70), (1.75, 6.25, 0.75), desk), 21.4),

        # Warm things a room has. None of them is a fault; the point of the
        # classroom run is that they are found, placed and shown.
        Surface(Box("radiator", (-1.90, 7.82, 0.28), (-0.50, 7.97, 0.76), (214, 140, 96)),
                52.0, 0.90, tracks_ambient=False, kind=TARGET, truth_id="radiator",
                note="the hottest thing in an ordinary room, and the easiest to recognise"),
        Surface(Box("laptop left", (-1.05, 4.20, 0.75), (-0.70, 4.45, 0.97), (208, 150, 110)),
                43.0, 0.92, tracks_ambient=False, kind=TARGET, truth_id="laptop_left",
                note="at 0.86 m, so the tunnel height band would set it aside; "
                     "in a room nothing is set aside"),
        Surface(Box("laptop right", (0.65, 4.25, 0.75), (1.00, 4.50, 0.95), (208, 150, 110)),
                41.0, 0.92, tracks_ambient=False, kind=DECOY, truth_id="laptop_right"),
        Surface(Box("coffee", (-1.30, 4.55, 0.75), (-1.22, 4.63, 0.85), (226, 170, 140)),
                58.0, 0.95, tracks_ambient=False, kind=TARGET, truth_id="coffee",
                note="small and very hot; whether it survives the minimum region "
                     "size is the thing to watch"),
        Surface(Box("person", (-0.10, 7.20, 0.00), (0.30, 7.44, 1.72), (222, 184, 162)),
                33.5, 0.98, tracks_ambient=False, kind=TARGET, truth_id="person",
                note="skin reads near 33 C and is the one shape anyone can check by eye"),

        # Colder than the room, which a hot-is-interesting colour scale gets wrong.
        Surface(Box("window", (-1.50, 7.96, 1.05), (1.50, L, 2.15), (178, 196, 214)),
                13.0, 0.84, tracks_ambient=False,
                note="single glazing on a cold day; the detector looks for heat above "
                     "the local background, so a cold region is not a finding"),

        # A phantom: room temperature, low emissivity, facing the radiator.
        Surface(Box("metal cabinet", (0.60, 7.85, 0.30), (1.60, 7.98, 1.50), (196, 198, 204)),
                21.0, 0.10, reflected_c=40.0, kind=MIRROR, truth_id="cabinet_reflection",
                note="bare metal at room temperature, reflecting the radiator; "
                     "reads warm with nothing warm behind it"),
    ]
    return tuple(surfaces)


def classroom_scene(**overrides) -> "TunnelScene":
    """A walk up the middle of the room, looking roughly level.

    The tunnel walk is pitched 20 degrees up because the pipes are at the crown.
    A room keeps what matters between knee and head height, so this looks almost
    level and sweeps instead: a 32 degree lens sees a narrow cone, and standing
    still in the middle of a room shows one slice of it. The sweep is slow
    enough that a target is tracked through several frames rather than swept
    past between two.

    What this does not show is the ceiling. A floor-height camera looking level
    never has it in frame, so ceiling lights and roof-mounted kit need the
    payload tilted up from the tablet. That is a property of where the camera
    is, not of the code.
    """
    options = dict(frames=36, speed_mps=0.4, start_y_m=1.0, end_y_m=5.0,
                   camera_height_m=0.60, pitch_up_deg=4.0,
                   yaw_sweep_deg=14.0, yaw_cycles=1.6,
                   fiducials=(), surfaces=classroom_surfaces(),
                   ambient=ROOM_AMBIENT, name="classroom-v1")
    options.update(overrides)
    return TunnelScene(**options)


def _intrinsics(width: int, height: int, hfov_deg: float) -> Intrinsics:
    fx = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    return Intrinsics(width, height, fx, fx, (width - 1) / 2.0, (height - 1) / 2.0)


def _yaw_matrix(angle_rad: float) -> np.ndarray:
    cos, sin = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def _rays(K: Intrinsics, T_world_camera: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vv, uu = np.mgrid[:K.height, :K.width]
    rays_camera = np.column_stack(((uu.ravel() - K.cx) / K.fx,
                                   (vv.ravel() - K.cy) / K.fy,
                                   np.ones(uu.size)))
    rays_world = rays_camera @ T_world_camera[:3, :3].T
    origins = np.broadcast_to(T_world_camera[:3, 3], rays_world.shape)
    return origins, rays_world


def render_thermal(surfaces: tuple[Surface, ...], K: Intrinsics, T_world_camera: np.ndarray,
                   timestamp_s: float, max_depth_m: float = 30.0,
                   ambient: Ambient = TUNNEL_AMBIENT) -> tuple[np.ndarray, np.ndarray]:
    """Apparent temperature in C and the surface index each pixel landed on."""
    boxes = tuple(surface.box for surface in surfaces)
    origins, directions = _rays(K, T_world_camera)
    depth, ids = cast_boxes(origins, directions, boxes, max_depth_m=max_depth_m)
    points = origins + directions * depth[:, None]
    local_ambient = ambient(points[:, 1])
    # A ray that hit nothing reports ambient where the camera stands, so an
    # unclosed scene never looks like a cold hole the detector could latch onto.
    apparent = np.where(ids >= 0, local_ambient, float(ambient(T_world_camera[1, 3])))
    for index, surface in enumerate(surfaces):
        hit = ids == index
        if hit.any():
            apparent[hit] = surface.apparent_c(local_ambient[hit], timestamp_s,
                                               ambient.base_c)
    return (apparent.reshape(K.height, K.width),
            ids.reshape(K.height, K.width).astype(np.int16))


@dataclass(frozen=True)
class ScenePass:
    """One rendered view with no sensor applied: apparent temperature and truth ids."""

    index: int
    timestamp_s: float
    T_world_camera: np.ndarray
    apparent_c: np.ndarray
    surface_ids: np.ndarray
    rgb: np.ndarray | None
    depth_m: np.ndarray | None
    # T_world_camera is what the robot reports and everything downstream uses.
    # T_true is where the camera actually was, which is what the scene was
    # rendered from and what the scoring compares against.
    T_true: np.ndarray | None = None


@dataclass
class TunnelScene:
    """A walk down the corridor with a forward, slightly upward thermal view.

    The camera is pitched up because the pipes are at the crown: looking level
    keeps them out of frame until they are too far away to resolve. It does not
    pan by default. A 32-degree field of view at the middle of a 2.2 m corridor
    already spans both walls beyond about 4 m, so panning buys coverage the walk
    gives for free, and a pan sampled at this frame rate aliases: a target is
    swept past between two frames instead of being tracked through several. The
    sweep parameters are kept for runs that want to exercise that. The default
    yaw of 3 degrees is body sway, not a pan.

    One consequence of walking parallel to the pipes is worth knowing before
    reading the scores: a gap in a pipe's lagging is occluded by the pipe itself
    when viewed along its axis, so it is in view for fewer frames than a fitting
    that stands proud of the pipe. That is a property of the geometry, not of
    the detector, and the per-target table separates the two.

    frames decimates the 7.5 Hz stream rather than slowing the walk; timestamps
    stay consistent with speed_mps so drift and flicker land where they would.
    """

    frames: int = 48
    speed_mps: float = 0.5
    start_y_m: float = 1.0
    end_y_m: float = 22.0
    camera_height_m: float = 0.55
    pitch_up_deg: float = 20.0
    pitch_sweep_deg: float = 0.0
    pitch_cycles: float = 2.7
    yaw_sweep_deg: float = 3.0
    yaw_cycles: float = 3.0
    sensor: SensorModel = field(default_factory=SensorModel)
    depth_width: int = 424          # Spot's front depth images are 424x240
    depth_height: int = 240
    depth_hfov_deg: float = 70.0
    render_rgbd: bool = True
    # Stereo depth is not exact and gets worse with range. These are plausible
    # stand-ins, not measurements from Spot: a noise that grows with distance,
    # a floor near the camera, and dropped pixels. Poses stay exact here; the
    # odometry drift that a real run carries is stage 4's problem.
    depth_noise_fraction: float = 0.015
    depth_noise_floor_m: float = 0.01
    depth_dropout: float = 0.04
    # Odometry drift, as a random walk that grows with distance travelled. The
    # reported poses carry it and the true poses are kept for scoring, so every
    # position derived downstream drifts exactly as it would on the robot.
    odometry_drift_m_per_m: float = 0.0
    odometry_yaw_drift_deg_per_m: float = 0.0
    # Legged odometry tends to come up short: feet slip, and the body travels
    # less than the legs say. A scale error is what makes distance along a route
    # drift steadily rather than wander, and it is the error an anchor removes.
    odometry_scale_error: float = 0.0
    fiducials: tuple[tuple[int, str, tuple[float, float, float]], ...] = TUNNEL_FIDUCIALS
    fiducial_range_m: float = 2.5
    fiducial_noise_m: float = 0.02
    fiducial_yaw_noise_deg: float = 1.0
    radiometric: bool = True
    surfaces: tuple[Surface, ...] = field(default_factory=tunnel_surfaces)
    ambient: Ambient = TUNNEL_AMBIENT
    name: str = "tunnel-v1"

    def __post_init__(self) -> None:
        if self.frames < 2:
            raise ValueError("A run needs at least two frames")
        self._plan_drift()
        self.thermal_K = _intrinsics(self.sensor.width, self.sensor.height, SPOT_CAM_IR_HFOV_DEG)
        self.depth_K = _intrinsics(self.depth_width, self.depth_height, self.depth_hfov_deg)
        self.boxes = tuple(surface.box for surface in self.surfaces)

    def __len__(self) -> int:
        return self.frames

    @property
    def duration_s(self) -> float:
        return abs(self.end_y_m - self.start_y_m) / self.speed_mps

    def true_pose_at(self, index: int) -> np.ndarray:
        phase = index / (self.frames - 1)
        y = self.start_y_m + (self.end_y_m - self.start_y_m) * phase
        eye = np.array([0.05 * np.sin(2 * np.pi * 2.5 * phase), y,
                        self.camera_height_m + 0.012 * np.sin(2 * np.pi * 3.1 * phase)])
        yaw = np.radians(self.yaw_sweep_deg) * np.sin(2 * np.pi * self.yaw_cycles * phase)
        pitch = np.radians(self.pitch_up_deg + self.pitch_sweep_deg
                           * np.sin(2 * np.pi * self.pitch_cycles * phase + 0.7))
        forward = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch),
                            np.sin(pitch)])
        return look_at(eye, eye + forward * 5.0)

    def pose_at(self, index: int) -> np.ndarray:
        """What the run works from: the reported pose, drift included."""
        return self.reported_pose_at(index)

    def timestamp_at(self, index: int) -> float:
        return index / (self.frames - 1) * self.duration_s

    def _plan_drift(self) -> None:
        """Dead reckoning with a wandering heading, integrated along the walk.

        Each step is added in the direction the robot thinks it is facing, so a
        small heading error turns into a position error that grows with the
        distance walked after it. That is how odometry actually goes wrong, and
        it is why an anchor part way along is worth more than a better gyro.
        """
        true_positions = np.array([self.true_pose_at(i)[:3, 3] for i in range(self.frames)])
        self._true_positions = true_positions
        reported = true_positions.copy()
        yaw = np.zeros(self.frames)
        if not self.has_drift:
            self._reported_positions, self._drift_yaw = reported, yaw
            return
        rng = np.random.default_rng((self.sensor.seed, 4242))
        for index in range(1, self.frames):
            step = true_positions[index] - true_positions[index - 1]
            length = float(np.linalg.norm(step))
            yaw[index] = yaw[index - 1] + rng.normal(
                0.0, np.radians(self.odometry_yaw_drift_deg_per_m) * length)
            slip = rng.normal(0.0, self.odometry_drift_m_per_m * length, 3) * [1., 1., .25]
            scaled = step * (1.0 + self.odometry_scale_error)
            reported[index] = reported[index - 1] + _yaw_matrix(yaw[index]) @ scaled + slip
        self._reported_positions, self._drift_yaw = reported, yaw

    @property
    def has_drift(self) -> bool:
        return bool(self.odometry_drift_m_per_m or self.odometry_yaw_drift_deg_per_m
                    or self.odometry_scale_error)

    def drift_at(self, index: int) -> tuple[np.ndarray, float]:
        """How wrong the robot's own position and heading are at this frame."""
        return (self._reported_positions[index] - self._true_positions[index],
                float(self._drift_yaw[index]))

    def reported_pose_at(self, index: int) -> np.ndarray:
        """The pose the robot believes it has."""
        pose = self.true_pose_at(index)
        if not self.has_drift:
            return pose
        drifted = np.eye(4)
        drifted[:3, :3] = _yaw_matrix(float(self._drift_yaw[index])) @ pose[:3, :3]
        drifted[:3, 3] = self._reported_positions[index]
        return drifted

    def fiducial_at(self, index: int) -> FiducialSighting | None:
        """The nearest tag within range, as the robot would report it.

        No field-of-view test: Spot looks for tags with its body cameras, which
        see all round, so a tag beside the robot counts.
        """
        if not self.fiducials:
            return None
        camera = self.true_pose_at(index)[:3, 3]
        nearest, best = None, self.fiducial_range_m
        for tag_id, name, position in self.fiducials:
            offset = np.asarray(position, dtype=float) - camera
            distance = float(np.linalg.norm(offset))
            if distance <= best:
                nearest, best = (tag_id, name, offset, distance), distance
        if nearest is None:
            return None
        tag_id, name, offset, distance = nearest
        yaw = float(self._drift_yaw[index])
        rng = np.random.default_rng((self.sensor.seed, 909, index))
        measured = _yaw_matrix(yaw) @ offset + rng.normal(0.0, self.fiducial_noise_m, 3)
        yaw_error = yaw + rng.normal(0.0, np.radians(self.fiducial_yaw_noise_deg))
        return FiducialSighting(tag_id, name, measured, float(yaw_error), distance)

    def truth_regions(self) -> dict[str, dict]:
        """Injected ground truth. Evaluation only; the detector never sees it."""
        return {surface.truth_id: {
            "kind": surface.kind,
            "center_m": surface.center_m.tolist(),
            "low_m": list(surface.box.low),
            "high_m": list(surface.box.high),
            "surface_temperature_c": surface.temperature_c,
            "emissivity": surface.emissivity,
            "apparent_c": float(surface.apparent_c(
                float(self.ambient(surface.center_m[1])), 0.0, self.ambient.base_c)),
            "ambient_c": float(self.ambient(surface.center_m[1])),
            "note": surface.note,
        } for surface in self.surfaces if surface.truth_id}

    def render_at(self, index: int) -> "ScenePass":
        """The scene as it is, before any sensor. Ray casting happens here only.

        The images are cast from where the camera really is. The pose that
        travels with them is the one the robot reports, drift included, because
        that is all the robot has. Keeping those two apart is what makes
        odometry drift show up downstream instead of cancelling out.
        """
        true_pose = self.true_pose_at(index)
        timestamp = self.timestamp_at(index)
        apparent, ids = render_thermal(self.surfaces, self.thermal_K, true_pose, timestamp,
                                       ambient=self.ambient)
        if self.render_rgbd:
            rgb, depth = render(self.boxes, self.depth_K, true_pose)
        else:
            rgb, depth = None, None
        return ScenePass(index, timestamp, self.reported_pose_at(index),
                         apparent.astype(np.float32), ids, rgb, depth, true_pose)

    def render_pass(self) -> list["ScenePass"]:
        """Render the whole walk once. Ray casting dominates the cost of a run."""
        return [self.render_at(index) for index in range(self.frames)]

    def measure(self, scene_pass: "ScenePass", sensor: SensorModel | None = None,
                radiometric: bool | None = None) -> InspectionFrame:
        """Put one sensor in front of one rendered pass.

        Keeping this apart from rendering is what lets the same walk be measured
        by several sensors: a different per-run bias is a different camera, or
        the same camera on a different day, and that is the comparison the
        absolute-threshold argument needs.
        """
        sensor = self.sensor if sensor is None else sensor
        radiometric = self.radiometric if radiometric is None else radiometric
        values, units = sensor.measure(scene_pass.apparent_c.astype(np.float64),
                                       scene_pass.timestamp_s, scene_pass.index,
                                       radiometric=radiometric)
        depth = self.measured_depth(scene_pass, sensor.seed)
        frame_id = f"{self.name}-{scene_pass.index:04d}"
        thermal = ThermalFrame(values, units, self.thermal_K, scene_pass.T_world_camera,
                               scene_pass.timestamp_s, "SIMULATED", frame_id)
        rgbd = None
        if scene_pass.rgb is not None:
            rgbd = RgbdFrame(scene_pass.rgb, depth, self.depth_K,
                             scene_pass.T_world_camera, scene_pass.timestamp_s,
                             scene_pass.timestamp_s, "SIMULATED", frame_id)
        true_pose = (scene_pass.T_true if scene_pass.T_true is not None
                     else self.true_pose_at(scene_pass.index))
        return InspectionFrame(thermal, rgbd, scene_pass.surface_ids, {
            "ambient_c": float(ambient_c(true_pose[1, 3])),
            "sensor_offset_c": sensor.bias_c + sensor.drift_at(scene_pass.timestamp_s),
            "T_world_camera_true": true_pose,
            "odometry_error_m": float(np.linalg.norm(
                scene_pass.T_world_camera[:3, 3] - true_pose[:3, 3])),
        }, self.fiducial_at(scene_pass.index))

    def measured_depth(self, scene_pass: "ScenePass", seed: int) -> np.ndarray | None:
        """Stereo depth with range-dependent noise and dropped pixels."""
        if scene_pass.depth_m is None:
            return None
        if not (self.depth_noise_fraction or self.depth_noise_floor_m or self.depth_dropout):
            return scene_pass.depth_m
        rng = np.random.default_rng((seed, 7919, scene_pass.index))
        depth = scene_pass.depth_m.astype(np.float64).copy()
        measured = depth > 0
        sigma = self.depth_noise_fraction * depth[measured] + self.depth_noise_floor_m
        depth[measured] += rng.normal(0.0, sigma)
        depth[rng.random(depth.shape) < self.depth_dropout] = 0.0
        return np.clip(depth, 0.0, None).astype(np.float32)

    def frames_from(self, passes: list["ScenePass"], sensor: SensorModel | None = None,
                    radiometric: bool | None = None) -> list[InspectionFrame]:
        return [self.measure(item, sensor, radiometric) for item in passes]

    def __iter__(self) -> Iterator[InspectionFrame]:
        for index in range(self.frames):
            yield self.measure(self.render_at(index))

    def true_route(self):
        """The route as walked, with the fiducials placed on it. Truth, and the
        thing a first visit would save for later visits to be measured against."""
        from .route import Route
        positions = np.array([self.true_pose_at(i)[:3, 3] for i in range(self.frames)])
        route = Route.from_walk(self.name, positions,
                                [(name, np.asarray(position, dtype=float))
                                 for _, name, position in self.fiducials],
                                camera_height_m=self.camera_height_m)
        for index, anchor in enumerate(route.anchors):
            tag = next((t for t, name, _ in self.fiducials if name == anchor.name), None)
            route.anchors[index] = type(anchor)(anchor.name, anchor.position_m,
                                                anchor.along_m, tag)
        return route

    def describe(self) -> str:
        targets = sum(s.kind == TARGET for s in self.surfaces)
        distractors = sum(s.kind in (DECOY, MIRROR) for s in self.surfaces)
        return (f"{self.name}: {self.frames} frames, {self.start_y_m:.0f}-{self.end_y_m:.0f} m "
                f"at {self.speed_mps} m/s ({self.duration_s:.0f} s of a "
                f"{SPOT_CAM_IR_HZ} Hz stream), thermal {self.sensor.width}x{self.sensor.height}, "
                f"{targets} targets, {distractors} distractors")
