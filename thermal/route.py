"""Where a finding is, said the way a steamfitter would say it.

A tunnel is effectively one-dimensional, so the useful address of a hot spot is
a distance along a known route from a named door or junction, which side it is
on, and roughly how high. That address survives things a 3D position does not.

Odometry drifts. Over a few hundred metres the robot's idea of where it is
wanders, and every position derived from it wanders with it. Two things keep the
address honest:

- the offset from the robot to the finding is measured now, by the depth and
  thermal cameras, so it carries no accumulated error at all;
- the robot's own position along the route is reset every time it sees a
  fiducial at a door or a junction, which Spot detects natively.

So the address is built as "distance to the last anchor the robot actually saw,
plus distance travelled since, plus the offset measured right now". Only the
middle term can drift, and an anchor every so often bounds it. That is why this
comes before full 3D placement rather than after it.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

from .frames import FiducialSighting

UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class Anchor:
    """A fiducial at a known place on the route."""

    name: str
    position_m: np.ndarray
    along_m: float
    tag_id: int | None = None
    # The tag's own heading in the frame of the walk that recorded this route.
    # On a later visit the same tag is measured again, and the difference is
    # the heading drift of that visit's odometry, which is the one thing a
    # robot can measure about its own frame error without being told it.
    yaw_rad: float | None = None

    def summary(self) -> dict:
        return {"name": self.name, "position_m": list(map(float, self.position_m)),
                "along_m": self.along_m, "tag_id": self.tag_id, "yaw_rad": self.yaw_rad}



@dataclass(frozen=True)
class RoutePosition:
    """A place, relative to the route."""

    along_m: float
    lateral_m: float          # positive to the left of the direction of travel
    height_m: float           # above the floor the robot is standing on
    anchor: str | None = None
    from_anchor_m: float = 0.0

    @property
    def side(self) -> str:
        if abs(self.lateral_m) < 0.25:
            return "centre"
        return "left" if self.lateral_m > 0 else "right"

    def describe(self) -> str:
        """Where this is, in words someone can walk to without a diagram.

        Three numbers, each measured from something a person can see: how far
        along the walk, how far to one side of it, and how far off the floor.
        The wording stays neutral about the space, because the same address has
        to read sensibly in a tunnel and in a room on a first session. Earlier
        this said "on the centreline", which means nothing in a classroom.
        """
        where = (f"{self.from_anchor_m:.1f} m past {self.anchor}" if self.anchor
                 else f"{self.along_m:.1f} m along the walk")
        offset = abs(self.lateral_m)
        side = ("straight ahead" if self.side == "centre"
                else f"{offset:.1f} m to the {self.side}")
        return f"{where}, {side}, {self.height_m:.1f} m off the floor"

    def summary(self) -> dict:
        return {"along_m": self.along_m, "lateral_m": self.lateral_m,
                "height_m": self.height_m, "side": self.side,
                "anchor": self.anchor, "from_anchor_m": self.from_anchor_m,
                "description": self.describe()}


@dataclass
class Route:
    """A saved walk: a polyline, the anchors on it, and how high the camera rode."""

    name: str
    points: np.ndarray
    anchors: list[Anchor] = field(default_factory=list)
    camera_height_m: float = 0.55

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=float)
        if self.points.ndim != 2 or self.points.shape[1] != 3 or len(self.points) < 2:
            raise ValueError("A route needs at least two 3D points")
        steps = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.cumulative = np.concatenate([[0.0], np.cumsum(steps)])

    @property
    def length_m(self) -> float:
        return float(self.cumulative[-1])

    def direction_at(self, along_m: float) -> np.ndarray:
        """Unit direction of travel, flattened to horizontal."""
        index = int(np.clip(np.searchsorted(self.cumulative, along_m) - 1,
                            0, len(self.points) - 2))
        direction = self.points[index + 1] - self.points[index]
        direction[2] = 0.0
        norm = np.linalg.norm(direction)
        return direction / norm if norm > 1e-9 else np.array([0.0, 1.0, 0.0])

    def point_at(self, along_m: float) -> np.ndarray:
        along = float(np.clip(along_m, 0.0, self.length_m))
        index = int(np.clip(np.searchsorted(self.cumulative, along) - 1,
                            0, len(self.points) - 2))
        span = self.cumulative[index + 1] - self.cumulative[index]
        fraction = 0.0 if span <= 1e-9 else (along - self.cumulative[index]) / span
        return self.points[index] + (self.points[index + 1] - self.points[index]) * fraction

    def project(self, point: np.ndarray) -> tuple[float, float]:
        """Closest point on the route: distance along it, and signed offset to the left."""
        point = np.asarray(point, dtype=float)
        starts, ends = self.points[:-1], self.points[1:]
        spans = ends - starts
        lengths = np.einsum("ij,ij->i", spans, spans)
        lengths[lengths < 1e-12] = 1e-12
        t = np.clip(np.einsum("ij,ij->i", point - starts, spans) / lengths, 0.0, 1.0)
        closest = starts + spans * t[:, None]
        flat = np.linalg.norm((closest - point)[:, :2], axis=1)
        index = int(flat.argmin())
        along = float(self.cumulative[index] + t[index] * np.linalg.norm(spans[index]))
        offset = point - closest[index]
        direction = self.direction_at(along)
        left = np.cross(UP, direction)
        return along, float(np.dot(offset, left))

    def anchor_before(self, along_m: float) -> Anchor | None:
        earlier = [a for a in self.anchors if a.along_m <= along_m + 1e-6]
        return max(earlier, key=lambda a: a.along_m) if earlier else None

    def height_above_floor(self, world_z: float, along_m: float) -> float:
        """Height measured from the floor, not from the frame's zero.

        The route was walked by a robot whose body rode `camera_height_m` above
        the floor, so the route itself marks where the floor is at every point.
        A raw z is relative to wherever the odometry frame started, which is not
        the floor and is different every run; this is the same number in both.
        """
        return float(world_z) - float(self.point_at(along_m)[2]) + self.camera_height_m

    def locate(self, point: np.ndarray, *, use_anchors: bool = True) -> RoutePosition:
        """Place a world point against this route, as truth. See RouteTracker for a run."""
        along, lateral = self.project(point)
        height = self.height_above_floor(point[2], along)
        anchor = self.anchor_before(along) if use_anchors else None
        return RoutePosition(along, lateral, height,
                             anchor.name if anchor else None,
                             along - anchor.along_m if anchor else along)

    def summary(self) -> dict:
        return {"name": self.name, "length_m": self.length_m,
                "points_m": np.round(self.points, 3).tolist(),
                "camera_height_m": self.camera_height_m,
                "anchors": [a.summary() for a in self.anchors]}

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.summary(), indent=2) + "\n")
        return path

    @classmethod
    def load(cls, path: Path) -> "Route":
        data = json.loads(Path(path).read_text())
        anchors = [Anchor(a["name"], np.asarray(a["position_m"], dtype=float),
                          float(a["along_m"]), a.get("tag_id"), a.get("yaw_rad"))
                   for a in data["anchors"]]

        return cls(data["name"], np.asarray(data["points_m"], dtype=float), anchors,
                   float(data.get("camera_height_m", 0.55)))

    @classmethod
    def from_walk(cls, name: str, positions: np.ndarray, anchors: list[tuple[str, np.ndarray]],
                  camera_height_m: float = 0.55) -> "Route":
        """Build a route from a walk, placing each anchor at its closest point on it."""
        route = cls(name, positions, [], camera_height_m)
        route.anchors = [Anchor(anchor_name, np.asarray(position, dtype=float),
                                route.project(position)[0])
                         for anchor_name, position in anchors]
        route.anchors.sort(key=lambda a: a.along_m)
        return route


class RouteTracker:
    """Distance along the route, from odometry, reset by fiducials.

    A run is assumed to start at the beginning of the saved route, because the
    robot's odometry frame has no fixed relationship to a route saved on another
    day. If it starts somewhere else, the first fiducial corrects it, which is
    another reason to put a tag at the door.

    `use_anchors=False` is the comparison: the same odometry with no resets, so
    the cost of drift over a route can be measured instead of assumed.
    """

    def __init__(self, route: Route, *, use_anchors: bool = True):
        self.route = route
        self.use_anchors = use_anchors
        self.along_m = 0.0
        self.last_position: np.ndarray | None = None
        self.anchor: Anchor | None = None
        self.along_at_anchor = 0.0
        self.travelled_since_anchor = 0.0
        self.yaw_correction_rad = 0.0
        self.resets = 0

    def update(self, reported_position: np.ndarray,
               sighting: FiducialSighting | None = None) -> float:
        position = np.asarray(reported_position, dtype=float)
        if self.last_position is not None:
            step = float(np.linalg.norm(position - self.last_position))
            self.along_m += step
            self.travelled_since_anchor += step
        self.last_position = position
        if sighting is not None and self.use_anchors:
            anchor = self._anchor_for(sighting)
            if anchor is not None:
                # The tag is at a known distance along the route, and the offset
                # from the robot to it was measured now, so the robot's own
                # distance follows without any of the accumulated error.
                forward = self.route.direction_at(anchor.along_m)
                self.along_m = anchor.along_m - float(np.dot(sighting.offset_m, forward))
                self.anchor = anchor
                self.along_at_anchor = anchor.along_m
                self.travelled_since_anchor = 0.0
                self.yaw_correction_rad = -self._yaw_error(anchor, sighting)
                self.resets += 1

        return self.along_m

    @staticmethod
    def _yaw_error(anchor: Anchor, sighting: FiducialSighting) -> float:
        """How far this run's frame has turned away from the frame the route was walked in.

        A tag does not move between visits, so the change in its measured
        heading is the change in the frame measuring it. When the route was
        recorded without a heading, or the robot does not report one, the
        sighting's own figure is used, which is how the synthetic scene feeds
        in the drift it injected.
        """
        if anchor.yaw_rad is None or sighting.tag_yaw_rad is None:
            return float(sighting.yaw_error_rad)
        difference = float(sighting.tag_yaw_rad) - float(anchor.yaw_rad)
        return float(np.arctan2(np.sin(difference), np.cos(difference)))

    def _anchor_for(self, sighting: FiducialSighting) -> Anchor | None:

        for anchor in self.route.anchors:
            if anchor.tag_id == sighting.tag_id or anchor.name == sighting.name:
                return anchor
        return None

    def locate(self, world_point: np.ndarray, camera_position: np.ndarray) -> RoutePosition:
        """Address a point seen from here: anchor, plus travel, plus what is measured now."""
        offset = np.asarray(world_point, dtype=float) - np.asarray(camera_position, dtype=float)
        if self.yaw_correction_rad:
            offset = _rotate_z(offset, self.yaw_correction_rad)
        forward = self.route.direction_at(self.along_m)
        left = np.cross(UP, forward)
        along = self.along_m + float(np.dot(offset, forward))
        lateral = float(np.dot(offset, left))
        height = self.route.height_above_floor(
            float(np.asarray(camera_position, dtype=float)[2] + offset[2]), along)
        anchor = self.anchor if self.use_anchors else None
        return RoutePosition(along, lateral, height,
                             anchor.name if anchor else None,
                             along - self.along_at_anchor if anchor else along)


def _rotate_z(vector: np.ndarray, angle_rad: float) -> np.ndarray:
    cos, sin = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([cos * vector[0] - sin * vector[1],
                     sin * vector[0] + cos * vector[1], vector[2]])


def fuse_route_positions(positions: list[RoutePosition], route: Route) -> RoutePosition:
    """One address from several sightings: the median of each part.

    A median rather than a mean because one bad sighting, from a mask that
    caught the wall behind the pipe, should not drag the address down the
    tunnel.
    """
    if not positions:
        raise ValueError("No route positions to fuse")
    along = float(np.median([p.along_m for p in positions]))
    lateral = float(np.median([p.lateral_m for p in positions]))
    height = float(np.median([p.height_m for p in positions]))
    named = [p.anchor for p in positions if p.anchor]
    # The most-named anchor, and on an even split the one seen first. Taking
    # the max over a set would depend on set iteration order, so the same run
    # could address a finding differently from one process to the next.
    anchor_name = max(dict.fromkeys(named), key=named.count) if named else None

    anchor = next((a for a in route.anchors if a.name == anchor_name), None)
    return RoutePosition(along, lateral, height, anchor_name,
                         along - anchor.along_m if anchor else along)


def track_observations(route: Route, frames, observations, *, use_anchors: bool = True
                       ) -> tuple[dict[str, RoutePosition], RouteTracker]:
    """Replay a run to address every observation. One pass, two possible settings.

    The observations are already placed; this only decides what to call where
    they are. Running it twice, with and without anchors, costs one more replay
    and makes the benefit of the anchors measurable rather than asserted.
    """
    tracker = RouteTracker(route, use_anchors=use_anchors)
    by_frame: dict[str, list] = {}
    for observation in observations:
        by_frame.setdefault(observation.frame_id, []).append(observation)
    located: dict[str, RoutePosition] = {}
    for frame in frames:
        camera = frame.thermal.T_world_camera[:3, 3]
        tracker.update(camera, frame.fiducial)
        for observation in by_frame.get(frame.frame_id, []):
            located[observation.observation_id] = tracker.locate(observation.center, camera)
    return located, tracker


def route_from_frames(name: str, frames, camera_height_m: float = 0.55) -> Route:
    """Build a route from a walk, taking its anchors from the tags that were seen.

    This is what a first visit produces. Each tag's position is the camera
    position plus the offset measured when it was seen, so the anchors are in
    the same frame as the walk. A later visit loads this file and measures
    itself against it.
    """
    positions = np.array([frame.thermal.T_world_camera[:3, 3] for frame in frames])
    seen: dict[int, tuple[str, np.ndarray, float, float | None]] = {}
    for frame in frames:
        sighting = frame.fiducial
        if sighting is None:
            continue
        position = frame.thermal.T_world_camera[:3, 3] + np.asarray(sighting.offset_m)
        previous = seen.get(sighting.tag_id)
        if previous is None or sighting.range_m < previous[2]:
            # The closest sighting, because that is where both the position and
            # the heading are measured best.
            seen[sighting.tag_id] = (sighting.name, position, sighting.range_m,
                                     sighting.tag_yaw_rad)
    route = Route.from_walk(name, positions,
                            [(item[0], item[1]) for item in seen.values()],
                            camera_height_m=camera_height_m)
    tags = {item[0]: tag_id for tag_id, item in seen.items()}
    yaws = {item[0]: item[3] for item in seen.values()}
    route.anchors = [Anchor(a.name, a.position_m, a.along_m, tags.get(a.name),
                            yaws.get(a.name))
                     for a in route.anchors]
    return route

