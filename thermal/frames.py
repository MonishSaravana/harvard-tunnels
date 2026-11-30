"""A thermal image beside a known-pose RGB-D frame.

Two unit systems are carried deliberately. A radiometric stream gives per-pixel
apparent temperature in Celsius. A colourised-only stream gives relative
brightness with per-frame auto-gain, which cannot be converted to Celsius and
cannot be compared between frames. Whether the Spot CAM+IR stream delivers the
first has not been checked here, so nothing downstream may assume it: every
reported difference carries the units it was measured in.

Apparent temperature is what the sensor would read, not surface temperature.
Emissivity and reflected energy sit between the two and are not inverted here.
"""

from dataclasses import dataclass

import numpy as np

from scope.data import Intrinsics, RgbdFrame

CELSIUS = "celsius"
RELATIVE = "relative"
UNITS = (CELSIUS, RELATIVE)


def unit_suffix(units: str) -> str:
    return " C" if units == CELSIUS else " rel"


@dataclass(frozen=True)
class ThermalFrame:
    """values is HxW apparent temperature in C, or 0-1 relative brightness."""

    values: np.ndarray
    units: str
    intrinsics: Intrinsics
    T_world_camera: np.ndarray
    timestamp_s: float
    source: str
    frame_id: str

    @property
    def is_radiometric(self) -> bool:
        return self.units == CELSIUS

    def validate(self) -> None:
        self.intrinsics.validate()
        h, w = self.intrinsics.height, self.intrinsics.width
        if self.units not in UNITS:
            raise ValueError(f"{self.frame_id}: unknown thermal units {self.units!r}")
        if self.values.shape != (h, w) or not np.issubdtype(self.values.dtype, np.floating):
            raise ValueError(f"{self.frame_id}: thermal values must be floating HxW")
        if not np.isfinite(self.values).all():
            raise ValueError(f"{self.frame_id}: thermal values are not all finite")
        T = self.T_world_camera
        if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(
                T[3], [0, 0, 0, 1], atol=1e-6):
            raise ValueError(f"{self.frame_id}: invalid camera transform")
        R = T[:3, :3]
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-4) or not np.isclose(
                np.linalg.det(R), 1, atol=1e-4):
            raise ValueError(f"{self.frame_id}: camera rotation is not rigid")
        if not np.isfinite(self.timestamp_s):
            raise ValueError(f"{self.frame_id}: invalid timestamp")


@dataclass(frozen=True)
class FiducialSighting:
    """A tag the robot reported seeing, and where it was relative to the robot.

    This is a measurement, not truth: the offset is in the robot's own frame,
    carrying whatever drift that frame has. Spot detects AprilTags natively
    through the world object service, with its body cameras rather than the
    payload, so a tag does not have to be in the thermal camera's view.
    """

    tag_id: int
    name: str
    offset_m: np.ndarray        # camera to tag, in the reported world frame
    # How far the reported frame's heading has drifted, when something knows.
    # A synthetic scene knows because it injected the drift. A robot does not,
    # and reports the tag's own heading instead, which the route turns into the
    # same number by comparing it with the heading recorded when the route was
    # walked. Either way it is a measurement about the frame, not about the tag.
    yaw_error_rad: float = 0.0
    range_m: float = 0.0
    tag_yaw_rad: float | None = None



@dataclass(frozen=True)
class InspectionFrame:
    """One capture: thermal, RGB-D, and evaluation-only truth from a synthetic scene.

    rgbd is None when depth was not captured. Detection needs only the thermal
    image, so a run that is scoring the detector can skip it; placing a finding
    in 3D cannot, and asks for it through `require_rgbd` rather than reading a
    frame of zeros.

    surface_ids and truth are None for anything measured. They index the scene's
    surfaces and are never read by the detector or the mapping path.
    """

    thermal: ThermalFrame
    rgbd: RgbdFrame | None = None
    surface_ids: np.ndarray | None = None
    truth: dict | None = None
    fiducial: FiducialSighting | None = None

    def require_rgbd(self) -> RgbdFrame:
        if self.rgbd is None:
            raise ValueError(f"{self.frame_id}: this frame carries no depth, so a finding "
                             f"cannot be placed from it")
        return self.rgbd

    @property
    def frame_id(self) -> str:
        return self.thermal.frame_id

    @property
    def timestamp_s(self) -> float:
        return self.thermal.timestamp_s

    def validate(self) -> None:
        self.thermal.validate()
        if self.rgbd is not None:
            self.rgbd.validate()
        if self.surface_ids is not None and self.surface_ids.shape != self.thermal.values.shape:
            raise ValueError(f"{self.frame_id}: truth ids do not match the thermal frame")
