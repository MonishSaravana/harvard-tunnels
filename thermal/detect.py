"""Hot-spot detection by difference against a local background, in one frame.

No learned detection anywhere in this application. A hot spot is a connected
region that sits far enough above the background estimated around it, and the
background is estimated inside the same frame so that the sensor's bias and
drift, which are common to the whole frame, cancel out.

The background estimate is deliberately not a mean. A hot region pulls a mean
toward itself and hides itself. It works in three steps:

1. a median per tile on a coarse grid, so a hot region has to fill most of a
   tile before it moves that tile's estimate;
2. a low quantile over the 3x3 neighbourhood of tile medians, so a tile that a
   hot region does fill borrows its background from its cooler neighbours;
3. bilinear interpolation back to full resolution, so the estimate follows the
   slow structure of the frame, which the array's fixed non-uniformity pattern
   and a long corridor both have.

`detect_absolute` is here as the comparison, not as an alternative: it is the
fixed-threshold detector the design argues against, kept so the argument can be
scored instead of asserted.

What this cannot see, measured on a 640x512 frame and pinned in
`tests/test_thermal_detect.py`:

- **Anything smaller than `min_area_px`**, however hot it is. Forty pixels at
  the payload's 69-degree field of view is about 1.4 cm across at a metre,
  2.7 cm at two and 6.8 cm at five. The floor is geometric, not thermal.
- **The middle of a warm area wider than the 3x3 tile window**, which is
  255x240 px on that frame, or roughly 0.9 m across at two metres. Past that
  size a region becomes its own background: the edge still fires and the
  region is still found, but what is reported is a band around the warm thing
  rather than the warm thing, and its measured size is the band's. Coarser
  tiles widen that limit and lose fine structure; it is the knob to reach for
  in a tunnel of warm walls.

Neither is a bug to be fixed here. They are what measuring difference instead
of temperature costs, and that trade is the right one for a sensor whose
absolute reading is uncalibrated: a warm pocket lifts a whole frame at once
and a fixed threshold fires on all of it.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .frames import CELSIUS, RELATIVE, ThermalFrame, unit_suffix


@dataclass(frozen=True)
class DetectorConfig:
    """Thresholds per unit system; a colourised stream has no Celsius scale.

    delta_relative is not a conversion of delta_celsius. It is a separate
    threshold in a fraction of the frame's own dynamic range, and a detection
    found under it cannot be reported in Celsius. It has to sit much higher than
    it looks, because auto-gain stretches a quiet frame until ordinary structure
    fills the range, and it moves with whatever else is in frame. That
    instability is the cost of the degraded mode, not a tuning problem.
    """

    delta_celsius: float = 6.0
    delta_relative: float = 0.40
    tile_rows: int = 6
    tile_cols: int = 8
    neighbourhood: int = 3
    background_quantile: float = 25.0
    min_area_px: int = 40
    # The peak has to clear the threshold by a fraction of it, not by a fixed
    # number: a margin in Celsius means nothing in a colourised frame's units.
    peak_margin_fraction: float = 0.25

    def threshold(self, units: str) -> float:
        if units == CELSIUS:
            return self.delta_celsius
        if units == RELATIVE:
            return self.delta_relative
        raise ValueError(f"Unknown thermal units {units!r}")

    def scaled_for(self, frame: ThermalFrame) -> "DetectorConfig":
        """Keep the tile grid and minimum area sensible on a small test frame."""
        pixels = frame.intrinsics.width * frame.intrinsics.height
        reference = 640 * 512
        if pixels >= reference:
            return self
        scale = max(pixels / reference, 1e-6)
        from dataclasses import replace
        return replace(self, min_area_px=max(8, int(round(self.min_area_px * scale))))


@dataclass(frozen=True)
class HotRegion:
    region_id: str
    frame_id: str
    mask: np.ndarray
    units: str
    peak_delta: float
    median_delta: float
    area_px: int
    centroid_px: tuple[float, float]
    background: float
    peak_value: float

    @property
    def box_xyxy(self) -> tuple[int, int, int, int]:
        yy, xx = np.nonzero(self.mask)
        return int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)

    def describe(self) -> str:
        suffix = unit_suffix(self.units)
        return (f"{self.region_id}: {self.area_px} px, peak {self.peak_delta:+.1f}{suffix} "
                f"over a background of {self.background:.1f}{suffix.strip() or ''}")


@dataclass
class FrameDetections:
    frame_id: str
    timestamp_s: float
    units: str
    ambient: float
    regions: list[HotRegion]
    background: np.ndarray = field(repr=False)
    delta: np.ndarray = field(repr=False)

    def __len__(self) -> int:
        return len(self.regions)

    @property
    def mask(self) -> np.ndarray:
        combined = np.zeros(self.delta.shape, dtype=bool)
        for region in self.regions:
            combined |= region.mask
        return combined


def _axis_weights(centres: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    position = np.arange(length, dtype=np.float64)
    index = np.clip(np.searchsorted(centres, position) - 1, 0, len(centres) - 2)
    span = centres[index + 1] - centres[index]
    fraction = np.clip((position - centres[index]) / span, 0.0, 1.0)
    return index, fraction


def _upsample(coarse: np.ndarray, height: int, width: int) -> np.ndarray:
    """Bilinear interpolation from tile centres back to pixels."""
    rows, cols = coarse.shape
    y_edges = np.linspace(0, height, rows + 1)
    x_edges = np.linspace(0, width, cols + 1)
    y_centres = (y_edges[:-1] + y_edges[1:]) / 2.0
    x_centres = (x_edges[:-1] + x_edges[1:]) / 2.0
    iy, fy = _axis_weights(y_centres, height)
    ix, fx = _axis_weights(x_centres, width)
    top = coarse[iy][:, ix] * (1 - fx) + coarse[iy][:, ix + 1] * fx
    bottom = coarse[iy + 1][:, ix] * (1 - fx) + coarse[iy + 1][:, ix + 1] * fx
    return top * (1 - fy)[:, None] + bottom * fy[:, None]


def background_map(values: np.ndarray, config: DetectorConfig = DetectorConfig()
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Return the full-resolution background estimate and the coarse tile medians."""
    height, width = values.shape
    rows = max(2, min(config.tile_rows, height))
    cols = max(2, min(config.tile_cols, width))
    y_edges = np.linspace(0, height, rows + 1).astype(int)
    x_edges = np.linspace(0, width, cols + 1).astype(int)
    tiles = np.empty((rows, cols), dtype=np.float64)
    for i in range(rows):
        for j in range(cols):
            tiles[i, j] = np.median(values[y_edges[i]:y_edges[i + 1],
                                           x_edges[j]:x_edges[j + 1]])
    pad = config.neighbourhood // 2
    padded = np.pad(tiles, pad, mode="edge")
    local = np.empty_like(tiles)
    for i in range(rows):
        for j in range(cols):
            window = padded[i:i + config.neighbourhood, j:j + config.neighbourhood]
            local[i, j] = np.percentile(window, config.background_quantile)
    return _upsample(local, height, width), tiles


def detect_hot_regions(frame: ThermalFrame, config: DetectorConfig = DetectorConfig()
                       ) -> FrameDetections:
    """Connected regions whose difference from the local background clears the threshold."""
    frame.validate()
    config = config.scaled_for(frame)
    values = frame.values.astype(np.float64)
    background, _ = background_map(values, config)
    delta = values - background
    threshold = config.threshold(frame.units)
    labels, count = ndimage.label(delta >= threshold)
    regions: list[HotRegion] = []
    for index, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        window = labels[slices] == index
        area = int(window.sum())
        if area < config.min_area_px:
            continue
        window_delta = delta[slices][window]
        peak = float(window_delta.max())
        if peak < threshold * (1.0 + config.peak_margin_fraction):
            continue
        mask = np.zeros(values.shape, dtype=bool)
        mask[slices] = window
        yy, xx = np.nonzero(mask)
        regions.append(HotRegion(
            f"{frame.frame_id}-r{len(regions):02d}", frame.frame_id, mask, frame.units,
            peak, float(np.median(window_delta)), area,
            (float(xx.mean()), float(yy.mean())),
            float(np.median(background[slices][window])),
            float(values[slices][window].max())))
    regions.sort(key=lambda region: region.peak_delta, reverse=True)
    return FrameDetections(frame.frame_id, frame.timestamp_s, frame.units,
                           float(np.median(values)), regions, background, delta)


def detect_absolute(frame: ThermalFrame, threshold: float,
                    config: DetectorConfig = DetectorConfig()) -> FrameDetections:
    """The fixed-threshold comparison: no background estimate, no bias rejection."""
    frame.validate()
    config = config.scaled_for(frame)
    values = frame.values.astype(np.float64)
    labels, _ = ndimage.label(values >= threshold)
    regions: list[HotRegion] = []
    for index, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        window = labels[slices] == index
        area = int(window.sum())
        if area < config.min_area_px:
            continue
        mask = np.zeros(values.shape, dtype=bool)
        mask[slices] = window
        yy, xx = np.nonzero(mask)
        window_values = values[slices][window]
        regions.append(HotRegion(
            f"{frame.frame_id}-a{len(regions):02d}", frame.frame_id, mask, frame.units,
            float(window_values.max() - threshold), float(np.median(window_values) - threshold),
            area, (float(xx.mean()), float(yy.mean())), threshold, float(window_values.max())))
    regions.sort(key=lambda region: region.peak_delta, reverse=True)
    return FrameDetections(frame.frame_id, frame.timestamp_s, frame.units,
                           float(np.median(values)), regions,
                           np.full(values.shape, threshold), values - threshold)


def temporal_delta_std(values: np.ndarray) -> np.ndarray:
    """Per-pixel standard deviation over a stationary burst, with the drift removed.

    Each frame's median is subtracted first, so a global offset that moves
    between frames does not show up as per-pixel variance. What is left is what
    separates a flickering plume from a steady hot pipe. It is only meaningful
    while the robot is still: motion puts a moving edge under every pixel.
    """
    stack = np.asarray(values, dtype=np.float64)
    if stack.ndim != 3 or len(stack) < 2:
        raise ValueError("Temporal variance needs a stack of at least two frames")
    centred = stack - np.median(stack, axis=(1, 2))[:, None, None]
    return centred.std(axis=0)
