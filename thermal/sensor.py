"""What the camera does to the scene before the detector sees it.

The figures here are plausible stand-ins, not measurements from a Spot CAM+IR.
They are chosen to reproduce the failure that drives the whole design: a global
offset that moves between frames and between runs, so an absolute threshold
tuned on one run is wrong on the next, while a within-frame difference survives.

Four terms, in the order they are applied:

- bias: one constant offset per run, drawn inside the published +/-5 C
  radiometric accuracy. Common-mode across the frame, so delta-T removes it.
- drift: a slow global offset that moves during a run. Also common-mode.
- non-uniformity: a fixed low-frequency pattern across the array, the residual
  left after a flat-field correction. Not common-mode, so this is the term a
  local background estimate has to absorb and a global one does not.
- noise: independent per-pixel per-frame.
"""

from dataclasses import dataclass

import numpy as np

from .frames import CELSIUS, RELATIVE

SPOT_CAM_IR_WIDTH = 640
SPOT_CAM_IR_HEIGHT = 512
SPOT_CAM_IR_HZ = 7.5
# From the Spot CAM+IR datasheet: "FoV = 69 x 56" for the IR camera, alongside
# the 640x512 resolution and 7.5 Hz above. Square pixels at that resolution make
# 69 degrees across imply 57.6 down, against the 56 stated, so the two agree to
# about a degree and a half and one focal length describes both axes.
#
# This was 32 degrees until the datasheet was read, carried as an explicitly
# flagged assumption. It was wrong by more than a factor of two, and it is not a
# cosmetic number: it sets the focal length every projection uses, so a region at
# the edge of the frame 5 m away was being placed 1.4 m off the camera axis when
# the truth is 3.4 m. Everything placed off-centre was pulled towards the middle.
SPOT_CAM_IR_HFOV_DEG = 69.0
SPOT_CAM_IR_VFOV_DEG = 56.0

# Also from the datasheet, and the reason a decode can be judged plausible at
# all: the scene temperature range is -40 to +160 C in high gain and -40 to
# +550 C in low gain. A frame outside that is not a frame.
SPOT_CAM_IR_SCENE_C = (-40.0, 550.0)
SPOT_CAM_IR_HIGH_GAIN_C = (-40.0, 160.0)


@dataclass(frozen=True)
class SensorModel:
    width: int = SPOT_CAM_IR_WIDTH
    height: int = SPOT_CAM_IR_HEIGHT
    accuracy_c: float = 5.0        # published +/-5 C, applied as a per-run bias
    drift_c: float = 4.0           # peak slow offset during a run
    drift_period_s: float = 90.0
    nonuniformity_c: float = 0.5   # peak fixed pattern across the array
    noise_c: float = 0.08          # per-pixel, per-frame
    quantisation_c: float = 0.04
    # Optical and motion blur, as a Gaussian sigma in pixels. Off by default,
    # because the fixture's published numbers were measured without it and
    # turning it on everywhere would move them silently. It exists because the
    # fixture renders flat boxes with exact ray casting, which makes edges
    # sharper than any real lens produces, and a picture of that is a
    # misleading thing to show someone as "what the camera sees".
    blur_px: float = 0.0
    seed: int = 20261123

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Sensor dimensions must be positive")
        for name in ("accuracy_c", "drift_c", "nonuniformity_c", "noise_c",
                     "quantisation_c", "blur_px"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")

    @property
    def bias_c(self) -> float:
        """One offset for the whole run, inside the published accuracy band."""
        return float(np.random.default_rng(self.seed).uniform(-self.accuracy_c, self.accuracy_c))

    def drift_at(self, timestamp_s: float) -> float:
        """Two incommensurate periods, so the offset does not repeat within a run."""
        p = self.drift_period_s
        return float(self.drift_c * (0.62 * np.sin(2 * np.pi * timestamp_s / p)
                                     + 0.38 * np.sin(2 * np.pi * timestamp_s / (p * 0.37) + 1.1)))

    def nonuniformity(self) -> np.ndarray:
        """A fixed smooth pattern, the same for every frame of a run."""
        rng = np.random.default_rng(self.seed + 1)
        v = np.linspace(-1, 1, self.height)[:, None]
        u = np.linspace(-1, 1, self.width)[None, :]
        pattern = np.zeros((self.height, self.width))
        for _ in range(3):
            au, av = rng.uniform(0.4, 1.6, 2)
            phase_u, phase_v = rng.uniform(0, 2 * np.pi, 2)
            pattern += np.cos(np.pi * au * u + phase_u) * np.cos(np.pi * av * v + phase_v)
        peak = np.abs(pattern).max()
        return (pattern / peak * self.nonuniformity_c) if peak else pattern

    def measure(self, apparent_c: np.ndarray, timestamp_s: float, frame_index: int,
                *, radiometric: bool = True) -> tuple[np.ndarray, str]:
        """Apparent scene temperature in, sensor reading out.

        radiometric=False stands in for a colourised-only stream: per-frame
        auto-gain to 0-1, which is what a display pipeline does and what
        destroys both the Celsius scale and comparability between frames.
        """
        if apparent_c.shape != (self.height, self.width):
            raise ValueError("Scene render does not match the sensor array size")
        rng = np.random.default_rng((self.seed, frame_index))
        scene = apparent_c
        if self.blur_px > 0:
            # Before the sensor terms, not after: a lens blurs the scene, and
            # the array's own fixed pattern and read noise are added to what
            # lands on it. Blurring afterwards would smooth the noise too.
            from scipy.ndimage import gaussian_filter
            scene = gaussian_filter(scene, sigma=self.blur_px, mode="nearest")
        values = scene + self.bias_c + self.drift_at(timestamp_s) + self.nonuniformity()
        values = values + rng.normal(0.0, self.noise_c, values.shape)
        if self.quantisation_c > 0:
            values = np.round(values / self.quantisation_c) * self.quantisation_c
        if radiometric:
            return values.astype(np.float32), CELSIUS
        return colourise(values), RELATIVE


def colourise(values_c: np.ndarray, *, low_percentile: float = 1.0,
              high_percentile: float = 99.0) -> np.ndarray:
    """Per-frame auto-gain to 0-1, the way a colourised stream is produced.

    The span is thrown away, so a 30 C difference and a 3 C difference can come
    back looking the same. Downstream code must not treat the result as Celsius.
    """
    low, high = np.percentile(values_c, [low_percentile, high_percentile])
    span = float(high - low)
    if span <= 0:
        return np.zeros_like(values_c, dtype=np.float32)
    return np.clip((values_c - low) / span, 0.0, 1.0).astype(np.float32)
