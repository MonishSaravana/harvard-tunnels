"""What a session learned about this payload, kept for the next one.

Three things about the Spot CAM+IR are assumed rather than measured, and all
three are written down in `ThermalCalibration`: where the thermal camera points,
where it sits relative to the depth camera, and what its absolute readings are
offset by. A bring-up can learn all three, and before this there was nowhere to
put the answers, so every session started from the same assumptions as the last.

This is that place. It stores what was learned, where each answer came from, and
what it is worth — because an alignment judged by eye at four metres and an
extrinsic reported by the payload are not the same kind of fact, and a file that
recorded them identically would be lying by omission.

Nothing here commands the robot. It is a dataclass and a JSON file.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime
import json
from pathlib import Path

# Where the overlay alignment came from. The distinction matters more than the
# number: one of these is a measurement and the other is a human judgement.
FROM_NOTHING = "none"
FROM_PAYLOAD = "reported"
FROM_EYE = "aligned_by_eye"

FILENAME = "calibration.json"


@dataclass(frozen=True)
class StoredCalibration:
    """One payload's answers, with the provenance of each.

    Every field is optional because a session that learns one thing and not the
    others is the ordinary case, not a failure.
    """

    # Where the IR camera was pointing when the run was set up. Later runs
    # compare against these to catch a camera that has been knocked.
    expected_pan_deg: float | None = None
    expected_tilt_deg: float | None = None

    # The nudge that lines the thermal image up over the visual one, in thermal
    # pixels. This is not an extrinsic: see `overlay_note`.
    overlay_dx_px: float = 0.0
    overlay_dy_px: float = 0.0
    overlay_source: str = FROM_NOTHING
    # The distance the alignment was judged at, when a person judged it.
    aligned_at_m: float | None = None

    # How far the payload's absolute readings sat from something of known
    # temperature. Differences within a frame do not carry this; findings are
    # differences, so this changes none of them.
    temperature_offset_c: float | None = None
    reference_c: float | None = None

    when: str = ""

    # -- questions the page asks ---------------------------------------------

    @property
    def has_pointing(self) -> bool:
        return self.expected_pan_deg is not None and self.expected_tilt_deg is not None

    @property
    def has_overlay(self) -> bool:
        return self.overlay_source != FROM_NOTHING

    @property
    def has_temperature(self) -> bool:
        return self.temperature_offset_c is not None

    @property
    def overlay_offset(self) -> tuple[float, float]:
        return (self.overlay_dx_px, self.overlay_dy_px)

    def overlay_note(self) -> str:
        """What the alignment is worth, in words an operator can act on.

        The two sources are not interchangeable and the wording says so. A
        reported transform is a measurement the payload made of itself. An
        alignment by eye is one person's judgement at one distance, and it gets
        worse as things come closer, because the error it corrects is parallax
        and parallax varies with range.
        """
        if self.overlay_source == FROM_PAYLOAD:
            return ("The payload reported where its cameras sit, so the overlay uses "
                    "a measured position rather than a guess. It should hold at any "
                    "distance.")
        if self.overlay_source == FROM_EYE:
            at = (f" at about {self.aligned_at_m:.0f} m"
                  if self.aligned_at_m else "")
            return (f"Lined up by eye{at}. It stays right at roughly that distance and "
                    f"drifts as things come closer, because what it corrects is the gap "
                    f"between the two lenses. Good enough to point at something; not a "
                    f"measurement.")
        return ("Not aligned. The two cameras are treated as sharing one lens, which "
                "they do not, so the thermal image sits slightly off the visual one — "
                "most visibly on close things.")

    def summary(self) -> list[str]:
        """The whole state as sentences, for a page rather than a file.

        Deliberately not field names: the operator is never asked to read
        `diagnostics.json`, and a wizard that lists its own internals is a wizard
        that has given up on explaining itself.
        """
        lines = []
        if self.has_pointing:
            lines.append(f"The camera's aim is recorded: {self.expected_pan_deg:.0f}° "
                         f"across and {self.expected_tilt_deg:.0f}° up or down. A later "
                         f"run checks against this and says if the camera has moved.")
        else:
            lines.append("The camera's aim has not been recorded, so nothing will "
                         "notice if it gets knocked between runs.")
        lines.append(self.overlay_note())
        if self.has_temperature:
            lines.append(f"Absolute readings are {self.temperature_offset_c:+.1f} C "
                         f"from a reference of {self.reference_c:.1f} C. This shifts "
                         f"the numbers on the scale and changes no finding, because "
                         f"findings are differences within a frame.")
        else:
            lines.append("No temperature reference taken. Absolute readings carry the "
                         "payload's own offset; the differences a finding is made of "
                         "do not.")
        return lines

    # -- storage --------------------------------------------------------------

    def saved(self) -> dict:
        return {**asdict(self), "when": self.when or _now()}

    @classmethod
    def load(cls, directory: Path) -> "StoredCalibration":
        """Read what is stored, or return the empty state.

        A file that is missing, unreadable, or not what it should be is treated
        as absent. Starting from assumptions is the normal case; refusing to
        start because a file is malformed is not.
        """
        try:
            raw = json.loads((Path(directory) / FILENAME).read_text())
        except (OSError, ValueError):
            return cls()
        if not isinstance(raw, dict):
            return cls()
        fields = {f: raw.get(f) for f in cls().__dataclass_fields__ if f in raw}
        try:
            return _clean(cls(**fields))
        except TypeError:
            return cls()

    def save(self, directory: Path) -> Path:
        path = Path(directory) / FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.saved(), indent=2) + "\n")
        return path


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _clean(calibration: StoredCalibration) -> StoredCalibration:
    """Make a stored file safe to use, whatever it says.

    A calibration file is input like any other. A hand-edited nudge of ten
    thousand pixels should land as nothing rather than as a blank overlay.
    """
    def number(value, low, high, default=None):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return default
        if value != value:                     # NaN
            return default
        return max(low, min(high, value))

    source = calibration.overlay_source
    if source not in (FROM_NOTHING, FROM_PAYLOAD, FROM_EYE):
        source = FROM_NOTHING
    return replace(
        calibration,
        expected_pan_deg=number(calibration.expected_pan_deg, -180.0, 180.0),
        expected_tilt_deg=number(calibration.expected_tilt_deg, -90.0, 90.0),
        overlay_dx_px=number(calibration.overlay_dx_px, -512.0, 512.0, 0.0) or 0.0,
        overlay_dy_px=number(calibration.overlay_dy_px, -512.0, 512.0, 0.0) or 0.0,
        overlay_source=source,
        aligned_at_m=number(calibration.aligned_at_m, 0.1, 100.0),
        temperature_offset_c=number(calibration.temperature_offset_c, -50.0, 50.0),
        reference_c=number(calibration.reference_c, -50.0, 300.0))


def from_payload_geometry(cameras: list[dict]) -> dict | None:
    """What the payload's own camera report is worth to the overlay, if anything.

    `camera_geometry` writes down whatever the firmware returns. Whether that
    includes the two fields the overlay would need — a parent frame and a
    transform to the sensor — is a question about firmware that has never been
    answered against hardware. So this reports what is there in words, and does
    not convert anything.

    Returning the transform is deliberately not the same as using it. Nothing
    downstream consumes this yet: a wrong extrinsic applied confidently is worse
    than a known-absent one, and the check against a real recording has not
    happened.
    """
    if not cameras:
        return None
    for camera in cameras:
        if not isinstance(camera, dict):
            continue
        name = str(camera.get("name", "")).lower()
        if "ir" not in name and "thermal" not in name:
            continue
        pose = camera.get("base_tform_sensor")
        frame = camera.get("base_frame_name")
        intrinsics = camera.get("intrinsics") or {}
        focal = (intrinsics or {}).get("focal_length_px")
        return {"name": camera.get("name"),
                "has_position": bool(pose and frame),
                "has_focal_length": bool(focal),
                "frame": frame,
                "pose": pose,
                "focal_length_px": focal}
    return None


def describe_payload_geometry(reported: dict | None) -> str:
    """One sentence about what the payload said, for the page.

    Never a field name. The operator is told what it means for them, and the
    full reply goes to the run folder for whoever reads it afterwards.
    """
    if reported is None:
        return ("The payload did not say anything about where its cameras are, so the "
                "overlay has to be lined up by eye.")
    if reported["has_position"] and reported["has_focal_length"]:
        return ("The payload reported both where its thermal camera sits and what it "
                "sees. That is better than anything measured by hand here — but it has "
                "not been checked against a recording yet, so it is offered rather than "
                "applied.")
    if reported["has_position"]:
        return ("The payload reported where its thermal camera sits, but not its lens "
                "detail. The position is the part the overlay needs.")
    if reported["has_focal_length"]:
        return ("The payload reported its lens detail but not where the camera sits. "
                "The overlay needs the position, so it still has to be lined up by eye.")
    return ("The payload listed its cameras but filled in neither where they sit nor "
            "what they see, so the overlay has to be lined up by eye.")
