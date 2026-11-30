"""The output a facilities supervisor reads: a local folder, a plain file, and crops.

Everything is written to a folder on this machine. Nothing is uploaded, nothing
is fetched, and no part of this needs a network. That is deliberate: it is the
answer to the question an Operational Technology group asks first, and it is
cheaper to hold to from the start than to retrofit.

Each finding gets an address in two forms, the difference above its
surroundings, a thermal crop, a visual crop and a timestamp. If a previous visit
was given, it also says whether the finding is new, gone, hotter, cooler or
unchanged since then.

The report says what was measured and what was assumed. A supervisor reading it
should be able to tell which numbers to act on, and that the absolute
temperatures are not among them.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np

from .frames import CELSIUS, unit_suffix
from .repeat import GONE, NEW, Change

CROPS = "crops"
REPORT = "report.md"
PADDING_PX = 24


def thermal_box_to_depth(box_xyxy, thermal, depth) -> tuple[int, int, int, int]:
    """The same patch in the depth camera's pixels, under the co-located assumption."""
    x0, y0, x1, y1 = box_xyxy
    def to_depth(u, v):
        x = (u - thermal.cx) / thermal.fx
        y = (v - thermal.cy) / thermal.fy
        return (int(round(depth.fx * x + depth.cx)), int(round(depth.fy * y + depth.cy)))
    (u0, v0), (u1, v1) = to_depth(x0, y0), to_depth(x1, y1)
    return (max(0, min(u0, u1)), max(0, min(v0, v1)),
            min(depth.width, max(u0, u1)), min(depth.height, max(v0, v1)))


def _pad(box, width, height, padding=PADDING_PX):
    x0, y0, x1, y1 = box
    return (max(0, x0 - padding), max(0, y0 - padding),
            min(width, x1 + padding), min(height, y1 + padding))


@dataclass
class FindingReport:
    finding_id: str
    address: str
    position_m: list[float]
    peak_delta: float
    median_delta: float
    units: str
    sightings: int
    height_m: float
    first_seen: str
    status: str
    status_note: str
    suppressed: str | None
    suppressed_note: str
    thermal_crop: str | None
    visual_crop: str | None
    sigma_m: float
    closest_range_m: float

    def summary(self) -> dict:
        return vars(self)


def _crop_images(run, finding, folder: Path, index: int) -> tuple[str | None, str | None]:
    """Thermal and visual crops from the sighting with the strongest difference."""
    from .viewer import false_colour
    from PIL import Image

    best = max(finding.observations, key=lambda o: o.peak_delta)
    frame = next((f for f in run.frames if f.frame_id == best.frame_id), None)
    if frame is None:
        return None, None
    folder.mkdir(parents=True, exist_ok=True)
    values = frame.thermal.values
    box = _pad(best.box_xyxy, values.shape[1], values.shape[0])
    patch = values[box[1]:box[3], box[0]:box[2]]
    if patch.size == 0:
        return None, None
    low = float(np.percentile(values, 40))
    high = float(max(patch.max(), low + 1e-3))
    thermal_name = f"{CROPS}/{finding.finding_id}-thermal.png"
    Image.fromarray(false_colour(patch, low, high)).resize(
        (patch.shape[1] * 3, patch.shape[0] * 3), Image.NEAREST
    ).save(folder.parent / thermal_name)

    visual_name = None
    if frame.rgbd is not None:
        depth_box = _pad(thermal_box_to_depth(best.box_xyxy, frame.thermal.intrinsics,
                                              frame.rgbd.intrinsics),
                         frame.rgbd.intrinsics.width, frame.rgbd.intrinsics.height, 16)
        rgb = frame.rgbd.rgb[depth_box[1]:depth_box[3], depth_box[0]:depth_box[2]]
        if rgb.size:
            visual_name = f"{CROPS}/{finding.finding_id}-visual.png"
            scale = max(1, int(round(180 / max(1, rgb.shape[1]))))
            Image.fromarray(rgb).resize((rgb.shape[1] * scale, rgb.shape[0] * scale),
                                        Image.NEAREST).save(folder.parent / visual_name)
    return thermal_name, visual_name


def _status_for(finding_id: str, changes: list[Change] | None) -> tuple[str, str]:
    if changes is None:
        return "not compared", "no previous visit was given"
    for change in changes:
        if change.after is not None and change.after.finding_id == finding_id:
            return change.kind, change.description
    return "not compared", "this finding was not matched to the previous visit"


def write_report(run, output: Path, *, captured_at: datetime | None = None,
                 changes: list[Change] | None = None, route_scores=None,
                 title: str = "Thermal inspection", simulated: bool = True,
                 source_note: str = "") -> Path:
    """Write report.md and the crops. Returns the path to the report."""
    output = Path(output)
    crops = output / CROPS
    captured_at = captured_at or datetime.now().astimezone()
    suffix = unit_suffix(run.units).strip()
    reports: list[FindingReport] = []
    for index, finding in enumerate(run.findings):
        address = run.finding_routes.get(finding.finding_id)
        status, note = _status_for(finding.finding_id, changes)
        thermal_crop, visual_crop = _crop_images(run, finding, crops, index)
        reports.append(FindingReport(
            finding.finding_id,
            address.describe() if address else "no route was given for this run",
            [round(float(v), 3) for v in finding.position],
            finding.peak_delta, finding.median_delta, run.units, finding.sightings,
            finding.height_m,
            (captured_at + timedelta(seconds=finding.first_seen_s - run.frames[0].timestamp_s)
             ).strftime("%Y-%m-%d %H:%M:%S"),
            status, note, finding.suppressed, finding.suppressed_note,
            thermal_crop, visual_crop,
            finding.position_sigma_m, finding.closest_range_m))

    gone = [c for c in (changes or []) if c.kind == GONE]
    set_aside = [item for item in reports if item.suppressed]
    reports = [item for item in reports if not item.suppressed]
    lines = [f"# {title}", "",
             f"Captured {captured_at.strftime('%Y-%m-%d %H:%M %Z')}. "
             f"{len(run.reported_findings)} places to look at over "
             f"{run.route_length_m:.0f} m, from {run.frame_detections} detections across "
             f"{len(run.frames)} frames."
             + (f" {len(run.suppressed_findings)} more were set aside by a plausibility "
                f"check and are listed below." if run.suppressed_findings else "")]
    if simulated:
        lines += ["", "**This is a simulated run.** No robot was used and nothing here was "
                      "captured in a tunnel. It is the format the real report takes, with "
                      "synthetic data in it."]
    if source_note:
        lines += ["", source_note]
    if run.mispointed_frames:
        lines += ["", f"**{run.mispointed_frames} of {len(run.frames)} frames were captured "
                      f"with the IR camera off its expected aim.** Hot regions in those "
                      f"frames were detected and counted, and none of them were placed: a "
                      f"camera that has been knocked puts every position after it in the "
                      f"wrong direction. Re-aim it and walk that stretch again."]

    lines += ["", "## What the numbers mean", "",
              f"Each finding is reported as a difference above the background in the same "
              f"frame, in {suffix}, not as an absolute temperature. Absolute readings from this "
              f"payload carry an offset of up to several degrees that changes between runs, so "
              f"they are not comparable; a difference within one frame is. Emissivity makes it "
              f"worse: bare metal reads far colder than it is, and a polished surface can "
              f"reflect something hot and read hot while being at ambient.",
              "",
              "A finding is a place worth looking at. It is not a diagnosis, and the list "
              "below includes things that are hot and harmless.", ""]
    if run.route is not None:
        lines += [f"Positions are given as a distance from the nearest anchor on the saved "
                  f"route, which is the form to walk to. The 3D coordinates are in the robot's "
                  f"own frame and carry its odometry error.", ""]
    lines += ["## Findings", "",
              f"| # | Where | Above surroundings | Seen | Since last visit |",
              "| --- | --- | --- | --- | --- |"]
    for item in reports:
        lines.append(f"| {item.finding_id} | {item.address} | "
                     f"{item.peak_delta:+.0f} {suffix} | {item.sightings}x | {item.status} |")
    if gone:
        lines.append("")
        lines.append("Places found on the previous visit and not this time:")
        for change in gone:
            where = change.before.route.describe() if change.before.route else \
                f"{change.before.position_m[1]:.1f} m along"
            lines.append(f"- {where}, was {change.before.peak_delta:+.0f} {suffix}")
    if set_aside:
        lines += ["", "## Set aside, not deleted", "",
                  "These were detected and placed, then held back by a plausibility check. "
                  "They are here so that a check set wrongly can be caught by reading this "
                  "section rather than by missing something.", ""]
        for item in set_aside:
            lines.append(f"- **{item.finding_id}**, {item.address}, "
                         f"{item.peak_delta:+.0f} {suffix}: {item.suppressed_note}")
    lines += ["", "## Each finding", ""]
    for item in reports:
        lines += [f"### {item.finding_id}", "",
                  f"- **Where:** {item.address}",
                  f"- **Above its surroundings:** {item.peak_delta:+.1f} {suffix} at its peak, "
                  f"{item.median_delta:+.1f} {suffix} across the region",
                  f"- **Height:** {item.height_m:.2f} m",
                  f"- **Seen:** {item.sightings} times, closest at "
                  f"{item.closest_range_m:.1f} m, first at {item.first_seen}",
                  f"- **Position in the robot's frame:** "
                  f"{item.position_m}, agreement between sightings "
                  f"{item.sigma_m:.2f} m",
                  f"- **Since the last visit:** {item.status} ({item.status_note})"]
        if item.thermal_crop:
            lines.append(f"\n![thermal crop of {item.finding_id}]({item.thermal_crop})")
        if item.visual_crop:
            lines.append(f"\n![visual crop of {item.finding_id}]({item.visual_crop})")
        lines.append("")
    ambient = np.array(run.ambient) if run.ambient else np.zeros(0)
    if len(ambient):
        lines += ["## Ambient along the route", "",
                  f"The frame median ran {ambient.min():.1f} to {ambient.max():.1f} {suffix} "
                  f"over the walk. This carries the sensor's own offset, so treat it as a "
                  f"relative profile of where the route is warmer rather than as a calibrated "
                  f"air temperature.", ""]
    lines += ["## What was not measured", "",
              "- The thermal camera's position relative to the depth camera is assumed, not "
              "calibrated, so 3D positions carry an unknown offset. The route-relative "
              "addresses do not depend on it.",
              "- Absolute temperatures are not corrected for emissivity, and no emissivity "
              "was measured for any surface here.",
              "- Nothing in this report was confirmed by hand with a contact thermometer.", ""]
    output.mkdir(parents=True, exist_ok=True)
    path = output / REPORT
    path.write_text("\n".join(lines) + "\n")
    (output / "report.json").write_text(json.dumps(
        {"title": title, "captured_at": captured_at.isoformat(), "simulated": simulated,
         "units": run.units, "findings": [item.summary() for item in reports],
         "set_aside": [item.summary() for item in set_aside],
         "gone": [c.summary() for c in gone],
         "route_scores": route_scores.summary() if route_scores else None}, indent=2) + "\n")
    return path
