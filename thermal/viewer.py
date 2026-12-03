"""Record an inspection run as a Rerun file: the walk, the thermal view, the findings.

Everything shares one timeline, so scrubbing moves the robot along the route,
the thermal image, the detections drawn on it, the ambient trace and the
findings as they are discovered, together.

Findings appear at the frame where that place was first seen, and their position
is fused from the observations up to that frame, so a marker visibly settles as
more sightings arrive rather than jumping to a final answer.
"""

from pathlib import Path

import numpy as np

from scope.mapping import FREE, OCCUPIED, UNKNOWN, VoxelMap
from scope.viewer import open_recording  # noqa: F401  (re-exported for the CLI)

from .findings import Finding, POSITION_SIGMA_FLOOR_M, _fuse
from .frames import unit_suffix

RECORDING = "inspection.rrd"
TARGET_COLOUR = (236, 128, 52)
DISTRACTOR_COLOUR = (120, 132, 150)


def _topdown_image(mapping: VoxelMap) -> np.ndarray:
    state = mapping.topdown().T[::-1]
    image = np.empty(state.shape + (3,), dtype=np.uint8)
    image[state == UNKNOWN] = [57, 64, 76]
    image[state == FREE] = [65, 153, 166]
    image[state == OCCUPIED] = [235, 156, 74]
    return image


def false_colour(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Inferno over a fixed range, so brightness means the same in every frame."""
    import matplotlib
    span = max(high - low, 1e-6)
    scaled = np.clip((values - low) / span, 0.0, 1.0)
    table = matplotlib.colormaps["inferno"](scaled)[..., :3]
    return (table * 255).astype(np.uint8)


def _blueprint(units: str):
    import rerun.blueprint as rrb
    suffix = unit_suffix(units).strip()
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="world", name="Route, map and findings",
                              contents=["world/**"], background=[17, 25, 35]),
            rrb.Vertical(
                rrb.Horizontal(
                    rrb.Spatial2DView(origin="world/thermal_camera/thermal",
                                      name="Thermal, false colour"),
                    rrb.Spatial2DView(origin="difference",
                                      name=f"Difference from local background ({suffix})")),
                rrb.Horizontal(
                    rrb.Spatial2DView(origin="map/topdown",
                                      name="Occupied orange - free teal - unknown gray"),
                    rrb.TimeSeriesView(origin="ambient",
                                       name=f"Ambient along the route ({suffix})"))),
            column_shares=[1.5, 1.0]),
        rrb.BlueprintPanel(expanded=False),
        rrb.SelectionPanel(expanded=False),
        rrb.TimePanel(expanded=True, timeline="frame"),
        auto_layout=False, auto_views=False)


def _progressive_findings(findings: list[Finding]) -> dict[str, list[tuple[Finding, int]]]:
    """For each frame id, the findings known by then, fused from what was seen."""
    by_frame: dict[str, list[tuple[Finding, int]]] = {}
    for finding in findings:
        running = Finding(finding.finding_id)
        for observation in sorted(finding.observations, key=lambda o: o.timestamp_s):
            running.observations.append(observation)
            _fuse(running, POSITION_SIGMA_FLOOR_M)
            snapshot = Finding(finding.finding_id, list(running.observations),
                               running.position.copy(), running.covariance.copy())
            by_frame.setdefault(observation.frame_id, []).append((snapshot, snapshot.sightings))
    return by_frame


def record_inspection(run, output: Path, *, truth: dict | None = None,
                      cloud_stride: int = 1) -> Path:
    """Write the run to `inspection.rrd` under `output`. Returns the file path."""
    import rerun as rr

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / RECORDING
    suffix = unit_suffix(run.units).strip()
    rr.init("Thermal tunnel inspection")
    rr.save(path, default_blueprint=_blueprint(run.units))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("ambient", rr.SeriesLines(colors=[235, 156, 74], names="frame median"), static=True)
    rr.log("notes", rr.TextLog(
        f"Simulated run from the synthetic tunnel fixture. Nothing here was captured by a "
        f"robot. Thermal values are apparent temperature in {suffix}; findings are differences "
        f"above the background estimated in the same frame, not absolute temperatures. "
        f"Marker size is the fused position uncertainty, which measures agreement between "
        f"sightings, not accuracy."), static=True)

    first_seen = _progressive_findings(run.findings)
    kinds = {}
    if truth:
        for match in truth.get("matches", []):
            kinds[match["finding_id"]] = match["kind"]

    low = float(np.percentile(run.frames[0].thermal.values, 2))
    high = max(float(np.percentile(run.frames[0].thermal.values, 99.9)), low + 10.0)
    for finding in run.findings:
        high = max(high, finding.observations[0].background + finding.peak_delta)

    known: dict[str, Finding] = {}
    mapping = VoxelMap(run.occupancy.config)
    trajectory = []
    for index, (frame, found) in enumerate(zip(run.frames, run.detections)):
        rr.set_time("frame", sequence=index)
        rr.set_time("elapsed", duration=frame.timestamp_s - run.frames[0].timestamp_s)
        thermal = frame.thermal
        pose = thermal.T_world_camera
        rr.log("world/thermal_camera", rr.Transform3D(translation=pose[:3, 3],
                                                      mat3x3=pose[:3, :3]))
        K = thermal.intrinsics
        rr.log("world/thermal_camera", rr.Pinhole(
            width=K.width, height=K.height, focal_length=[K.fx, K.fy],
            principal_point=[K.cx, K.cy], camera_xyz=rr.ViewCoordinates.RDF,
            image_plane_distance=0.5))
        rr.log("world/thermal_camera/thermal", rr.Image(false_colour(thermal.values, low, high)))
        rr.log("difference", rr.Image(false_colour(found.delta, 0.0, max(6.0, high - low) / 2)))

        boxes = [region.box_xyxy for region in found.regions]
        if boxes:
            centres = [((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in boxes]
            sizes = [(x1 - x0, y1 - y0) for x0, y0, x1, y1 in boxes]
            labels = [f"{region.peak_delta:+.0f} {suffix}" for region in found.regions]
            for entity in ("world/thermal_camera/thermal/detections", "difference/detections"):
                rr.log(entity, rr.Boxes2D(centers=centres, sizes=sizes, labels=labels,
                                          colors=[236, 128, 52]))
        else:
            rr.log("world/thermal_camera/thermal/detections", rr.Clear(recursive=False))
            rr.log("difference/detections", rr.Clear(recursive=False))

        if frame.rgbd is not None:
            mapping.integrate(frame.rgbd)
            points, colors, counts = mapping.cloud()
            if len(points):
                rr.log("world/occupancy", rr.Points3D(
                    points[::cloud_stride], colors=colors[::cloud_stride], radii=0.022))
            rr.log("map/topdown", rr.Image(_topdown_image(mapping)))

        trajectory.append(pose[:3, 3].copy())
        rr.log("world/route", rr.LineStrips3D([trajectory], colors=[35, 218, 219], radii=0.02))
        rr.log("ambient", rr.Scalars(found.ambient))

        for snapshot, _ in first_seen.get(frame.frame_id, []):
            known[snapshot.finding_id] = snapshot
        if known:
            ordered = sorted(known.values(), key=lambda f: f.finding_id)
            rr.log("world/findings", rr.Points3D(
                [f.position for f in ordered],
                radii=[max(0.09, f.position_sigma_m) for f in ordered],
                colors=[DISTRACTOR_COLOUR if kinds.get(f.finding_id) in ("decoy", "mirror")
                        else TARGET_COLOUR for f in ordered],
                labels=[f"{f.finding_id} {f.peak_delta:+.0f} {suffix} "
                        f"x{f.sightings}" for f in ordered]))
            hot, deltas = run.field_map.hot_voxels()
            if len(hot):
                strength = np.clip(deltas / max(deltas.max(), 1e-6), 0.15, 1.0)
                rr.log("world/hot_voxels", rr.Points3D(
                    hot, radii=0.05,
                    colors=np.column_stack([np.full(len(hot), 236), 90 + 90 * strength,
                                            np.full(len(hot), 40)]).astype(np.uint8)))
        rr.log("status", rr.TextLog(
            f"frame {index + 1}/{len(run.frames)} | {len(found)} detections | "
            f"{len(known)} places found | ambient {found.ambient:.1f} {suffix}"))
    rr.log("notes", rr.TextLog(
        f"Run complete: {run.frame_detections} detections across {len(run.frames)} frames "
        f"became {len(run.findings)} places. {len(run.unplaced)} detections had no depth to "
        f"place them."))
    return path


REPORTED_COLOUR = "#ec8034"
SET_ASIDE_COLOUR = "#8893a0"
TRUTH_COLOUR = "#4fae7a"
WRONG_COLOUR = "#c2506a"


def _plan_panel(axis, run, styles, caption):
    """The route in plan view, with each finding numbered where it sits.

    The numbers go inside the markers and the detail goes in a list below, so
    that two findings at the same place along the tunnel cannot write over each
    other or over their own markers.
    """
    points, _, _ = run.occupancy.cloud()
    if len(points):
        axis.scatter(points[:, 1], points[:, 0], s=1.0, c="#4a5260", linewidths=0)
    route = run.camera_positions
    axis.plot(route[:, 1], route[:, 0], color="#23dadb", linewidth=1.6, zorder=3,
              label="route walked")
    for number, finding in _numbered(run):
        face, edge, text = styles(finding)
        axis.scatter(finding.position[1], finding.position[0], s=230, marker="o",
                     facecolor=face, edgecolor=edge, linewidths=1.7, zorder=5)
        axis.annotate(str(number), (finding.position[1], finding.position[0]),
                      ha="center", va="center", fontsize=7.5, fontweight="bold",
                      color=text, zorder=6)
    axis.set_ylabel("across (m), exaggerated")
    axis.set_ylim(-1.9, 1.9)
    axis.set_title(caption, fontsize=10)
    axis.grid(alpha=.15)


def _numbered(run):
    """Findings numbered along the tunnel, so the picture reads left to right."""
    ordered = sorted(run.findings, key=lambda finding: finding.position[1])
    return list(enumerate(ordered, start=1))


def _ambient_panel(axis, run, suffix):
    axis.plot(run.camera_positions[:, 1], run.ambient, color="#eb9c4a", linewidth=1.6)
    axis.set_xlabel("distance along the walk (m)")
    axis.set_ylabel(f"ambient ({suffix})")
    axis.set_title("Ambient, as the frame median of the raw reading, against where the robot "
                   "was. It carries the sensor's offset,\nand it leads the warm stretch it "
                   "reports: the camera is looking several metres ahead of the robot.",
                   fontsize=9)
    axis.grid(alpha=.15)


def _detail_lines(run, suffix, note_for):
    lines = []
    for number, finding in _numbered(run):
        address = run.finding_routes.get(finding.finding_id)
        where = address.describe() if address else f"{finding.position[1]:.1f} m along"
        note = note_for(finding)
        lines.append(f"{number}.  {where}   {finding.peak_delta:+.0f} {suffix}   "
                     f"seen {finding.sightings}x" + (f"   {note}" if note else ""))
    return lines


def _write_figure(figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    import matplotlib.pyplot as plt
    plt.close(figure)
    return path


def _layout():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure = plt.figure(figsize=(13, 8.6))
    grid = figure.add_gridspec(3, 1, height_ratios=[1.35, 0.95, 0.62], hspace=0.42,
                               left=0.07, right=0.98, top=0.93, bottom=0.05)
    plan = figure.add_subplot(grid[0])
    trace = figure.add_subplot(grid[1], sharex=plan)
    listing = figure.add_subplot(grid[2])
    listing.axis("off")
    return figure, plan, trace, listing


def save_overview(run, path: Path, *, simulated: bool = True,
                  provenance: str | None = None) -> Path:
    """A still of the run, drawn from what the system decided and nothing else.

    Reported findings and findings a plausibility check set aside are the two
    categories, and both exist whether the frames came from a scene or from a
    robot. Nothing here reads an answer key: a picture whose colours depend on
    ground truth is a picture that cannot be drawn on a real run, and drawing it
    anyway is how a real run ends up looking like it found nothing.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    suffix = unit_suffix(run.units).strip()
    figure, plan, trace, listing = _layout()

    def styles(finding):
        if finding.reported:
            return REPORTED_COLOUR, REPORTED_COLOUR, "white"
        return "none", SET_ASIDE_COLOUR, SET_ASIDE_COLOUR

    reported = len(run.reported_findings)
    aside = len(run.suppressed_findings)
    # `provenance` is spelled out by callers whose run is neither wholly
    # simulated nor wholly captured: a thermal channel invented over real
    # RGB-D footage is both, and a caption saying either one is wrong.
    if provenance is None:
        provenance = "simulated run" if simulated else "captured on a robot"
    _plan_panel(plan, run, styles,
                f"{run.scene_name}: {reported} "
                f"{'place' if reported == 1 else 'places'} to look at from "
                f"{run.frame_detections} detections"
                + (f", {aside} set aside" if aside else "")
                + f"  ({provenance})")
    plan.legend(handles=[
        Line2D([], [], color="#23dadb", linewidth=1.6, label="route walked"),
        Line2D([], [], marker="o", linestyle="none", markersize=9,
               markerfacecolor=REPORTED_COLOUR, markeredgecolor=REPORTED_COLOUR,
               label="reported"),
        Line2D([], [], marker="o", linestyle="none", markersize=9, markerfacecolor="none",
               markeredgecolor=SET_ASIDE_COLOUR, label="set aside, not deleted")],
        loc="lower right", fontsize=8)
    _ambient_panel(trace, run, suffix)
    lines = _detail_lines(run, suffix,
                          lambda finding: "" if finding.reported
                          else f"set aside: {finding.suppressed_short}")
    listing.text(0.0, 1.0, "\n".join(lines) or "nothing was found on this route",
                 transform=listing.transAxes, va="top", ha="left", fontsize=8.5,
                 family="monospace", color="#2d3340")
    return _write_figure(figure, path)


def save_scored_overview(run, score, path: Path) -> Path:
    """The same route, coloured by the injected truth. Only a fixture has one.

    This is an evaluation artefact, not the picture to show anyone: it exists so
    that a synthetic run can be checked against its own answer key. `inspect`
    writes it; a live run cannot and does not.
    """
    from matplotlib.lines import Line2D

    suffix = unit_suffix(run.units).strip()
    kinds = {match["finding_id"]: (match["kind"], match["truth_id"])
             for match in score.summary()["matches"]}
    figure, plan, trace, listing = _layout()

    def styles(finding):
        kind, _ = kinds.get(finding.finding_id, ("unmatched", None))
        if kind == "target":
            return TRUTH_COLOUR, TRUTH_COLOUR, "white"
        return WRONG_COLOUR, WRONG_COLOUR, "white"

    real = sum(1 for kind, _ in kinds.values() if kind == "target")
    _plan_panel(plan, run, styles,
                f"{run.scene_name} scored against the injected truth: {real} of "
                f"{len(run.findings)} places are real targets  (simulated run; a run on a "
                f"robot has no truth to score against)")
    plan.legend(handles=[
        Line2D([], [], color="#23dadb", linewidth=1.6, label="route walked"),
        Line2D([], [], marker="o", linestyle="none", markersize=9,
               markerfacecolor=TRUTH_COLOUR, markeredgecolor=TRUTH_COLOUR,
               label="an injected target"),
        Line2D([], [], marker="o", linestyle="none", markersize=9,
               markerfacecolor=WRONG_COLOUR, markeredgecolor=WRONG_COLOUR,
               label="a distractor or nothing injected")],
        loc="lower right", fontsize=8)
    _ambient_panel(trace, run, suffix)

    def note(finding):
        kind, truth_id = kinds.get(finding.finding_id, ("unmatched", None))
        label = truth_id or "nothing injected here"
        return (f"{label} [{kind}]"
                + ("" if finding.reported else "   set aside by the height band"))
    listing.text(0.0, 1.0, "\n".join(_detail_lines(run, suffix, note)),
                 transform=listing.transAxes, va="top", ha="left", fontsize=8.5,
                 family="monospace", color="#2d3340")
    return _write_figure(figure, path)


def _room_cloud(run, stride: int = 9):
    """The mapped surfaces, rebuilt from the frames the run already integrated."""
    mapping = VoxelMap(run.occupancy.config)
    for frame in run.frames:
        if frame.rgbd is not None:
            mapping.integrate(frame.rgbd)
    points, colours, _ = mapping.cloud()
    if not len(points):
        return np.zeros((0, 3)), np.zeros((0, 3))
    return points[::stride], (colours[::stride] / 255.0)


def save_map_view(run, path: Path, *, simulated: bool = True,
                  provenance: str | None = None,
                  elevation_deg: float = 18.0, azimuth_deg: float = -72.0) -> Path:
    """A still of the 3D map: mapped surfaces, the walk, and where the heat is.

    The recording is the thing to explore, but it needs Rerun open and someone
    driving it. This is the same content as one picture that can be put in a
    slide or handed to someone who is not going to install anything, which is
    most people most of the time.

    Two panels rather than one, because a single 3D view hides exactly the
    thing people want to check: the plan view underneath says where in the room
    each place is, with no perspective to argue about.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    suffix = unit_suffix(run.units).strip()
    points, colours = _room_cloud(run)
    hot, deltas = run.field_map.hot_voxels()
    track = np.asarray(run.camera_positions, dtype=float)
    findings = sorted(run.findings, key=lambda item: item.finding_id)

    figure = plt.figure(figsize=(13.5, 9.2))
    grid = figure.add_gridspec(1, 2, width_ratios=[1.32, 1.0], wspace=0.08,
                               left=0.02, right=0.97, top=0.90, bottom=0.08)
    space = figure.add_subplot(grid[0], projection="3d")
    plan = figure.add_subplot(grid[1])

    # -- the 3D view -------------------------------------------------------
    if len(points):
        space.scatter(points[:, 0], points[:, 1], points[:, 2], s=1.4, c=colours,
                      alpha=0.42, linewidths=0, depthshade=False)
    if len(hot):
        strength = np.clip(deltas / max(float(deltas.max()), 1e-6), 0.25, 1.0)
        space.scatter(hot[:, 0], hot[:, 1], hot[:, 2], s=7.0,
                      c=matplotlib.colormaps["autumn_r"](strength), alpha=0.55,
                      linewidths=0, depthshade=False)
    if len(track) > 1:
        space.plot(track[:, 0], track[:, 1], track[:, 2], color="#23dadb", linewidth=2.0)
        space.scatter(*track[0], color="#23dadb", s=34, marker="o")
    for number, finding in enumerate(findings, start=1):
        x, y, z = finding.position
        colour = REPORTED_COLOUR if finding.reported else SET_ASIDE_COLOUR
        space.scatter([x], [y], [z], s=190, facecolor=colour, edgecolor="white",
                      linewidths=1.4, depthshade=False, zorder=5)
        space.text(x, y, z + 0.22, str(number), color="#1d2330", fontsize=10,
                   fontweight="bold", ha="center")
    _room_box(space, points, track)
    space.set_xlabel("across the room (m)", fontsize=8)
    space.set_ylabel("distance along the walk (m)", fontsize=8)
    space.set_zlabel("height (m)", fontsize=8)
    space.tick_params(labelsize=7)
    space.view_init(elev=elevation_deg, azim=azimuth_deg)
    space.set_box_aspect(None, zoom=0.86)

    # -- the plan view -----------------------------------------------------
    if len(points):
        plan.scatter(points[:, 0], points[:, 1], s=1.6, c=colours, alpha=0.40, linewidths=0)
    if len(hot):
        plan.scatter(hot[:, 0], hot[:, 1], s=6.0, color="#f0a33a", alpha=0.30, linewidths=0)
    if len(track) > 1:
        plan.plot(track[:, 0], track[:, 1], color="#23dadb", linewidth=2.0, zorder=4)
    for number, finding in enumerate(findings, start=1):
        x, y, _ = finding.position
        colour = REPORTED_COLOUR if finding.reported else SET_ASIDE_COLOUR
        plan.scatter([x], [y], s=220, facecolor=colour, edgecolor="white",
                     linewidths=1.4, zorder=6)
        plan.annotate(str(number), (x, y), ha="center", va="center",
                      fontsize=9, fontweight="bold", color="white", zorder=7)
        plan.annotate(f"+{finding.peak_delta:.0f} {suffix}", (x, y),
                      textcoords="offset points", xytext=(13, 7), ha="left",
                      fontsize=8.5, color="#2d3340", zorder=7)
    if len(points):
        margin = 0.35
        plan.set_xlim(points[:, 0].min() - margin, points[:, 0].max() + margin)
        plan.set_ylim(points[:, 1].min() - margin, points[:, 1].max() + margin)
    plan.set_aspect("equal")
    plan.set_xlabel("across the room (m)", fontsize=9)
    plan.set_ylabel("distance along the walk (m)", fontsize=9)
    plan.set_title("looking down on the room", fontsize=10, color="#2d3340")
    plan.grid(alpha=0.18, linewidth=0.6)
    plan.tick_params(labelsize=8)
    for edge in ("top", "right"):
        plan.spines[edge].set_visible(False)

    reported = len(run.reported_findings)
    if provenance is None:
        provenance = ("simulated room, no robot involved" if simulated
                      else "built from robot captures")
    figure.suptitle(
        f"{run.scene_name}: the map built while walking "
        f"{run.route_length_m:.1f} m  -  {reported} "
        f"{'place' if reported == 1 else 'places'} worth looking at  ({provenance})",
        fontsize=12, color="#1d2330", y=0.965)
    figure.legend(handles=[
        Line2D([], [], color="#23dadb", linewidth=2.0, label="where the robot walked"),
        Line2D([], [], marker="o", linestyle="none", markersize=7,
               markerfacecolor="#f0a33a", markeredgecolor="none", alpha=0.75,
               label="warmer than the surface around it"),
        Line2D([], [], marker="o", linestyle="none", markersize=9,
               markerfacecolor=REPORTED_COLOUR, markeredgecolor="white",
               label="a place to look at"),
        Line2D([], [], marker="o", linestyle="none", markersize=9,
               markerfacecolor=SET_ASIDE_COLOUR, markeredgecolor="white",
               label="set aside, still in the record")],
        loc="lower center", ncol=4, fontsize=9, frameon=False,
        bbox_to_anchor=(0.5, 0.005))
    return _write_figure(figure, path)


def _room_box(axis, points: np.ndarray, track: np.ndarray) -> None:
    """Draw the room at its own proportions.

    Forcing one cube over all three axes puts a 2.9 m ceiling inside an 8 m box
    and leaves most of the picture empty. Each axis gets its own range and the
    box is shaped to match, so a metre is still a metre in every direction and
    a long low room looks long and low.
    """
    stack = [item for item in (points, track) if len(item)]
    if not stack:
        return
    everything = np.vstack(stack)
    low, high = everything.min(axis=0) - 0.2, everything.max(axis=0) + 0.2
    low[2] = min(low[2], 0.0)
    axis.set_xlim(low[0], high[0])
    axis.set_ylim(low[1], high[1])
    axis.set_zlim(low[2], high[2])
    axis.set_box_aspect(tuple(np.maximum(high - low, 0.1)))


def save_thermal_frame(thermal, path: Path, *,
                       title: str | None = None) -> tuple[Path, float, float, bool]:
    """One thermal frame as a picture, with a scale on it.

    This is the picture that answers "does the camera work at all". It needs no
    depth, no pointing, no tag and no map, so it is drawn straight from a frame
    and written before anything that could fail.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .frames import CELSIUS

    values = thermal.values
    low, high = float(np.percentile(values, 1)), float(np.percentile(values, 99))
    celsius = thermal.units == CELSIUS
    figure, axis = plt.subplots(figsize=(7.0, 5.6))
    drawn = axis.imshow(values, cmap="inferno", vmin=low, vmax=max(high, low + 1e-3))
    axis.set_xticks([])
    axis.set_yticks([])
    # Spelled out by callers for whom the default sentence is not true. A run
    # over recorded RGB-D has no thermal camera in it at all, and a picture
    # captioned as one would be the one false thing in the whole output.
    axis.set_title(title.format(w=values.shape[1], h=values.shape[0]) if title else
                   f"what the thermal camera sees  ({values.shape[1]}x{values.shape[0]})")
    bar = figure.colorbar(drawn, ax=axis, fraction=0.046, pad=0.03)
    bar.set_label("degrees C" if celsius else "relative brightness, not temperature")
    hottest = np.unravel_index(int(values.argmax()), values.shape)
    axis.plot(hottest[1], hottest[0], marker="o", markersize=14, markerfacecolor="none",
              markeredgecolor="#35dadb", markeredgewidth=1.6)
    axis.annotate(f"hottest {values.max():.1f}" + (" C" if celsius else ""),
                  (hottest[1], hottest[0]), textcoords="offset points", xytext=(14, 10),
                  color="#35dadb", fontsize=9)
    figure.text(0.5, 0.025,
                ("Absolute temperatures carry the payload's own offset, which has not "
                 "been calibrated.\nDifferences across the frame do not."
                 if celsius else
                 "The colourised path has no temperature scale: this is an ordering, "
                 "not degrees."),
                ha="center", fontsize=8, color="#5a6068")
    figure.subplots_adjust(bottom=0.14)
    return _write_figure(figure, path), low, high, celsius


def thermal_over_visual(values: np.ndarray, thermal_K, rgb: np.ndarray, visual_K,
                        *, low: float, high: float, alpha: float = 0.6,
                        offset_px: tuple[float, float] = (0.0, 0.0)
                        ) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """The thermal image painted over the visual one, plus the box it covers.

    This is the picture people ask for first, and it rests on an assumption that
    has to be said out loud: the two cameras are treated as sharing one optical
    centre, so a ray is carried between them by its direction alone. That is
    false on the robot. The IR camera sits beside the visual one, and the
    parallax between them grows as a surface gets closer, so near things are
    offset while far things line up. Correcting it needs the extrinsic between
    the two, which has not been measured on this payload.

    So: good enough to point at a wall across a room and say "that patch, there",
    and not good enough to measure from. Findings are placed from depth, never
    from this.

    `offset_px` shifts the thermal sample by a fixed number of thermal pixels.
    It is what an operator sets by sliding the thermal image until edges line
    up, and it corrects the parallax above at one distance only — the distance
    they judged it at. It does not make this a measurement, and nothing
    downstream reads it.

    The box the thermal actually covers comes back with the image, because a
    viewer who does not know where it ends reads the uncovered edges as cold.

    That box used to be a narrow crop in the middle, and this docstring used to
    say so. It was describing an assumed 32 degree IR lens; the datasheet says
    69, which is nearly the depth camera's 70. Measured on a 640x480 visual
    frame, coverage goes from 17.9% to 98.1% — so the thermal now covers almost
    all of what the visual camera sees, and the box is a thin margin rather than
    a centre crop. Anything written for an operator about how little the IR
    lens takes in was wrong for the life of that constant.
    """
    import matplotlib

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("the visual image must be HxWx3")
    height, width = rgb.shape[:2]
    vv, uu = np.mgrid[:height, :width]
    # Direction of each visual ray, then straight back onto the thermal array.
    x = (uu - visual_K.cx) / visual_K.fx
    y = (vv - visual_K.cy) / visual_K.fy
    dx, dy = offset_px
    tu = np.rint(x * thermal_K.fx + thermal_K.cx + dx).astype(np.int64)
    tv = np.rint(y * thermal_K.fy + thermal_K.cy + dy).astype(np.int64)
    inside = ((tu >= 0) & (tu < values.shape[1]) & (tv >= 0) & (tv < values.shape[0]))
    if not inside.any():
        return rgb.copy(), None

    sampled = values[np.clip(tv, 0, values.shape[0] - 1),
                     np.clip(tu, 0, values.shape[1] - 1)]
    span = max(high - low, 1e-6)
    hot = matplotlib.colormaps["inferno"](np.clip((sampled - low) / span, 0.0, 1.0))[..., :3]

    # Grey the visual underneath so the thermal reads as the layer on top.
    grey = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    base = np.repeat(grey[..., None], 3, axis=2) / 255.0
    blended = base.copy()
    weight = alpha * inside[..., None]
    blended = blended * (1 - weight) + hot * weight
    out = (np.clip(blended, 0, 1) * 255).astype(np.uint8)

    rows, cols = np.nonzero(inside)
    box = (int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1)
    return out, box


STATUS_COLOURS = {"in every visit": "#4a7fc1", "appeared": "#ec8034",
                  "went away": "#8893a0", "intermittent": "#b07bc4",
                  "unresolved": "#c2506a"}


def _stitch_plan(axis, stitched, places) -> None:
    """The route in its own coordinates: along the walk against offset to one side.

    A stitched map is drawn in route coordinates rather than in any one visit's
    odometry frame, because that frame is the thing the visits disagree about.
    The route is a straight line here by construction, which is the point: every
    visit is measured against it.
    """
    route = stitched.route
    length = route.length_m if route else max(
        (float(place.address[0]) for place in places), default=1.0)
    axis.plot([0.0, length], [0.0, 0.0], color="#23dadb", linewidth=1.6, zorder=2)
    for anchor in (route.anchors if route else []):
        axis.axvline(anchor.along_m, color="#4a5260", linewidth=0.9, linestyle=":",
                     zorder=1)
        axis.annotate(anchor.name, (anchor.along_m, 1.72), rotation=90, fontsize=7,
                      ha="right", va="top", color="#4a5260")
    for number, place in enumerate(places, start=1):
        along, across, _ = place.address
        colour = STATUS_COLOURS.get(place.status, "#4a5260")
        face = "none" if place.suppressed else colour
        axis.scatter(along, across, s=240, marker="o", facecolor=face, edgecolor=colour,
                     linewidths=1.8, zorder=5)
        axis.annotate(str(number), (along, across), ha="center", va="center",
                      fontsize=7.5, fontweight="bold", zorder=6,
                      color=colour if place.suppressed else "white")
    axis.set_xlabel("distance along the saved route (m). The dotted lines are its anchors; "
                    "every visit is addressed against them.", fontsize=9)
    axis.set_ylabel("offset to one side (m),\npositive to the left")
    axis.set_ylim(-1.9, 1.9)
    axis.grid(alpha=.15)


def _visit_grid(axis, stitched, places, suffix) -> None:
    """One row per visit, one column per place: what each walk made of each spot.

    This is the part that answers the question a series is asked. A column that
    is filled all the way down is a place that is always there; one that fills
    partway down appeared, and one that empties went away.
    """
    from .repeat import format_delta

    visits = stitched.visits
    axis.set_xlim(0.5, len(places) + 0.5)
    axis.set_ylim(len(visits) - 0.5, -0.5)
    for row, visit in enumerate(visits):
        for column, place in enumerate(places, start=1):
            record = place.sightings.get(visit)
            colour = STATUS_COLOURS.get(place.status, "#4a5260")
            if record is None:
                axis.scatter(column, row, s=120, marker="x", color="#c9ccd2",
                             linewidths=1.2)
                continue
            axis.scatter(column, row, s=430, marker="s", facecolor=colour, alpha=.22,
                         edgecolor=colour, linewidths=1.0)
            axis.annotate(format_delta(record.peak_delta, stitched.units),
                          (column, row), ha="center", va="center", fontsize=7,
                          color="#2d3340")
    axis.set_yticks(range(len(visits)))
    axis.set_yticklabels(visits, fontsize=8)
    axis.set_xticks(range(1, len(places) + 1))
    axis.set_xticklabels([str(n) for n in range(1, len(places) + 1)], fontsize=8)
    axis.set_xlabel(f"place, numbered along the walk. A cross is a visit that found "
                    f"nothing there; a square is the peak in {suffix} over that "
                    f"frame's background.")
    axis.grid(alpha=.12)


def save_stitched_map(stitched, path: Path) -> Path:
    """Several visits to one route as a single picture.

    Each run keeps its own overview; this is drawn only from the addresses and
    the per-visit history, so nothing here depends on a run still having its
    point cloud or its recording to hand.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from .stitch import UNRESOLVED

    suffix = unit_suffix(stitched.units).strip()
    places = stitched.places
    figure = plt.figure(figsize=(13.5, 9.0))
    grid = figure.add_gridspec(3, 1, height_ratios=[1.0, 0.95, 0.80], hspace=0.40,
                               left=0.09, right=0.98, top=0.92, bottom=0.06)
    plan = figure.add_subplot(grid[0])
    cells = figure.add_subplot(grid[1])
    listing = figure.add_subplot(grid[2])
    listing.axis("off")

    unresolved = len(stitched.with_status(UNRESOLVED))
    name = stitched.route.name if stitched.route else "no saved route"
    plan.set_title(f"{name}: {len(stitched.visits)} visits, {len(places)} "
                   f"{'place' if len(places) == 1 else 'places'}"
                   + (f", {unresolved} unresolved" if unresolved else ""), fontsize=10)
    _stitch_plan(plan, stitched, places)
    plan.legend(handles=[Line2D([], [], marker="o", linestyle="none", markersize=9,
                                markerfacecolor=colour, markeredgecolor=colour,
                                label=status)
                         for status, colour in STATUS_COLOURS.items()],
                loc="lower right", fontsize=8, ncol=5)
    _visit_grid(cells, stitched, places, suffix)

    lines = []
    for number, place in enumerate(places, start=1):
        slack = f"matched within {place.slack_m:.1f} m" if place.slack_m else "one visit only"
        lines.append(f"{number}.  {place.status:14s} {place.describe()}   ({slack})")
        for note in place.notes:
            lines.append(f"      {note}")
    for visit, why in stitched.excluded.items():
        lines.append(f"-   {visit} is not on this map: {why}")
    listing.text(0.0, 1.0, "\n".join(lines) or "no places to show",
                 transform=listing.transAxes, va="top", ha="left", fontsize=8.0,
                 family="monospace", color="#2d3340")
    return _write_figure(figure, path)


def save_pipeline_strip(frame, detections, path: Path, *, note: str = "") -> Path:
    """One frame at all four stages, so the whole chain is visible at once.

    Written for runs over real RGB-D footage, where the question a picture has
    to answer first is which half of it was measured. The two panels on the
    left were recorded by a camera. The two on the right were computed: a
    thermal field invented from the geometry on the left, and what the detector
    makes of it. Saying so on the figure is the point of the figure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from .frames import CELSIUS

    rgbd = frame.require_rgbd()
    values = frame.thermal.values
    celsius = frame.thermal.units == CELSIUS
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])

    axes[0][0].imshow(rgbd.rgb)
    axes[0][0].set_title("1. colour, as recorded", fontsize=11)

    depth = np.where(rgbd.depth_m > 0, rgbd.depth_m, np.nan)
    drawn = axes[0][1].imshow(depth, cmap="viridis")
    measured = float((rgbd.depth_m > 0).mean())
    axes[0][1].set_title(f"2. depth, as recorded  "
                         f"({measured:.0%} of pixels measured)", fontsize=11)
    figure.colorbar(drawn, ax=axes[0][1], fraction=0.046, pad=0.03).set_label("metres")

    low, high = float(np.percentile(values, 1)), float(np.percentile(values, 99))
    drawn = axes[1][0].imshow(values, cmap="inferno", vmin=low, vmax=max(high, low + 1e-3))
    axes[1][0].set_title("3. thermal, invented from 1 and 2", fontsize=11)
    figure.colorbar(drawn, ax=axes[1][0], fraction=0.046, pad=0.03).set_label(
        "degrees C" if celsius else "relative brightness, not temperature")

    delta = detections.delta
    drawn = axes[1][1].imshow(delta, cmap="magma", vmin=0.0,
                              vmax=max(float(np.percentile(delta, 99.5)), 1e-3))
    for region in detections.regions:
        x0, y0, x1, y1 = region.box_xyxy
        axes[1][1].add_patch(Rectangle((x0 - 2, y0 - 2), x1 - x0 + 4, y1 - y0 + 4,
                                       fill=False, edgecolor="#35dadb", linewidth=1.4))
        axes[1][1].annotate(f"+{region.peak_delta:.1f}", (x0, y0 - 6), color="#35dadb",
                            fontsize=8)
    found = len(detections.regions)
    axes[1][1].set_title(f"4. difference from local background  "
                         f"({found} region{'' if found == 1 else 's'} over threshold)",
                         fontsize=11)
    figure.colorbar(drawn, ax=axes[1][1], fraction=0.046, pad=0.03).set_label(
        "degrees C above surroundings" if celsius else "above surroundings, not degrees")

    figure.suptitle("left column measured, right column computed", fontsize=12)
    if note:
        figure.text(0.5, 0.015, note, ha="center", fontsize=8, color="#5a6068")
        figure.subplots_adjust(bottom=0.075)
    figure.tight_layout(rect=(0, 0.045 if note else 0, 1, 0.965))
    return _write_figure(figure, path)
