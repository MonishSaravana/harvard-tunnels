"""Offline thermal inspection CLI. No Spot SDK import and no robot command path.

Stage 1 is here: render a synthetic tunnel run and score the hot-spot detector
against the injected truth. Everything it prints is measured on that run.
"""

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from .detect import DetectorConfig, detect_hot_regions
from .evaluate import (format_findings, format_route, format_score, format_sweep,
                       score_findings, score_route, score_run, threshold_sweep)
from .pipeline import inspect_frames, run_inspection
from .repeat import (SCENARIOS, VisitRecord, compare_visits, format_changes,
                     scenario_scenes, score_changes)
from .report import write_report
from .route import Route, route_from_frames
from .stitch import (format_stitch, load_visits, score_places, series_scenes,
                     stitch_visits, write_stitch)
from .scene import TunnelScene
from .sensor import SensorModel

SWEEP_C = (3.0, 4.0, 6.0, 8.0, 10.0, 14.0)
SWEEP_RELATIVE = (0.15, 0.25, 0.35, 0.45, 0.55, 0.70)


def _default_output(name: str) -> Path:
    return Path("runs") / f"thermal-{name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"


def _scene(args: argparse.Namespace) -> TunnelScene:
    sensor = SensorModel(seed=args.seed)
    if args.no_sensor_errors:
        sensor = replace(sensor, accuracy_c=0.0, drift_c=0.0, nonuniformity_c=0.0)
    drift = {} if not getattr(args, "needs_depth", False) or args.no_drift else {
        "odometry_drift_m_per_m": args.drift,
        "odometry_yaw_drift_deg_per_m": args.drift_yaw,
        "odometry_scale_error": args.drift_scale}
    return TunnelScene(frames=args.frames, speed_mps=args.speed, sensor=sensor,
                       radiometric=not args.colourised,
                       render_rgbd=getattr(args, "needs_depth", False), **drift)


def _save_preview(frames, path: Path, index: int, config: DetectorConfig) -> None:
    """One frame as an image: the reading, the background estimate and the masks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = frames[min(index, len(frames) - 1)]
    found = detect_hot_regions(frame.thermal, config)
    figure, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    values = frame.thermal.values
    images = [(values, "sensor reading"),
              (found.background, "background estimate"),
              (found.delta, "difference from background")]
    for axis, (data, title) in zip(axes, images):
        handle = axis.imshow(data, cmap="inferno")
        axis.set_title(f"{title} ({frame.thermal.units})", fontsize=9)
        axis.set_xticks([]), axis.set_yticks([])
        figure.colorbar(handle, ax=axis, fraction=0.04)
    for region in found.regions:
        x0, y0, x1, y1 = region.box_xyxy
        axes[2].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                        edgecolor="white", linewidth=1.0))
        axes[2].text(x0, y0 - 4, f"{region.peak_delta:+.0f}", color="white", fontsize=7)
    figure.suptitle(f"{frame.frame_id}: {len(found.regions)} regions over "
                    f"{config.threshold(frame.thermal.units)} "
                    f"{'C' if frame.thermal.is_radiometric else 'relative'}", fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def _bias_table(scene: TunnelScene, passes, config: DetectorConfig,
                absolute_threshold_c: float, seeds: int) -> list[dict]:
    """The same walk seen by several cameras, each with its own offset.

    Only the sensor changes between rows: the scene is rendered once. The point
    of the table is the spread down each column, not any single row.
    """
    rows = []
    for step in range(seeds):
        seed = scene.sensor.seed + step * 101
        sensor = replace(scene.sensor, seed=seed)
        frames = scene.frames_from(passes, sensor)
        delta = score_run(scene, "delta", config, frames=frames)
        absolute = score_run(scene, "absolute", config,
                             absolute_threshold_c=absolute_threshold_c, frames=frames)
        rows.append({"seed": seed, "bias_c": sensor.bias_c,
                     "delta_recall": delta.recall, "delta_precision": delta.precision,
                     "absolute_recall": absolute.recall,
                     "absolute_precision": absolute.precision})
    return rows


def _format_bias_table(rows: list[dict], absolute_threshold_c: float) -> str:
    lines = [f"  {'seed':>9s} {'bias':>7s} {'delta-T recall':>15s} {'precision':>10s} "
             f"{'absolute recall':>16s} {'precision':>10s}"]
    for row in rows:
        lines.append(f"  {row['seed']:9d} {row['bias_c']:+6.1f} C {row['delta_recall']:15.2f} "
                     f"{row['delta_precision']:10.2f} {row['absolute_recall']:16.2f} "
                     f"{row['absolute_precision']:10.2f}")
    delta = [row["delta_recall"] for row in rows]
    fixed = [row["absolute_recall"] for row in rows]
    lines.append(f"  delta-T recall spans {min(delta):.2f} to {max(delta):.2f}; the fixed "
                 f"{absolute_threshold_c:.0f} C threshold spans {min(fixed):.2f} to "
                 f"{max(fixed):.2f}")
    return "\n".join(lines)


def _run_evaluate_detector(args: argparse.Namespace) -> int:
    scene = _scene(args)
    config = DetectorConfig()
    if args.delta is not None:
        config = replace(config, delta_celsius=args.delta, delta_relative=args.delta)
    print(scene.describe())
    band = (f" (inside the published +/-{scene.sensor.accuracy_c:.0f} C)"
            if scene.sensor.accuracy_c else "")
    print(f"sensor: bias {scene.sensor.bias_c:+.1f} C{band}, "
          f"drift +/-{scene.sensor.drift_c:.1f} C, "
          f"non-uniformity {scene.sensor.nonuniformity_c:.1f} C peak, "
          f"noise {scene.sensor.noise_c:.2f} C")
    print("rendering...", flush=True)
    passes = scene.render_pass()
    frames = scene.frames_from(passes)
    units = frames[0].thermal.units
    threshold = config.threshold(units)
    print(f"\ndelta-T detector, threshold {threshold} over the local background:\n")
    delta_score = score_run(scene, "delta", config, frames=frames)
    print(format_score(delta_score, scene))
    print("  (on the distractor rows, 'found' is how often it was wrongly reported)")

    absolute_score = None
    if units == "celsius":
        print(f"\nfixed absolute threshold at {args.absolute_threshold:.1f} C, the comparison "
              f"this design argues against:\n")
        absolute_score = score_run(scene, "absolute", config,
                                   absolute_threshold_c=args.absolute_threshold, frames=frames)
        print(format_score(absolute_score, scene))
    else:
        print("\nthe colourised stream has no Celsius scale, so the absolute comparison "
              "is not meaningful and is skipped. The threshold above is a fraction of each "
              "frame's own dynamic range, and it moves with whatever else is in frame.")

    bias_rows = None
    if units == "celsius" and args.seeds > 0:
        print(f"\nthe same walk measured by {args.seeds} cameras, each with its own offset "
              f"inside the +/-{scene.sensor.accuracy_c:.0f} C accuracy band:\n")
        bias_rows = _bias_table(scene, passes, config, args.absolute_threshold, args.seeds)
        print(_format_bias_table(bias_rows, args.absolute_threshold))

    sweep = None
    if not args.no_sweep:
        print("\nwhere the threshold sits:\n")
        sweep = threshold_sweep(scene, SWEEP_C if units == "celsius" else SWEEP_RELATIVE,
                                config, frames=frames)
        print(format_sweep(sweep, units))

    if args.preview:
        _save_preview(frames, Path(args.preview), args.preview_frame, config)
        print(f"\nwrote {args.preview}")

    if args.output:
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        payload = {
            "scene": scene.describe(),
            "sensor": asdict(scene.sensor) | {"bias_c": scene.sensor.bias_c},
            "detector": asdict(config),
            "truth": scene.truth_regions(),
            "delta": delta_score.summary(),
            "absolute": absolute_score.summary() if absolute_score else None,
            "absolute_threshold_c": args.absolute_threshold if absolute_score else None,
            "sweep": [{"threshold": t, **s.summary()} for t, s in sweep] if sweep else None,
            "sensor_seeds": bias_rows,
        }
        (output / "detector-metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nwrote {output / 'detector-metrics.json'}")
    return 0


def _height_band(args: argparse.Namespace):
    """The plausible height band for this run, from the defaults or the flags."""
    from .findings import PlausibleHeightBand
    band = PlausibleHeightBand(enabled=not getattr(args, "no_height_band", False))
    floor, ceiling = getattr(args, "height_floor", None), getattr(args, "height_ceiling", None)
    return replace(band, floor_m=floor if floor is not None else band.floor_m,
                   ceiling_m=ceiling if ceiling is not None else band.ceiling_m)


def _run_inspect(args: argparse.Namespace) -> int:
    args.colourised = getattr(args, "colourised", False)
    args.no_sensor_errors = False
    args.needs_depth = True
    scene = _scene(args)
    config = DetectorConfig()
    if args.delta is not None:
        config = replace(config, delta_celsius=args.delta, delta_relative=args.delta)
    output = Path(args.output) if args.output else _default_output("inspect")
    print(scene.describe())
    print(f"depth: {scene.depth_width}x{scene.depth_height}, clipped at 6 m, "
          f"{scene.depth_noise_fraction:.1%} of range of noise and "
          f"{scene.depth_dropout:.0%} dropped pixels. Poses are exact.")
    if scene.has_drift:
        print(f"odometry: {scene.odometry_scale_error:+.1%} scale error, "
              f"{scene.odometry_drift_m_per_m:.1%} of distance of slip, "
              f"{scene.odometry_yaw_drift_deg_per_m} deg/m of heading wander. "
              f"Plausible for legged odometry; not measured on Spot.")
    print("walking the route...", flush=True)
    route = scene.true_route()
    run = run_inspection(scene, config, route=route, height_band=_height_band(args))
    score = score_findings(run, scene)
    changes = None
    if args.previous:
        previous = VisitRecord.load(Path(args.previous))
        changes = compare_visits(previous, VisitRecord.from_run(run, "this visit"))
    print()
    print(format_findings(score, run))
    routes = score_route(run, scene, score)
    print("\nwhere each finding is, along the walk:\n")
    print(format_route(routes))
    if changes is not None:
        print(f"\nagainst {args.previous}:\n")
        print(format_changes(changes, run.units))

    output.mkdir(parents=True, exist_ok=True)
    payload = {"scene": scene.describe(), "run": run.summary(),
               "detector": asdict(config), "truth": scene.truth_regions(),
               "findings": [finding.summary() for finding in run.findings],
               "scored": score.summary(), "route_scored": routes.summary(),
               "ambient_c": [round(value, 2) for value in run.ambient],
               "camera_positions_m": np.round(run.camera_positions, 3).tolist(),
               "note": "Synthetic run. No robot was involved and nothing here was "
                       "captured in a tunnel."}
    (output / "findings.json").write_text(json.dumps(payload, indent=2) + "\n")
    route.save(output / "route.json")
    print(f"\nwrote {output / 'findings.json'} and {output / 'route.json'}")

    report = write_report(run, output, changes=changes, route_scores=routes,
                          title=f"Thermal inspection: {scene.name}", simulated=True)
    print(f"wrote {report}")
    from .viewer import save_overview, save_scored_overview
    overview = save_overview(run, output / "overview.png", simulated=True)
    scored = save_scored_overview(run, score, output / "overview-scored.png")
    print(f"wrote {overview} and {scored}")

    if not args.no_recording:
        from .viewer import record_inspection
        recording = record_inspection(run, output, truth=score.summary())
        print(f"wrote {recording} ({recording.stat().st_size / 1e6:.0f} MB)")
        print(f"\nopen it with:\n  .venv/bin/rerun {recording}")
        if args.open:
            from .viewer import open_recording
            open_recording(recording)
    return 0


def _check(label: str, step) -> bool:
    """Run one pre-flight step and print a line for it."""
    try:
        detail = step()
    except Exception as exc:                   # noqa: BLE001 - a check reports, it does not raise
        print(f"  FAIL  {label}: {type(exc).__name__}: {exc}")
        return False
    print(f"  ok    {label}" + (f": {detail}" if detail else ""))
    return True


def _run_demo(args: argparse.Namespace) -> int:
    """What the whole thing looks like, with no robot and nothing to set up.

    A first session is the wrong time to be seeing the output format for the
    first time as well. This renders a simulated room - a radiator, two
    laptops, a person, a cold window and a sheet of bare metal reflecting the
    radiator - and writes the same files a real run writes, so the pictures can
    be looked at, argued about and shown to someone before the robot is
    anywhere near. Every file it writes says it is simulated.
    """
    from .bringup import SEPARATOR
    from .findings import PlausibleHeightBand
    from .pipeline import run_inspection
    from .scene import classroom_scene, TunnelScene
    from .sensor import SensorModel
    from .viewer import save_map_view, save_overview, save_thermal_frame

    room = args.place == "room"
    # The fixture ray-casts flat boxes, so its edges are sharper than any lens
    # produces. --realistic blurs and roughens the frame towards what an
    # uncooled array on a walking robot actually hands over. It is the honest
    # picture to show someone, and the numbers below say what it costs.
    sensor = (SensorModel(blur_px=2.0, noise_c=0.35, nonuniformity_c=1.2)
              if args.realistic else SensorModel())
    scene = (classroom_scene(frames=args.frames, sensor=sensor) if room
             else TunnelScene(frames=args.frames, sensor=sensor))
    output = Path(args.output) if args.output else _default_output(f"demo-{args.place}")
    output.mkdir(parents=True, exist_ok=True)

    print(SEPARATOR)
    print(f"Offline demo: a simulated {args.place}. No robot is involved and nothing")
    print("here was captured anywhere. This is what the output looks like.")
    print("Nothing is named or classified: the output is warm regions and where they")
    print("are, never what they are.")
    if args.realistic:
        print("Blurred and roughened towards what a real array hands over.")
    else:
        print("Edges are sharper than a real lens gives. Add --realistic to see the")
        print("difference that makes.")
    print(SEPARATOR)
    print(scene.describe())
    print("rendering the walk...", flush=True)

    config = DetectorConfig()
    if args.delta is not None:
        config = replace(config, delta_celsius=args.delta, delta_relative=args.delta)
    run = run_inspection(scene, config, route=scene.true_route(),
                         height_band=PlausibleHeightBand(enabled=not room))

    frame, low, high, _ = save_thermal_frame(run.frames[0].thermal,
                                             output / "thermal-frame.png")
    print(f"\n  {frame.name}: one frame, {low:.1f} to {high:.1f} C across it")
    print(f"  {save_map_view(run, output / 'map-3d.png').name}: the 3D map and "
          f"where the warm places are")
    print(f"  {save_overview(run, output / 'overview.png').name}: the walk from above, "
          f"with the findings numbered")

    suffix = "C"
    print(f"\n{run.frame_detections} sightings across {len(run.frames)} frames became "
          f"{len(run.findings)} places:")
    for number, finding in enumerate(sorted(run.findings, key=lambda f: f.finding_id), 1):
        where = run.finding_routes.get(finding.finding_id)
        aside = "" if finding.reported else f"   [set aside: {finding.suppressed_short}]"
        print(f"  {number}. +{finding.peak_delta:.0f} {suffix} above its surroundings, "
              f"seen {finding.sightings}x - {where.describe() if where else 'no address'}{aside}")
    if run.unplaced:
        print(f"\n{len(run.unplaced)} sightings had nowhere to go: "
              + ", ".join(f"{count} {reason}" for reason, count in run.unplaced_reasons.items()))

    print(f"\neverything is in {output}")
    print("the same files a real run writes, drawn the same way.")
    print(SEPARATOR)
    return 0


def _run_footage(args: argparse.Namespace) -> int:
    """Real RGB-D footage with a simulated thermal channel laid over it.

    The offline demo renders its tunnel from flat boxes: exact planes, exact
    depth, no dropouts, and a detector that looks good against it is looking
    good against a cleanliness no room has. This runs the same detector, the
    same clustering and the same pictures over geometry a camera really
    recorded, which brings back the holes behind every shiny surface, range
    noise that grows with distance, and the occlusion that hides a warm thing
    at the moment you wanted to see it.

    The temperatures are still invented. `thermal/footage.py` sets out which
    half is measured and which is not, and every file written here says so.
    """
    from .bringup import SEPARATOR
    from .findings import PlausibleHeightBand
    from .footage import Footage, FootageSource, plant_sources, score_planted
    from .pipeline import inspect_frames
    from .route import route_from_frames
    from .viewer import (save_map_view, save_overview, save_pipeline_strip,
                         save_thermal_frame)

    footage = Footage.load(args.path, stride=args.stride)
    sources = plant_sources(footage, args.sources)
    source = FootageSource(footage, sources, frames=args.frames)
    output = Path(args.output) if args.output else _default_output("footage")
    output.mkdir(parents=True, exist_ok=True)

    print(SEPARATOR)
    print("Footage run. Half of this was measured and half of it was invented:")
    print("  measured  the camera's motion, the shape of the space, the depth and")
    print("            its dropouts, and the pose a motion capture rig recorded")
    print("  invented  every temperature, every emissivity, every warm place, and")
    print("            the sensor bias, drift and noise laid over them")
    print("No thermal camera recorded this footage and none of these degrees is a")
    print("measurement of anything. What is being shown is the detector working")
    print("against real geometry, not a thermal survey of a real room.")
    print(SEPARATOR)
    print(source.describe())
    print(f"\nrendering {len(source)} frames...", flush=True)

    frames = list(source)
    config = DetectorConfig()
    if args.delta is not None:
        config = replace(config, delta_celsius=args.delta, delta_relative=args.delta)
    route = route_from_frames(output.name, frames)
    # The height band is off, and has to be said rather than left to the
    # default. It is a prior about where steam pipework hangs in a tunnel, and
    # this footage is a hall recorded from a wheeled robot at knee height.
    # Leaving it on sets aside findings for being at the wrong height in a
    # building that has no pipework at any height.
    run = inspect_frames(frames, source.name, config, route=route,
                         height_band=PlausibleHeightBand(enabled=False))

    frame, low, high, _ = save_thermal_frame(
        run.frames[0].thermal, output / "thermal-frame.png",
        title="thermal invented over recorded footage  ({w}x{h})")
    print(f"\n  {frame.name}: one frame, {low:.1f} to {high:.1f} C across it")
    busiest = max(run.detections, key=len)
    shown = next(f for f in run.frames if f.frame_id == busiest.frame_id)
    strip = save_pipeline_strip(
        shown, busiest, output / "pipeline.png",
        note=f"{footage.name}, frame {busiest.frame_id.rsplit('-', 1)[-1]}. "
             f"Colour and depth were recorded; the thermal field and everything "
             f"drawn from it were computed.")
    print(f"  {strip.name}: one frame at all four stages, measured beside computed")
    # "simulated room" would be wrong on both counts here: the room is real and
    # the thermal is not. Neither of the stock captions fits, so say it.
    mixed = "real room, invented thermal"
    print(f"  {save_map_view(run, output / 'map-3d.png', provenance=mixed).name}: "
          f"the 3D map and where the warm places are")
    print(f"  {save_overview(run, output / 'overview.png', provenance=mixed).name}: "
          f"the walk from above, with the findings numbered")

    print(f"\n{run.frame_detections} sightings across {len(run.frames)} frames became "
          f"{len(run.findings)} places:")
    for number, finding in enumerate(sorted(run.findings, key=lambda f: f.finding_id), 1):
        where = run.finding_routes.get(finding.finding_id)
        aside = "" if finding.reported else f"   [set aside: {finding.suppressed_short}]"
        print(f"  {number}. +{finding.peak_delta:.0f} C above its surroundings, "
              f"seen {finding.sightings}x - "
              f"{where.describe() if where else 'no address'}{aside}")
    if run.unplaced:
        print(f"\n{len(run.unplaced)} sightings had nowhere to go: "
              + ", ".join(f"{count} {reason}" for reason, count in run.unplaced_reasons.items()))

    # Scored against what was planted. The rule lives in `footage.py` because
    # the browser console prints the same comparison into its transcript.
    print()
    for line in score_planted(sources, run.findings):
        print(line)
    print(f"\neverything is in {output}")
    print(SEPARATOR)
    return 0


def _run_console(args: argparse.Namespace) -> int:
    """The browser console. Nothing it serves can command the robot."""
    from .console import run_console
    return run_console(args)


def _run_bringup(args: argparse.Namespace) -> int:
    """The first session with a robot, start to finish, in one command."""
    from .bringup import run_bringup
    return run_bringup(args)


def _run_check(args: argparse.Namespace) -> int:
    """Everything that has to work, checked before it matters in a tunnel.

    The offline half needs nothing but this checkout. The robot half runs the
    first few checks from docs/spot-thermal-hardware-checks.md: that a capture
    comes back, in which mode, how long a cycle takes, whether the pointing
    angle can be read, whether the temperatures populate, and whether Spot is
    seeing any fiducials. It reads only, and deletes the log point it makes.
    """
    print("this machine:")
    passed = [
        _check("python packages", lambda: ", ".join(
            name for name in ("numpy", "scipy", "PIL", "rerun", "matplotlib")
            if __import__(name))),
        _check("the thermal package", lambda: __import__("thermal").__version__),
    ]

    def synthetic_end_to_end():
        from .sensor import SensorModel
        scene = TunnelScene(frames=4, sensor=SensorModel(width=192, height=152),
                            depth_width=128, depth_height=96)
        run = run_inspection(scene, route=scene.true_route())
        if not run.findings:
            raise RuntimeError("a synthetic run found nothing, which should not happen")
        return (f"{run.frame_detections} detections, {len(run.findings)} places, "
                f"addresses like '{list(run.finding_routes.values())[0].describe()}'")
    passed.append(_check("detect, place, address and compare, end to end",
                         synthetic_end_to_end))

    def recording():
        import tempfile
        from .viewer import record_inspection
        from .sensor import SensorModel
        scene = TunnelScene(frames=2, sensor=SensorModel(width=128, height=96),
                            depth_width=96, depth_height=72)
        with tempfile.TemporaryDirectory() as folder:
            path = record_inspection(run_inspection(scene), Path(folder))
            return f"{path.stat().st_size / 1e3:.0f} kB written"
    passed.append(_check("Rerun recording", recording))

    if not args.host:
        print("\nNo --host given, so the robot was not checked. "
              "To check it too:\n  .venv/bin/python -m thermal check --host 192.168.80.3")
        return 0 if all(passed) else 1

    print(f"\nthe robot at {args.host} (reading only; nothing is commanded):")
    password = args.password
    if password is None:
        from scope.robot_login import saved_password
        password = saved_password(args.user)
    if password is None:
        print("  FAIL  password: none saved. Run the launcher once, or pass --password.")
        return 1
    from .spot_source import SpotThermalSource, ThermalCalibration

    source = None
    def connect():
        nonlocal source
        source = SpotThermalSource.connect(args.host, args.user, password,
                                           calibration=ThermalCalibration())
        return "authenticated, time synced, read-only clients opened"
    if not _check("connect", connect):
        return 1

    passed.append(_check("a thermal capture", lambda: (
        lambda values, units, cycle: f"{values.shape[1]}x{values.shape[0]}, {units}, "
                                     f"{cycle:.2f} s per cycle "
                                     f"({1.0 / cycle:.2f} Hz if sustained)"
    )(*source.capture_thermal())))
    passed.append(_check("capture mode", lambda: (
        "per-pixel temperature from the log point"
        if source.active_mode == "radiometric"
        else "colourised only, so differences are in relative units, not Celsius")))
    passed.append(_check("the IR pointing angle", lambda: (
        lambda pan, tilt: f"pan {pan}, tilt {tilt}" if pan is not None
        else "not readable; findings cannot be aimed without it")(*source.ir_pointing())))

    def temperatures():
        reading = source.temperatures()
        if not reading.payload and not reading.battery and not reading.motors:
            raise RuntimeError("nothing reported a temperature")
        payload = reading.hottest_payload
        motor = reading.hottest_motor
        return (f"payload {payload[0]} {payload[1]:.1f} C, " if payload else "") + \
               (f"battery {max(reading.battery):.1f} C, " if reading.battery else "") + \
               (f"hottest motor {motor[0]} {motor[1]:.1f} C" if motor else "")
    passed.append(_check("temperatures for the heat abort", temperatures))

    def images():
        source.rgbd_source.poll()
        frame = source.rgbd_source.rgbd(source.visual_source, source.depth_source)
        valid = float((frame.depth_m > 0).mean())
        return (f"{frame.intrinsics.width}x{frame.intrinsics.height}, "
                f"{valid:.0%} of pixels have depth")
    passed.append(_check("visual and depth images", images))

    def fiducials():
        sighting = source.fiducial(np.zeros(3))
        return (f"nearest is {sighting.name} at {sighting.range_m:.1f} m" if sighting
                else "none in view. Route anchors need a tag Spot can see.")
    passed.append(_check("fiducials", fiducials))

    for warning in source.status()["warnings"]:
        print(f"  note: {warning}")
    print("\nall good; nothing was sent to the robot." if all(passed)
          else "\nsomething above needs fixing before a run.")
    return 0 if all(passed) else 1


def _run_compare(args: argparse.Namespace) -> int:
    output = Path(args.output) if args.output else _default_output("compare")
    if args.scenario:
        before_scene, after_scene, expected = scenario_scenes(
            args.scenario, frames=args.frames, seed=args.seed)
        print(f"scenario {args.scenario}: two visits, {args.frames} frames each, "
              f"different sensor offset and different odometry drift on the second")
        print("walking visit 1...", flush=True)
        before_run = run_inspection(before_scene, route=before_scene.true_route())
        print("walking visit 2...", flush=True)
        after_run = run_inspection(after_scene, route=after_scene.true_route())
        before = VisitRecord.from_run(before_run, "visit 1")
        after = VisitRecord.from_run(after_run, "visit 2")
    elif args.before and args.after:
        before, after = VisitRecord.load(Path(args.before)), VisitRecord.load(Path(args.after))
        before_scene = after_scene = expected = None
        after_run = None
        print(f"comparing {args.before} with {args.after}")
    else:
        raise SystemExit("compare needs either --scenario NAME, or --before DIR --after DIR")

    changes = compare_visits(before, after)
    print()
    print(format_changes(changes, after.units))
    payload = {"before": before.summary(), "after": after.summary(),
               "changes": [change.summary() for change in changes]}
    if expected is not None:
        scored = score_changes(changes, expected, before_scene, after_scene)
        payload["scored"] = scored
        print(f"\n  scored against the injected change: {scored['correct']} of "
              f"{scored['of']} real targets classified correctly")
        if scored["wrong"]:
            for key, item in scored["wrong"].items():
                print(f"    {key}: expected {item['expected']}, reported {item['reported']}")
        if scored["distractors"]:
            print(f"  the {len(scored['distractors'])} known distractors are scored "
                  f"separately, as false positives and not as changes:")
            for key, verdict in scored["distractors"].items():
                print(f"    {key}: {verdict}")
            count = scored["false_positives"]
            print(f"    {count} came through as "
                  f"{'an ordinary row' if count == 1 else 'ordinary rows'}")


    output.mkdir(parents=True, exist_ok=True)
    (output / "changes.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {output / 'changes.json'}")
    if after_run is not None:
        report = write_report(after_run, output, changes=changes,
                              title=f"Thermal inspection: {args.scenario} scenario",
                              simulated=True)
        print(f"wrote {report}")
    return 0


def _run_stitch(args: argparse.Namespace) -> int:
    """Several visits to one route, read as one map."""
    from .viewer import save_stitched_map

    output = Path(args.output) if args.output else _default_output("stitch")
    scenes = expected = None
    if args.demo:
        scenes, route, expected = series_scenes(visits=args.visits, frames=args.frames,
                                                seed=args.seed)
        print(f"{args.visits} visits to {route.name}, {args.frames} frames each, each "
              f"with its own sensor offset and its own odometry drift.")
        print("one thing appears partway through the series; one is repaired before "
              "the last visit.")
        visits = []
        for index, scene in enumerate(scenes, start=1):
            print(f"walking visit {index}...", flush=True)
            walked = run_inspection(scene, route=route)
            visits.append(VisitRecord.from_run(walked, f"visit {index}"))
    elif len(args.runs) >= 2:
        visits = load_visits([Path(folder) for folder in args.runs])
        print(f"stitching {len(visits)} runs: {', '.join(v.name for v in visits)}")
    else:
        raise SystemExit("stitch needs two or more run directories, or --demo")

    stitched = stitch_visits(visits)
    print()
    print(format_stitch(stitched))

    scored = None
    if expected is not None:
        scored = score_places(stitched, expected, scenes)
        print(f"\n  scored against the injected series: {scored['correct']} of "
              f"{scored['of']} real targets placed and classified correctly")
        for key, item in scored["wrong"].items():
            print(f"    {key}: expected {item['expected']}, reported {item['reported']}")
        if scored["split"]:
            for key, places in scored["split"].items():
                print(f"    {key} was split across {len(places)} places")
        if scored["distractors"]:
            print(f"  the {len(scored['distractors'])} known distractors are scored "
                  f"separately, as false positives and not as changes:")
            for key, verdict in scored["distractors"].items():
                print(f"    {key}: {verdict}")

    written = write_stitch(stitched, output)
    if scored is not None:
        payload = stitched.summary() | {"scored": scored}
        (output / "places.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {written} and {output / 'places.json'}")
    if not args.no_map:
        print(f"wrote {save_stitched_map(stitched, output / 'stitched-map.png')}")
    return 0


def _run_live(args: argparse.Namespace) -> int:
    """Connect to a real robot, capture, and write the same outputs as a synthetic run."""
    from .spot_source import HeatAbort, SpotThermalSource, ThermalCalibration, ThermalLimits

    output = Path(args.output) if args.output else _default_output("live")
    config = DetectorConfig()
    if args.delta is not None:
        config = replace(config, delta_celsius=args.delta, delta_relative=args.delta)
    password = args.password
    if password is None:
        from scope.robot_login import saved_password
        password = saved_password(args.user)
    if password is None:
        raise SystemExit(
            "No password. Run the launcher once to save it in the Keychain, or pass "
            "--password.")
    options = {"mode": args.mode,
               "limits": ThermalLimits(payload_c=args.max_payload_c,
                                       battery_c=args.max_battery_c,
                                       motor_c=args.max_motor_c),
               "calibration": ThermalCalibration(expected_pan_deg=args.expected_pan,
                                                 expected_tilt_deg=args.expected_tilt)}
    if args.visual:
        options["visual_source"] = args.visual
    if args.depth:
        options["depth_source"] = args.depth
    print(f"connecting to {args.host} as {args.user}. This reads only: no lease is taken, "
          f"no E-stop is claimed, and nothing is ever commanded.")
    source = SpotThermalSource.connect(args.host, args.user, password, **options)
    print(f"connected. Drive with the tablet; this records while you walk.")
    print(f"stop with Ctrl-C, or it stops itself if the payload or the robot gets too hot.")

    frames: list = []
    def progress(frame):
        if len(frames) % 5 == 1 or len(frames) < 3:
            status = source.status()
            temperatures = frame.truth.get("temperatures", {})
            payload = temperatures.get("payload_c") or {}
            hottest = max(payload.values()) if payload else float("nan")
            print(f"  {len(frames):4d} captures | {status['mode']} | "
                  f"{status['median_cycle_s'] or 0:.2f} s per capture | "
                  f"payload {hottest:.1f} C", flush=True)
    try:
        frames = source.run(max_frames=args.frames, duration_s=args.duration,
                            min_period_s=args.period,
                            on_frame=lambda frame: (frames.append(frame), progress(frame))[0])
    except KeyboardInterrupt:
        print("\nstopping on Ctrl-C; writing what has been captured so far")
    except HeatAbort as abort:
        print(f"\n{abort}")
    if not frames:
        raise SystemExit("No frames were captured, so there is nothing to write.")

    status = source.status()
    print(f"\n{len(frames)} captures, {status['mode']} mode, "
          f"{status['median_cycle_s']:.2f} s per capture "
          f"({status['achieved_hz']:.2f} Hz achieved).")
    for warning in status["warnings"]:
        print(f"  warning: {warning}")
    route = Route.load(Path(args.route)) if args.route else route_from_frames(
        output.name, frames)
    run = inspect_frames(frames, source.name, config, route=route,
                         height_band=_height_band(args))
    changes = None
    if args.previous:
        changes = compare_visits(VisitRecord.load(Path(args.previous)),
                                 VisitRecord.from_run(run, "this visit"))
    print()
    print(_live_findings_text(run))
    if changes is not None:
        print()
        print(format_changes(changes, run.units))

    output.mkdir(parents=True, exist_ok=True)
    route.save(output / "route.json")
    (output / "findings.json").write_text(json.dumps(
        {"run": run.summary(), "source": status, "detector": asdict(config),
         "findings": [finding.summary() for finding in run.findings],
         "ambient": [round(value, 2) for value in run.ambient],
         "note": "Captured from a real Spot. Absolute temperatures carry the payload's "
                 "offset; the differences do not."}, indent=2) + "\n")
    report = write_report(
        run, output, changes=changes, title="Thermal inspection", simulated=False,
        source_note=f"Captured from a Spot CAM+IR in {status['mode']} mode at "
                    f"{status['median_cycle_s']:.2f} s per frame. The thermal camera's "
                    f"position relative to the depth camera is assumed, not calibrated.")
    print(f"\nwrote {output / 'findings.json'}, {output / 'route.json'} and {report}")
    if not args.no_recording:
        from .viewer import record_inspection, save_overview
        recording = record_inspection(run, output)
        save_overview(run, output / "overview.png", simulated=False)
        print(f"wrote {recording}\n\nopen it with:\n  .venv/bin/rerun {recording}")
    return 0


def _live_findings_text(run) -> str:
    """The findings table for a run with no injected truth to score against."""
    from .frames import unit_suffix
    suffix = unit_suffix(run.units).strip()
    reasons = ", ".join(f"{count} {reason}"
                        for reason, count in run.unplaced_reasons.items())
    lines = [f"{len(run.frames)} captures, {run.route_length_m:.0f} m of route",
             f"  {run.frame_detections} detections became {len(run.findings)} distinct places"]
    if run.mispointed_frames:
        lines.append(f"  {run.mispointed_frames} frames had the IR camera off its aim; "
                     f"nothing from them was placed")
    if reasons:
        lines.append(f"  {len(run.unplaced)} could not be placed: {reasons}")
    lines += ["", f"      {'finding':11s} {'where it is':56s} {'peak':>9s} {'seen':>5s}"]

    for finding in run.findings:
        address = run.finding_routes.get(finding.finding_id)
        lines.append(f"  {'   ' if finding.reported else 'SET'} {finding.finding_id:11s} "
                     f"{(address.describe() if address else '-'):56s} "
                     f"{finding.peak_delta:+6.1f} {suffix:<2s} {finding.sightings:5d}")
    if run.suppressed_findings:
        lines.append(f"  {len(run.suppressed_findings)} set aside (SET above), kept in "
                     f"findings.json with the reason:")
        for finding in run.suppressed_findings:
            lines.append(f"    {finding.finding_id}: {finding.suppressed_note}")
    return "\n".join(lines)


def main(
argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m thermal",
        description="Thermal tunnel inspection. Synthetic data only; nothing here has "
                    "run on a robot.")
    commands = parser.add_subparsers(dest="command", required=True)

    evaluate = commands.add_parser(
        "evaluate-detector",
        help="render a synthetic tunnel run and score the hot-spot detector")
    evaluate.add_argument("--frames", type=int, default=36,
                          help="frames in the run; the walk is decimated, not slowed "
                               "(default 36, about 0.5 s per frame to render)")
    evaluate.add_argument("--speed", type=float, default=0.5, help="walking speed in m/s")
    evaluate.add_argument("--seed", type=int, default=SensorModel.seed,
                          help="sensor seed; changes the per-run bias and the noise")
    evaluate.add_argument("--delta", type=float, default=None,
                          help="detection threshold above local background "
                               "(C, or relative units with --colourised)")
    evaluate.add_argument("--absolute-threshold", type=float, default=47.0,
                          help="the fixed-threshold comparison, in C (default 47, which is "
                               "the fixture's nominal ambient plus 10)")
    evaluate.add_argument("--colourised", action="store_true",
                          help="run the degraded mode: a colourised stream with per-frame "
                               "auto-gain and no Celsius scale")
    evaluate.add_argument("--no-sensor-errors", action="store_true",
                          help="turn off bias, drift and non-uniformity, to see what they cost")
    evaluate.add_argument("--no-sweep", action="store_true", help="skip the threshold sweep")
    evaluate.add_argument("--seeds", type=int, default=4,
                          help="how many sensor offsets to measure the same walk with "
                               "(default 4; 0 skips it)")
    evaluate.add_argument("--preview", type=str, default=None,
                          help="write one frame as a PNG: reading, background and masks")
    evaluate.add_argument("--preview-frame", type=int, default=0, help="which frame to draw")
    evaluate.add_argument("--output", type=str, default=None,
                          help="directory for detector-metrics.json")
    evaluate.set_defaults(handler=_run_evaluate_detector)

    inspect = commands.add_parser(
        "inspect",
        help="walk a synthetic route, place findings in 3D and write a Rerun recording")
    inspect.add_argument("--frames", type=int, default=36,
                         help="frames in the run (default 36, about 0.6 s each to render)")
    inspect.add_argument("--speed", type=float, default=0.5, help="walking speed in m/s")
    inspect.add_argument("--seed", type=int, default=SensorModel.seed, help="sensor seed")
    inspect.add_argument("--delta", type=float, default=None,
                         help="detection threshold above local background, in C")
    inspect.add_argument("--height-floor", type=float, default=None,
                         help="bottom of the plausible height band, in metres above the floor")
    inspect.add_argument("--height-ceiling", type=float, default=None,
                         help="top of the plausible height band, in metres above the floor")
    inspect.add_argument("--no-height-band", action="store_true",
                         help="report every finding, including ones at implausible heights")
    inspect.add_argument("--previous", type=str, default=None,
                         help="a previous run directory to compare this one against")
    inspect.add_argument("--no-drift", action="store_true",
                         help="walk with perfect odometry instead of a drifting one")
    inspect.add_argument("--drift", type=float, default=0.02,
                         help="odometry slip, as a fraction of distance travelled")
    inspect.add_argument("--drift-yaw", type=float, default=0.4,
                         help="heading wander in degrees per metre")
    inspect.add_argument("--drift-scale", type=float, default=-0.03,
                         help="odometry scale error; negative reports short")
    inspect.add_argument("--output", type=str, default=None,
                         help="run directory (default runs/thermal-inspect-<timestamp>)")
    inspect.add_argument("--no-recording", action="store_true",
                         help="skip the Rerun file and only print the findings")
    inspect.add_argument("--open", action="store_true",
                         help="launch the Rerun viewer on the recording")
    inspect.set_defaults(handler=_run_inspect)

    bringup = commands.add_parser(
        "bringup",
        help="the whole first session in one command: check, settle the byte order, "
             "capture, map, and write everything to one folder")
    bringup.add_argument("--host", type=str, default=None,
                         help="robot address; omit to check this machine only")
    bringup.add_argument("--user", type=str, default="user")
    bringup.add_argument("--password", type=str, default=None,
                         help="omit to use the macOS Keychain entry the launcher saves")
    bringup.add_argument("--frames", type=int, default=24,
                         help="how many captures to take (default 24)")
    bringup.add_argument("--period", type=float, default=0.0,
                         help="wait at least this long between captures, in seconds")
    bringup.add_argument("--mode", choices=["auto", "radiometric", "colourised"],
                         default="auto")
    bringup.add_argument("--delta", type=float, default=None,
                         help="detection threshold above local background. The default is "
                              "6 C, which suits steam pipework; indoors try 3")
    bringup.add_argument("--room", action="store_true", default=True,
                         help="a room rather than a tunnel: no height band, so a hot laptop "
                              "on a desk is reported instead of set aside (the default)")
    bringup.add_argument("--tunnel", dest="room", action="store_false",
                         help="a tunnel: apply the plausible-height band for pipework")
    bringup.add_argument("--no-height-band", action="store_true",
                         help="report findings at every height, even with --tunnel")
    bringup.add_argument("--chunk", type=int, default=8,
                         help="every this many captures, run what has been caught so far "
                              "through the detector and print the count, so a long walk is "
                              "not silent. Runs on its own thread, so capture never waits "
                              "for it; 0 turns it off")
    bringup.add_argument("--max-payload-c", type=float, default=42.0,
                         help="stop the run if the payload gets this hot. The Spot CAM+IR "
                              "is rated to 45 C; 42 leaves a margin. Raise it only if you "
                              "are watching the number yourself")
    bringup.add_argument("--max-battery-c", type=float, default=52.0,
                         help="stop the run if the battery gets this hot")
    bringup.add_argument("--max-motor-c", type=float, default=85.0,
                         help="stop the run if any motor gets this hot")
    bringup.add_argument("--output", type=str, default=None,
                         help="where to write (default runs/bringup-<timestamp>)")
    bringup.add_argument("--no-open", action="store_true",
                         help="do not launch the Rerun viewer at the end")
    bringup.set_defaults(handler=_run_bringup)

    console = commands.add_parser(
        "console",
        help="a browser page on this laptop to start a run from and watch it, "
             "instead of typing flags. Reads only, like everything else here")
    console.add_argument("--port", type=int, default=0,
                         help="local port; 0 chooses an available one")
    console.add_argument("--no-browser", action="store_true",
                         help="do not open the browser automatically")
    console.add_argument("--runs-dir", type=str, default=None,
                         help="where runs are written (default runs/)")
    console.set_defaults(handler=_run_console)

    demo = commands.add_parser(
        "demo", help="no robot: render a simulated room or tunnel and write the same "
                     "pictures a real run writes")
    demo.add_argument("--place", choices=["room", "tunnel"], default="room",
                      help="a classroom-like room (the default) or the steam-tunnel fixture")
    demo.add_argument("--frames", type=int, default=36,
                      help="frames to render (default 36, about 0.6 s each)")
    demo.add_argument("--realistic", action="store_true",
                      help="blur and roughen the frames towards what a real uncooled "
                           "array on a moving robot produces")
    demo.add_argument("--delta", type=float, default=None,
                      help="detection threshold above local background, in C")
    demo.add_argument("--output", type=str, default=None,
                      help="where to write (default runs/thermal-demo-<place>-<timestamp>)")
    demo.set_defaults(handler=_run_demo)

    footage = commands.add_parser(
        "footage", help="no robot: lay a simulated thermal channel over real RGB-D "
                        "footage and run the whole pipeline on it")
    footage.add_argument("--path", type=str, required=True,
                         help="a TUM RGB-D sequence directory; see docs/footage.md "
                              "for the download and the licence")
    footage.add_argument("--stride", type=int, default=24,
                         help="take every Nth recorded frame (default 24, which turns "
                              "a 30 Hz sequence into a walk of about 1.25 Hz)")
    footage.add_argument("--frames", type=int, default=None,
                         help="stop after this many; the default walks the whole sequence")
    footage.add_argument("--sources", type=int, default=4,
                         help="how many warm places to plant on real surfaces (max 4)")
    footage.add_argument("--delta", type=float, default=None,
                         help="detection threshold above local background, in C")
    footage.add_argument("--output", type=str, default=None,
                         help="where to write (default runs/thermal-footage-<timestamp>)")
    footage.set_defaults(handler=_run_footage)

    check = commands.add_parser(
        "check", help="pre-flight: verify this machine, and the robot if --host is given")
    check.add_argument("--host", type=str, default=None,
                       help="robot address; omit to check this machine only")
    check.add_argument("--user", type=str, default="user")
    check.add_argument("--password", type=str, default=None)
    check.set_defaults(handler=_run_check)

    compare = commands.add_parser(
        "compare", help="compare two visits to the same route and say what changed")
    compare.add_argument("--scenario", choices=SCENARIOS, default=None,
                         help="generate two synthetic visits with a known change")
    compare.add_argument("--before", type=str, default=None, help="earlier run directory")
    compare.add_argument("--after", type=str, default=None, help="later run directory")
    compare.add_argument("--frames", type=int, default=30, help="frames per visit")
    compare.add_argument("--seed", type=int, default=SensorModel.seed)
    compare.add_argument("--output", type=str, default=None, help="where to write the report")
    compare.set_defaults(handler=_run_compare)

    stitch = commands.add_parser(
        "stitch", help="read several visits to one route as a single map")
    stitch.add_argument("runs", nargs="*", help="run directories, earliest walk first")
    stitch.add_argument("--demo", action="store_true",
                        help="generate a synthetic series with a known change and score it")
    stitch.add_argument("--visits", type=int, default=3, help="visits in the demo series")
    stitch.add_argument("--frames", type=int, default=30, help="frames per visit")
    stitch.add_argument("--seed", type=int, default=SensorModel.seed)
    stitch.add_argument("--output", type=str, default=None, help="where to write the map")
    stitch.add_argument("--no-map", action="store_true", help="skip the figure")
    stitch.set_defaults(handler=_run_stitch)

    live = commands.add_parser(
        "live", help="capture from a real Spot and its thermal payload (read-only)")
    live.add_argument("--host", type=str, default="192.168.80.3", help="robot address")
    live.add_argument("--user", type=str, default="user", help="robot username")
    live.add_argument("--password", type=str, default=None,
                      help="omit to use the macOS Keychain entry the launcher saves")
    live.add_argument("--frames", type=int, default=None, help="stop after this many captures")
    live.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    live.add_argument("--period", type=float, default=0.0,
                      help="wait at least this long between captures, in seconds")
    live.add_argument("--mode", choices=["auto", "radiometric", "colourised"], default="auto",
                      help="auto uses per-pixel temperature and falls back to relative units")
    live.add_argument("--route", type=str, default=None,
                      help="a saved route.json; without one, this run saves its own")
    live.add_argument("--previous", type=str, default=None,
                      help="a previous run directory to compare against")
    live.add_argument("--delta", type=float, default=None, help="detection threshold")
    live.add_argument("--height-floor", type=float, default=None,
                      help="bottom of the plausible height band, in metres above the floor")
    live.add_argument("--height-ceiling", type=float, default=None,
                      help="top of the plausible height band, in metres above the floor")
    live.add_argument("--no-height-band", action="store_true",
                      help="report every finding, including ones at implausible heights")
    live.add_argument("--visual", type=str, default=None, help="visual image source name")
    live.add_argument("--depth", type=str, default=None, help="depth image source name")
    live.add_argument("--max-payload-c", type=float, default=42.0,
                      help="stop the run above this payload temperature")
    live.add_argument("--max-battery-c", type=float, default=52.0)
    live.add_argument("--max-motor-c", type=float, default=85.0)
    live.add_argument("--expected-pan", type=float, default=None,
                      help="where the IR camera should be pointing, in degrees")
    live.add_argument("--expected-tilt", type=float, default=None)
    live.add_argument("--output", type=str, default=None, help="run directory")
    live.add_argument("--no-recording", action="store_true")
    live.set_defaults(handler=_run_live)

    args = parser.parse_args(argv)
    return args.handler(args)
