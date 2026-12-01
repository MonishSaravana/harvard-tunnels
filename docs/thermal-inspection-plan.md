# Thermal tunnel inspection

This application looks for steam leaks and hot spots with a thermal payload and writes a findings
report. It began inside the SCOPE console's repository and now has its own. SCOPE is a separate
project, an independent Spot control console that drives the robot and maps a room; nine of its
modules do the projection, mapping, recording and login work here and are copied into `scope/`,
used as a library and not changed.

Status: nothing here has run on a robot or in a tunnel. Everything described below is built and
scored against synthetic data, on purpose, because tunnel access is not guaranteed and the work
has to be testable without it.

## The job

Harvard's steam distribution tunnels run about 2.25 miles. Steam leaves the Blackstone plant at
roughly 400 F. The tunnels are walked monthly in segments, around 700 steam traps are inspected
twice a year, and some stretches go a long time between visits. A thermal camera carried along a
route can record what a walker can only remember.

A finding is useful to a steamfitter when it says where to go and what to expect. The target form
is "122 m from the Lamont access door, left wall, about 1.8 m up, 24 C above its surroundings,
new since the last run". Anything less specific is a picture, not a work order.

## What is known, and how well

Provisional until checked against Boston Dynamics' current documentation. The two robot numbers
disagree between sources, which is itself worth carrying:

| Item | Value | Source |
| --- | --- | --- |
| Spot operating range | -20 to 45 C | 2020 spec sheet |
| Spot operating range | -20 to 55 C | current product page |
| Spot CAM+IR operating range | -20 to 45 C | payload page |
| Spot CAM+IR thermal sensor | 640x512, 7.5 Hz | payload page |
| Radiometric accuracy | +/-5 C | payload page |
| Gain states | high -40 to +160 C, low -40 to +550 C | payload page |
| Ingress rating | IP65 | payload page |
| Battery and per-motor temperatures | reported in Celsius | `spot-sdk/protos/bosdyn/api/robot_state.proto:373`, `:492` |
| Per-pixel IR temperature | `0.1 * int value in Kelvin`, from a stored log point | `spot_cam/logging.proto:134` |
| The video path | colourised for people, not radiometric | `spot_cam/compositor.proto:106` |
| Payload thermometers | named sensors in millidegrees C | `spot_cam/health.proto` |
| IR pointing | its own tilt range, read separately from the PTZ | `spot_cam/ptz.proto:39` |

The last four are read from the protocol definitions in the local `spot-sdk` checkout, not
exercised on hardware. `docs/spot-thermal-hardware-checks.md` lists what to confirm with the
robot in front of you, and the first three of those checks decide the architecture of stage 6.

Reported from the call with Harvard's Manager of Utility Distribution Systems, not measured here:
ambient around 100 F (38 C), hot pockets up to 120-130 F (49-54 C), water alarms and sump pits,
grating over pits, dust and debris, non-continuous tunnels, light fixtures and oxygen sensors
that fail early in the heat, tight security, and an Operational Technology group that will ask
how data is captured, stored and shared.

The thermal payload is the binding constraint, not the robot: a 45 C rated payload in a space
reported at 38 C ambient has about 7 C of margin, and the reported hot pockets are above its
rating. That is a reason to log ambient along the route before planning a long run, and a reason
the run has to be able to abort itself.

## Design decisions

**Detection is delta-T above local background, not absolute temperature.** At +/-5 C radiometric
accuracy an absolute threshold is not meaningful, and emissivity error is larger still: bare
shiny steel at 96 C can read near 60 C, lagged pipe reads close to honest, and a polished panel
reflects a hot source and reads hot while being at ambient. Sensor offset error is largely
common-mode across a frame, so a within-frame comparison cancels most of it. Everything the
detector reports is a difference against the background estimated in that same frame, from a
robust statistic rather than a mean, because a hot region pulls a mean toward itself.

Absolute temperature is still recorded. It is context for a human reading the report, not the
detection signal. The payload does give true per-pixel temperature on the log-point path, and
that does not change this decision: the reason for delta-T is accuracy, not availability. What
it does buy is that a delta is in real degrees rather than in a frame's own brightness range,
so a 24 C difference measured today means the same as one measured a fortnight ago. That is
what makes the cross-run comparison in stage 5 worth anything.

**Temporal variance is the second feature.** A steam plume flickers; a hot pipe does not. Per-pixel
standard deviation over a few seconds while the robot is stationary separates them. It needs the
robot to stop, so it is a second pass on a candidate, not a property of every frame. If the raw
capture path turns out to be stop-and-go rather than continuous, the camera is already stationary
whenever it captures, and this feature comes almost free.

**Where a finding sits is evidence about what it is.** Steam mains and condensate returns hang
below the crown with clearance for hangers and for a person to pass. Lighting, cable tray and
sensors are mounted at the crown itself. So a hot spot at the very top of the tunnel is more
likely to be a light fixture than a leak, and a plausible height band is a cheap way to say so.

Three things keep this from becoming a lie the system tells itself:

- The band is a named parameter of the findings stage with its rationale written down, not a
  constant buried in the detector. The defaults, 1.00 to 2.10 m above the floor, span the
  synthetic fixture's pipe runs with margin and stop below its crown. They are a geometric prior
  about where pipework lives, not a measurement of anything in Harvard's tunnels, and an operator
  should set them from the real pipe heights on the route before trusting them.
- Height is measured from the floor, not from the frame's zero. The route records how high the
  robot's body rode, so the route itself marks the floor at every point. A raw z is relative to
  wherever the odometry frame started, which is different every run.
- A finding outside the band is suppressed, never deleted. It stays in `findings.json` with the
  reason and the height that triggered it, it is listed in its own section of the report, and the
  run prints precision and recall both with and without the band. If the band is ever wrong, it
  has to be possible to see what it hid by reading the output rather than by missing a leak.

It does not solve the reflective panel, and it must not be narrowed until it does. The panel sits
at 1.37 m, exactly where real pipework sits, because a phantom hot spot appears on whatever
surface is reflecting. Tuning the band to catch it would be fitting the prior to the answer. That
one stays open; see below.

**Cross-run comparison is the argument for using a robot at all.** Same route, same place, two
weeks apart, what got hotter. A person compares against memory. A robot compares against a
recording. This is the one thing the robot does that a walker with a thermal camera cannot.

**Ambient along the route is a first-class output.** It answers two separate questions: whether a
robot can survive a segment, and whether a segment is abnormally hot because something is wrong.
It is logged whether or not anything is detected.

**Route-relative localisation comes before 3D placement.** A tunnel is effectively
one-dimensional. Distance travelled along a saved route, reset at AprilTag fiducials placed at
doors and junctions, which Spot detects natively, gives a finding a location a steamfitter can
walk to. Full 3D placement needs thermal-to-depth extrinsic calibration, which is the hardest
piece here: a printed checkerboard is useless because ink and paper are the same temperature, so
it needs an emissivity-contrast or heated target. Treating 3D as an upgrade on top of working
route-relative findings means a calibration problem delays precision, not the whole application.

**Capture cadence is not assumed.** Per-pixel temperature comes from a store-then-retrieve log
point, not from the video stream, and a store-and-retrieve cycle may not keep up with the 7.5 Hz
the spec sheet quotes for video. The cycle time is unmeasured. So the thermal source is an
iterator of timestamped captures and nothing downstream may assume they arrive at a fixed rate or
without gaps: the same pipeline has to run whether the robot captures continuously while walking
or stops at inspection points and captures several frames there. The synthetic scene already
works this way, since it decimates the walk rather than slowing it, and each frame carries the
timestamp it would have had.

> **No longer true of the whole repository.** This section describes the design
> of the recording half and still holds for `thermal/`, which is held to it by
> an import test. Driving was added later, at the maintainer's request, in a
> separate `drive/` package that takes a lease and commands motion; it cannot be
> reached from `thermal/`, and a test enforces that. The reasoning below is why
> the recording half is built the way it is, not a claim about what the
> repository can do. See the safety section of the README.

**The recording half never commands the robot.** It reads state, pose and images and captures
thermal. It takes no lease, owns no E-stop, and has no drive, stand, power or posture path. The
image and robot-state services are read-only and need no lease, so there is nothing to interlock
and nothing that can go wrong with motion if the application stops mid-run. That is a better
safety story than reproducing the console's movement interlocks here, and it keeps the E-stop
where the operator already has it, on the tablet. The user drives with the tablet throughout.

The heat abort follows from this: past a configurable limit it stops capturing, writes out what
it has and says to walk the robot out. It does not stop, sit or power down the robot.

**Not knowing is not the same as being safe.** Three places in this application can fail by
returning nothing, and nothing reads as fine:

- A temperature service that stops answering returns an empty reading, and an empty reading
  exceeds no limit. The abort would switch itself off silently, in exactly the hot section where
  it matters. So a reading records which sources were asked and which did not answer, and a few
  blind checks in a row stop the run with a message that says it is not a reading over a limit,
  it is no reading at all. A source with no thermometer at all says so when it is built.
- A thermal camera knocked off its aim still returns a perfectly good-looking frame. Every
  finding placed from it would be placed in the wrong direction, and no later processing
  recovers that. Frames whose IR pointing is outside tolerance are still detected in and still
  counted, and nothing from them is placed; the run reports how many, and the report says to
  re-aim and walk that stretch again.
- The raw IR decode depends on a byte order the protocol does not state. A wrong guess produces
  a full frame of numbers that look like temperatures and are not. So the decoded frame is
  checked for being physically possible, at its middle and at its hot end, and a failure names
  byte order first and says what the other order would have given. In auto mode the run then
  drops to the colourised path rather than ending in a tunnel. A perfectly flat frame can still
  slip through, which is why the byte order is on the list of things to settle at the robot
  rather than infer here.


**Everything stays local, and nothing is fetched at run time.** Synthetic runs and findings go to
a local folder. No cloud, no network egress. There is no learned detection anywhere in this
application, so there is nothing to download, and the laptop sits on Spot's Wi-Fi, which has no
internet. Working offline is therefore a property to keep rather than a limitation to work
around, and it is a deliberate answer to the Operational Technology group's question about where
the data goes. It is cheaper to state now than to retrofit.

## Stages

Each stage runs from one command with no robot and no tunnel. All seven are built. Stages 1 to 5
and 7 are scored against synthetic data; stage 6 reads a real robot and has been exercised only
against stub clients, never against hardware. What to run is under "Running it" below.

1. **Synthetic thermal scenes and the hot-spot detector.** A tunnel scene with pipe runs, injected
   hot regions at known 3D positions and known delta-T, a sensor model with noise, a drifting
   global offset and a per-run bias, a reflective panel that produces a phantom hot spot, and a
   warm but harmless light fixture. Scored by precision and recall against the injected truth,
   including how often the reflection and the decoy are reported.
2. **Placing findings in 3D.** Detector masks through `scope.objects.project_object` into a
   temperature-annotated voxel map beside the occupancy map, with repeated observations clustered
   into one finding with an uncertainty. Scored by position error against the injected positions.
3. **Recording and visualising.** A Rerun recording with the thermal image, the masks, finding
   markers in 3D, the occupancy map, the robot path and ambient as a scalar series on a shared
   timeline.
4. **Route-relative localisation.** Distance travelled along a saved route, fiducial anchors that
   reset accumulated drift, and findings reported as distance from the last named anchor, which
   side, and approximate height. Odometry drift is injected into the synthetic runs so the anchor
   reset is exercised, and the error is reported with and without anchors.
5. **Cross-run comparison.** The same route twice, aligned, with each finding classified as new,
   gone, grown, shrunk or unchanged, following the approach the SCOPE console takes to repeat
   visits. Scored against synthetic scenario pairs where the change is known.
6. **Live Spot source.** A thermal source reading the real payload behind the same interface as the
   synthetic one, so the stages above run unchanged. It reads only: no lease, no E-stop, no
   movement commands. The user drives with the tablet, or from the laptop through `drive/`, which
   is a separate package this source cannot reach. Per-pixel temperature comes from the raw
   log-point path, which is store-then-retrieve rather than a stream, while the video path is
   colourised and lossy; the colourised relative-brightness mode stays as the fallback, not as an
   equal possibility, and the source says in the code and in the output which mode is running. The
   source supports continuous capture and stop-at-point capture, because the cycle time that
   decides between them is unmeasured. The IR pointing angle is read, never commanded: if
   commanding the PTZ turns out to need a lease, the operator points the camera once by hand. The
   heat abort watches the payload's own thermometers and the robot's battery and motor
   temperatures, since the payload is rated lower than the robot, and past a configurable limit it
   stops the run rather than commanding anything.

   It gets a launcher in the style of the console's: the same pre-flight checks, the same macOS
   Keychain service, `SCOPE Spot`, so a user who has already set up the console is not asked for
   a password again, a guard against a second copy, and a clean shutdown that
   finishes a recording in progress. That window is not an E-stop and must not be mistaken for
   one. The console's launcher doubles as the class E-stop because the console commands motion.
   This one does not.
7. **Findings report.** A local folder with location in both forms, delta-T above surroundings,
   thermal and visual crops, timestamp, and whether the finding is new since the last run.

## Running it

Every command below is local: no network, nothing downloaded, nothing uploaded. The synthetic
ones need no robot. A run takes about a minute, most of it ray casting thermal frames at 640x512.

**Check everything works** before relying on it:

```sh
.venv/bin/python -m thermal check
```

That verifies this machine: the packages, and a whole run from detection through placement,
addressing and recording. With `--host 192.168.80.3` it also checks the robot, which runs the
first few checks from [the hardware checklist](spot-thermal-hardware-checks.md): that a capture
comes back and in which mode, how long a store-and-retrieve cycle takes, whether the IR pointing
angle can be read, whether the temperatures the heat abort depends on populate, whether depth
comes back, and whether Spot can see any fiducials. Like the rest of `thermal/` it reads only,
and it deletes the log point
it makes. Run it before going to a tunnel.

**Score the detector** against the injected ground truth:

```sh
.venv/bin/python -m thermal evaluate-detector
```

Precision and recall per target, how often the reflective panel and the light fixtures were
reported, the same walk measured by four sensor offsets, and a threshold sweep. `--colourised`
runs the degraded mode, `--no-sensor-errors` shows what the sensor model costs, `--output DIR`
writes `detector-metrics.json`.

**Walk a route** and produce findings, a report and a recording:

```sh
.venv/bin/python -m thermal inspect --output runs/tunnel-demo
```

```sh
.venv/bin/rerun runs/tunnel-demo/inspection.rrd
```

It writes `report.md` with a crop of each finding, `findings.json`, `route.json`,
`overview.png`, `overview-scored.png` and `inspection.rrd`, and prints each finding both as a 3D
position and as a distance from the last fiducial. Odometry drift is on by default so the two
can be compared; `--no-drift` turns it off, and `--previous runs/<earlier>` compares against an
earlier visit.

Findings at implausible heights are set aside rather than reported: `--height-floor` and
`--height-ceiling` move the band, `--no-height-band` turns it off, and the run prints precision
and recall with and without it either way.

`overview.png` is the picture to show someone: the route in plan view with the findings numbered
where they sit, ambient along the tunnel beneath it, and a numbered list underneath. It is drawn
from what the system decided and nothing else, with reported findings filled and findings a
plausibility check set aside drawn hollow, so it is the same picture whether the frames came
from a scene or from a robot. `overview-scored.png` is the evaluation artefact, coloured by the
injected truth; only a synthetic run has a truth to colour by, so only `inspect` writes one.

The recording puts five things on one timeline, so scrubbing moves all of them together: the
occupancy map with the route and the findings as markers that appear when first seen and settle
as more sightings arrive; the voxels carrying a temperature difference; the thermal image in
false colour with each detection outlined; the difference image the detector thresholds; and
ambient along the route.

**Compare two visits**:

```sh
.venv/bin/python -m thermal compare --scenario grown --output runs/change-demo
```

`--scenario` is one of `unchanged`, `new_leak`, `repaired`, `grown`, `shrunk`: it generates both
visits with the change known and scores the classifier against it. To compare two real runs
instead, pass `--before runs/<first> --after runs/<second>`.

**On the robot.** Double-click `Start Thermal Inspection.command`, or:

```sh
.venv/bin/python -m thermal live --output runs/tunnel-$(date +%Y%m%d)
```

The launcher checks the environment, the SDK and that the robot answers, reads the password from
the macOS Keychain under the same `SCOPE Spot` entry the console uses, and runs until Ctrl-C.
**That window is not an E-stop.** The console's launcher doubles as the class E-stop because the
console commands motion; this application never does, so the E-stop stays on the tablet where the
operator already has it.

Drive with the tablet. The run records while you walk, reports which capture mode it is in and
the cadence it is achieving, and stops itself if the payload or the robot passes a temperature
limit. To measure a visit against a saved route and an earlier run:

```sh
THERMAL_ROUTE=runs/tunnel-20261124/route.json THERMAL_PREVIOUS=runs/tunnel-20261124 zsh "Start Thermal Inspection.command"
```

## What the synthetic runs measure

These are numbers from the fixture, not from a tunnel. They say the pipeline does what it was
designed to do on data where the answer is known.

- **Detection.** Recall 1.00, precision 0.57 on the default run. Of the wrong detections, most
  are the two light fixtures and the reflective panel. A fixed 47 C threshold gets recall 0.79
  and floods to whole-frame blobs once the sensor bias and the hot pocket push the background
  past it; across four sensor offsets its recall spans 0.79 to 1.00 while delta-T holds at 1.00.
- **Placement.** 82 detections across 36 frames become 7 distinct places. With perfect odometry
  every one lands inside the box that produced it, 1 to 9 cm from its centre, which is the
  surface-versus-centre bias and little else. With the default odometry drift only 2 of 7 land
  inside, and the worst is 0.54 m out at the far end of the route, because a 3D position is in
  the robot's own frame and carries its drift. The route-relative address of the same findings
  stays within 0.12 m. That is the case for the address being the primary output and the 3D
  position the secondary one.


  About half the detections cannot be placed at all, nearly all because the hot region is beyond
  the depth camera's 6 m range while the thermal camera can still see it clearly. That gap is the
  other half of the same argument.
- **Route-relative addressing.** With odometry that reports 3% short and wanders 0.4 degrees per
  metre, the median distance-along-route error is 0.02 m with fiducial anchors and 0.17 m
  without, and the worst case is 0.12 m with and 0.52 m at the far end of a 21 m route without.
  The anchored error does not grow with distance; the unanchored one does. Across and height, the
  median errors are 0.13 m and 0.02 m.

- **Cross-run comparison.** All five scenario pairs classify every real target correctly,
  including the two visits having different sensor biases and different odometry drift. The
  three known distractors are not scored as changes: expecting a decoy to be reported as
  "unchanged" would pay the system for keeping its false positives and fine it for setting them
  aside. They are counted as what they are, and in every scenario two are set aside and the
  reflective panel comes through as an ordinary row, which is the open problem below and not a
  change-detection result.

  The threshold for "this moved" is in the units of the visit. A colourised run's difference is
  a 0-1 fraction of that frame's own span, so a threshold in Celsius can never be reached and
  every comparison in the degraded mode would read as unchanged. The relative threshold is the
  same share of the detector's relative threshold that the Celsius one is of its Celsius
  threshold, and it is coarse on purpose: that path gives an ordering, not a measurement.

- **The height band.** Precision goes from 0.57 to 0.80 and recall stays at 1.00: it sets aside
  both light fixtures, at 2.30 and 2.32 m, and touches nothing else. The reflective panel at
  1.37 m survives it, as it should.

## The open problem

The reflective panel is the one distractor nothing here can separate from a real finding. It is a
sheet of galvanised steel at ambient temperature, facing something hot, and it reads about 19 C
above its surroundings because a low-emissivity surface reflects rather than emits. It is at the
height real pipework is at, it is on a wall where pipework runs, it is steady rather than
flickering, and it does not change between visits. Every test this project applies, it passes.

The property that does separate it is parallax: a reflection moves across the surface as the
camera moves, and a hot spot does not. Each finding already keeps its observations with the
camera position each was seen from, and the spread of those viewpoints is recorded, so the data
to test it is in the record. The test itself is not implemented. Until it is, a reflective
surface facing a hot pipe will be reported as a finding, and the report says plainly that a
finding is a place worth looking at rather than a diagnosis.

## What has not been checked

- No thermal frame from a real Spot CAM+IR has been read here. The per-pixel temperature
  encoding and the colourised video path are read from the SDK protocol definitions; the capture
  cadence of the raw path, the gain state behaviour and whether IR pointing angle can be
  correlated with a capture are all unverified.
- The byte order of the raw IR frame is a guess. `spot_cam/logging.proto:134` gives the 0.1 K
  scale and says nothing about endianness, so the decode assumes big-endian and checks the
  result for being physically possible rather than trusting it. It takes one frame and a print
  statement at the robot to settle, and it cannot be diagnosed afterwards from a recording.
- Whether reading IR data and reading the IR pointing angle need a lease has not been confirmed.

  The read-only design of `thermal/` above assumes they do not. If reading itself turns out to need one, that
  assumption has to be revisited, not worked around.
- The live source has never been run against a robot. It is exercised in the tests against stub
  clients built from the SDK's own protobuf messages, so a field that moves breaks a test rather
  than a run, but that is not the same as working.
- The thermal camera's field of view, and its position relative to the depth camera, are both
  assumed. The code treats the two cameras as sharing an optical centre, which is false on the
  robot. Until that extrinsic is measured, a 3D position carries an unknown offset of the order
  of the distance between the two cameras, and the route-relative address is the one to trust.
  The live source reads the IR pointing angle and refuses to place findings from frames where
  the camera has been moved away from where the run assumes it is.
- The sensor noise, drift, non-uniformity and odometry figures in the fixture are plausible
  stand-ins chosen to make the failures they model appear. None was measured from this hardware.
- The thermal-to-depth extrinsic is assumed, not calibrated. The synthetic scenes place the
  thermal and depth cameras at one pose, which real hardware will not.
- The sensor model's noise, drift and non-uniformity figures are plausible stand-ins chosen to
  make absolute thresholds fail the way they fail in practice. They are not measured from the
  payload.
- Emissivity values in the scenes are taken from published ranges for the material class, not
  measured from anything in the tunnels.
- Nothing has been run in a tunnel, and tunnel access is not guaranteed.
