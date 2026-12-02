# The thermal console

A page you open in a browser to start a run and watch it, instead of typing
flags into a terminal. It serves from this laptop on localhost. Nothing in it
commands the robot.

```sh
.venv/bin/python -m thermal console
```

It prints a URL and opens it. `--no-browser` leaves it closed, `--port` picks the port,
`--runs-dir` says where runs go. For a look without a robot, choose the offline demo on
the page: no robot is contacted.

## What it is for

The run already printed everything worth knowing; it printed it as a scrolling
transcript, which is the wrong shape for watching. Numbers that matter — seconds
per capture, percent with depth, payload temperature — arrive once and scroll
away. The console puts those four or five numbers in a fixed place where they
can be watched changing, and puts the knobs behind labelled controls so the
choice is made by reading rather than by remembering a flag.

It does not replace the transcript. The same `console.txt`, `diagnostics.json`
and report are written exactly as before, and the transcript is echoed into the
page as well, because that is what gets zipped and carried back when something
goes wrong.

## Driving, and the belief underneath it

The request for WASD inside this application rested on a belief: that a tablet
holding the lease stops a laptop from reading images, so the laptop has to do
the driving if it is going to capture anything.

That belief is wrong, and the Spot SDK's own documentation says so directly. This repository
ships no SDK checkout, so the quote below was read from `spot-sdk/docs/concepts/lease_service.md`
in a local checkout of SDK 5.2.0:

> Services which command or control the robot require a lease. [...] Note, some
> services will only read information from the robot, and do not require a lease
> (e.g. image service or robot-state service).

The code agrees. `bosdyn/client/image.py`, `bosdyn/client/robot_state.py` and
`bosdyn/client/spot_cam/media_log.py` contain no reference to a lease at all;
`bosdyn/client/robot_command.py` contains twenty-six. At the protocol level
`GetImageRequest` has no lease field, while `RobotCommandRequest` carries one as
field 2.

So the tablet can hold the lease, keep the E-stop and drive, while this
application reads images at the same time. That is the arrangement the bring-up
crib sheet already describes, and it is the one to use when there is a tablet.
When there is not, the console can hold an E-stop of its own — see "Ending the
recording is not stopping the robot" below. It still does not drive.

**This has not been checked against a robot.** It is read from Boston Dynamics'
documentation and from the structure of their client code, which is strong
evidence about an interface and not a measurement. The thing to watch on the
first hardware session is whether both clients connect at once at all — a
concurrent-connection limit would show up as a refused connection, not as a
lease error, and would be a different problem with a different fix.

Two smaller caveats, neither of which a lease would explain: the thermal path
stores and deletes log points on the Spot CAM payload, which is a write to the
payload's own storage rather than a robot command, and nothing else is expected
to be using that; and if the tablet is streaming video hard over the same
wireless link, the capture rate is the number to watch, not the lease.

## The architecture, and why driving is not in here

Driving is **not** in the thermal application, and the console does not add it.
Of the three options considered:

**(a) A separate driving module the console starts alongside the run.** This
keeps `thermal/` read-only in the narrow sense the import test checks, while
putting a second thing that can command the robot on the laptop. The test would
pass and the property it exists to protect would be gone. Rejected: it is the
shape of change that defeats a check without disagreeing with it.

**(b) Reuse the SCOPE console for driving.** Driving already works there,
correctly, including every safety behaviour this project requires.

**(c) Chosen: the thermal console reads, SCOPE drives, and they stay separate
processes.** This is (b) with the integration kept deliberately thin. The
thermal console links to SCOPE and reports whether it is reachable. It does not
proxy commands to it, because a proxy is a command path with extra steps.

The reasoning:

- The necessity argument is gone. Driving in this application was wanted because
  of a constraint that does not exist. What is left is convenience — one page
  rather than two — and that is not worth what it costs below.
- The drive safety machinery in `scope_web.py` is the most safety-critical code
  in this project: fresh readiness before every command, zero velocity on key
  release and on Stop, on focus loss, on failure and on shutdown, a movement
  expiry measured in a fraction of a second, single-controller arbitration, and
  a control epoch that invalidates a stale browser tab. Copying that into a
  second process does not give two safe systems. It gives two things that can
  command the robot with nothing arbitrating between them, which is worse than
  one.
- `thermal/console.py` lives inside `thermal/`, so the existing import test
  walks it like every other module. The read-only property is not preserved by
  keeping the console outside the test's reach; it is preserved by the console
  genuinely not importing anything that can move the robot, and still checked.

The practical consequence: on the first hardware session, drive from the tablet.
That is what the crib sheet already says, and the lease finding above means it
costs nothing. If the tablet is not there, drive from the operator console and
have this one hold the E-stop; what stays true in both arrangements is that the
thing driving and the thing recording are not the same program.

## Ending the recording is not stopping the robot

There are two controls and they do different things. Confusing them is the
mistake this section exists to prevent.

**End recording** stops capturing and writes the report — the same thing Ctrl-C
does in the terminal. It does nothing to the robot.

**STOP** cuts motor power. It appears only once the console is holding an
E-stop, and it is the only control on the page that can stop Spot.

This section used to say the console had no such button, because it had none:
the E-stop lived on the tablet, and a button that looked like it could stop the
robot without being able to would have been worse than nothing. That is still
the right rule. What changed is that the button can now back the claim up.

### Why the console can hold one

The tablet is not always connected. Without it, the only thing that could stop
Spot from this side was the separate `estop_nogui.py` window — a second terminal
behind the browser, which nobody is looking at while they watch the page. An
operator who needs to stop the robot should not have to find another window
first.

Authority to cut motor power belongs to whoever registers an E-stop endpoint and
keeps a heartbeat on it. When asked, the console registers one of its own. Two
consequences, and the second is the one people do not expect:

- STOP on the page cuts power, because the endpoint says so.
- Closing the page, quitting the console or losing the laptop also stops the
  robot, about five seconds later, because the endpoint stops answering. That is
  the fail-safe working, not a fault. The page and the launcher both say it.

Cutting motor power drops a standing Spot. So the second consequence is not
only that the robot stops when you close a tab: it is that the robot goes down
where it is standing. Sit it down from the tablet before you close anything
while an endpoint is held, or accept that it falls. Nobody expects a browser
tab to be load-bearing, which is exactly why it is written here, on the page
and in the launcher rather than left to be discovered.

It registers *alongside* whatever is already holding, never instead of it. The
SDK's `force_simple_setup` would replace the entire configuration with one
endpoint and silently deregister the E-stop window; `thermal/estop_hold.py`
copies the active configuration, appends one endpoint, then reads the robot's
own status back and refuses — restoring what it found — if anything that was
registered before has gone. Two E-stops that are really one is the failure
nobody can see from the page, so it is the one case the code will not proceed
through.

None of that has run against a Spot. The coexistence refusal is covered by a
stub in `tests/test_thermal_estop.py`, and that test is the honest account of
what is proven and what is not.

### What is still forbidden in `thermal/`

Holding an E-stop is not a lease. The recording half, `thermal/`, takes no lease
and sends no movement command, so it cannot move the robot, only stop it — which
is why this is the one piece of robot authority the package is allowed. Said
about `thermal/` and not about the project: `drive/` moves the robot, which is
the whole reason that distinction is worth a guard. The import walk in
`tests/test_thermal_live.py` still fails on a lease or a command client, and a
second test allowlists which E-stop names may be imported so that nothing else
arrives under the same banner.

## What it shows

Across the top, in a strip rather than a panel: the one control that starts
and ends the recording, the keys that move the robot on the entry point that
can move it, the numbers below, and the control that stops Spot. None of it
can be dragged elsewhere or hidden, which is the point — the rest of the page
is a board whose panels can be, and the control that cuts motor power may not
be something a saved arrangement puts out of reach.

Live, while a run is going:

| | Where it comes from |
| --- | --- |
| captures taken, and of how many | the capture loop |
| seconds per capture | `source.status()`, the number that decides walk versus stop-and-capture |
| percent of pixels with depth | the payload checks; below about 30% and findings will not place |
| payload and battery temperature | the same readings the heat abort uses |
| findings so far | what `--chunk` already computes every few captures |
| the checklist | each `Stage`, with `ok`, `FAIL` or `--` as the transcript prints it |

Below the strip, two halves. On the left, where things are: the room in 3D
over the plan view and the list of places. Those three are one question asked
three ways and are linked, so a row picked in the list is a mark on both maps.
On the right, what the robot sees over the record of what was written.

One view at a time is large, in the slot at the top left, and clicking any
smaller one brings it up there and sends what was there down to the space it
came from. Six things go through that slot: the room in 3D, the plan view, the
visual frame, the thermal frame, the depth frame, and the first two overlaid
through `thermal.viewer.thermal_over_visual`. They are all the same kind of
element, which is what makes the swap two `appendChild` calls rather than a
case per pair — and it is why the thermal readout, the crosshair and the
colour scale keep working wherever that view is: they are attached to it and
travel with it.

Pointing at the thermal frame reads out how far that spot sits above the
surface around it, which the picture alone cannot say: a false-colour JPEG
carries no temperatures, so the numbers are fetched separately.

Both maps are drawn in the browser. The plan view comes from the route and the
findings — the walk as a line, findings as numbered marks. The 3D view comes
from the voxel map built while walking, coloured by how far above its local
surroundings the thermal camera read each surface, with a scale in the corner
saying what the colours are worth. Both are deliberately less than Rerun.
Rerun stays — the run writes `inspection.rrd` as before and the page links to
it as the full view.

## When a finding appears, and what that costs

The detector runs on every frame. A finding does not: placing a hot region in
the world needs depth, and a place needs sightings from several frames
clustered together. So the list is produced by re-running the whole pipeline —
detect, place, cluster, address — over everything captured so far, and that
happens **every eight captures** by default, on a worker thread.

Two consequences, both measured on the classroom fixture rather than
estimated:

| at capture | the pass takes | places |
| --- | --- | --- |
| 8 | 0.9 s | 5 |
| 16 | 1.8 s | 7 |
| 24 | 3.4 s | 7 |
| 32 | 5.6 s | 9 |
| 40 | 6.4 s | 10 |

**It grows with the run**, because each pass redoes every frame rather than
adding to a result. Detection alone is about 22 ms a frame, so almost all of
that is re-detection of frames already detected.

**It is not paid out of the capture loop.** It used to be: the pass ran
between one frame and the next, so at one second a capture a six-second pause
every eight captures was most of a minute of a forty-frame run standing still,
and worse the longer you walked. It now runs on its own thread, the way the
live map does, and the capture loop hands over a snapshot of the frame list
and carries on.

What that changes is where the time goes, not how much of it there is. The
pass still takes what the table says, so on a long run it stops finishing
inside the gap between checks. When that happens the newer snapshot replaces
the waiting one rather than queuing behind it — a waiting snapshot is strictly
contained in the one that would replace it, so running both would spend a
whole pass computing an answer that was already out of date. Checks lost that
way leave no gap, because every pass starts from every frame captured so far,
and the findings panel says how many have been overtaken rather than letting
the list quietly stop being current. The diagnostics row *last check* gives
the measured seconds and the frames they covered, which is what says whether
eight is still a sensible interval for the run you are on.

Setting *check findings every* to 0 turns it off and the findings then appear
once, at the end.

A finding is also not final until the run is. Each pass re-derives everything
from scratch, so numbering can change, two places can merge into one as a
sighting arrives between them, and a place can be set aside by the height band
only once the route is long enough to say where the floor is. The pass at the
end of the run is the one the report and the recording are built from.

Picking a row in the findings list marks it on both maps and opens what the
row leaves out: how hot the hottest pixel was and how hot the patch was
typically, the size in metres, how many pixels the area threshold was applied
to and how many of them carried depth, how far away it was measured from, how
many frames agreed, and the apparent reading with the uncalibrated figure
beside it.

It also opens two pictures of that place, cropped from the frame that saw it
hottest: the thermal crop and the colour crop, side by side. Both come from
one sighting rather than from the fused finding, and the page says so — the
position is worth fusing and a photograph is not, and the mean of two
bounding boxes measured from different angles is a box nobody measured. They
are rendered when the finding is last updated and kept in memory, because the
frames are in hand then and gone by the time anyone clicks. A failure to
render one drops the picture and never the finding.

## What is not in it

- **Driving.** Above.
- **Cross-run map stitching.** Proposed separately. The groundwork is there
  (`thermal/route.py`, `--route`, `--previous`, the `compare` command), and the
  console exposes the repeat-visit path, but stitching several runs into one map
  is a different piece of work with its own questions about what to do when two
  routes disagree. Folding it in here would have meant doing it badly.
- **Any control of the robot at all**, including posture, power and the camera's
  own pan and tilt. The PTZ is readable and is read; pointing it is the tablet's
  job.
