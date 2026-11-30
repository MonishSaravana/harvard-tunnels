# Thermal tunnel inspection for Spot

A read-only application for walking a steam tunnel with a Boston Dynamics Spot carrying a
Spot CAM+IR thermal payload, finding warm places on the walls and pipework, and writing a report
that says where each one is and how much hotter it is than its surroundings.

It has never been run on a robot or in a tunnel. Everything that works today works against
synthetic data. That is deliberate: tunnel access is not guaranteed, so the detection, placement,
addressing and comparison stages are built and scored against fixtures with known truth, and the
live source is written behind the same interface so those stages run unchanged when a robot is
available.

This is an independent project. It is not a Boston Dynamics product and is not endorsed by
Boston Dynamics.

## What it does today, offline

Run `python -m thermal demo` and it renders a simulated room, detects the warm regions, places
them in 3D, and writes the same pictures a real run writes:

```
15 sightings across 4 frames became 5 places:
  1. +25 C above its surroundings, seen 2x - 3.3 m along the walk, 0.6 m to the left, 0.9 m off the floor
  ...
3 sightings had nowhere to go: 2 beyond the depth camera's range, 1 depth under the region was too scattered
```

The pieces behind that:

- **Detection** is delta-T above the local background within a frame, not absolute temperature.
  The payload is rated +/-5 C and emissivity error is larger still, so an absolute threshold is not
  meaningful; sensor offset is largely common-mode across a frame, so a within-frame comparison
  cancels most of it. Absolute Celsius is recorded as context for the reader, not as the signal.
- **Placement** projects each warm region onto the RGB-D depth under it and accumulates it into a
  voxel map, so repeated sightings of one thing become one place rather than fifteen.
- **Addressing** turns a 3D point into something a steamfitter can act on: distance along the walk,
  which side, height off the floor.
- **A height band** keeps tunnel findings between 1.0 and 2.1 m off the floor by default, where
  pipework is. Everything outside it is set aside with the reason kept, not deleted. In a room the
  band is off, so a laptop on a desk is reported.
- **Comparison** runs the same route against a previous run and classifies each finding as new,
  gone, grown, shrunk or unchanged.
- **Stitching** reads a series of visits to one route as a single map: which places are in every
  visit, which appeared, which went away, and which could not be matched with confidence. The
  matching tolerance is derived from how far the robot had walked since it last saw an anchor
  rather than fixed, and where it cannot decide, the output says so instead of merging.
- **A heat abort** watches the payload's own thermometers and the robot's battery and motor
  temperatures, and stops when either passes a limit or stops answering.

**Nothing is recognised.** There is no object detection and no model. A finding is "this patch of
surface is N degrees warmer than the surface around it, and it is here". It cannot say what the
warm thing is, and no output claims to.

## What has not been checked

- No frame has come off a real payload. The live source is written from the Spot SDK protocol
  definitions, and the raw IR decode assumes big-endian `uint16` because `spot_cam/logging.proto`
  gives the 0.1 K scale and says nothing about byte order. `python -m thermal bringup` prints the
  first values both ways on the robot so this can be settled in one frame; it cannot be settled
  afterwards from a recording.
- The fixtures are built from flat boxes, so their edges are sharper than any lens gives.
  `--realistic` blurs and roughens them towards an uncooled array on a moving robot, which is a
  guess at the degradation, not a measurement of it.
- The tunnel figures in [the plan](docs/thermal-inspection-plan.md) come from a spec sheet, a
  product page and a conversation with Harvard's Manager of Utility Distribution Systems. They are
  reported, not measured here, and the two robot operating-range numbers disagree between sources.
- The payload is the binding constraint, not the robot: a 45 C rated payload in a space reported at
  38 C ambient leaves about 7 C of margin, and the reported hot pockets are above its rating.

## Setup

Checked on macOS with Homebrew Python 3.15 and 3.14. Python 3.11 or newer should work; nothing
here is version-specific. Nothing but the packages in `requirements.txt` is needed: no Spot SDK
checkout, no model bundle, no robot.

```bash
git clone https://github.com/MonishSaravana/harvard-tunnels.git && cd harvard-tunnels
```

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
```

```bash
.venv/bin/python -m unittest discover
```

373 tests, all offline, no robot and no network. They take two to four minutes, most of it
rendering synthetic frames. Some of them print `FAIL` lines from the bring-up transcript as they
exercise its failure paths; the line that matters is `OK` at the end. Two groups of them drive
the console over a real socket on the loopback interface, one for recording and one for
driving; where binding a local port is not allowed they skip as groups and the run reports
352 instead.

## Running it

Without a robot, the simulated room, which writes `thermal-frame.png` (one frame with a Celsius
scale), `map-3d.png` (the room, the walk and the numbered places) and `overview.png`:

```bash
.venv/bin/python -m thermal demo
```

```bash
.venv/bin/python -m thermal demo --place tunnel --realistic
```

The full synthetic run, with a Rerun recording and a `report.md` carrying a crop of each finding:

```bash
.venv/bin/python -m thermal inspect --output runs/tunnel-demo
```

```bash
.venv/bin/rerun runs/tunnel-demo/inspection.rrd
```

Scoring and change detection:

```bash
.venv/bin/python -m thermal evaluate-detector
```

```bash
.venv/bin/python -m thermal compare --scenario grown
```

Several visits to one route, read as one map. Give it run directories, earliest walk first:

```bash
.venv/bin/python -m thermal stitch runs/visit-1 runs/visit-2 runs/visit-3
```

`--demo` walks a synthetic series instead, with one thing appearing partway through and one
repaired before the last visit, and scores the matching against that truth.
[How runs are registered against each other, and what the output refuses to
claim](docs/cross-run-stitching.md):

```bash
.venv/bin/python -m thermal stitch --demo
```

Before a robot session, this checks the machine, and the robot too if `--host` is given. It
commands nothing:

```bash
.venv/bin/python -m thermal check --host 192.168.80.3
```

There is also a browser console on this laptop, if a page suits the moment better than flags. It
serves on localhost, puts the choices behind labelled buttons and the live numbers in a fixed
place instead of scrolling past, and commands nothing. Its "End the run" button is not an E-stop:
it stops capturing and writes the report, which is what Ctrl-C does in a terminal.
[What is in it and what is deliberately not](docs/thermal-console.md).

```bash
.venv/bin/python -m thermal console
```

On a robot, double-click **Start Thermal Inspection.command**. It asks where you are — a room (the
default), a tunnel, a repeat visit, the no-robot demo, or the browser console — then checks the
machine, connects,
settles the byte order, runs the payload checks, captures, builds the map, opens the 3D view and
writes one folder with everything in it. The one-page version for a first session is
[the bring-up crib sheet](docs/bringup-crib-sheet.md).

It reads the Spot password from the macOS Keychain under the entry `SCOPE Spot`, saving it there
once if it is not already present. No password is written to any file in this repository.

## Safety

It reads only: **no lease, no E-stop claim, no movement commands**. You drive with the tablet, and
the tablet keeps the E-stop. `tests/test_thermal_live.py` walks every import in `thermal/` and
fails if any of them could move the robot, so that promise is checked rather than asserted.

**The launcher window is not an E-stop.** Closing it stops the recording and nothing else. The run
stops itself if the payload or the robot gets too hot, and also if it stops being able to read
those temperatures at all, since an unanswered reading is not a safe one.

## Layout

```
drive/     keyboard driving: the lease, the command loop, and the checks that
           guard it. Separate from thermal/ on purpose, so the read-only test
           over that package keeps its meaning
thermal/   the application: scene fixtures, detection, placement, addressing,
           comparison, cross-visit stitching, report, the live Spot source, the
           browser console and the page it serves (thermal/web/), and the
           command line
scope/     nine modules copied from the SCOPE console and used as a library
tests/     373 tests, offline
docs/      the plan, the bring-up crib sheet, the hardware checklist, the
           parameters, the console's design notes and the stitching design
```

`scope/` is a copy of part of [SCOPE](https://github.com/MonishSaravana/boston-dynamics-spot-control-console),
a separate project by the same maintainer: an independent Spot control console. It does the RGB-D
projection, voxel mapping, Rerun recording, Keychain login and live image conversion this
application needs, so those nine modules are copied here under their original package name rather
than reimplemented. The console's other sixty-odd modules are not here. The copy is faithful on
purpose: a fix belongs in the console first and then comes across.

## What comes next

1. A robot session with the payload, to run the checks in
   [the hardware checklist](docs/spot-thermal-hardware-checks.md). The first three decide the
   architecture of the live source: whether raw IR retrieval works end to end, which byte order is
   right, and what the capture cycle time actually is.
2. Enough of a real capture to replace the synthetic fixtures in the scoring, so the detector's
   precision and recall mean something about tunnels rather than about boxes.
3. Named anchors along a route — an access door, a junction — so findings are addressed from the
   last anchor rather than from the start of the walk, and odometry drift is reset instead of
   accumulated.

[The plan](docs/thermal-inspection-plan.md) has the full staging and the reasoning behind each
design decision.

## Licence

MIT. See [LICENSE](LICENSE).
