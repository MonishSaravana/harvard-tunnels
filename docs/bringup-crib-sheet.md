# Bring-up crib sheet

> **This page used to promise that nothing in it could move the robot. That is
> no longer true.** A sixth choice drives Spot from the laptop, and it changes
> where the E-stop lives. If you have read this page before, read the table
> again rather than from memory.

One page for the first session with the robot.

- **Choices 1 to 5 command nothing.** You drive with the tablet, the tablet
  keeps the E-stop, and none of the windows those choices open is one.
- **Choice 6 drives from the laptop.** It takes a lease, commands motion, and
  its terminal window *is* the class E-stop. Separate procedure, at the bottom
  of this page.

For a first session with the robot, use the tablet.

## Before you leave

Double-click **Start Thermal Inspection.command** and choose **4, Show me
first**. No robot is involved: it renders a simulated room and writes the same
pictures a real run writes, so the output format is familiar before it matters.
Look at `thermal-frame.png` and `map-3d.png` in the folder it names.

Then check the machine itself:

```sh
.venv/bin/python -m thermal bringup
```

No robot is touched. It should print two `ok` lines and stop. If it does not,
fix it now rather than in the room.

## At the robot

Join Spot's Wi-Fi, power on and stand the robot from the tablet, then
double-click **Start Thermal Inspection.command**.

It asks where you are:

| Choice | When | What changes |
| --- | --- | --- |
| **1  In a room** (press Return) | a classroom, lab, workshop, anywhere indoors | Warm things at any height are reported, so a laptop on a desk counts. No AprilTag expected. |
| **2  In a tunnel** | a steam tunnel, pipework overhead | Only findings 1.0 to 2.1 m off the floor are reported. The rest are set aside with the reason kept, not deleted. |
| **3  Repeat visit** | you have a route saved from an earlier run | Measures against that route and says what changed. |
| **4  Show me first** | no robot, any time | Renders a simulated room. Nothing is captured and nothing is connected to. |
| **5  Open the page** | you would rather click than read a terminal | Opens a browser console on this laptop. Same choices as buttons, the knobs labelled, and the numbers worth watching in one place. It reads only, like 1 to 4. |
| **6  Drive and record** | you want to drive from the laptop instead of the tablet | **This one moves the robot.** The window becomes the class E-stop and must stay open. See below. |

Press Return for a room. That is the whole procedure: it checks the laptop,
connects, settles the byte order, runs the payload checks, captures 24 frames,
builds the map, opens the 3D view, and writes one folder with everything in it.

## If you drive from the laptop (choice 6)

Everything above assumes the tablet drives. Choice 6 is the exception and it
changes where the E-stop lives, which is the only part worth memorising.

- **That terminal window becomes the E-stop.** It runs the SDK's own
  `estop_nogui.py`: space stops, `r` releases, `q` quits and closes the page.
  Keep it open and where you can reach it. Every other window in this project
  is not an E-stop; this one is.
- **It needs the Spot SDK checkout** at `./spot-sdk`, because that is where the
  E-stop program lives. Without it, choice 6 refuses to start rather than
  driving without one.
- **Driving stays locked** until the E-stop is released and a fresh reading says
  Spot is standing still. W A S D or the arrow keys, 0.05 to 0.35 m/s.
- **Commands expire 0.35 s after they are sent**, so Spot stops on its own if
  the laptop sleeps, the Wi-Fi drops or the program dies. Letting go of the key
  stops it sooner; this is the floor, not the plan.
- Nothing in this has been run on a robot. The first time should be the E-stop
  window open, somebody's hand on the tablet, and one tap of `W`.

**The page is not an E-stop either.** Closing it, or closing the terminal window
that keeps it running, stops the recording and nothing else. "End the run" on
the page stops capturing and writes the report, which is what Ctrl-C does here.
The tablet keeps the E-stop. The page cannot do a repeat visit: choice 3 is a
terminal run, not a page one.

Walk the robot slowly while it captures, or leave it standing and pan the
camera from the tablet. Either works. The thermal camera sees a 69 degree cone
across, wider than it looks: in a 2.2 m corridor it takes in both walls from
about 1.6 m out. Tilt it up from the tablet if you want the ceiling.

## What the lines mean

The session prints a labelled line per check. `ok` is good, `FAIL` is something
that was meant to work, and `--` is something absent but harmless.

| Line | What to look at |
| --- | --- |
| `which way round the raw IR bytes are` | The important one. It should say a median near room temperature, and that the other order is not a picture of a room. If it says **both orders look possible**, point the camera at a kettle and run it again. |
| `a thermal capture` | The size, the units, and the seconds per capture. Under 1 s means you can walk and capture. Several seconds means stop at points and capture there. |
| `capture mode` | `radiometric` gives Celsius. `colourised` means the raw path failed and you have an ordering, not degrees. |
| `temperatures, for the heat abort` | Real numbers here mean the run will stop itself if the payload overheats. A FAIL means watch it yourself. |
| `visual and depth images` | The percentage with depth. Below about 30% and hot spots will not place. Point at a matte wall, not glass or anything shiny. |
| `an AprilTag in view` | Expect `--` in a classroom. It costs you the named addresses and nothing else. |

At the end: **everything that had to work, worked**, or a list of what did not
and what each one costs.

## The numbers worth watching

- **Seconds per capture.** This decides walk-and-capture versus stop-and-capture.
  It has never been measured on this payload.
- **Percent with depth.** No depth, no 3D placement.
- **Median frame temperature.** If it is not roughly the room, the decode is
  wrong whatever else the console says.
- **`+N.N above local background`** on each finding. Detection is a difference
  from the local background, not an absolute threshold, so this is the number
  that matters, not the raw Celsius.

## What to show someone

The folder printed at the end holds:

| File | What it is |
| --- | --- |
| `thermal-frame.png` | What the camera sees, with a Celsius scale and the hottest point marked. The one picture that needs nothing else to have worked. |
| `map-3d.png` | The 3D map as a still: the room, the walk, and the numbered places. Needs nothing installed to look at. |
| `inspection.rrd` | The same map, explorable. Opens with `.venv/bin/rerun <file>`. |
| `overview.png` | The walk from above, with the findings numbered. |
| `report.md` | The written version, with the caveats attached. |

Addresses read like `3.2 m along the walk, 1.0 m to the left, 0.9 m off the
floor`. All three numbers are measured from the walk itself: how far along, how
far to one side, how high off the floor the robot was standing on. With an
AprilTag in view the first number becomes `7.8 m past <the tag's name>`
instead.

## If something is wrong

Do not try to fix it in the room. The folder already holds the console
transcript, every error with its traceback, the undecoded IR bytes, the
telemetry, and the frames. Zip it:

```sh
cd runs && zip -r bringup.zip bringup-<timestamp>
```

That folder is the whole diagnosis. Spot's Wi-Fi has no internet, so nothing
can be uploaded while it happens; carrying the folder back is the design.

## Knobs you might want

| Flag | When |
| --- | --- |
| `--delta 3` | Indoors, if a warm laptop is not being picked up. The default 6 C suits steam pipework. |
| `--frames 60` | A longer walk. |
| `--period 2` | Stop-and-capture: wait at least 2 s between captures. |
| `--tunnel` | Apply the pipework height band. Choice 2 in the menu does this for you. |
| `--mode colourised` | Skip the raw path entirely, if it is misbehaving and you just want pictures. |

For the offline demo (choice 4), `--realistic` blurs and roughens the frames
towards what a real array on a moving robot produces. The simulated room is
built from flat boxes, so without it the edges are sharper than any lens gives.

Every other knob, and when to turn it, is in
[the parameter reference](thermal-parameters.md).

Pass them through the launcher with `THERMAL_ARGS`:

```sh
THERMAL_ARGS="--delta 3 --frames 60" zsh "Start Thermal Inspection.command"
```

## What this does not do

- **It does not recognise anything.** There is no object detection and no
  model. A finding is "this patch of surface is N degrees warmer than the
  surface around it, and it is here". It cannot tell you that the warm thing is
  a radiator, and nothing in the output claims to. If a picture somewhere names
  the objects in a scene, that picture was drawn from a simulator that already
  knew the answer.
- It does not know the thermal camera's exact position relative to the depth
  camera. That extrinsic is assumed, so placements are roughly right in
  direction, not precise.
- Absolute temperatures carry the payload's own uncalibrated offset.
  Differences across a frame do not, which is why findings are reported as a
  difference.
- The byte order is settled from a frame, not from documentation. If both
  orders look like a room, it says so and keeps the assumption.
