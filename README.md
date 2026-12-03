# Thermal tunnel inspection for Spot

A Boston Dynamics Spot carrying a thermal camera walks a steam tunnel, finds the places that
are hotter than what surrounds them, and writes down where each one is.

This is an independent project. It is not a Boston Dynamics product and is not endorsed by
Boston Dynamics.

## The problem

Harvard distributes steam through tunnels under the campus. The pipework in them fails in ways
that are invisible to the eye and obvious to a thermal camera: lagging missing from a main, a
steam trap stuck open, a leaking joint. Each one wastes heat continuously until somebody finds
it.

Finding them means a person walking a hot, confined space with a handheld camera, and then
remembering or writing down where they were. The space is reported at around 38 °C with hotter
pockets, which limits how long anyone wants to be down there and how carefully the far end of a
run gets looked at. Two visits months apart are hard to compare, because the second one is a
different person standing in a slightly different place.

## What we are making

A robot carries the camera instead, and the output is a list rather than a memory.

Each finding is **a difference, a position and a picture**: this patch of surface is N degrees
warmer than the surface around it, it is this far along the walk and this high off the floor,
and here is the thermal crop and the photograph of it. Walk the same route again next month and
the system says which places are new, which have grown, and which have gone.

Three things it deliberately does not do:

- **It does not recognise anything.** No object detection, no model. It cannot tell you the warm
  thing is a steam trap; a person reads the list and decides that.
- **It does not report absolute temperature as the signal.** The payload is rated ±5 °C and
  emissivity error is larger still, so a finding is always a difference measured inside one
  frame, where the sensor's own offset cancels.
- **It does not throw away what it set aside.** A finding excluded for being at an implausible
  height stays in the record with the reason attached.

## What it looks like

The console. Pick where you are, press one button, watch it run. One strip across the top holds
the control that starts and ends the recording, the numbers worth watching, and &mdash; once the
console is holding an E-stop &mdash; the control that stops Spot. Everything the robot sees and
everything it found is under it, on one screen without scrolling. Point at the thermal frame and
it reads out how far that spot sits above the surface around it. The room fills in as you walk:
grey where a surface was mapped, lit where the thermal camera read one above its own surroundings.

Panels can be dragged, resized and hidden, and the arrangement is remembered. The strip cannot,
which is the point.

![The console after an offline demo run: the run strip, the room in 3D over a plan view and a list of nine findings, and one camera view large over the other three](docs/images/console.jpg)

One thermal frame, exactly as the program writes it. Colour is temperature, the bar beside it
carries the degrees, and the ring marks the hottest point with its reading. Nothing in it is
named: there is no object detection here and no model, only warm regions and where they are.

![A thermal frame of a simulated room, with a radiator, two laptops, a person and a cold window](docs/images/thermal-frame.png)

The map built while walking, with each place it found numbered on it.

![The map of a simulated room, in 3D and from above, with nine numbered places and the line the robot walked](docs/images/map-3d.png)

Every picture here is rendered from a simulated room. Nothing in this repository was captured in
a tunnel or anywhere else.

## Run it without a robot

Needs Python 3.11 or newer and nothing else — no Spot SDK checkout, no model bundle, no robot.
Checked on macOS with Python 3.14 and 3.15.

```bash
git clone https://github.com/MonishSaravana/harvard-tunnels.git && cd harvard-tunnels
```

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
```

```bash
.venv/bin/python -m thermal demo
```

That renders the simulated room above and writes the same files a real run writes. For the
console instead of the terminal:

```bash
.venv/bin/python -m thermal console
```

The demo's room is ray-cast from flat boxes, so its surfaces are exactly planar and its
depth is exact. To run the same detector and mapper over geometry a camera really recorded,
download an RGB-D sequence and lay an invented thermal channel over it:

```bash
.venv/bin/python -m thermal footage --path data/rgbd_dataset_freiburg2_pioneer_slam2
```

The motion, the shape of the room, the depth and its dropouts are measured; every temperature
is invented. The console offers the same thing as a fourth choice under "Where are you".
[docs/footage.md](docs/footage.md) has the download, the licence and what that split does
and does not let you claim.

On a robot, double-click **Start Thermal Inspection.command** and pick where you are. The
one-page version for a first session is [the bring-up crib sheet](docs/bringup-crib-sheet.md);
every setting and when to change it is in [the parameters](docs/thermal-parameters.md).

## What has not been checked

**No frame has ever come off a real payload.** Everything that works today works against
synthetic fixtures, which are built from flat boxes and so have sharper edges than any lens
gives. The live source is written from the Spot SDK's protocol definitions and has never met the
hardware it describes.

The raw IR decode assumes a byte order the protocol does not state. `thermal bringup` settles it
from one real frame on the robot, because it cannot be settled afterwards from a recording.

The thermal camera's position relative to the depth camera is assumed rather than measured, so a
finding's direction is better than its distance. The payload may report its own geometry; every
bring-up now asks and writes down the answer.

The tunnel figures come from a spec sheet, a product page and a conversation with Harvard's
Manager of Utility Distribution Systems. They are reported, not measured here. The payload is the
binding constraint rather than the robot: 45 °C rated against a space reported at 38 °C, and the
reported hot pockets are above its rating.

## Safety

`thermal/` **cannot move the robot.** It takes no lease, claims no E-stop and imports no command
or motion service. `tests/test_thermal_live.py` walks every import in the package and fails if
any of them could, so the promise is checked rather than asserted.

Driving lives apart from it, in `drive/`. That package does take a lease and does command
motion, and it refuses to drive at all unless the class E-stop — the SDK's own `estop_nogui.py`,
running in its own window — is live.

**No button on any page is an E-stop.** "End recording" stops capturing and writes the report.
Closing a recording launcher window stops the recording and nothing else — but closing the
*driving* window stops the robot, because that window is the E-stop. The physical stop is the
tablet, or that window. A run also stops itself if the payload or the robot gets too hot,
and if it stops being able to read those temperatures at all, since an unanswered reading is not
a safe one.

## Licence

MIT. See [LICENSE](LICENSE). `scope/` is a copy of nine modules from
[SCOPE](https://github.com/MonishSaravana/boston-dynamics-spot-control-console), a separate
project by the same maintainer, used here as a library.
