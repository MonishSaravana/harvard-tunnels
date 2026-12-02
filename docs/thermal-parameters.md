# Every knob, and when to turn it

Nothing here has to be set. The defaults run a session on their own, and the
launcher's menu covers the one choice that actually changes the result. This
page exists so that when something looks wrong at the robot, the fix is a line
to copy rather than a guess.

Pass anything on this page through the launcher:

```sh
THERMAL_ARGS="--delta 3 --frames 60" zsh "Start Thermal Inspection.command"
```

or run the command directly:

```sh
.venv/bin/python -m thermal bringup --host 192.168.80.3 --delta 3
```

## The one choice that matters

Room or tunnel, which the launcher asks for in words. It cannot work this out
for itself: a hot spot 0.8 m off the floor is a laptop in a classroom and is
nothing at all on a tunnel wall, and no measurement tells the two apart.

| | Room (press Return) | Tunnel (press 2) |
| --- | --- | --- |
| Height band | off | 1.00 to 2.10 m off the floor |
| A warm laptop on a desk | reported | set aside, reason kept |
| An AprilTag | not expected | used for named addresses if seen |
| Flag | `--room` | `--tunnel` |

Set aside is not deleted. A suppressed finding stays in `findings.json` and in
the report with the height that excluded it, so the decision can be argued with
afterwards.

## Detection

| Flag | Default | When to change it |
| --- | --- | --- |
| `--delta` | 6.0 C | The threshold above the local background. 6 suits steam pipework. Indoors, **3** picks up laptops and people. If the frame fills with junk regions, **10** or more. |
| `--no-height-band` | off | Report every height even in tunnel mode. |

The threshold is a difference from the surrounding surface in the same frame,
never an absolute temperature. That is deliberate: the payload's own offset
moves between runs, and a hot pocket lifts a whole frame at once. A difference
within one frame survives both.

These are not exposed as flags, and changing them means editing
`DetectorConfig` in `thermal/detect.py`:

| Name | Default | What it does |
| --- | --- | --- |
| `min_area_px` | 40 | Smallest region that counts. Raise it to drop speckle. |
| `tile_rows` / `tile_cols` | 6 / 8 | The grid the local background is measured on. |
| `background_quantile` | 25.0 | Which percentile of a tile counts as its background. |
| `peak_margin_fraction` | 0.25 | How far the peak must clear the threshold. |
| `delta_relative` | 0.40 | The threshold for a colourised stream, in a fraction of the frame's own range. Not a conversion of `--delta`. |

## Capture

| Flag | Default | When to change it |
| --- | --- | --- |
| `--frames` | 24 | How many captures to take. **60** for a longer walk. |
| `--period` | 0 | Minimum seconds between captures. Set **2** to stop at points and capture there, if the seconds-per-capture line comes back slow. |
| `--mode` | `auto` | `radiometric` forces the per-pixel Celsius path; `colourised` skips it entirely and gives an ordering, not degrees. Use `colourised` only if the raw path is misbehaving and you just want pictures. |
| `--chunk` | 8 | Every this many captures, run what has been caught so far through the detector and print the count, so a long walk is not silent. Runs on its own thread, so capture never waits for it; a check that cannot finish before the next one is due is replaced by it, and the console says so. **0** turns it off. |

Watch the **seconds per capture** line in stage 2. Under 1 s means you can walk
and capture. Several seconds means use `--period` and stop at points.

## Where a run stops itself

| Flag | Default | Note |
| --- | --- | --- |
| `--max-payload-c` | 42.0 | The Spot CAM+IR is rated to 45 C; 42 leaves a margin. In a warm room this is the one most likely to end a run early. Raise it only while watching the number yourself. |
| `--max-battery-c` | 52.0 | Spot is rated to 45 or 55 C depending on the source. |
| `--max-motor-c` | 85.0 | |

These come from published ratings and have not been checked against a robot.
The run also stops if it loses the ability to read them at all, because an
unanswered reading is not a safe one.

## Connection and output

| Flag | Default | Note |
| --- | --- | --- |
| `--host` | `192.168.80.3` via the launcher | Omit it entirely to check this laptop and stop, touching no robot. |
| `--user` | `user` | |
| `--password` | from the Keychain | Omit it. If nothing is saved, it asks. |
| `--output` | `runs/bringup-<timestamp>` | |
| `--no-open` | off | Do not launch Rerun at the end. |

`SPOT_HOST` and `SPOT_USER` set the first two for the launcher.

## The offline demo

| Flag | Default | Note |
| --- | --- | --- |
| `--place` | `room` | `tunnel` uses the steam-tunnel fixture instead. |
| `--frames` | 36 | About 0.6 s each to render. |
| `--realistic` | off | Blur and roughen the frames towards what a real array gives. The fixture is flat boxes, so without this its edges are sharper than any lens produces. |

## What the payload's own datasheet says

These are measured values from Boston Dynamics' Spot CAM+IR datasheet, not
assumptions, and the code now uses them.

| | |
| --- | --- |
| IR field of view | 69 x 56 degrees |
| IR resolution | 640 x 512 |
| IR frame rate | 7.5 Hz |
| Scene temperature range | -40 to +160 C high gain, -40 to +550 C low gain |
| Radiometric accuracy | +/- 5 C |
| Payload operating temperature | -20 to 45 C |
| PTZ pointing accuracy | 2 degrees |
| PTZ tilt range | -30 to 270 degrees |

The field of view was carried as a flagged assumption of 32 degrees until the
datasheet was read. That was wrong by more than a factor of two, and it set the
focal length every projection used: a hot region at the edge of the frame 5 m
away was being placed 1.4 m off the camera axis when the truth is 3.4 m.
Everything off-centre was pulled towards the middle. Fixed.

Two consequences worth knowing. The IR lens is nearly as wide as the depth
camera, so the thermal view covers most of what the robot sees rather than a
narrow cone in the middle; aiming matters less than it appeared to. And a
target stays in frame far longer, which is why findings are now fused from many
more viewpoints.

## What no flag will fix

- **The thermal-to-depth offset.** The two cameras are treated as sharing an
  optical centre. They do not. Until that extrinsic is measured, a finding's 3D
  position carries an unknown offset of the order of the distance between the
  cameras, and the route-relative address is the one to trust.

  This one may not need a calibration rig at all. `spot_cam/camera.proto`
  can report each camera's parent frame, its transform from that frame, and its
  real focal length, which are the measured versions of both numbers this
  pipeline assumes. Whether a given payload fills those fields in is a firmware
  question nobody here has answered, so every bring-up now asks and writes the
  answer into `diagnostics.json` under `camera_geometry`. Nothing uses it yet.
  Check that field after the first real session.
- **Emissivity.** Bare metal reads far colder than it is; a polished surface
  facing something hot reads hot while being at ambient. No threshold separates
  those from a real finding. Parallax between viewpoints would; it is not
  implemented.
- **Absolute temperature.** The payload's offset is uncalibrated. Differences
  within a frame do not carry it, which is why findings are reported as
  differences.
- **What a warm thing is.** There is no object detection and no model.
