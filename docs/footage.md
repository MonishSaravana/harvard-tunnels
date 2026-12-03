# Running the pipeline over real RGB-D footage

The offline demo renders its tunnel by ray-casting flat boxes. Every surface is
exactly planar, every depth value is exact, nothing drops out and nothing
occludes anything by accident. A detector that looks good against that is
looking good against a cleanliness no room has.

`python -m thermal footage` runs the same detector, the same clustering, the
same route and the same pictures over geometry a camera really recorded, and
invents only the thermal channel on top of it.

## What is measured and what is invented

| measured | invented |
| --- | --- |
| the camera's motion through the space | every temperature |
| the shape of the space, from depth | every emissivity |
| depth noise, and where depth dropped out | every warm place, and how hot |
| the pose a motion capture rig recorded | the sensor's bias, drift and noise |
| the lighting, clutter and texture of a real room | |

**No thermal camera recorded this footage.** Nothing in a footage run is a
measurement of temperature, in that room or anywhere else. What the run shows
is the detector working against real geometry, which is a different and more
useful claim than a thermal survey would be.

`thermal/footage.py` holds the radiometry and says where each number came from.
The short version: grey-body apparent temperature, the same equation
`thermal/scene.py` uses, with emissivity guessed from how a pixel looks in
colour, emissivity falling off at grazing angles, reflected temperature raised
near a heat source, and the whole field pulled toward ambient with range.

## Why do it at all

Three things come back that the box fixture does not have:

- **Depth dropouts.** The Kinect measures around 84% of the pixels in a typical
  frame of this sequence, and the missing ones are not random: they sit behind
  every specular surface, past the sensor's range, and in the shadow of its own
  projector. A finding has to be placed from the depth that exists.
- **Range noise that grows with distance**, so a region found at five metres is
  placed less precisely than the same region at two.
- **Occlusion that happens at the wrong moment.** A warm thing goes behind a
  pillar as the robot turns, which is the normal case on a real route and never
  happens to a box in free space.

And because the warm places are planted at known world coordinates on surfaces
the footage really contains, a run can be **scored** rather than admired: the
planted positions are printed beside the found ones at the end of every run.

## Getting the footage

The sequences come from the TUM RGB-D benchmark. They are **not redistributed
here** and `data/` is ignored by git; neither the footage nor any picture drawn
from it belongs in this repository.

```bash
mkdir -p data && cd data && curl -LO https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_pioneer_slam2.tgz && tar -xzf rgbd_dataset_freiburg2_pioneer_slam2.tgz
```

That one is about 1.2 GB and holds 115 seconds of a wheeled robot driving
roughly 21 m through a large hall, which is the closest thing in the benchmark
to walking a route. Any Freiburg 1, 2 or 3 sequence works; the loader picks the
right camera calibration out of the directory name.

### Licence and attribution

The TUM RGB-D benchmark data is licensed **CC BY 4.0**. Using it requires
attribution:

> J. Sturm, N. Engelhard, F. Endres, W. Burgard and D. Cremers. *A Benchmark for
> the Evaluation of RGB-D SLAM Systems*. Proc. of the International Conference
> on Intelligent Robot Systems (IROS), 2012.

Check the licence on the page you download from rather than trusting this file;
it was CC BY 3.0 in the original paper and the site now states 4.0.

## Running it

```bash
.venv/bin/python -m thermal footage --path data/rgbd_dataset_freiburg2_pioneer_slam2
```

| flag | what it does |
| --- | --- |
| `--path` | the sequence directory, the one holding `rgb.txt` |
| `--stride` | take every Nth recorded frame. Default 24, which turns the 30 Hz recording into a walk of about 1.25 Hz, close to the Spot CAM+IR's 7.5 Hz decimated the way a real run decimates it |
| `--frames` | stop after this many; by default it walks the whole sequence |
| `--sources` | how many warm places to plant, up to 4 |
| `--delta` | detection threshold above local background, in C |
| `--output` | where to write; the default is `runs/thermal-footage-<timestamp>` |

It writes the same pictures a real run writes, plus `pipeline.png`: one frame at
all four stages, with the two measured panels on the left and the two computed
ones on the right.

Rendering costs about a second a frame, most of it in filling the depth holes
and computing normals. A whole sequence at the default stride is a minute or
two.

### From the console

`python -m thermal console` offers it as a fourth choice under "Where are you",
beside **In a room**, **In a tunnel** and **Offline demo**. Give it the same
directory and it runs the same code, one frame at a time so the page fills as
it goes, and prints the scoring into the transcript. The four readings that
only a robot can fill - seconds per capture, percent with depth, payload and
battery temperature - stay empty, and the page says why rather than leaving
four dashes to be read as a fault.

The number of warm places is fixed at four there. The CLI's `--sources` exists
because a shorter sequence has room for fewer; on the page it would be one more
knob for a quantity nobody has a reason to change.

## Things worth knowing before reading the output

- **No height band.** `findings.PlausibleHeightBand` is a prior about where
  steam pipework hangs in a tunnel. This footage is a hall recorded from a
  wheeled robot at knee height, so the prior is not applied: suppressing a
  finding for being at the wrong height in a building with no pipework at that
  height would be nonsense.
- **Frames get dropped.** The motion capture rig loses its markers from time to
  time in a hall that size. A frame with no pose within 20 ms is dropped rather
  than extrapolated, because a guessed pose puts a real finding in an invented
  place. The run prints how many went.
- **Lens distortion is not inverted.** The benchmark publishes radial
  distortion for the Freiburg 1 and 2 colour cameras, but its depth is
  registered to the colour frame by the driver, and undistorting one without the
  other would pull them apart. It is worth about 10 px at the corner of the
  frame and nothing at the centre, which at 3 m is a few centimetres on a
  finding's position: below the depth noise at the same range.
- **The world is turned upright by the camera, not by hand.** The mocap world
  has whatever orientation the rig was set up with, while everything downstream
  reads height off world Z. The loader takes "down" from the mean of the
  camera's own optical Y axis over the trajectory and reports the worst
  per-frame deviation from it, so a sequence held sideways says so instead of
  quietly putting every finding on the wrong wall.
- **The phantom hot spots are not a bug.** A bright, desaturated pixel is
  guessed to be bare metal and given an emissivity of 0.28, which makes it show
  whatever warm thing is near it without being warm itself. That is a guess
  about a pixel rather than a measurement of a material, and it is wrong often
  enough to be useful: a real IR camera is fooled by polished steel in exactly
  this way, and the detector has to survive it.

## What the pictures do and do not survive

`map-3d.png` is the one that gains most from real footage: the point cloud is a
room rather than six boxes, and a finding either sits on a surface that exists
or it does not.

`overview.png` does not survive a looping sequence. It plots findings against
distance *along* the walk and offset *across* it, which assumes a route that
advances — a corridor, a tunnel, a tour. `pioneer_slam2` drives a loop around a
hall, so "along" doubles back on itself and the plot is unreadable. That is a
property of the plot's model of a route, not of the footage. A sequence that
goes somewhere, such as `fr2/large_no_loop`, reads normally.

## Reading the scoring line

Every run ends by comparing the planted positions with the found ones, counting
a match within the source's own radius plus half a metre. Two things are worth
knowing about what that number means.

**Not every planted place should be found.** A warm place that is broad and
gentle raises its own local background along with itself, so the difference the
detector measures is much smaller than the temperature rise that was planted.
The detector asks for a peak of `delta_celsius` plus a `peak_margin_fraction`
of it — 7.5 C at the defaults — and a soft, metre-wide source can clear 6 C and
still never clear 7.5. That is the limit `thermal/detect.py` documents, showing
up where it was always going to.

**Sightings are lost between the detector and the map.** A region can be found
in the image and still have nowhere to go, because placing it in 3D needs depth
underneath it and the depth sensor drops out hardest on exactly the thin, shiny
and distant things worth looking at. The run prints these as "too few depth
pixels under the region". The box fixture cannot produce them at all, and they
are the single biggest difference between the two.

## A visible artifact, left visible

Look at a thin object standing in front of a wall - a tripod leg, a pole, a
ladder rail - in `pipeline.png`, and it reads warm when the wall behind it is
warm. That is wrong. A metal pole in front of a warm wall is not warm.

It is not the hole-filling. The depth sensor returns a value for those pixels;
the value is just the wall's, because a structured-light sensor matching a
pattern across a two-pixel-wide pole lands on the background behind it. So the
render asks "what is at this pixel" and the measured depth answers "the wall",
and the wall is warm, so the pole comes out warm.

This is the honest limit of inventing a thermal channel from RGB-D: the
temperature can only ever be as right as the depth. Heat is already held back
where depth had to be guessed from far away (`Radiometry.fill_confidence_px`),
which removes the worst of it, but depth that is measured and wrong cannot be
caught that way without also throwing away every real finding that sits on a
depth edge, which is most of them.

Left visible on purpose. A fixture whose failures are in the picture is worth
more than one whose failures are in a comment.

## What one run actually showed

`fr2/pioneer_slam2`, every 24th frame, four warm places planted, defaults
otherwise. Numbers from this workspace on 2 December 2026, not from a robot:

- 72 usable frames of 89 paired; 17 dropped for want of a pose, which is the
  motion capture rig losing its markers in a hall that size.
- 44 detections became 3 places. **3 of the 4 planted places were recovered,
  2 cm to 17 cm from where they were planted**, and nothing was reported that
  had not been planted.
- The fourth was never detected in any frame. It was the broad, gentle one:
  7.5 C over a metre, which raises its own local background along with itself.
  The best difference it ever presented to the detector was 7.03 C against the
  7.5 C a peak has to clear. It missed by under half a degree, exactly the way
  `thermal/detect.py` says a wide warm area will.
- 12 detections were found but could not be placed, 11 of them for having too
  few depth pixels underneath. That is the failure mode the box fixture cannot
  produce, and it cost the run about a quarter of its sightings.
- A planted rise of 30 C reached the detector as 20 C. The rest went to
  emissivity, the grazing-angle term and the range term, which is the point of
  having them: a difference measured off a surface is not the surface's
  temperature.
