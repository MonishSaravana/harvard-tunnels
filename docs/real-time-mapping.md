# Can the map keep up?

The ask was for the room to fill in while you walk, rather than appearing after
capture ends. Before building that, the question worth answering is whether
integrating each frame as it arrives is affordable at the rate frames arrive —
because a map that lags visibly is worse than one that says it is behind.

So it was measured rather than assumed.

## What it costs

`VoxelMap.integrate` on the classroom fixture, which produces the same
`RgbdFrame` shape a robot does (240x424 depth), at the 0.10 m voxel size the
pipeline uses:

| frames | median | max |
| --- | --- | --- |
| 1–9 | 75 ms | 410 ms |
| 10–18 | 89 ms | 120 ms |
| 19–27 | 146 ms | 172 ms |
| 28–36 | 140 ms | 150 ms |

Overall median 125 ms. Reading the result back out for drawing — `cloud()` —
costs 2.5 ms for fifteen thousand points, which is not worth optimising.

Two things in that table matter more than the headline number.

**The cost grows as the map fills, then settles.** It roughly doubles over the
first twenty frames and then holds near 150 ms. That is the shape of a
structure being populated, not a leak: a longer run spends almost all of its
time in the plateau. A bigger space than a classroom will plateau higher, and a
steam tunnel is a bigger space, so 150 ms is a floor for the real case rather
than an estimate of it.

**There is a spike.** One frame in the first ten took 410 ms, against a median
of 75 ms in that band. It is reproducible in position but not explained here;
most likely a grid reallocation. It is small enough not to change the answer
and large enough that a design assuming smooth per-frame cost would stutter.

## The answer

At one second per capture — what the crib sheet calls the good case, where you
can walk and capture — integrating every frame costs about 15% of the interval
on a background thread. It keeps up.

Below about 150 ms per capture it would not, and nothing here has measured what
the payload's capture cycle actually is. That number is the one the bring-up
prints as **seconds per capture**, and the first hardware session is when it
stops being unknown. The Spot CAM path stores a log point, polls it, retrieves
it and deletes it, so it is very unlikely to be that fast — but "unlikely" is
not "measured", and the design below does not depend on being right about it.

## How it is built, given that

Integration runs on its own worker, taking frames from a bounded queue, so a
slow integrate never delays a capture. Capture is the thing with a deadline;
drawing the room is not.

When the queue has anything in it, the page says so — *map is 3 frames behind* —
rather than drawing a room that is quietly out of date. If the queue fills, the
oldest frames are dropped from the **live view only** and the page says that
too. Nothing is dropped from the run: every captured frame still goes to disk
and still goes through the full pipeline at the end, which is what the report
and the recording are built from. The live map is a view, and a view is allowed
to be approximate as long as it admits it.

This is the same principle as the rest of the console. The thing that must be
right is the record; the thing on screen has to be honest about how right it
is.

## What an eighty-frame walk actually did

The figures above come from a thirty-six frame run. The open question was what
happens on a longer one, when the point count climbs. Measured on eighty:

| captures | integrated | behind | dropped | points |
| --- | --- | --- | --- | --- |
| 3 | 3 | 0 | 0 | 4,727 |
| 18 | 18 | 0 | 0 | 7,791 |
| 44 | 44 | 0 | 0 | 8,773 |
| 80 | 80 | 0 | 0 | 8,904 |

It kept up the whole way — never more than one frame behind, nothing dropped,
and it finished level.

**The point count plateaus.** It climbs steeply over the first twenty frames
and then flattens, because the map is voxels rather than accumulated samples:
walking back through space already seen adds nothing. That is why the per-frame
cost plateaus too, and it means a long walk is cheaper than the early frames
suggest rather than more expensive. The worry that prompted this measurement —
that a long run would slowly bury the worker — does not happen, at least in a
room-sized space.

A tunnel is bigger and will plateau higher. The shape of the curve is the part
that carries over; the height of it is not.

## What the temperature costs

The map draws the room by how warm each surface is rather than by what the
colour camera saw, and the voxel map stores one colour per cell and nothing
else — so temperature has to be computed per frame and encoded into those
channels. That is a background estimate over the whole thermal frame, the same
work the detector does, and it was measured rather than assumed.

On the classroom fixture, 640x512 thermal against 240x424 depth:

| step | per frame |
| --- | --- |
| estimate the background and encode it | 14 ms |
| integrate and read back out | 87 ms |

So it is about 14% of what the worker already spends, and the worker is the
thread without the deadline. The capture loop is unchanged: it hands over a
reference to the thermal frame and returns, exactly as it handed over the depth
frame before.

The encoding is lossy in a way worth stating. It covers two and a half times
the detector's threshold and clips above that, so the difference between very
hot and extremely hot is not in the picture — the findings list carries the
actual figure. It stores the difference as one byte, which is a twentieth of a
degree at the default threshold, divided by how much of the voxel was in the
IR camera's view.

## What was not measured

- The payload's real capture cycle, which decides whether any of this is
  needed. If captures are seconds apart, the map keeps up trivially.
- A tunnel-sized space. The plateau above is a classroom's.
- Whether the 410 ms spike recurs on a longer run or scales with map size.
