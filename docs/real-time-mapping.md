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

## What was not measured

- The payload's real capture cycle, which decides whether any of this is
  needed. If captures are seconds apart, the map keeps up trivially.
- A tunnel-sized space. The plateau above is a classroom's.
- Whether the 410 ms spike recurs on a longer run or scales with map size.
