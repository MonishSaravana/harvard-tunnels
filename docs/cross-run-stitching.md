# Reading several visits as one map

`compare` answers "what changed since last time" for two visits. This is the same
question asked of a series: four walks down the same tunnel over a term, read as one
map rather than three separate change reports.

The hard part is not drawing the map. It is deciding, honestly, when a hot spot in one
walk and a hot spot in another are the same hot spot.

## Why the runs disagree

The route is walked by hand with the tablet. The second walk is not the first walk:

- the operator does not take the same line, so the robot passes the same pipe at a
  different standoff and sees the fitting from a different angle;
- odometry drifts, and differently each time, because the slip depends on the floor and
  the gait on the day;
- the detector places a finding at the centroid of what it clustered, and what it
  clustered depends on which frames caught the thing.

So the same trap can land a metre apart in two runs, and two different fittings a metre
and a half apart can land closer together than that. A fixed tolerance either merges
things that are not the same or splits things that are, and it gives no way to tell
which it just did.

## The shared frame is the saved route

Runs are not registered to each other by aligning point clouds. Each run is already
addressed against a saved `route.json` — distance along the walk, offset to one side,
height off the floor — and that address is built so that the only term which can drift
is bounded:

> distance to the last anchor the robot actually saw, plus distance travelled since,
> plus the offset measured right now.

Two runs addressed against the same route file are therefore already in one frame. The
stitch does not re-register them; it checks that they share a frame and then works in
it. A run addressed against a different route, or in different units, is left off the
map and named, rather than being bent to fit.

AprilTags give the named anchors. They are not an optional extra here: they are what
makes the along-route term comparable between visits at all, and they are what the
uncertainty below is derived from.

## The tolerance is derived, not chosen

How well a finding's address is known depends on how far the robot had walked since it
last saw a tag. Right at an anchor the address is as good as the depth measurement.
Forty metres later it carries forty metres of accumulated slip.

So the matching tolerance is computed per finding:

    along uncertainty  = 0.35 m + 0.03 x (metres since the last anchor)
    across and height  = 0.40 m

The 0.03 is the scale error a legged run accumulates between anchors — feet slip and the
body travels less than the legs say. It is taken from the drift the synthetic scenes
inject, not measured on Spot. The fixed terms are the placement scatter: the offset to
the finding is measured now by the depth and thermal cameras, so it carries no
accumulated error, only the noise of the measurement and of the clustering.

Two findings are candidates for the same place when their separation, divided by the
combined uncertainty of the pair, is at most one in all three axes together:

    d = sqrt( (along/tol_along)^2 + (across/tol_across)^2 + (height/tol_height)^2 ) <= 1

Dividing by the uncertainty rather than comparing to a fixed gate is the whole point:
near an anchor the gate closes to about half a metre, and far from one it opens to
whatever the drift actually justifies. The number of metres of slack used is reported
alongside each place, so a reader can see which matches were made on a tight address and
which on a loose one.

Places are then built by taking the candidate pairs in order of that distance and
merging, with the rule that one visit contributes at most one finding to a place. That
is the same greedy pairing `compare` uses, extended across the whole series so that a
place missing from the middle visit does not split into two.

## What counts as the same place, and what the output refuses to say

Once places are built, each is one of:

- **in every visit** — seen in all of them;
- **appeared** — absent from the early visits, present from one visit onward and in every
  visit after it;
- **went away** — present in the early visits, absent from one visit onward;
- **intermittent** — seen in some visits with no clean appear or disappear story. It is
  not called new or gone, because it is neither;
- **unresolved** — the matching could not decide.

Unresolved is a real answer, not a failure to produce one. Two things land there:

**More than one candidate.** Some visit has two findings inside this place's
uncertainty. Picking the nearer one would be arbitrary, so the place is reported with
both and the reason, and it is kept out of the appeared/went away counts.

**A near miss.** The place is absent from some visit, but that visit's nearest finding
sits just outside the gate — within twice the uncertainty. Calling that "gone" would be
a claim the address cannot support; the honest statement is that the nearest finding in
that visit was 1.3 m away, the address there is good to 0.6 m, and whether it is the
same place cannot be settled from these runs.

Either way the output says which visits, how far, and how much slack the address had, so
the next walk can be aimed at the question instead of repeating it.

Both checks pass over any finding that already sits in a place several visits agree on.
A finding with its own corroborated history across the series is not a plausible
alternative reading of this place: the story where it is really this place instead has
to break the match it already has in every other visit. Without that rule every place
that genuinely appeared beside an established one comes out unresolved, which is not
caution — it is hedging where the data has an answer. It is also the difference between
5 of 5 and 4 of 5 on the scored series below.

A finding with no route address at all cannot be placed on this map. Those are counted
and listed separately rather than being dropped.

## What this does not do

Nothing here corrects a run's odometry after the fact. The uncertainty model is
deliberately crude — one linear term since the last anchor — because the thing it is
modelling has never been measured on this robot. The synthetic scenes inject 2 % of
distance of wander and a 3 % scale error, and the test walks the same route three times
with that drift and known changes and scores the matching against the truth. That is the
only evidence behind the numbers above.

It also does not merge the maps themselves. Each run keeps its own occupancy grid,
overview and recording; the stitch reads the findings and their addresses and writes a
new folder beside them.
