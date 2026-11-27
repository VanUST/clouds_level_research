# The window pattern: is it there, do the matches land on it, and how much height does it carry?

**Purpose.** The rig's window sits in front of both lenses with condensation and a
deposit on it (the inspection photograph shows a fogged, soiled housing). A
structure fixed to the window stands on the *same pixel in every frame* and
therefore gives **zero disparity** — indistinguishable from cloud at infinite
height. That is a candidate mechanism for the pseudo-pairs on a regular grid, the
flattened 2100 m plateau and the spikes up to 9.7 km. This document measures the
candidate on the raw frames and on the stored match dumps, and states how much
height it actually carries. No matcher was re-run, no image was cleaned.

**Scope.** One day of raw frames per camera and the dump of the same day. Nothing
here changes a calibration or an estimator.

## Verdict

**The fixed pattern exists but is small and the matches do not land on it.** On
2025-05-23, the joint criterion (spatial gradient of the median **and** relative
temporal spread — two criteria at once) selects **1 300 px = 0.460 %** of the
camera-1 mask (253 clusters, median cluster 2 px) and **967 px = 0.342 %** of the
camera-2 mask. The matches hit that set at **0.2217 %** (camera 1) and **0.2502 %**
(camera 2) of 822 148 matches — *below* the rate a random point on the same 8-px
match lattice would give (0.2488 % / 0.3393 %), i.e. **no concentration: ratio
0.89 and 0.74**. Excluding every match that touches the set moves the median height
from **1 811.0 m to 1 812.9 m (+1.9 m)**; the paired per-frame median change is
**+2.4 m** (sd 5.6 m), no frame moves by more than 100 m, and the tallest frame
(3 687.6 m) does not change at all.

Two facts about the premise came out of the raw data and matter as much as the
numbers above:

- **The "regular grid" of the pseudo-pairs is the matcher's own coordinate
  lattice, not an optical pattern.** The dump's coordinates are integers with an
  8-px step: 822 148 matches contain only **75 distinct u and 75 distinct v**
  values, so the whole mask is a **75 x 75 = 5 625-site lattice (4 421 sites inside
  the r = 300 px mask)**. A pattern of 2-px specks can only be hit where a lattice
  site falls on it — which is why the fair expected rate is measured on the lattice
  and not on the area.
- **The visible condensation is day-specific, not a permanent window structure.**
  On the clear day 2025-05-22 the median shows large bright droplet rings; under
  the same criterion they give a set of 218 px (0.077 % of the mask) with **zero
  overlap** with the 2025-05-23 set (Jaccard 0.0). Whatever sat on the window on
  one day did not sit there on the other.

## Map: what the frames themselves say

Day **2025-05-23** (the cloudy day — the day of the dump and of the heights),
window **08:00–16:00** (the matcher's own acquisition window): **2 884 frames per
camera on disk in that window** (8 633 camera-1 frames for the whole day),
**1 442 used** (every second frame, 20 s sampling) and **181 of them stacked for
the median**. The mask is `cbh.data.mask`: r = 300 px around (960, 960) for
camera 1 and around (1 014.1, 965.0) for camera 2, **282 697 px = 7.67 % of the
frame**.

| map (camera 1, inside the mask) | p50 | p95 | p99 |
|---|---|---|---|
| median, DN | 101 | — | — |
| temporal std, DN | 30.4 | 38.7 | 40.7 |
| temporal std of the high-pass (3 px), DN | 3.36 | 5.90 | 8.21 |
| relative spread (high-pass std / median) | 0.0327 | 0.0502 | — |
| spatial gradient of the median, DN/px | 0.276 | 0.673 | 0.940 |

The high-pass removes the day-long illumination trend, so the spread is a
*relative* quantity and a dark patch is not mistaken for a stable one. Camera 2
gives the same shape (median 104 DN, spread 0.0295, gradient p99 0.917 DN/px).

The static high-gradient set is `gradient >= p99 AND relative spread <= p25`
(0.940 DN/px and 0.0265 for camera 1). It looks like **isolated dark specks of
1–3 px**, concentrated in the upper-left quadrant of camera 1 and the upper centre
of camera 2, each sitting on a dark dot of the median; **the broad arcs and
streaks** visible in the median are *not* selected — they brighten with the sun and
fail the spread criterion. On the map (`experiments/v2/optic_pattern.png`,
right column) the set is the red speckle, not a connected structure.

Sensitivity to the thresholds (camera 1, share of the mask): 0.18 % at
p99/p10, **0.46 % at p99/p25**, 0.61 % at p99/p50, 0.89 % at p95/p10, 1.89 % at
p95/p25, 2.95 % at p95/p50. The verdict is computed at p99/p25 and repeated below
at the widest setting.

## Do the matches land on it?

Dump `2025-05-23_kornia_loftr.npz`: **481 frames, 822 148 matches**, all of
them inside the mask. Camera-1 positions are recovered from the dump frame through
the inverse of the calibration affine
(`2025-05-22_affine_old`); camera-2 positions are already in camera-2
coordinates. The expected rate is measured on the **same lattice**
(4 421 sites in the mask), so the comparison is not biased by the 8-px
quantisation.

| camera | observed | same-lattice expectation | ratio | area share of the mask | uniform random points |
|---|---|---|---|---|---|
| 1 | **0.2217 %** (1 823 / 822 148), 95 % CI 0.212–0.232 % | 0.2488 % (11 / 4 421) | **0.89** | 0.4599 % | 0.4673 % (0.447–0.489 %) |
| 2 | **0.2502 %** (2 057 / 822 148), 95 % CI 0.240–0.261 % | 0.3393 % (15 / 4 421) | **0.74** | 0.3420 % | 0.3495 % |

The matches are **not** concentrated on the fixed pattern: they hit it at or below
the rate of a random point on the same lattice, and at about half the rate of its
share of the area. The continuous random control (400 000 points, same mask)
reproduces the area share — 0.467 % against 0.460 % — which confirms that the
lattice, not the pattern, is what suppresses the raw area comparison.

**Limit of this test.** The same-lattice expectation rests on only 11 (camera 1)
and 15 (camera 2) sites, so the expectation itself carries a ±30 % / ±26 %
Poisson uncertainty. What the data establish is the *absence of an excess*; the
11 % and 26 % deficits are within that uncertainty. To make sure this is not a
small-set or threshold artefact, the same test was run at all six threshold
settings (`matches.variants.<camera>.all_variants` in the JSON): the ratio to the
same-lattice expectation is **0.79–0.90 for camera 1** and **0.49–0.98 for camera 2**,
and **no setting reaches 1** — at the widest setting (p95/p50, 2.95 % of the mask,
where the expected rate is a solid 2.6 %) the ratio is 0.89 and 0.98.

## Height with and without the static-pixel matches

The stored dump is fitted frame by frame with the project's own robust height fit
(`cbh.geometry.fit.fit_height`, Huber IRLS, the calibration held fixed):
**453 of 481 frames** carry a fit.

| population | frames | median H | mean H | p95 | max H |
|---|---|---|---|---|---|
| all matches | 453 | **1 811.0 m** | 1 924.8 m | 2 730.9 m | 3 687.6 m |
| exclude camera-1 static hits | 453 | 1 812.2 m (+1.1) | 1 926.3 m | 2 734.7 m | 3 687.6 m |
| exclude camera-2 static hits | 453 | 1 811.7 m (+0.7) | 1 926.6 m | 2 737.1 m | 3 687.6 m |
| exclude either side | 453 | **1 812.9 m (+1.9)** | 1 928.0 m | 2 740.8 m | 3 687.6 m |

Paired over the 453 common frames: median **+2.4 m**, mean +3.2 m, sd 5.6 m, the
largest single-frame change **81.5 m**, and **no frame changes by more than
100 m**. The tallest frames are untouched: 3 687.6 m (0 static hits), 3 624.3 m
(4 camera-1 and 6 camera-2 hits, +25.9 m), 3 529.1 m (+1.6 m). **No frame in this
dump reaches 5 km**, and the maximum over all 39 stored series is 5 870.5 m, so
the "9.7 km spike" is not present in the data this test can reach: it cannot be
assigned to the window pattern here, nor cleared by it.

The pattern therefore carries **about 2 m of the median height**, not a plateau and
not a spike.

## Against the archive's own static maps

`archive/v1/experiments/temporal_alignment/static_{median,std}.png` are
1920x1920 8-bit PNGs **with no script, no frame count and no date in the file**.
Compared pixel by pixel with this day's camera-1 maps inside the mask:

| archive map | Pearson r inside the mask | Pearson r inside the image circle (r <= 860 px) |
|---|---|---|
| static_median.png | **0.82** | 0.88 |
| static_std.png | **-0.32** | 0.58 |

The median map agrees with the archive's static median (the same scene and
alignment, r = 0.82 in the mask, 0.88 over the circle), so the archive map is this
day's camera 1. The standard-deviation maps agree over the whole circle (r = 0.58,
dominated by the moving trees) but **anti-correlate inside the mask**: the archive
was built from a different frame set and its grey rendering was stretched, so its
values are not numerically comparable. What can be said qualitatively is that the
archive's std map also shows **no compact dead zone inside r = 300** — it has the
same mottled texture as this day's map, with the high-variance glare region to the
lower right. The picture therefore **agrees on the shape and on the absence of an
extended stable structure**, and cannot be compared numerically because the
archive kept no method or frame list.

## Reproduce

```
$ python experiments/v2/optic_pattern.py
...
devID1 static primary: 1300 px = 0.4599 % of mask, 253 clusters
devID2 static primary: 967 px = 0.3420 % of mask, 257 clusters
devID1: matches 0.2217 % vs lattice 0.2488 % (11/4421 sites), ratio 0.89, z -4.9
devID2: matches 0.2502 % vs lattice 0.3393 % (15/4421 sites), ratio 0.74, z -13.9
```

Writes `experiments/v2/optic_pattern.json` (every number above, including the
threshold sensitivity and the per-frame paired heights) and
`experiments/v2/optic_pattern.png` (median, temporal std, gradient and the
static set for both cameras). The per-pixel maps are cached under
`experiments/v2/maps/` so a re-run costs the fit loop only.

## What this does not establish

- The criterion cannot tell a fixed pattern from a **cloud that sat still all
  day**; on this day the selected specks coincide with dark dots of the median and
  with no moving edge, which is what a window speck looks like, but the frames do
  not carry an independent label.
- The static set is a **threshold object** (p99/p25). The sensitivity table shows
  the area from 0.18 % to 2.95 %; the conclusion (no concentration, ~2 m of height)
  is stated at the primary threshold and checked at the widest one.
- Heights are the **model's fit** to the stored LoFTR dump, not a reference. The
  camera-2 static set is applied in camera-2 coordinates; the camera-1 set through
  the affine.
- One day with matches (2025-05-23) and one clear day (2025-05-22) exist on disk,
  so the day-specificity of the condensation is measured on exactly two days.
