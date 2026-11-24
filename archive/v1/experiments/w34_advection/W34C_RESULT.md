# W34 package C — advection-fusion pilot: NULL

**Round:** W34 · **Package:** C · **Pre-registration:** [`experiments/w34/PREREGISTRATION.md`](../w34/PREREGISTRATION.md) §4 + Addenda A1/A2
**Script:** [`w34c_advection.py`](w34c_advection.py) · **Numbers:** [`w34c_advection.json`](w34c_advection.json) · **Figure:** [`docs/report/w34c_advection.png`](../../docs/report/w34c_advection.png)
**Run:** `python experiments/w34_advection/w34c_advection.py`, status `ok`, exit 0.
**Data:** 8 h RoMa dump (2799 frames), DOL-2 `H1` (MSK, +3 h), `q2_cloud_motion.json` (1798 pairs, 09:00–13:59 UTC).

## Verdict

**NULL.** The physical advection (DOL-2 `H1` advected with the image-derived wind) does **not**
produce the negative space-time association the fusion hypothesis requires. The two-way
fixed-effects correlation (cell + 300 s bin removed) is **positive** in every window:

| window | point baseline (du vs H1) | physical-wind rho | 95 % block CI | rotated-wind control | gate |
|---|---|---|---|---|---|
| 09–11 UTC | +0.537 | **+0.091** | [−0.055, +0.222] | +0.025 | **NULL** |
| 11–13 UTC | +0.751 | **+0.071** | [−0.049, +0.226] | +0.085 | **NULL** |
| 13–14 UTC | +0.677 | **+0.126** | [−0.080, +0.274] | +0.192 | **NULL** |
| 09–14 UTC | +0.751 | **+0.091** | [−0.001, +0.168] | +0.071 | **NULL** |

The sign is wrong: the predicted sign is negative (higher advected height → lower disparity),
while the measured spatial correlation is positive and the point baseline is *stronger*
positive. The pre-registered gate (negative, CI excluding zero, and at least 0.05 above the
rotated-wind control) fails on the first two conditions in every window; it also fails the
control condition in 11–13 and 13–14, where the rotated wind is *larger* than the physical
wind.

**The reversed-time result is not a pass.** Running the advection backwards
(`t0 = t + (...)`) gives −0.099, −0.064, −0.131 and −0.085 in the four windows. That is
**anti-advection**, not the physical wind; it would make the lidar sample the wrong air
parcel. It is reported as a control and must not be read as evidence for the fusion.

**Coverage.** Only **34.3 %** of matches receive a valid `H_adv` (the q2 motion nearest-pair
window, the lidar interpolation, and the cell-bin floor). The cell-bins are 24,576 per 2 h
window (61,439 pooled), so the correlation is not underpowered in the usual sense, but the
coverage is a material limitation: the result describes the subset of matches whose
upstream time falls inside the observed lidar record.

## What this rules out

- **The global image wind + a single-layer lidar advection is not enough.** The advected
  height field does not track the stereo disparity field with the correct sign; the
  inversion is not a footprint/point mismatch that a global wind can repair.
- **The wind direction is not the missing ingredient.** The rotated-wind control is not
  consistently smaller (13–14 UTC it is larger: +0.192 vs +0.126), so the spatial pattern is
  not organised by the image wind at the 2D level measured here.
- **The two-way metric is not the earlier per-cell artifact.** Addendum A2 removed the
  global temporal mode; the positive correlation survives that removal. This is a real
  spatial association of the same sign as the inversion, not the session-wide mode.

## What it does not rule out

- **A per-layer wind.** The `q2` field is a single-plane median over the whole sky disc. A
  two-layer scene (low deck + high cirrus) has different winds; the global median can be a
  mixture. Sector-shear/per-layer motion (R7) and the `H2` layer are the natural next test.
- **The layer identity.** The lidar's `H1` may not be the layer the camera sees (R-55/R-71:
  the lidar switches layers 44 times; the camera's high regime is 2016 m, below both). A
  correct-height but wrong-layer advection would produce exactly this null.
- **A 3-D / vertical-motion correction.** The advection assumes a frozen 2-D tracer; cloud
  evolution and vertical motion over the 200–500 s advection time are not modelled.
- **A local, per-cell advection.** The global median wind is one vector; a spatially varying
  flow could do better.

## Limits

1. Only 09:00–14:00 UTC (the q2 motion record); 13–15 is 13–14 only.
2. 34.3 % valid `H_adv`; the result is a subset, not the full session.
3. The two-way correlation is a spatial association, not a height estimate; the product is
   a lidar-anchored field, and the lidar is the height source.
4. The rotated-wind control is one rotation; it is not a full null distribution.
5. No production claim: this is a pilot, and it failed its gate.

## Reproduce

`python experiments/w34_advection/w34c_advection.py` (≈4 min; writes the JSON, the figure
and a provenance manifest under `experiments/w34_advection/<timestamp>_w34c-advection_*/`).
