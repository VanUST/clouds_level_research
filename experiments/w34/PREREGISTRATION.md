# W34 — first gate on the time dimension

**Round:** W34 · **Registered:** 2026-10-19 · **Status:** intermediate / pilot.
This is the first implementation gate for the time-dimension workplan, not a final claim.
Three packages are pre-registered: cheap reference/anchor checks (A), a synthetic
identifiability test of time-lag stereo (B), and a real advection-fusion pilot (C).

## 0. Why this round exists

W33 removed the static linear `u`-gradient by a synthetic 0.838 % calibration scale and
left the level inversion at ρ = +0.673 (baseline +0.663). The static/spatial lever is
exhausted; the remaining error is temporal (a +2.04 px regime step). The workplan therefore
tests the time dimension: the camera's *motion* is not contaminated by the static field,
and the DOL-2 time series can be advected into the camera's image.

The intermediate question is **not** "does the stereo now recover the height". It is:

1. Do the cheap reference/anchor fixes move the inversion? (A)
2. Is the absolute height identifiable from stereo + motion alone, or only with an
   external height scale? (B)
3. Does advecting the DOL-2 with the image-derived wind produce a space-time reference
   that the camera's disparity field tracks better than the point comparison? (C)

## 1. Data and constraints

- 8 h RoMa dump: `experiments/w28/matches_roma_full_20250523.npz` (2799 frames,
  08:00–15:59 UTC), the R-72 basis.
- DOL-2 log: `~/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt` (MSK, +3 h).
  `L` is dead (2 of 5759 slots); `Q` and `H2` are the only secondary fields.
- Images: `~/clouds_data/images`, 10 s cadence, 1920×1920.
- Synthetic renderer: `experiments/w7/w7_renderer.py` (validated gate) + `cloud_texture`.
- Motion field: `experiments/temporal_alignment/q2_cloud_motion.json` and its script.
- G1: the ceilometer is a comparison target only. In C it supplies the absolute height
  scale for the advection, which is a **fusion product**, not a standalone stereo
  estimate; this distinction must be stated in every result.
- G2/G3: pre-register before the run; fit on one time block, report on another.
- G10: a failed gate is a result and must be recorded.

## 2. Package A — cheap checks (diagnostic)

**A1 known-height anchor.** Within the low regime (`H1 < 3000 m`), take the 10 % of frames
whose per-frame median-disparity height is closest to `H1` as the anchor. For every low-regime
frame compute `Δdu = median du − anchor median du` and `ΔH = H1 − anchor H1`; report
Spearman ρ(Δdu, ΔH). The baseline within-low-regime ρ(median du, H1) is **−0.473** (R‑29);
the physically correct sign is negative.

- Prediction: the anchor does not fix the wrong sign. If it does (ρ moves to ≤ 0 with a
  block-bootstrap CI excluding the baseline), the static field is the cause and this is a
  major positive result.
- This uses the ceilometer to *select* the anchor; it is a diagnostic, not a production
  estimator.

**A2 `Q`/`H2` stratification.** Recompute the 300 s-binned level and first-difference
correlations for: all frames, `Q ≥ median`, `Q < median`, `H2` present, `H2` absent.
Report `n_eff`, p_eff and the sign.

- Prediction: the inversion (positive level ρ) persists in every subset. If one subset
  removes it, layer identity is the cause.

**A3 full-field subset.** Re-match 100 frames spanning the day at a 960×960 centre crop
(same affine/roll, `field_radius` enlarged to use the outer field) and at the shipped
640×640. For each, report the static `u`-span and the level ρ against `H1`.

- Prediction: the inversion persists; the static ramp may grow. If the 960 crop flips the
  sign, the central crop is the cause.

## 3. Package B — synthetic identifiability of time-lag stereo

Extend the validated W7 renderer to a **moving texture**: sample the texture at
`P − W·t` for camera 1 at time `t` and at `P − W·(t+τ)` for camera 2 at time `t+τ`.
Render `H ∈ {1500, 2000, 3000} m`, `W ∈ {5, 10} m/s`, `τ ∈ {0, 10, 20, 30} s`, with and
without the W33 static affine error `k* = −8.382×10⁻³` applied to camera 1's warp.
Match with RoMa and fit the exact time-lag model

```
d(τ) = s(x) + (f/H)(B + Wτ)
```

with `s(x)` a low-order static field (the known affine error is used as the control) and
`H`, `W` free. Report:

1. recovered `H`, `W` and the fit residual for each `(H,W,τ)` set;
2. the **H uncertainty / H–W ridge**: profile the fit over `H` (re-optimise `W` and `s` at
   each `H`) and report the 1σ width; if the profile is flat, the height is unidentifiable;
3. the **static cancellation**: compare `d(τ=10) − d(τ=0)` with and without the affine error;
   the difference should be independent of the static field;
4. the static-stereo height (`τ=0`) as the baseline.

**Gate.**
- **PASS (standalone height viable):** the free fit recovers `H` within 10 % at all three
  heights, with a profile 1σ < 10 %, and the static error does not bias it.
- **DEGENERATE (wind sensor):** the free fit has a flat H profile / H–W ridge, but fixing
  `W` recovers `H` to <10 % and fixing `H` recovers `W` to <10 %. Then the stereo + motion
  measures `W/H` and `B/H`, not absolute `H`; the lidar must supply the scale (package C).
- **FAIL:** neither the free nor the fixed fits recover the known value within 20 %, or the
  static cancellation fails. Then the time-lag route is not viable on this rig.

## 4. Package C — real advection-fusion pilot

Use the existing `q2` motion field (image displacement per 10 s, `fit_a`, `fit_b`, and
direction) to advect the DOL-2 `H1` into the camera's image:

```
H_adv(x, t) = H1( t − (x − x_L)·u / |u|² · Δt )
```

where `u` is the image displacement per `Δt` from `q2`. The wind comes from the **image**,
not from the lidar; the lidar supplies the height. Compare, over 1–2 hours with good motion
and cloud:

- the **space-time anomaly correlation**: remove the temporal mean per 20 px cell from both
  the per-match `du` and `H_adv`, then correlate the anomalies across all matches and frames;
- the point baseline: per-frame median `du` vs `H1` (the R-72 inversion);
- a block bootstrap over 10-minute blocks for the CI.

**Gate.**
- **PASS:** the advected anomaly correlation is negative (higher advected height → lower
  disparity) and its magnitude exceeds the point baseline by at least 0.10, with a bootstrap
  CI excluding zero.
- **NULL:** the advected correlation is not negative or not stronger than the point baseline.
  Then the footprint/layer identity is not fixed by advection, or the `q2` wind is too noisy;
  report which.

**Circularity guard.** The wind is measured from the image flow, not fitted to `H1`; the
advection is validated by the space-time consistency of the camera field, not by a level
match to the lidar. The product is a lidar-anchored field, not a standalone stereo estimate.

## 5. What would refute the time-dimension thesis

- Package B is DEGENERATE and package C is NULL: the time dimension gives a wind/association
  signal but not a height or a usable reference. Then the honest boundary stands.
- The `q2` motion field is incoherent at 10 s (fit rms comparable to the displacement) and
  no window passes the C gate.
- The advected field is not better than the point baseline in any 1-hour block.

## 6. Artefacts

Each package writes, in its own directory: `PREREGISTRATION` reference, script, JSON,
`RESULT.md`, and a figure in `docs/report/`. No shared document is edited by the package;
the parent integrates the results.

## Addendum A1 — the C metric is a cell-level anomaly correlation (before the C run)

The advected comparison and the point baseline have different sample sizes (millions of
matches vs 85 bins), so "magnitude exceeds the point baseline by 0.10" is not an
apples-to-apples gate. The C metric is therefore fixed as:

- bin each frame's matches into 20 px cells; take each cell's median `du`;
- for the same cell and 300 s bin, take the median `H_adv` of the matches in it;
- remove the temporal mean per cell from both series;
- correlate the cell–bin anomalies across all cells and bins (Spearman);
- get a 95 % CI by a block bootstrap over contiguous 10-minute blocks.

The sign is the claim: a correct advection/layer association gives a **negative**
correlation (higher advected height → lower disparity), while the point inversion is
positive. The gate is: **negative and the 95 % CI excludes zero**. If the correlation is
positive, the advection or the layer identity is wrong; if it is negative but the CI
includes zero, the pilot is underpowered and the next window/round decides.

The point baseline remains the R-72 per-frame median vs `H1` (ρ = +0.663), reported for
context, not as a magnitude target.

## Addendum A2 — the C metric must remove the global temporal mode (before the C run)

A first probe found that removing only the per-cell temporal mean leaves the **global
temporal mode** in the correlation: the inversion is a session-wide positive relation
between `du` and `H1`, so every cell shares it and the cell–bin correlation is positive
even when the advection is correct. The metric is therefore fixed as a **two-way
fixed-effects residual**:

```
r_du  = du  − cell_mean(du)  − bin_mean(du)  + grand_mean(du)
r_h   = H_adv − cell_mean(H_adv) − bin_mean(H_adv) + grand_mean(H_adv)
correlate r_du and r_h across all cell–bins
```

and, as a consistency check, the **within-bin spatial correlation**: for each 300 s bin,
Spearman across cells after removing the cell means, averaged over bins.

The advection time sign is not assumed: compute both `t0 = t ∓ (...)`. The physically
correct sign is the one that gives a **negative** spatial correlation with a real-wind
magnitude clearly above the rotated-wind control. The control is the same calculation
with `(dx, dy) → (−dy, dx)`; it must be near zero. A positive correlation at both signs
means the advection is not tracking the cloud; a negative correlation only at the rotated
wind is a sign error, not a result.

The gate becomes: **the correct-sign real-wind two-way correlation is negative, its 95 %
block-bootstrap CI excludes zero, and its magnitude exceeds the rotated-wind control by at
least 0.05.** The point baseline remains the R-72 per-frame median vs `H1` for context.
