# W33 — Does removing the static linear u-gradient by a synthetic calibration change recover the retrieval?

**Round:** W33 · **Registered:** 2026-10-19 · **Status:** confirmatory test (an exploratory
pass preceded it; see §0).

## 0. What was already known when this was registered

This round was prompted by a question, not by a result: *the static disparity field is dominated
by a linear gradient in image `u` (R-45, R-77); if that gradient is a rectification error, what
happens if the calibration is synthetically adjusted to remove it?*

An **exploratory** pass on the same 8 h dump was run before this file was written. It established
the approximate sign and size of the effect (a horizontal scale of ≈ −0.75 % nulls the 4.80 px
ramp; the level inversion moves from ρ = +0.663 to about +0.676). Those numbers are reported as
**exploratory** in `W33_RESULT.md`. Everything below fixes the **confirmatory** criteria in
advance: the out-of-sample correction, the transfer tests, the dose–response range, and the
decision rule. The confirmatory run is the out-of-fold series, which was not computed in the
exploratory pass.

## 1. Question and hypothesis

**Question.** The static field's linear-in-`u` term is what a relative horizontal scale error
between the two rectified images produces. If the calibration is adjusted by exactly that scale,
the term is removed by construction. Does removing it change the retrieval's **level**, its
**level inversion**, or its **dynamics**?

**Hypothesis H1 (rectification-error hypothesis).** The linear `u`-gradient is a calibration
(rectification) error, and correcting it should flatten the height field. This is a statement about
the *static* field only.

**Hypothesis H2 (the one under test).** If the gradient is also the cause of the level inversion,
then removing it should weaken or remove the positive correlation between the per-frame disparity
level and the reference. If the inversion is a separate, temporal effect, removing the static
gradient will leave it intact.

These are different claims: H1 can be true while H2 is false.

## 2. Data and period

- **Primary dump:** `experiments/w28/matches_roma_full_20250523.npz`, 2799 frames,
  08:00:00–15:59:53 UTC (7.92 h), 32.6 M matches, the R-72 basis.
- **Reference:** DOL-2 `H1`, `~/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt`,
  MSK, offset +3 h (established). Used only for comparison, never for the correction (G1).
- **Consistency arm:** `experiments/w4/matches_roma_20250523.npz`, 386 frames, 2.22 h, the
  R-16/R-45 basis.
- **Matching:** RoMa grid, `certainty_threshold: 0.0`, 640×640 centre crop, the same preparation
  as W4/W28. The correction is applied to the **rectified camera-1 coordinates**; camera 2 and
  the baseline are untouched.

## 3. The synthetic calibration change

A horizontal scale about the crop centre `c = 320`,

```
u1' = c + (1 + k) (u1 - c)          v1' = v1
```

is applied to every match in camera 1. In full-frame terms this is an affine
`A = [[1+k, 0, -k·960], [0, 1, 0], [0, 0, 1]]` pre-multiplied to the shipped rectification matrix
`M`; the modified matrix is written to `w33_calibration_u_null.json`. The coordinate change is
exact for an affine re-rectification of the same correspondences; the end-to-end validation in §7
re-runs the matcher on re-rectified images.

The scale is fitted **without the ceilometer** from the static field:

1. For each frame, compute `du = u1 − u2` and `dv = v1 − v2`, and subtract that frame's median
   (a per-frame level removal, so the fit is to the *shape*, not the level).
2. Pool the frame-demeaned values into 20 px cells; take each cell's median.
3. Regress the cell medians on `(u − 320)` and `(v − 320)`; the `u` coefficient is `b`.
4. The **u-null scale** is `k* = −b`. On the 8 h dump `b = +7.500 × 10⁻³` (a 4.80 px ramp across
   the crop), so `k* = −7.500 × 10⁻³` (−0.75 %).

The full affine variant additionally nulls the linear `v` terms of `du` and `dv`; it is a secondary
test, not the primary correction. A level-preserving variant adds a translation that leaves the
training-set median disparity unchanged. An **anti** variant uses `k = +b` (it doubles the ramp),
which is the falsification control: a causal gradient would make the inversion *stronger*, not
weaker.

## 4. Estimator and metrics

All series follow W28 exactly: 300 s bins, per-bin median (primary) and mean (secondary) of the
pooled per-match `du`, DOL-2 `H1` median over the same bin (≥ 3 samples), `n_eff` from the lag-1
autocorrelation of the reference, and the `n_eff`-adjusted p-value of the statistic (not the
nominal one). This reproduces R-72 exactly on the baseline: 85 bins, `n_eff = 28.5`,
ρ = +0.663, p_eff = 0.0019, dynamics ρ = +0.240, p_eff = 0.32.

**Primary endpoint.** Out-of-sample level ρ after the u-null correction, where each frame's `k`
was fitted on the other four contiguous time folds (5-fold, 300 s embargo) and never on itself.

**Secondary endpoints.**

| endpoint | definition |
|---|---|
| static u-ramp | fitted `b·640`, px before/after |
| level μ | median per-frame `du`; height `H = fB/μ`, `f = 654`, `B = 45` |
| low-regime level | frames with reference `H1 < 3000 m`; median `H`, and its bias against the median `H1` |
| high-regime level | frames with `H1 ≥ 3000 m` |
| regime shift | median `du(high) − du(low)` |
| dynamics | Spearman ρ of first differences, gap-safe, p_eff |
| matched-population effect | per-frame `Δ median du = k(median u − 320)`; its standard deviation and its ρ with the reference |
| spatial effect | height at `u = 0, 320, 640` from the fitted static profile, exact triangulation |

## 5. Predictions and decision rule

The correction is fitted to the static shape, so **P1** (construction) is that it nulls the
held-out static `u`-ramp to |span| < 0.1 px.

**P2 (level).** Because the matched population is centred within a few px of `c`, the level
changes by |Δμ| < 0.25 px (|ΔH| < 40 m at 2 km).

**P3 (primary, inversion).** The inversion is **not** removed out of sample:
`|ρ_corr − ρ_base| < 0.10`, the sign stays positive, and p_eff < 0.05.

- **Refutation of H2's causal form:** if `ρ_corr` falls below the critical |ρ| = 0.370 at
  `n_eff = 28.5`, or changes sign, then the gradient is a candidate cause and the paper's
  attribution changes.
- **Confirmation of H2's null form:** if `ρ_corr` stays within 0.10 of +0.663 and p_eff < 0.05,
  the gradient is not the lever.

**P4 (dynamics).** No dynamic signal appears: `|ρ_dyn| < 0.30` or p_eff > 0.05, as in R-72.

**P5 (transfer).** The fitted `k` is stable across folds: the interquartile range of the five fold
values is < 25 % of `|k*|`. The half-split fits (first→second half, second→first) also agree in
sign and within 50 %.

**P6 (dose–response).** Across `k ∈ {−3, −2, −1, −0.5, 0, +0.5, +1, +2, +3}·k*` the range of
level ρ is < 0.10, and no `k` in that window removes the inversion. This is the falsification
test: a genuine causal gradient should produce a monotone dose–response through zero.

## 6. What is exploratory and what is confirmatory

- **Exploratory (already seen):** the approximate `k*`, the in-sample sweep, the approximate
  change in ρ.
- **Confirmatory (not yet seen at registration):** the 5-fold out-of-fold series, the half-split
  transfer, the fold stability, the 140-frame re-rectified end-to-end validation, and the exact
  low/high-regime and spatial numbers.

## 7. End-to-end validation of the analytic transform

The main analysis applies `A` to the stored matches, which assumes the matcher would find the same
physical points after a real re-rectification. This is checked on **140 frames** (every 20th frame
of the 8 h dump, skipping pairs with a missing `devID2`):

- re-warp camera 1 with `M' = A·M`, re-run RoMa, and match exactly as the dump does;
- compare the per-frame median `du` with the analytic transform of the old matches;
- fit the static `u`-slope on the 140-frame subset for baseline and corrected.

**Validation criterion.** The re-rectified corrected slope must be < 0.0015 px/px (baseline
≈ 0.0075), and the subset level ρ must stay within 0.10 of the subset baseline. If the analytic
proxy fails this, the main result is labelled provisional and the re-rectified subset becomes the
primary evidence.

## 8. What would make this round uninformative

- The static field is not stable enough to fit a single scale (fold IQR ≥ 25 % of `k*`): then the
  correction is not identifiable from this session.
- The re-rectified validation disagrees with the analytic transform by more than 0.1 px in the
  median or 0.0015 px/px in the slope: then the coordinate shortcut is not faithful.
- The baseline does not reproduce R-72 (85 bins, `n_eff = 28.5`, ρ = +0.663): then the comparison
  is on a different series and must be re-based before any conclusion.

## 9. Artefacts

- `w33_synthetic_calibration.py` → `w33_result.json`, `run_manifest.json`, `run.log`,
  `w33_calibration_u_null.json`, `docs/report/w33_synthetic_calibration.png`.
- `w33_validate_matcher.py` → `w33_validate_matcher.json`.
- `W33_RESULT.md` — the write-up, including the exploratory pass and its label.

## Addendum A1 — the operational scale is the fixed point (2026-10-19, before the confirmatory run)

The one-step fit `k1 = −b` is not exact. The frame demean is applied **after** the correction,
and the corrected coordinates change the cell assignment, so the cell-median slope fitted on the
corrected field is not zero: on a 10 %-frame smoke test it leaves 0.58 px of the 4.73 px ramp.
The question is "the calibration that eliminates the gradient", and the honest operational
definition is therefore the fixed point

```
k ← k − b_res(k),        b_res(k) = cell-median slope fitted on the corrected coordinates,
```

iterated until `|b_res·640| < 0.01 px` (at most 8 iterations; on the smoke test it converges in
three, to `k = −8.34 × 10⁻³` from `k1 = −7.46 × 10⁻³`). The family is still a single horizontal
scale, the fit still uses no reference, and the one-step value is reported as `k1` alongside the
fixed point `k*`.

**What changes in §5.** P1 is evaluated on the fixed-point fit. P5's stability criterion uses the
fixed-point values. The sweep in P6 is expressed in multiples of the fixed point. P2–P4 are
unchanged. This addendum was written before the full confirmatory run; the only prior data were
the 10 %-frame smoke test used to discover the residual.
