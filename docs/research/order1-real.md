# Order-1 focal term on real data, with the footprint controlled

**Purpose.** Carry the synthetic identifiability result to real data: the cross-talk sweep
gave the R-16 linear-`u` coefficient a recovery slope of 0.981 (RoMa) / 0.882 (LoFTR) and
cross-talk <= 0.024, while height and principal point stayed inseparable. On the eight real
days that coefficient ranges from 0.00029 to 0.0108 (a factor of 37). This analysis fits it
per day and matcher, describes the footprint from the matches alone, regresses the
coefficient on the footprint, decomposes its variance, and asks what `eps` survives.

**Verdict: real data yield a day-stable order-1 term and a BOUND on `eps`, not a fitted
value.** The day-stable part is 76 % of the variance and the implied `eps` is **0.82 %
+- 0.12 %** (RoMa) and **1.07 % +- 0.13 %** (LoFTR). That **agrees with the 0.84 %
hypothesis** (both 2-sigma intervals contain 0.84 %) and **excludes the 7.0 % implied by the
direct focal 654 vs the nominal 611.15** by a factor of five. But the footprint control moves
the estimate down to 0.28 % / 0.47 %, so the data support a range of roughly **0.3-1.4 %**,
not a value. The binding limitation is that the real `u`-ramp mixes the focal term with the
scene's own linear gradient (cloud-base slope), which the footprint descriptors reduce
(R^2 = 0.435) but do not identify.

## Inputs and commands

```
$ PY=/home/iustimov/miniconda3/envs/clouds/bin/python
$ $PY experiments/gt/order1_real.py     # rc=0, writes experiments/gt/order1_real.json
```

Inputs: `/tmp/multiday/dumps/*.npz` (16 files, eight days x two matchers),
`experiments/gt/cross_talk_sweep.json` (slopes 0.981 / 0.882 and zero-injection offsets
-0.27 % / -0.41 %), `experiments/gt/multiday_invariance.json` (raw and population-matched
coefficients). No new matching was run.

## Per day and matcher

| day | matcher | u_ramp | +- | cells | fill | sd_u | du med | h med (m) | eps implied |
|---|---|---|---|---|---|---|---|---|---|
| 2025-05-15 | roma | 0.00983 | 0.00026 | 1024 | 1.00 | 184.7 | 13.15 | 2495 | +1.28 % |
| 2025-05-15 | loftr | 0.00606 | 0.00013 | 918 | 0.90 | 172.9 | 13.59 | 2407 | +1.16 % |
| 2025-05-18 | roma | 0.00214 | 0.00026 | 1024 | 1.00 | 184.7 | 8.34 | 4214 | +0.50 % |
| 2025-05-18 | loftr | 0.00436 | 0.00018 | 919 | 0.90 | 172.5 | 8.87 | 3918 | +0.96 % |
| 2025-05-21 | roma | 0.00759 | 0.00023 | 1024 | 1.00 | 184.7 | 10.79 | 3121 | +1.05 % |
| 2025-05-21 | loftr | 0.00851 | 0.00017 | 929 | 0.91 | 172.9 | 9.97 | 3417 | +1.43 % |
| 2025-05-24 | roma | 0.00956 | 0.00031 | 1024 | 1.00 | 184.7 | 14.45 | 2249 | +1.25 % |
| 2025-05-24 | loftr | 0.00392 | 0.00004 | 929 | 0.91 | 172.9 | 15.03 | 2152 | +0.91 % |
| **2025-05-28** | roma | **0.05500** | 0.00209 | 1024 | 1.00 | 184.7 | 23.78 | 1304 | **exception** |
| 2025-05-28 | loftr | - | - | 0 | 0.00 | - | - | - | unusable (1,975 matches) |
| 2025-05-31 | roma | 0.01081 | 0.00029 | 1024 | 1.00 | 184.7 | 14.16 | 2299 | +1.38 % |
| 2025-05-31 | loftr | 0.00478 | 0.00011 | 921 | 0.90 | 172.9 | 14.49 | 2241 | +1.01 % |
| 2025-06-03 | roma | 0.00029 | 0.00037 | 1024 | 1.00 | 184.7 | 11.65 | 2859 | +0.31 % |
| 2025-06-03 | loftr | 0.00120 | 0.00016 | 891 | 0.87 | 172.5 | 6.69 | 5519 | +0.60 % |
| 2025-06-06 | roma | 0.00236 | 0.00015 | 1024 | 1.00 | 184.7 | 3.15 | 16430 | +0.52 % |
| 2025-06-06 | loftr | 0.00500 | 0.00023 | 919 | 0.90 | 176.1 | 1.76 | 73926 | excluded by quality rule |

`eps` per row is `(u_ramp - offset) / slope` with the matcher's synthetic slope and
zero-injection offset. The geometric `sd_u` is constant for RoMa because it fills the crop,
so it cannot explain anything within that matcher - stated rather than used.

**Exclusions, both argued before the fit:**
- **2025-05-28 (clear day)**: its `u_ramp` is 0.055, six times the largest cloudy day, with
  1.88 M matches; LoFTR yields 1,975 matches over 161 frames and no usable field. The
  population is mismatch-dominated (clear-sky texture), so it cannot inform the focal term.
  Shown as the exception; including it moves the RoMa mean to 1.52 %.
- **2025-06-06 LoFTR**: median disparity 1.76 px implies a 74 km height, which is not a
  cloud-base population; the rule `du_median >= 3 px` (height <= 10 km) drops it.

## Footprint descriptors (matches only) and the regression

Descriptors per day and matcher: cells fitted / cells in crop, filled fraction, matches per
cell, centroid and radius of the fitted region, `sd_u`, `sd_v`, `uv` correlation, median and
IQR of the cell disparity, median and IQR of the implied height. **No reference series
enters any of them.**

Regression of `u_ramp` on `du_median_px`, `du_iqr_px`, `matches_per_cell`, `uv_corr`,
`centroid_radius_px` plus a matcher dummy (n = 13):

```
R2 = 0.435   residual_sd = 0.00264
  intercept            -0.029699 +- 0.167483
  matcher_loftr        +0.031265 +- 0.144768
  du_median_px         +0.000547 +- 0.000350
  du_iqr_px            -0.000811 +- 0.001032
  matches_per_cell     +0.000017 +- 0.000092
  uv_corr              -0.013546 +- 0.615849
  centroid_radius_px   -0.000650 +- 0.001448
```

The footprint explains 43.5 % of the total variance; **no descriptor is individually
significant**, and the two with the largest coefficients (`matches_per_cell`, `uv_corr`) have
standard errors of the same size - the footprint is a real but poorly resolved regressor,
not a set of identifiable predictors.

## Variance decomposition (13 day-matcher points in the fit)

| component | share of total |
|---|---|
| day-stable (between-day, matcher removed) | **76.1 %** |
| day x matcher interaction | 17.3 % |
| matcher | 6.6 % |
| footprint regression (R^2 of total) | 43.5 % |

**Does a day-stable part survive the footprint?** Yes as a component - 76 % of the variance
is between days, i.e. the coefficient is not a per-matcher artefact - but the part that
survives *as an eps* shrinks by a factor of three once the footprint terms are included
(0.82 -> 0.28 %, 1.07 -> 0.47 %), because the footprint and the focal term are collinear in
this design: the scene gradient that a focal mismatch mimics is exactly what the descriptors
measure.

## The implied eps against the two numbers in the repository

| quantity | value | from |
|---|---|---|
| eps, RoMa, day-stable mean | **0.82 % +- 0.12 %** (2 sigma: 0.58-1.05 %) | this analysis |
| eps, LoFTR, day-stable mean | **1.07 % +- 0.13 %** (2 sigma: 0.80-1.33 %) | this analysis |
| eps after footprint control | 0.28 % +- 0.07 % / 0.47 % +- 0.08 % | this analysis |
| population-matched coefficients | 0.69 % / 1.02 % | `multiday_invariance.json` |
| 0.84 % hypothesis (3.8 px at the corner) | 0.84 % | `docs/research/calibration-algorithms.md` |
| direct focal 654 +- 11 vs nominal 611.15 | **7.01 %** | the registry |

- **The 0.84 % hypothesis is inside both 2-sigma intervals** (0.58-1.05 and 0.80-1.33), and
  the RoMa raw estimate is 0.02 % from it. That is agreement, not proof: it is one
  measurement against a hypothesis with the same sign and size.
- **The 7.01 % implied by the direct focal measurement is excluded** by both matchers: it
  lies 30-45 sigma away. Whatever the direct focal measurement is measuring, it is not the
  relative focal ratio of the matched field.
- **After footprint control neither agrees**: 0.28 / 0.47 % are outside the 0.84 % interval.
  This is the honest spread of the method, not a refutation.

## Sensitivity

| variation | eps |
|---|---|
| clear day included (RoMa) | 1.52 % |
| clear day excluded (RoMa) | 0.82 % |
| population-matched, RoMa / LoFTR | 0.69 % / 1.02 % |
| raw, RoMa / LoFTR | 0.82 % / 1.07 % |
| footprint-controlled | 0.28 % / 0.47 % |

The conclusion - "around one percent, of the same sign and size as 0.84 %, far from 7 %" -
is stable under every variation except the footprint control, which is the one that says the
number cannot be pinned to better than a factor of two.

## Verdict

1. **Stable term: yes.** A day-stable order-1 component survives (76 % of variance), its
   sign and size agree between the two matchers (0.82 % vs 1.07 %), and it does not depend
   on the clear day or on population matching.
2. **Stable eps: no.** It is a bound of roughly **0.3-1.4 %** (2 sigma of the raw estimates,
   and 0.28-0.47 % after the footprint terms), not a fitted value.
3. **Agreement: the 0.84 % hypothesis, not the 7.01 % direct-focal discrepancy.** The 7 % is
   excluded; 0.84 % is inside both raw 2-sigma intervals.
4. **Binding limitation:** on real data the `u`-ramp is the sum of the focal term and the
   scene's linear gradient. The footprint descriptors explain 43.5 % of the variance but are
   collinear with the term they are meant to remove, so the honest output is a bound.

## Limits

- Synthetic slopes (0.981 / 0.882) and offsets (-0.27 % / -0.41 %) are transferred from a
  plane-parallel synthetic scene; real clouds are not planes.
- Eight days, one site, two matchers; the day-stable estimate has a 7-point spread of
  0.73 %, so the standard error of the mean is small but the population is narrow.
- No calibration change is proposed or adopted; this measures whether the term exists.

## Reproduce

```
$ $PY experiments/gt/order1_real.py     # rc=0
# JSON keys: rows, unusable, quality_rule, regression, variance, eps, sensitivity, verdict
```
