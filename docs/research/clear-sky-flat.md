# Clear-sky flat: is the matcher's invented field a removable prior?

**Purpose.** The eight-day test found RoMa's `u`-ramp on the clear day 2025-05-28 at
**0.0550**, 5.6× the largest cloudy-day value, while LoFTR found 12.3 matches per frame
and no field. This document asks whether that invented field is a **stable spatial prior**
— a flat that can be subtracted — or a per-day artefact. Two clear days have RoMa dumps
(2025-05-22, 2025-05-28), so stability can be measured; if stable, the flat is subtracted
at unit and at fitted scale from every cloudy day and the residual `u`-ramp and regime
effect are compared with the raw ones. **Nothing is adopted.**

**Scope.** Field provenance only. No cloud-height claim, no estimator, no calibration or
config change, no new acquisition.

## How the clear field is defined (and what the reference is used for)

The maps are built from the image dumps alone (R-16: 20 px cells, per-cell median `du`,
`c0 + c_u·u_c + c_v·v_c + c_r·r + c_r2·r²/320 + c_r3·r³/320²`). The reference is used
**only as a label**: 2025-05-28 is clear because `docs/data/ceilometer-gt-audit.md` §3
counts 219 valid `H1` slots, and 2025-05-22 is clear because
`docs/data/dataset-2025-05.md` established it as cloud-free; the hysteresis series is used
only for the regime labels. No cell, scale or day is chosen with the reference.

| clear day | frames | matches | cells ≥50 | `u`-ramp | R² | rms | static sd | `du` p1 / p50 / p99 | `du` sd | certainty mean |
|---|---|---|---|---|---|---|---|---|---|---|
| 2025-05-22 | 244 | 2,843,421 | 1024 | **0.190951** | 0.570 | 33.60 px | 51.29 px | −151.4 / 31.2 / +357.2 | 89.86 px | 0.0147 |
| 2025-05-28 | 161 | 1,875,614 | 1024 | **0.054998** | 0.433 | 12.31 px | 16.37 px | −180.8 / 22.1 / +202.7 | 63.54 px | 0.0051 |
| *cloudy reference: 2025-05-15* | 159 | 1,851,869 | 1024 | 0.009834 | 0.633 | 1.53 px | 2.52 px | −10.0 / 12.9 / +102.7 | 19.05 px | 0.1168 |

The table also shows *what* the clear-day dump is: a **mismatch population**. Its disparity
has a p1–p99 span of 500 px where a real field spans a few pixels, its certainty is 0.005–
0.015 against 0.117 on a cloudy day, and its per-cell field is 6–20× larger than any
cloudy-day field. The invented field is real in the sense that it has spatial structure; it
is not a small offset.

## Question 1 — is the clear-day field stable across clear days?

**No.** The two maps are correlated only moderately, differ by tens of pixels, and their
`u`-ramps differ by a factor 3.5:

| quantity | value |
|---|---|
| common cells | 1024 |
| Pearson r | **0.646** (R² 0.417) |
| `u`-ramp 2025-05-22 / 2025-05-28 | 0.190951 / 0.054998 |
| ramp ratio (05-28 ÷ 05-22) | **0.288** (the pre-registered stability bound was a factor 2) |
| rms difference between the two maps | **48.11 px** — larger than any cloudy-day field, and 2× the clear-day `du` median |
| static sd | 51.29 px vs 16.37 px |
| combined flat (mean of the two) | `u`-ramp **0.122975** |

A removable instrument or matcher flat would be a *fixed* map; these two maps are two
different mismatch populations whose cell medians differ by tens of pixels. The result
fails the pre-registered stability test (`stable_across_clear_days: false`).

## Question 2 — is the clear-day field the same spatial object as the cloudy-day field?

**No.** Across the seven cloudy days the correlation with the combined flat averages
**r = 0.29** (SD 0.29) and the cloudy `u`-ramp is ~20× smaller than the flat's:

| day | raw `u`-ramp | r with flat | ramp ratio day ÷ flat |
|---|---|---|---|
| 2025-05-15 | 0.00983 | 0.54 | 0.080 |
| 2025-05-18 | 0.00214 | −0.02 | 0.017 |
| 2025-05-21 | 0.00759 | 0.49 | 0.062 |
| 2025-05-24 | 0.00956 | 0.52 | 0.078 |
| 2025-05-31 | 0.01081 | 0.53 | 0.088 |
| 2025-06-03 | 0.00029 | −0.08 | 0.002 |
| 2025-06-06 | 0.00236 | 0.06 | 0.019 |

Four days correlate at 0.49–0.54 — a shared smooth component exists — but the amplitudes
are not commensurate: the flat's ramp is one to two orders of magnitude larger, and the
days with the strongest correlation are not the days with the largest cloudy ramp.

## Question 3 — does subtracting the flat remove the `u`-ramp or the regime effect?

**Neither.** Unit scale over-corrects by 20–400×; a fitted scale leaves a residual that is
still many sigma from zero and flips its sign relative to the raw value:

| day | raw `u`-ramp | residual, unit scale | residual, fitted scale | fitted scale | raw regime high−low | regime high−low after subtraction |
|---|---|---|---|---|---|---|
| 2025-05-15 | 0.00983 | −0.11314 ± 0.00350 | −0.01743 | 0.22 | +0.00576 ± 0.00038 | +0.00576 ± 0.00498 |
| 2025-05-18 | 0.00214 | −0.12084 ± 0.00358 | −0.01306 | 0.12 | n/a | n/a |
| 2025-05-21 | 0.00759 | −0.11538 ± 0.00354 | −0.01519 | 0.19 | −0.00254 ± 0.00134 | −0.00703 ± 0.01018 |
| 2025-05-24 | 0.00956 | −0.11341 ± 0.00352 | −0.02077 | 0.25 | +0.00094 ± 0.00042 | +0.00094 ± 0.00501 |
| 2025-05-31 | 0.01081 | −0.11217 ± 0.00351 | −0.01859 | 0.24 | +0.00393 ± 0.00045 | +0.00393 ± 0.00501 |
| 2025-06-03 | 0.00029 | −0.12269 ± 0.00352 | −0.02090 | 0.17 | +0.00222 ± 0.00050 | +0.00222 ± 0.00504 |
| 2025-06-06 | 0.00236 | −0.12062 ± 0.00359 | −0.00419 | 0.05 | +0.00374 ± 0.00050 | +0.00374 ± 0.00504 |

- **Unit scale:** the flat's `u`-ramp (0.123) is 20× the mean cloudy ramp (0.0061), so the
  residual is **−0.117 ± 0.004** — the subtraction removes the field and everything else.
- **Fitted scale:** the best fit of the flat to a cloudy map is a factor **0.05–0.25**, and
  the residual is still **−0.0042 to −0.0209** (mean −0.0157), i.e. 3–50× the raw value and
  far outside its standard error (~0.0003). No scale makes the cloudy ramp the flat's
  residual.
- **Regime effect:** subtracting a flat removes the *same* field from both regime maps, so
  where the two regimes keep the same cell set the high−low difference cannot change — and
  it does not (delta = 0.0 exactly on 05-15, 05-24, 05-31, 06-03, 06-06; 05-21 moves by
  −0.0045 where its cell sets differ). Subtracting the flat also inflates the regime
  difference's standard error **12×** (0.0004 → 0.005), because the residual scatter is
  that of the flat. The subtraction therefore cannot be credited with removing a regime
  effect it never touches, and it destroys the precision of the one it does not change.

The verdict stored in the JSON: `classification = "clear-day ramp is not a removable
flat-field"`, with `stable_across_clear_days=false`, `same_spatial_object_as_cloudy=false`,
`subtraction_removes_u_ramp=false`.

## What this means

1. **The clear-day field is not a fixed flat.** It is a mismatch population with 500 px
   disparity tails and near-zero certainty, whose cell-median map changes by 48 px rms
   between two clear days and whose `u`-ramp changes by 3.5×. A prior that is not
   reproducible across two clear days cannot be measured once and subtracted.
2. **The earlier "matcher prior" reading survives in a corrected form.** The field is still
   not the instrument — it appears only when there is nothing to match and it is absent
   under LoFTR — but it is a *day-specific mismatch structure*, not a stable additive map.
   The eight-day document's phrase "a field that grows when there is nothing to match is a
   prior" should be read with that qualification.
3. **Subtracting it is not a candidate correction.** No scale removes the cloudy-day
   `u`-ramp, and even the algebraically untouched regime difference loses a factor 12 of
   precision.

## Limits

- **The test is RoMa-only.** LoFTR has no clear-day field at all (12.3 matches per frame on
  2025-05-28, 0 cells), so a matcher-independent flat cannot be measured; the 05-22 LoFTR
  dump does not exist.
- **Two clear days cannot separate a stable prior from a day-specific artefact.** They
  refute *stability* but cannot say whether a third clear day would look like either of
  them.
- **The 05-22 dump covers 08:00–09:26 UTC only** (244 frames), against a full 08:00–16:00
  day on 05-28; the time-of-day composition differs, which is one more reason the two maps
  are not interchangeable.
- The flat is defined from the mean of the two clear maps, so it inherits both mismatch
  populations; the unit-scale and fitted-scale results are reported separately and the
  **claim is the fitted-scale one** (the unit scale is reported to show it is meaningless
  at this amplitude ratio).

## Reproduce

```
$ PY=/home/iustimov/miniconda3/envs/clouds/bin/python
$ $PY experiments/gt/clear_sky_flat.py        # rc=0, writes experiments/gt/clear_sky_flat.json
```

JSON keys behind each section: `match_population` (the three populations above), `clear`
(per-day frames, matches, cells, fit), `stability`, `cloudy` (per day: raw fit, correlation
with the flat, unit- and fitted-scale residuals, regime rows), `summary`, `verdict`.
