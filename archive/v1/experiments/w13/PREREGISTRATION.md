# W13 pre-registration — the Δv–du coupling discriminator, and the H2 layer-switch test

Written before any w13 code ran, per guardrail G2. Two parallel items on existing data.

## 0. What each item is, honestly labelled

- **Part A** tests whether the W12 finding — `r(|dv|, du) ≈ +0.26` **within both regimes** — is a
  depth-dependent geometric defect or a position-dependent residual-rectification/calibration
  artefact. This is new.
- **Part B** tests whether the ceilometer's reported base changes layer *identity* across the
  regime transition. This is **not a new avenue**: `H2` is already recorded in
  [`research-workplan.md:434`](../../docs/plan/research-workplan.md#L434) (R6, "present in 29 % of
  H1-valid samples"; 267 window samples) and measured by
  [`ceilometer_layers.py`](../../experiments/report/ceilometer_layers.py), and `H1`'s own layer
  switching is recorded at [`research-workplan.md:804`](../../docs/plan/research-workplan.md#L804).
  Part B is the **population half of R6**, executed without its R5 dependency, and is labelled as
  such so it is not mistaken for a new discovery.

Neither part builds a stereo estimate from the reference (G1); neither tunes a threshold on the
scored data (G3).

## 1. Data, period, config

- Part A: `experiments/w4/matches_roma_20250523.npz` — 372 frames with a reference, 4,335,993
  matches (the W12 basis; per-frame regime from the nearest reference within 120 s).
- Part B: `Звенигород/scilometer/Zve_Sci_250523.txt`, the DOL-2 four-field slots.
- Regime thresholds everywhere: low `H1 < 2750 m`, high `H1 > 3500 m` — the recorded split, not re-tuned.

## 2. Part A — pre-registered metrics and rules

### 2.1 The three correlations (all within-regime, as W12)

| statistic | definition |
|---|---|
| `r_raw` | Pearson `r(\|dv\|, du)` within each regime, no correction (the W12 baseline: low +0.2580, high +0.2562) |
| `r_res` | the same after subtracting a **per-cell** static `(du, dv)` field (`fit_cell`, the W9 family, **extended to `dv`**) — a pre-registered extension, not reuse |
| `r_partial` | the partial correlation of `\|dv\|` and `du` controlling **linear** `(u, v)`, no subtraction |

**Out-of-sample discipline for `r_res`.** The per-cell field is fitted on one **contiguous half**
of the frames and applied to the other half (both directions reported and pooled), never fitted
and scored on the same frames — the W9 blocked design, reduced to two folds because the field is
known time-stable (r = 0.91–0.98 between halves).

### 2.2 Pre-committed reading rule (used exactly, not adjusted after seeing the result)

| `r_partial` | `r_res` | verdict |
|---|---|---|
| ≥ 0.15 | ≥ 0.15 | **depth-dependent geometric candidate** |
| ≥ 0.15 | < 0.05 | **position-dependent artefact** — spatially structured at a scale the linear control misses |
| < 0.05 | < 0.05 | **position-dependent artefact** — the coupling was the static pattern re-expressing itself |
| any other combination | | **inconclusive** |

### 2.3 Slope homogeneity

Tile the 640 crop into 8×8 cells of 80 px. In each cell with ≥ 200 matches, fit the within-regime
`|dv|`-on-`du` slope. Report the slope distribution, a heterogeneity Q statistic, and the
Spearman correlation of the per-cell slope with cell `u` and cell `v`.

**Pre-committed rule:** slopes are "strongly position-dependent" if the per-cell slope IQR
exceeds 0.5× its median, **or** `|Spearman(slope, u)| ≥ 0.3`, **or**
`|Spearman(slope, v)| ≥ 0.3`. Strong position dependence ⇒ residual rectification/distortion,
not a global baseline term.

### 2.4 Amendment B — temporal-stability mirror

Split the frames into two contiguous session halves. In each half, compute the per-frame
within-frame `|dv|`-on-`du` slope, then the Pearson `r` between the two halves' slope series
(frames matched by relative position, or the pooled half slope if series lengths differ).

**Pre-committed rule:** cross-half `r ≥ 0.7` ⇒ stable/geometric candidate; below ⇒
cloud-structure-driven. **The regime composition of each half is reported with it**, because the
transition falls mid-session and could confound the comparison.

## 3. Part B — pre-registered metrics and rules

### 3.1 Population, recorded before the test

From the log (already known and reported here as fact, not as a blind gate): in 12:00–17:00 MSK,
906 H1-valid slots, **267 with H2 (29 %)**; by regime, H2 present in **185/367 (50 %)** low,
27/47 (57 %) mid, **55/492 (11 %)** high.

### 3.2 The discriminator

Restrict to the low-regime slots where `H2` is valid (n = 185) and the high-regime slots where
`H1` is valid (n = 492). Compare the two distributions.

| observation | verdict |
|---|---|
| high-regime `H1` **median** inside the low-regime `H2` IQR (p25–p75) | **layer-switch candidate** — the reported base may be the layer previously reported as second |
| high-regime `H1` **median** above the low-regime `H2` p90 | **genuine rise** — the base rose above the layer previously detected as second |
| otherwise | **inconclusive**, reported as such |

Also reported, and pre-registered as secondary:

- the fraction of high-regime `H1` samples falling inside the low-regime `H2` [p10, p90];
- **track continuity**: the last low-regime `H2` value before the transition against the first
  high-regime `H1` value after it — continuous if `|Δ| < 250 m`.

### 3.3 What this cannot decide

The DOL-2 reports up to two layers; it does not guarantee that a layer absent in one slot is the
same physical layer as one present in another. A "layer-switch candidate" is therefore a
candidate about the *reference's reported identity*, not proof that the cloud did not rise, and
it does not by itself attribute the stereo inversion.

## 4. What would falsify each claim

| claim | falsifier |
|---|---|
| the coupling is depth-dependent | `r_res` collapses below 0.05 while `r_partial` persists, or both collapse — position-dependent artefact |
| the coupling is a global (position-independent) term | per-cell slopes are strongly position-dependent by the §2.3 rule |
| the coupling is time-stable | cross-half `r < 0.7` |
| the reference switched layers across the transition | high-regime `H1` median lies above the low-regime `H2` p90 (genuine rise) |
| a genuine rise | high-regime `H1` median lies inside the low-regime `H2` IQR, with a continuous track |

Both outcomes are results and are recorded (G10). No correction is fitted as a deliverable; a
positive residual stays a candidate (workplan:1158).
