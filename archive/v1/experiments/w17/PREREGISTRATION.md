# W17 pre-registration — the disparity-magnitude control (B), then the superposition re-score (A)

Written before any W17 code ran, per guardrail G2.

## 0. Corrections carried into this design

1. **W8 is a hybrid, not two real images.** The cloud layer is a four-octave **procedural**
   texture (`cloud_texture(1024, 90.0, seed=3)`) rendered through the validated
   `w7_renderer`; the sky layer is a **real** pipeline-processed 2025-05-22 frame
   (`sky_frame = img-2025-05-22T12-00-09`); the blend is `alpha*c + (1-alpha)*s_norm`. So the
   cloud layer's higher-order statistics are procedural, and the α = 1 row is the renderer's
   control, not the observation (median du 14.85 px against the observed low-regime 12.27 px).
   Only the **texture generator** is inherited from the withdrawn `w7_synthetic`; the retraction
   was about that module's *geometry*, and `cloud_texture` is geometry-free — stated here so the
   retraction is not silently imported.
2. **Vector B's metric as proposed is circular.** `variance_by_disparity_bin` bins matches by
   `du` and then measures the spread **of `du`** within those bins. The spread of a quantity
   within bins of itself is bounded by the bin width and largely determined by the binning, so
   the statistic cannot separate a magnitude effect from a regime effect in the direction
   claimed. Corrected below.
3. **The premise direction is inverted.** The recorded measured disparity is
   **12.27 px (low) → 14.07 px (high)** (gate3). The high regime has the *larger* measured
   disparity, so a "spread grows at small disparity" resolution confound predicts *narrower*
   high-regime spread — the opposite of the W15 observation. The control is therefore a
   two-sided falsifier: if the high-regime excess persists at matched disparity the effect is
   regime-specific; if it vanishes it was magnitude-driven.

## 1. Part B — the disparity-magnitude control (this round)

### 1.1 Hypothesis

The W15 edge-stratum widening in the high regime (per-frame span 26.9 → 85.7 px at 3 px scale;
edge−interior contrast −26.1 → +29.9 px at 65 px) is a **matcher-resolution / disparity-magnitude**
effect rather than a regime-specific one.

### 1.2 Non-circular metric (the correction)

`|dv|` — the perpendicular epipolar residual — is the **error proxy**, and it is independent of
`du` in the ideal stereo model. Both quantities are measured per match; neither is binned by the
quantity whose spread is measured.

- Data: `experiments/w15/w15_geometry_cache.npz` (372 frames, per-match `du`, `u`, `v`, regime)
  and `experiments/w4/matches_roma_20250523.npz` (for `dv`).
- Strata: the edge strata from W15 at S4 — `mag2` (top gradient tercile) and `ap2`
  (aperture-limited).
- **`du` bins** (fixed, pre-registered): `[0, 6, 9, 12, 15, 20, 30, 200]` px.
- Within each `(stratum, du bin, regime)`: the per-frame **median `|dv|`** and **p90 `|dv|`**,
  reduced by the median across frames. Frames contributing fewer than 200 matches to a bin are
  dropped for that bin and the drop is logged.

### 1.3 Pre-committed rules

Let `R_bin = median|dv|_high / median|dv|_low` at a matched `du` bin (both regimes present,
≥ 30 usable frames each).

- **regime-specific** if `median(R_bin) ≥ 1.2` over the matched bins;
- **disparity-magnitude-driven** if `median(R_bin) ≤ 1.1` with no bin exceeding 1.2;
- otherwise **mixed**, reported as such.

Secondary, extending W13 to the edge stratum: the within-regime slope of `|dv|` on `du` with
its standard error, per stratum, so the matched-bin ratios can be read against the slopes.

### 1.4 What would falsify each claim

| claim | falsifier |
|---|---|
| the W15 edge excess is regime-specific | `R_bin` ≈ 1 at matched disparity across bins |
| it is a disparity-magnitude/resolution effect | `R_bin ≥ 1.2` persists at every matched bin |
| the W13 Δv coupling is the same object | the edge-stratum slopes differ from the pooled W13 slopes (0.169–0.198) by more than their standard errors |

## 2. Part A — W8 superposition re-score (after Part B)

Re-run `w8_superposition.py` with the per-`(H, alpha)` **per-frame disparity retained**, and
reduce with the W16 per-frame functional. **The α = 1 row is a gate on reachability:** its own
per-frame skewness is reported before any α is scored, because a low-skew synthetic layer cannot
reproduce a collapse from a high-skew base. The sweep is scored only if the α = 1 control's
skewness is at least as large as the observed low-regime value (1.669); otherwise the result is
recorded as **inconclusive by reachability**, not as a refutation or a support.

## 3. Constraints

No ceilometer in an estimate (G1); no threshold chosen after seeing a result (G3); the target is
the per-frame functional (per-frame statistic, median across frames), never the pooled ×2.2.

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w17/PREREGISTRATION.md` |
| Part B | `experiments/w17/w17_disparity_magnitude.py` · `w17_disparity_magnitude.json` |
| Part A | `experiments/w17/w17_superposition_rescore.py` · `w17_superposition_rescore.json` |
