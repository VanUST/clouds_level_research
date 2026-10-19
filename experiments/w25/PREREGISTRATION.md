# W25 pre-registration — is the `dv` step a geometry coupling or a matcher offset?

Written before any W25 code ran, per guardrail G2.

## 0. What is already established

- `dv` is computed in the **rectified** space ([`dump_matches.py:77-80`](../w4/dump_matches.py#L77-L80)):
  camera 1 warped by the affine, camera 2 roll-corrected, both centre-cropped, matcher run on those.
  The renderer's ground-truth `dv(zenith) = 0.000`. So non-zero `dv` is an **epipolar violation**.
- **Spatial sampling is refuted at 0 %**: the two regimes' centroids differ by `< 0.02 px`
  ((317.2, 317.3) both), so the expected `dv` step from the static field is **+0.0000 px** against
  the observed **+0.410 px** (W24 contrast). RoMa's fixed grid (R-25) makes the sampling identical.
- The rectification leaves a **static `dv` field of mean +1.69 px, std 1.13 px**
  (range −1.45 … +7.78 px), whose linear structure is weak (plane R² 0.343). Recorded as an
  instrument residual independent of the regime question.

## 1. Question

Is the +0.41 px `dv` step a **residual-geometry coupling** (`dv` responds to `du` through a
residual epipolar angle, and `du` changes between regimes) or a **matcher offset** (a level shift
at matched geometry)?

The two make opposite predictions:

| candidate | prediction |
|---|---|
| geometry coupling | the `dv`-on-`du` **slope** differs between regimes; the step **vanishes** at matched `du` |
| matcher offset | the slope is the **same** in both regimes; the step **persists** at matched `du` |

## 2. Design

1. **Per-frame slope.** For each frame, OLS `dv ~ du + 1` over its matches, giving `β` (px per px)
   and `α`. Reduced by the median across frames within each regime.
   For a residual epipolar angle `θ`, `β = tan θ`; a coupling that produced the observed step
   would need `Δβ ≈ 0.41 / du_level ≈ 0.032` (≈ 1.8°).
2. **Matched-`du` comparison (primary, non-parametric).** Fixed `du` bins
   `[0, 8, 10, 12, 14, 16, 20, 200]` px. Within each bin present in both regimes, the per-frame
   median `dv`, reduced by the median across frames. Frames contributing fewer than 150 matches to
   a bin are dropped for that bin, and the drop is logged.

## 3. Pre-committed reading rules

Let `D_matched` = the median over matched bins of `median dv_high − median dv_low`, and `D_uncond`
= the unconditional step (+0.410 px).

- **matcher offset** if `|D_matched| ≥ 0.7 · |D_uncond|`;
- **geometry coupling** if `|D_matched| ≤ 0.3 · |D_uncond|`;
- otherwise **mixed**, reported with the bin profile.

Secondary: `Δβ = β_high − β_low` with a bootstrap CI. A coupling is corroborated if
`Δβ`'s CI excludes 0 and implies a step of the right size; an offset is corroborated if the CI
covers 0.

## 4. What would falsify each claim

| claim | falsifier |
|---|---|
| matcher offset | `dv` converges between regimes at matched `du` |
| geometry coupling | `dv`'s step persists at matched `du`, or `Δβ ≈ 0` |
| the step is a position artefact | the `du` bins sample different positions (checked: centroids agree to < 0.02 px) |

## 5. Constraints

G1 (ceilometer labels only); G3 (all thresholds fixed here); the per-frame functional with the
median across frames. No mechanism claim beyond the two candidates.

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w25/PREREGISTRATION.md` |
| experiment | `experiments/w25/w25_dv_step.py` |
| result | `experiments/w25/w25_dv_step.json` |
| figure | `docs/report/w25_dv_step.png` |
