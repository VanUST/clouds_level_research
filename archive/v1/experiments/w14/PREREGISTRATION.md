# W14 pre-registration — matcher-texture coupling and the resurrection of dead LRC

Written before any W14 code ran, per guardrail G2. This document incorporates the three
premise corrections from the review: the basis-dependence of skewness, the existence of dead
LRC code, and the collinearity of regime and texture.

## 0. What this is, and what it corrects

This experiment tests whether the disparity distribution's shape change (the skewness change
and tail growth that drive the estimator-dependent inversion) is a **matcher-texture coupling
artifact** or a **physical atmospheric effect**. It does so on two independent axes:

1. **Texture-frequency stratification**, correcting the basis-dependence error by defining the
   shape on a per-frame basis and using partial correlation to break the regime-texture
   collinearity.
2. **Cycle-consistency (LRC) filtering**, resurrecting the dead code in `filters.py:176` to
   test whether the heavy tail is composed of geometric mismatches that RoMa's internal
   certainty (`conf`) fails to reject.

Neither vector uses the ceilometer to build an estimate (G1). All thresholds are fixed before
execution (G3).

## 1. Data, pipeline, configuration

- **Raw input**: 1920×1920 JPEGs from `~/clouds_data/images/` for 2025-05-23.
- **Preparation**: crops rebuilt deterministically via `prepare_pair` (`analyze.py:202`) using
  the versioned affine, 1.5° roll and 640×640 centre crop from
  `configs/paper_dlcp2026_roll.yaml`.
- **Matcher**: RoMa on GPU (`cuda`), `grid_stride: 8`, `certainty_threshold: 0.0` — matching
  the anomaly-analysis dump, not the shipped 0.05 defect.
- **Regime labels**: per-frame nearest DOL-2 H1 reference within 120 s (low < 2750 m,
  high > 3500 m).
- **Shape basis**: per-frame disparity distribution; regime shape = the **median** of the
  per-frame statistics (with the mean reported alongside). See addendum A3.

## 2. Vector 1 — texture-frequency stratification

### 2.1 Texture metric

For each 640×640 grayscale crop (camera 1, as the matcher sees it), compute the 2D power
spectrum `P = |FFT|²` and form two statistics over the annulus outside a high-frequency
threshold of **0.1 cycles/pixel** (fixed before measurement; Nyquist is 0.5):

- `hf_frac` — the fraction of total power above the threshold (normalised; **primary**);
- `hf_abs` — the absolute high-frequency power (**secondary**).

Primary is the normalised fraction because absolute HF power is confounded with frame contrast,
and the low/high regimes differ in contrast by construction. See addendum A2.

### 2.2 Statistical design (collinearity-aware)

1. **Partial correlation** `r(skew_f, hf_frac | regime)`.
2. **Within-regime correlation** `r(skew_f, hf_frac)` for low frames and high frames separately.
3. The same three for `span_f = p99 − p1`, and for `hf_abs` as secondary.

### 2.3 Pre-committed reading rule

- **matcher-texture coupling** if the within-regime correlation is significant (p < 0.05) in
  **both** regimes **and** the partial correlation ρ ≥ 0.3.
- **physical / between-regime factor** if the within-regime correlation is absent (p > 0.1 in
  both) while the regime medians differ.
- otherwise **inconclusive**.

## 3. Vector 2 — cycle-consistency (resurrecting dead code)

### 3.1 Implementation

`filter_matches_cycle_consistency` (`filters.py:176`) is called on the rebuilt crops with RoMa
in both directions on GPU. The bidirectional matches are computed **once per frame** and both
thresholds applied to the same forward/backward result, so the two thresholds are not two
independent measurements.

### 3.2 Thresholds

- **Primary**: `pixel_thresh = 1.0` px.
- **Secondary**: `pixel_thresh = 2.0` px (the shipped default).

### 3.3 Count-matched null (the W11 lesson)

Every LRC result is compared against a **count-matched random-removal null**: for each frame,
remove the same number of matches that LRC removed, uniformly at random; 200 draws. The null
distribution of the shape statistic and of the tail mass is the reference.

### 3.4 Reading rule (corrected — see addendum A1)

- **Tail composition**: LRC tail mass below the null 2.5th percentile (p < 0.01 one-sided) ⇒
  the heavy tail is composed of geometric mismatches.
- **Shape**: LRC shape statistic below the null 2.5th percentile ⇒ mismatch-driven; inside the
  null band ⇒ geometrically valid (physical), because random removal of the same count does
  not change the shape.

## 4. Step 0 — API verification

Executed before the 372-frame run:

1. signatures and return types of `prepare_pair` and `filter_matches_cycle_consistency`;
2. RoMa compatibility with `visualize=` and a two-direction call;
3. FFT high-frequency integration on a dummy 640×640 array;
4. GPU inference and memory.

## 5. What would falsify each claim

| claim | falsifier |
|---|---|
| shape change is matcher-texture coupling | within-regime r is not significant in both regimes, or partial ρ < 0.1 |
| heavy tail is composed of RoMa mismatches | LRC tail mass is not below the count-matched null |
| LRC threshold choice drives the result | the verdict flips between 1.0 px and 2.0 px (both must agree qualitatively) |

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w14/PREREGISTRATION.md` |
| texture script | `experiments/w14/w14_texture_fft.py` |
| LRC script | `experiments/w14/w14_lrc_filter.py` |
| results | `experiments/w14/w14_texture.json`, `experiments/w14/w14_lrc.json` |

---

## Addendum — three pre-execution corrections, recorded before the run

These fix internal inconsistencies or confounds in the design above. None was informed by a
W14 result (none exists yet).

### A1. The LRC shape reading rule was internally inconsistent

The draft said "if the LRC skewness drops to near zero (within ±0.5 of the null mean), the
shape change is a matcher artifact; if the LRC skewness remains high and matches the null, the
tail is geometrically valid". Those two cannot both hold: the count-matched null mean is close
to the *baseline* shape statistic (random removal of the same count barely moves it), so it is
not near zero. Corrected to a one-sided comparison against the **null distribution**: LRC below
the null 2.5th percentile ⇒ mismatch-driven; inside the null band ⇒ geometrically valid.

### A2. Absolute high-frequency power is a contrast proxy

The low (overcast) and high (broken) regimes differ in frame contrast by construction, and
absolute HF power scales with contrast. Using it as the primary texture metric would make the
test partly a contrast test. Primary metric is therefore the **normalised** high-frequency
fraction `hf_frac`; `hf_abs` is reported as secondary.

### A3. "Mean of per-frame skewness" is not the paper's basis

W10's published "skewness collapse" is the **median over 300 s bins** of the per-bin skewness.
Per-frame skewness is heavy-tailed and the mean is outlier-sensitive. W14 reports the
**median** of the per-frame statistics as the primary regime shape (the mean alongside), and
also reports the W10 bin-median basis so the result is interpretable against the paper's number
rather than against a third object.
