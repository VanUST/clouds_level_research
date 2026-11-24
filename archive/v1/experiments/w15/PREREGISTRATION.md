# W15 pre-registration — local geometry: gradient magnitude and the aperture axis

Written before any W15 code ran, per guardrail G2.

## 0. What this is, and the prior it must beat

W14 ruled out **global** frame texture as the driver of the shape change (within-regime
r ≈ −0.009 / +0.074 against normalised high-frequency power). W6 ruled out the **orientation**
coupling at one small scale. W13-A showed the Δv–du coupling is position-dependent. W15 tests
the remaining local hypothesis: that the shape change (skewness collapse, 1–99 span growth) is
a **mixture shift over per-match local geometry** — gradient magnitude (edge vs interior) and
gradient orientation relative to the epipolar axis (the aperture problem).

**This is a scale extension of W6 plus a new mixture decomposition, not a new mechanism.** The
prior, recorded in [`w6_photometric.json`](../w6/w6_photometric.json), measured within-frame at
Sobel `ksize=3`:

| W6 quantity | value |
|---|---|
| `ρ(\|cos θ∇\|, \|Δv\|)` — the aperture signature | **−0.0001 (p = 0.906)** |
| `ρ(\|∇\|, \|Δv\|)` | +0.117 |
| `ρ(\|∇\|, du)` | +0.002 |

W15 must beat that null **at some scale** while surviving a null that maximises across scales
the same way.

## 1. Data, config, basis

- `experiments/w4/matches_roma_20250523.npz` (the anomaly dump, `certainty_threshold: 0.0`) and
  the raw JPEGs; crops rebuilt exactly as the matcher sees them (affine + 1.5° roll + 640 crop
  from `configs/paper_dlcp2026_roll.yaml`).
- Regime labels: per-frame nearest DOL-2 reference within 120 s (low < 2750 m, high > 3500 m).
- **Shape basis is per-frame** (W14's lesson): compute each stratum's skewness and span **within
  a frame**, then take the **median across frames**. Pooling matches across frames within a
  stratum is forbidden — it manufactures the very tail the experiment is trying to explain.

## 2. Scales (fixed before measurement)

Four Gaussian-derivative scales, smoothing σ in px, with the equivalent window for reference:

| scale | σ (px) | equivalent window |
|---|---|---|
| S1 | 0.5 | 3 |
| S2 | 1.5 | 9 |
| S3 | 5.5 | 33 |
| S4 | 10.8 | 65 |

The 81.5 px texture **decorrelation length** (q5: `lag_px 82`, 230 m at 1837 m) is the feature
scale, so S3/S4 reach it and S1/S2 do not; all four are reported.

## 3. Local-geometry strata (fixed)

- **Magnitude terciles**, computed **within each frame** from the frame's own match magnitudes:
  bottom third (interior-like), middle, top third (edge-like).
- **Aperture bins** from the gradient direction relative to the epipolar (u) axis, with
  `a = |gy| / |g|` (`a = 1` ⇒ gradient along v ⇒ horizontal edge ⇒ disparity unobservable):
  - `a < 0.5` — well-constrained;
  - `0.5 ≤ a ≤ 0.866` — oblique;
  - `a > 0.866` — aperture-limited (edge within 30° of horizontal).

## 4. Pre-registered statistics and rules

For each scale, each regime and each stratification:

- per-frame skewness and 1–99 span per stratum → median across frames;
- `Δ_span` and `Δ_skew` = top minus bottom stratum (magnitude) and aperture-limited minus
  well-constrained (orientation);
- **mixture shift** = the change in stratum fractions between regimes, and the shape the mixture
  alone would predict given the per-stratum shapes.

### 4.1 Primary (max-across-scales), with a matched null

`M_span = max over the four scales of |Δ_span|` and `M_skew` likewise. The null permutes the
stratum labels across matches **within each frame** (so the mixture and the match positions are
preserved and only the geometry↔disparity association is destroyed), recomputes the maximum
across the same four scales, and is drawn 200 times. **The effect is real only if the observed
`M` exceeds the null's 97.5th percentile.**

### 4.2 Scalar reporting

All four scales are reported, not only the winner. A scale is called **morphological** if the
effect is monotonic in σ or peaks at S3/S4; a peak at S1/S2 alone is reported as **noise-scale**
and does not support the mechanism.

### 4.3 Mixture decomposition (Vector A)

The regime shape change is "explained by the mixture" only if, using the per-stratum shapes, the
observed mixture change predicts at least half of the observed regime `Δspan`; otherwise the
change is within-stratum and the mixture account fails.

## 5. What would falsify each claim

| claim | falsifier |
|---|---|
| the shape change is a local-geometry mixture shift | `M_span`/`M_skew` do not exceed the permuted null, or the mixture predicts < 50 % of the regime Δspan |
| the tail is carried by aperture-limited (horizontal) edges | the aperture-limited stratum has no larger span/skew than the well-constrained stratum, at every scale — extending W6's 3 px null to the wide scales |
| gradient magnitude (edge vs interior) drives the shape | no monotonic trend in skew/span across magnitude terciles at any scale, or a trend that peaks only at S1/S2 |

Both outcomes are recorded (G10). No ceilometer enters an estimate (G1); no threshold is chosen
after seeing a result (G3).

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w15/PREREGISTRATION.md` |
| experiment | `experiments/w15/w15_local_geometry.py` |
| result | `experiments/w15/w15_local_geometry.json` |
| figure | `docs/report/w15_local_geometry.png` |
