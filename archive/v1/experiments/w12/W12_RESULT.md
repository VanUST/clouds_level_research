# W12 result — replication of the scale-error source separation, and the one new signal

The supervisor's `separate_scale_error_sources` (Tests A/B/C) and `test_dv_depth_dependence`
were run as specified on the existing data, to check whether the design reproduces the
recorded separation and whether its branch rules survive a direct test. The design was
pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md) before any code ran.

## 1. The recorded numbers reproduce

| quantity | recorded | W12 | note |
|---|---|---|---|
| R8 linear-in-u coefficient | +0.00394 px/px (+16.6 % across the crop) | **+0.003943 px/px (+16.6 %)**, 927 cells, R² 0.663 | exact |
| Δv median, low regime | 0.866 px | **0.866 px** | exact |
| Δv median, high regime | 1.885 px | **1.885 px** | exact |
| static height spread, crop centre + distortion | 92 m | **98 m** | within 7 % |
| static height spread, c2 + distortion | 115 m | **119 m** | within 4 % |
| static height spread, crop centre, no distortion | 173 m | **177 m** | within 2 % |
| static height spread, c2, no distortion | 169 m | **173 m** | within 2 % |
| r between session halves, ordering | c2 ≥ crop centre | **0.983 vs 0.973** | ordering reproduces; absolute values differ because the per-cell recipe here uses a 20 px cell and a ≥20-match floor |

The replication is successful: two quantities are exact and the rest are inside the
pre-registered tolerance.

## 2. Where the supervisor's design does not hold

### 2.1 Test A is not a test of the instrument

The per-frame slope of `du` on `u` has mean **+0.01241 px/px** and CV **205 %** — against the
supervisor's rule that CV < 5 % means time-stable. By the rule, the scale is wildly unstable.
But the instability is not an instrument property: **the mean slope differs 2.5× between
regimes** (low +0.00821, high +0.02077). At 20 s cadence the per-frame slope is dominated by
where the cloud is and how much relief it has, not by a fixed camera parameter. A CV computed
from this estimator measures cloud structure, so its pass/fail branch does not decide anything
about the principal point, the focal ratio, or occupancy.

### 2.2 Test B's estimator flips the sign of the effect it is meant to diagnose

The frame-demeaned pooled fit over 4,335,993 matches gives

| term | coefficient | se | verdict |
|---|---|---|---|
| a0 | +0.012433 | 0.000025 | significant |
| **a1 (linear u)** | **−0.002089** | 0.000025 | significant — **negative** |
| a2 (linear v) | +0.001749 | 0.000052 | significant |
| a3 (radial r) | +0.000000 | 0.004691 | not significant |

The supervisor's branch rule returns `distortion_or_mixed` (both `a1` and `a2` significant).
**On the same data, R8's own estimator — the per-cell median static disparity field, fitted on
`u` — gives a1 = +0.003943 px/px, the opposite sign.** The two estimators differ by design:
one pools frame-demeaned per-match disparity, the other fits the per-cell static field. A
branch rule that flips sign under a change of estimator cannot attribute a cause, and the
negative sign here is not the +16.6 % scale error the repository measured.

## 3. Where the design agrees with the repository

- **Principal point: rejected again, by the direct test.** Recomputing the per-match heights
  with the alignment-condition centre `c2 = (374.10, 325.03)` does not reduce the static field:
  the spread rises 98 → 119 m (recorded: 92 → 115 m), even though the session-halves
  correlation improves slightly (0.973 → 0.983; recorded 0.912 → 0.939). The "fix" leaves the
  pattern as strong or stronger, exactly as the workplan found. The principal-point diagnosis
  is not supported.
- **Occupancy via match quality: no support.** Stratifying by the median RoMa certainty gives
  a1 = −0.002152 (high) against −0.002111 (low), a ratio of **1.019** — nowhere near the 2×
  the supervisor's Test C requires. The scale term is not a property of match quality.

## 4. The one new positive signal: Δv grows with disparity within both regimes

This test had not been run. Pooling all 4,335,993 matches:

| stratum | Pearson r(\|dv\|, du) | slope | n |
|---|---|---|---|
| pooled | +0.2632 | +0.17914 | 4,335,993 |
| **low regime** | **+0.2580** | +0.19821 | 2,505,848 |
| **high regime** | **+0.2562** | +0.16860 | 1,398,695 |
| regime-demeaned | +0.2664 | — | 4,335,993 |

The correlation is **positive within each regime**, not only across the regime boundary, so it
is not the between-regime difference (which the pre-registration flagged as the obvious
confound: low mean du 12.46 vs high 14.68). By the supervisor's rule this is a
**depth-dependent calibration-error candidate**.

**Two confounds must be ruled out before it is called a cause, both named in advance:**

1. **3-D relief is a physical explanation with the same signature.** A cloud with vertical
   extent produces a larger vertical parallax where the base is more sloped; R-38 cleared
   relief only up to 2× physical relief *in the renderer*, which does not exclude it on real
   data. The discriminating measurement is whether the effect survives when the within-frame
   relief proxy is held fixed, or whether it disappears for frames whose match-count/IQR
   indicates a thin layer.
2. **A spatially structured calibration error also predicts \|dv\| ∝ du.** `du` and `dv` are
   measured at the same pixel; any residual rotation/scale error makes `(du, dv)` a linear
   function of `(u, v)`, which can couple them without any depth dependence. The
   discriminating measurement is whether the correlation survives after the static
   `(u, v)` pattern is regressed out (the W9 correction families already exist for this).

Until one of those is run, the honest statement is: **the perpendicular residual carries a
depth-correlated component of r ≈ +0.26 within both regimes; it is a candidate for the
depth-dependent geometric defect, not yet a cause.**

## 5. What this changes

- The supervisor's Test A and Test B, as written, do not attribute the scale error and Test B
  is sign-unstable; they should not be used as designed.
- The repository's three recorded verdicts stand: principal point rejected, focal ratio
  confirmed at 0.30–0.39 %, occupancy partial (66 % instrumental / 34 % regime-dependent).
- **The new actionable item is the Δv–du coupling**, which now has a measurement (r ≈ +0.26
  within both regimes) and two named discriminating tests. It is a better-posed target than a
  re-derivation of the scale separation.

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| experiment | [`w12_scale_audit.py`](w12_scale_audit.py) |
| result | [`w12_scale_audit.json`](w12_scale_audit.json) |
| figure | [`../../docs/report/w12_scale_audit.png`](../../docs/report/w12_scale_audit.png) |

Reproduce with `python experiments/w12/w12_scale_audit.py`.
