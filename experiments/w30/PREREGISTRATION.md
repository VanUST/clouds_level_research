# W30 pre-registration — Pivot 4: a 3D spherical rotation fit against the cost of a scale

Written before any W30 code ran, per guardrail G2.

## 0. The proposal, and the two prior results it must be read against

The supervisor proposes to *"remove the 2D affine warp completely"* and instead fit a full
`R(α, β, γ) ∈ SO(3)` and a baseline azimuth `φ_B` by minimising the 3D epipolar ray-intersection
residual

    min_{R, φ_B}  Σ_i | b(φ_B) · ( d1_i × R d2_i ) |²,

claiming that this *"will simultaneously eliminate the linear u-gradient (66 % of static
variance) and the +1.69 px vertical disparity offset."*

Two results already constrain the claim, and the experiment is designed to decide between them
rather than to re-run either:

- **R-16 / R-45**: the static disparity field is dominated by a **linear-in-u term carrying
  41.9–66 % of its variance**, attributed to a **~16.6 % horizontal scale** (`s11 ≈ 1.006`), not
  to a radial law and not to an out-of-plane rotation. A rotation is **not** a scale: over the
  640 px crop (`r/f ≤ 0.55 rad`) a yaw shifts `u` by `≈ f·β·cos θ`, a near-constant offset, and
  cannot generate a 2 px ramp across the field. If the static term is really a scale, the
  supervisor's model class cannot represent it.
- **R-69**: the `dv` regime step is a **matcher offset**, not a geometry coupling — at matched
  disparity the high regime's median `dv` is +0.31 px higher while the `dv`-on-`du` slope is
  identical. A single global rotation fitted on pooled data would absorb that regime-dependent
  offset, so a *transfer test* across regimes is the discriminant: a genuine rectification error
  transfers, a matcher offset does not.

## 1. Question

Does a full SO(3) rotation plus baseline azimuth, fitted against the exact 3D epipolar residual,
remove the static field's dominant term — and does it beat a **horizontal scale**, the model class
R-16 says the term is?

## 2. Design

**Data.** The shipped 386-frame raw-match dump (`experiments/w4/matches_roma_20250523.npz`),
coordinates in the rectified 640×640 common frame. Up to `NSUB = 800` matches per frame,
subsampled with a fixed seed, to keep the fit tractable.

**Rays.** `pixels_to_rays` with `f = 654`, `centre = (320, 320)`, `a = −0.30` — the production
geometry (`src/clouds/geometry/triangulation.py:41`).

**Models.** All include the baseline azimuth `φ_B` (`b = (cos φ_B, sin φ_B, 0)`):

| id | model | params | provenance |
|---|---|---|---|
| **M0** | identity (shipped geometry) | 0 | `R = I`, `φ_B = 0` |
| **M1** | rotation `R`, azimuth | 4 | the supervisor's Pivot 4 |
| **M2** | horizontal scale `s` on camera 2's pixels, azimuth | 2 | R-16's candidate |
| **M3** | rotation + scale + azimuth | 5 | both terms together |

`M0` is the baseline every model must beat. `M2` exists because a model that cannot represent
the dominant term must be shown to lose to one that can.

**Residual.** `res_i = B · ( b̂(φ) · (d1_i × R d2_i) )`, in **metres** (`B = 45`).

**Splits and transfer (the discriminant).**
1. **Temporal**: fit on the first half of the frames, evaluate on the second (and the reverse).
2. **Regime**: fit on the low regime (`H1 ≤ 2750 m`), evaluate on the high (`H1 ≥ 3500 m`), and
   the reverse. This is the test R-69 makes decisive.

**Metrics on held-out data.**
- RMS epipolar residual in metres, and the reduction against `M0`;
- the fraction of the residual's variance explained by a linear fit in `u` (the static field's
  signature), before and after;
- the mean perpendicular (`dv`) residual, before and after;
- the fitted parameters with a frame-level bootstrap 95 % CI.

## 3. Pre-committed reading rules

- **ROTATION EXPLAINS THE STATIC FIELD** if, on held-out data, M1 reduces the residual RMS by
  **≥ 50 % relative to M0** *and* leaves **≤ 5 %** of the residual variance explained by `u`
  (M0's baseline for that R² is measured, not assumed).
- **THE TERM IS A SCALE, NOT A ROTATION** if M2's held-out reduction exceeds M1's by **≥ 2×**
  while M1 leaves the `u`-R² nearly unchanged. This is R-16's reading and refutes the mechanism.
- **REGIME-DEPENDENT (MATCHER) OFFSET** if the parameters fitted on one regime do not transfer:
  the held-out reduction on the other regime is **< 25 %**. This is R-69's reading.
- **INCONCLUSIVE** otherwise.

Every threshold is fixed here. A model that wins on its own training split is not a result;
only held-out numbers are read.

## 4. What would falsify each claim

| claim | falsifier |
|---|---|
| a rotation removes the u-gradient | M1's held-out `u`-R² stays near M0's |
| the dominant term is a scale | M2 fails to beat M1 out of sample |
| the residual is a fixed rectification error | the fitted `R`/`s` differ between the two regimes and the held-out reduction collapses |
| the epipolar residual is not just matcher noise | M0's residual is already at the sub-pixel-equivalent level |

## 5. Constraints

G1 (the ceilometer is used only to label regimes, never inside a fit or a metric); G3 (models,
splits, thresholds and metrics fixed above); no per-frame parameter tuning — **one `R`, `s`, `φ_B`
per fit**, evaluated on frames the fit never saw; the dump is the shipped artefact, unmodified.

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w30/PREREGISTRATION.md` |
| fit experiment | `experiments/w30/w30_spherical_fit.py` |
| fit result | `experiments/w30/w30_spherical_fit.json` |
| sensitivity probe | `experiments/w30/w30_sensitivity.py` |
| sensitivity result | `experiments/w30/w30_sensitivity.json` |
| figure | `docs/report/w30_spherical_fit.png` |

## Addendum A1 — the pooled `u`-R² is the wrong estimator (added while the first run was in progress)

The pre-registered metric "the fraction of the residual's variance explained by a linear fit in
`u`" was implemented on the **pooled** held-out residual. That estimator is confounded, and the
confound is physical, not statistical: the epipolar residual is an angular error times range, so a
frame of high cloud carries a proportionally larger residual (measured M0 RMS: 0.162 m on the
first half against 0.715 m on the second). Pooling frames of different height therefore injects a
between-frame variance that can dwarf a within-frame ramp, and the pooled R² is bounded below by
that confound.

**Correction, fixed before the corrected run:** the decision uses the **within-frame** linear fit —
per frame, regress the residual on `(u − 320)`, and report the **median R² over frames** (with the
90th percentile and the median slope). Both the pooled and the within-frame values are stored and
reported, so the change is visible rather than silent. No model, split, threshold or fitted
parameter is changed by this addendum; only the estimator of the same residual property is
corrected, for the same reason the project's own harness defects were corrected by checking where
a number came from rather than what it was worth.

