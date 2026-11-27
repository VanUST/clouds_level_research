# Calibration status: what the static field establishes, and what it supersedes

**Status:** research consolidation, documentation only. No code, no run, no new analysis, no
calibration or config change. **Date:** 2026-11-23. **Task:** task-mwthv9v8-vnqb72.

**Inputs.** [calibration-algorithms.md](calibration-algorithms.md) — the radial-order
decomposition, the R-75 blindness proof and the "only Sun/Moon" conclusion;
[cross-talk-sweep.md](cross-talk-sweep.md) — the synthetic identifiability sweep and its
falsifier adjudication; [order1-real.md](order1-real.md) — the real-data bound;
[static-field-invariance.md](static-field-invariance.md) and
[multiday-invariance.md](multiday-invariance.md) — the field is a mixture and its
matcher-dependent part is day-specific; [clear-sky-flat.md](clear-sky-flat.md) — the clear day
is an exception; [../plan/w1-calibration.md](../plan/w1-calibration.md) §W1.17 — the accuracy
budget the numbers are read against. Every number below is copied from the section named beside
it. Nothing is re-derived and no run was made for this page.

## 1. Status in one paragraph

The static disparity field decomposes by radial order. **Order 1 carries the relative focal
mismatch `ε`, and on this rig the order-1 coefficient is identifiable**: the synthetic sweep
recovers it with slope **0.981** (RoMa) / **0.882** (LoFTR) and cross-talk at most **0.024**,
and real data give a day-stable order-1 term whose implied `ε` is **0.82 ± 0.12 %** (RoMa) /
**1.07 ± 0.13 %** (LoFTR). **Order 0 does not**: the principal-point offset `δu` and the layer
height move each other by **4,298 m** (RoMa) / **5,440 m** (LoFTR) per 100 px, so `δu`, the
absolute level and the absolute focal constant remain unfittable from this field. The field is
a **mixture** — 84 % of its spatial variance survives a matcher change, the `u`-ramp that
carries the order-1 term does not — and the clear day is a **mismatch population**, excluded
from the estimate rather than subtracted as a flat.

## 2. The radial-order decomposition

Each radial order of the static field is a different observable with a different degeneracy.
The decomposition is stated in [calibration-algorithms.md](calibration-algorithms.md) §1 item 4
and its magnitudes in §4.3 (at `f = 654` px/rad, `B = 45` m, crop corner `r = 452` px,
`θ = 0.691` rad):

| order | what it carries | magnitude over the crop | identifiable from the field? |
|---|---|---|---|
| **0** | the principal-point offset `δu` **and** the layer height `h` — they are the same observable | 20 px for a 20 px offset; 19.6 px at 1.5 km at zenith, **7.7 px** of `θ²` variation to the corner | **no** — see §4: 4,298 / 5,440 m per 100 px |
| **1** | the relative focal mismatch `ε = f₂/f₁ − 1` | **3.8 px** at the corner for `ε = 0.84 %`, 4.5 px for 1 % | **yes** — see §4 and §5 |
| **2** | the layer's own `cos²θ` parallax | the 7.7 px `θ²` term above | separable from `ε` only if the crop is centred and the matched population is symmetric (§1 item 4) |
| **3** | a distortion difference `Δa` | the fitted cubic `a = −0.30` is ~16 % angular at the corner (quoted in calibration-algorithms.md §4.3) | weakly — order 3 over a small `θ` range is collinear with order 1 (§4.4) |

The decomposition is the whole identifiability argument: it says which parameter lives in which
coefficient before any estimator is chosen. The parameter-by-parameter verdict is
calibration-algorithms.md §4.4; the order-0 pair is the binding one.

## 3. The epipolar residual is blind to order 1 (R-75)

R-75 measured the epipolar (coplanarity / Sampson) residual's response to perturbations of the
shipped geometry: **pitch 0.008 rad → +29.9 %**, baseline azimuth 0.5 rad → **+18.0 %**, roll
→ **+1.0 %**, **yaw 0.008 rad (5.2 px) → −0.09 %**, and **R-16's +0.6 % horizontal scale →
−0.04 %** ([../results/README.md](../results/README.md) R-75 row; the same ordering in
[calibration-algorithms.md](calibration-algorithms.md) §3.1). The residual measures only the
out-of-plane component `b·(d₁×d₂)`; a yaw or a horizontal scale moves points *within* the
epipolar plane and enters at second order. That is structural, not numerical, and better
optimisation cannot repair it (§1 item 1, §3.1).

Two consequences are load-bearing here:

- **A residual-minimising objective is the wrong instrument for `ε`.** This is why the sweep
  scores a cross-talk matrix rather than a residual
  ([cross-talk-sweep.md](cross-talk-sweep.md) §Verdict 3).
- **R-75 is a statement about the residual, not about the field.** The static field's order-1
  coefficient is a different observable, and R-75 does not constrain it. The pre-registered
  falsifier that asked for residual flatness across the `ε` sweep **did fire (50.7 %)** — but
  on the R-16 field-model rms, not on the epipolar residual it was written for; on a planar
  synthetic scene the epipolar residual is identically ~0 and cannot discriminate
  ([cross-talk-sweep.md](cross-talk-sweep.md) §The three pre-registered falsifiers). Read that
  falsifier before quoting it: it is not evidence that order 1 is unidentifiable.

## 4. Synthetic sweep: order 1 recovers, order 0 does not

The sweep injects a known `ε`, `δu`, `δv`, height and occupancy into the validated W7
renderer and re-estimates the R-16 cell field (20 px cells, per-cell median disparity, fit
`c0 + c_u·u_c + c_v·v_c + r + r²/320 + r³/320²`); `eps_hat` **is the linear-`u`
coefficient** ([cross-talk-sweep.md](cross-talk-sweep.md) §Method).

| quantity | RoMa | LoFTR | source |
|---|---|---|---|
| recovery slope `d(eps_hat)/d(eps)` | **0.981** | **0.882** | §The focal sweep |
| offset at zero injection | −0.27 % | −0.41 % | §The focal sweep |
| cross-talk `J[eps][δu]` / `J[eps][H]` | 0.0043 / 0.0037 | −0.0235 / −0.0043 | §Cross-talk matrix |
| **cross-talk range** | **0.004–0.024** against a 0.2 threshold | same | §Verdict 1 |
| `d(H_hat)/d(δu)` | **4,298 m per 100 px** | **5,440 m per 100 px** | §Cross-talk matrix |
| condition number of the `(eps, H)` block | 1.07e4 | 3.42e4 | §Cross-talk matrix |
| null-space component along `eps` | **0.352** | **0.223** | §Cross-talk matrix |
| `d(eps_hat)/dH` | −2.1e-06 per km | +1.1e-06 per km | §Compensation test |
| occupancy spread of `eps_hat` at +0.84 % | 0.00082 | 0.00026 | §Compensation test |

- **Order 0 is not separable.** The height and the principal-point offset move each other by
  thousands of metres per 100 px; the null-space direction along `eps` is carried by that
  order-0 pair, not by `eps` (§Verdict 2).
- **Order 1 is separable.** Both nuisance derivatives are three orders of magnitude below the
  0.2 threshold, and the null-space arm — `δu` moved with `H` so the order-0 term stays
  constant — produces no false `eps` (−0.0094 at 1 km, −0.0004 at 2 km, −0.0009 at 3 km
  against a zero-injection −0.0027; §Null-space arm).
- **Limits.** Synthetic only: one texture family (`cloud_texture`, seed 3), a plane-parallel
  layer, no textureless-sky matcher failures. The height axis of `J` is poor (1,313 m per km
  for RoMa), so the height conclusion is about *degeneracy*, not height accuracy
  (§Limits).

## 5. Real data: a day-stable order-1 term, bounded

[order1-real.md](order1-real.md) fits the same R-16 linear-`u` coefficient per day and matcher
on eight days, describes the footprint from the matches alone, regresses the coefficient on the
footprint, and decomposes its variance. No new matching was run.

| quantity | value | source |
|---|---|---|
| day-stable share of the coefficient's variance | **76.1 %** | §Variance decomposition |
| day × matcher interaction / matcher | 17.3 % / 6.6 % | §Variance decomposition |
| footprint regression | **R² = 0.435**, residual sd 0.00264, no descriptor individually significant | §Footprint descriptors |
| implied `ε`, RoMa, day-stable mean | **0.82 % ± 0.12 %** (source gives 2σ: 0.58–1.05 %) | §The implied eps |
| implied `ε`, LoFTR, day-stable mean | **1.07 % ± 0.13 %** (source gives 2σ: 0.80–1.33 %) | §The implied eps |
| `ε` after footprint control | **0.28 % ± 0.07 %** / **0.47 % ± 0.08 %** | §The implied eps |
| population-matched coefficients | 0.69 % / 1.02 % | §The implied eps |
| 0.84 % hypothesis | inside both 2σ intervals; RoMa raw is 0.02 % from it | §The implied eps |
| 7.01 % direct-focal ratio | excluded by both matchers, **30–45σ** away | §The implied eps |

- **Which day is excluded, and why.** 2025-05-28 is the clear day: its RoMa `u`-ramp is
  **0.0550**, six times the largest cloudy day, with 1.88 M matches, while LoFTR returns
  **1,975 matches over 161 frames** and no usable field. Its population is mismatch-dominated
  (clear-sky texture), so it cannot inform the focal term; including it moves the RoMa mean to
  **1.52 %** (§Exclusions, §Sensitivity). 2025-06-06 LoFTR is also excluded: median disparity
  1.76 px implies a 74 km height, and the rule `du_median ≥ 3 px` (height ≤ 10 km) drops it
  (§Exclusions).
- **The honest output is a range.** The source's verdict: the day-stable term survives, but the
  part that survives *as an `ε`* shrinks by a factor of three once the footprint terms are
  included (0.82 → 0.28 %, 1.07 → 0.47 %), because the footprint descriptors are collinear with
  the scene gradient that a focal mismatch mimics. The bound is roughly **0.3–1.4 %**
  (2σ of the raw estimates, and 0.28–0.47 % after the footprint terms; §Verdict 2).
- **What is not claimed.** No calibration change is proposed or adopted; the analysis measures
  whether the term exists (§Limits). The synthetic slopes and offsets are transferred from a
  plane-parallel synthetic scene; real clouds are not planes (§Limits).

## 6. The field is a mixture, and the clear day is the exception

The order-1 term sits inside a field that is not wholly instrument. The one-window matcher test
(2025-05-23, 211 frames, 2,459,601 RoMa and 554,354 LoFTR matches) finds **84 % of the static
field's spatial variance matcher-invariant** (r = 0.914, R² = 0.835 over 930 common cells), while
the `u`-ramp — the term that becomes the order-1 coefficient — moves with the matcher by
**6.3×** its 2σ bound raw and **3.1×** after population matching, and rises with the cloud regime
by **2.22×** (RoMa) / **3.35×** (LoFTR) ([static-field-invariance.md](static-field-invariance.md)
§Verdict, §Regime invariance). Over eight days the pre-registered criterion returns **mixture /
occupancy**: the matcher gap is outside its own 2σ on **7 of 7 measurable days** and its sign
alternates; the RoMa regime difference (high − low) averages **+0.00759 ± 0.00051**
([multiday-invariance.md](multiday-invariance.md) §Cross-day aggregate). The *mean* gap is
consistent with zero (|−0.00078| ≤ 2·0.00101) — what fails is stability, not a systematic bias.

The clear day is where the mixture becomes visible. On 2025-05-28 RoMa returns a `u`-ramp of
**0.0550**, **5.6×** the largest cloudy day, with 11,650 matches per frame, while LoFTR returns
**12.3 matches per frame** and 0 usable cells
([multiday-invariance.md](multiday-invariance.md) §What the eight days add). That dump is a
**mismatch population**, not a small offset: its disparity has a **p1–p99 span of 500 px** and
its certainty is **0.005–0.015** against **0.117** on a cloudy day, and its per-cell field is
**6–20×** larger than any cloudy-day field ([clear-sky-flat.md](clear-sky-flat.md) §How the clear
field is defined). It is **not a removable flat**: the two clear days' maps correlate only
**r = 0.646**, their ramps differ by a factor of **3.5** (ratio **0.288**), and they differ by
**48.11 px rms**
(§Question 1); subtracting the combined flat at unit scale over-corrects by 20–400×, and a fitted
scale of **0.05–0.25** leaves a residual of **−0.0042 to −0.0209** — still far outside its
standard error (§Question 3, §What this means).

**The population guard this implies for the article: quote the order-1 `ε` from the cloudy-day
population only, with 2025-05-28 excluded as mismatch-dominated.** The sensitivity is explicit:
including the clear day moves the RoMa mean from **0.82 % to 1.52 %** ([order1-real.md](order1-real.md)
§Sensitivity), which is why the exclusion is argued before the fit, not after it.

## 7. What is superseded, and why

### 7.1 Superseded: "only the Sun or Moon gives a non-degenerate objective"

[calibration-algorithms.md](calibration-algorithms.md) §1 item 6 states: *"Only one objective in
the shortlist is non-degenerate — the Sun/Moon angular congruence, because it uses an object at
infinity rather than the scene."* §7.4 closes: *"The route that survives all three is O1, which
does not use the field at all."*

**That is superseded for `ε`.** The claim is true of the epipolar residual (§3 above), but it
was written before the field's order-1 coefficient was tested. On synthetic data that
coefficient recovers the injected `ε` with slope 0.981 / 0.882 and cross-talk at most 0.024,
and on real data it carries a day-stable term of 0.82 ± 0.12 % / 1.07 ± 0.13 %. A scene-based,
non-degenerate objective for `ε` therefore exists; the Sun/Moon is not the *only* one.

**What is not superseded.** O1 remains the only route to the *absolute* focal constant and to
`δu` (a direction at infinity is needed for those), and the Sun/Moon disc remains the only
instrument that does not use the cloud field at all.

### 7.2 Superseded: the position that the relative focal mismatch can only be bounded

The earlier note quotes W33 as the measured differential limit: the scale is *"within the
calibration uncertainty — 0.84 % against 1.7 %"*, and *"the data therefore cannot say whether
the shipped calibration or the nulled one is closer to the truth"*
([calibration-algorithms.md](calibration-algorithms.md) §5.3), with `ε` "identifiable in
principle" only under a centred crop and symmetric occupancy (§4.4).

**That is superseded as the final word.** The same order-1 coefficient is now *estimated*: on
synthetic data its recovery slope is measured (0.981 / 0.882), and on real data the day-stable
term is 76.1 % of the variance with central values 0.82 % / 1.07 %. The real-data estimate is
still *bounded* in the honest sense — 0.3–1.4 %, and 0.28 / 0.47 % after footprint control —
but it is no longer only a bound against the 1.7 % focal uncertainty.

### 7.3 The two labels are both in the record — a disagreement to carry, not to resolve

The task summary for this page says the mismatch is "now both bounded and estimated". The
source document's own verdict is stricter: *"real data yield a day-stable order-1 term and a
BOUND on `ε`, not a fitted value"* ([order1-real.md](order1-real.md) §Verdict 2). Both
statements are recorded here and neither is chosen:

- what is **estimated** is the day-stable mean of the order-1 coefficient and its implied `ε`
  (0.82 % / 1.07 %, with the 2σ intervals above);
- what is **bounded** is `ε` itself, to roughly 0.3–1.4 %, because the footprint control is
  collinear with the term it is meant to remove.

Quote the central values as "the day-stable mean", never as a calibrated `ε` that has been
adopted. No source adopts one.

### 7.4 Not superseded

Unchanged from [calibration-algorithms.md](calibration-algorithms.md) §8 and §4.4: the
principal-point offset `δu` (order 0, shared with the height), the absolute focal constant to
better than ±1.7 %, yaw and horizontal scale *from the epipolar residual*, any common-mode
(both-camera) error, and the instrument/occupancy split from temporal invariance alone.

## 8. The 654 ± 11 px/rad number is a scale against nominal — not a camera-to-camera ratio

The direct focal measurement is `f ≈ 654 ± 11` px/rad (1σ; R-4, W1.8), *"a ratio of
1.070 ± 0.018 to the assumed `ξ₀/π = 611.2`"*
([../plan/w1-calibration.md](../plan/w1-calibration.md) §W1.11; the same constants in §W1.17:
`f = 654 ± 11` px/rad, nominal `f₀ = 1920/π = 611.15` px/rad, "*7 % low*").

It is **one camera's focal constant against an assumed nominal**, i.e. a scale-against-nominal.
It is **not** the camera-to-camera ratio `f₂/f₁`, which is what `ε` is: "camera 2's focal
constant is 0.84 % high" and "camera 1's is 0.84 % low" are the same relative measurement
([calibration-algorithms.md](calibration-algorithms.md) §5.3). The two quantities are different
by construction. The *direct-focal* discrepancy that [order1-real.md](order1-real.md) records
as **7.01 %** — the direct focal `654 ± 11` against the nominal `611.15` — is therefore not
`ε`; the same document excludes it at 30–45σ (§The implied eps). Quoting 654 ± 11 as if it
were a camera ratio reproduces exactly the excluded value.

**Two other numbers that are not `ε`, so the article does not re-derive a large focal term:**
`3.8 px` is the *displacement at the crop corner* produced by an `ε` of 0.84 %
([calibration-algorithms.md](calibration-algorithms.md) §4.3), and the results register's R-16
row calls the static error a *"~16 % horizontal SCALE"* while the same register's R-75 row calls
the same term *"R-16's +0.6 % horizontal scale"*
([../results/README.md](../results/README.md) R-16 and R-75 rows) — a different quantity from
the distortion cubic's ~16 % angular in §2. The two register rows disagree on that number
(16 % against 0.6 %), no document in this thread uses either as `ε`, and the 16 % must not be
quoted as a focal ratio. Report the register disagreement rather than picking one.

## 9. What to quote in the article

| quantity | value | uncertainty | source | holds under |
|---|---|---|---|---|
| order-1 recovery slope, RoMa | **0.981** | — (one sweep) | [cross-talk-sweep.md](cross-talk-sweep.md) §The focal sweep | synthetic, plane-parallel layer, `cloud_texture` seed 3 |
| order-1 recovery slope, LoFTR | **0.882** | — (one sweep) | same | same |
| cross-talk of `eps_hat` with `H`, `δu`, `δv`, occupancy | **0.004–0.024** | threshold 0.2 | [cross-talk-sweep.md](cross-talk-sweep.md) §Verdict 1 | synthetic, nominal point |
| order-0 coupling `d(H_hat)/d(δu)` | **4,298 m / 100 px** (RoMa), **5,440** (LoFTR) | — | [cross-talk-sweep.md](cross-talk-sweep.md) §Cross-talk matrix | synthetic; states degeneracy, not height accuracy |
| implied `ε`, RoMa, day-stable mean | **0.82 %** | ±0.12 % (source also gives 2σ 0.58–1.05 %) | [order1-real.md](order1-real.md) §The implied eps | **cloudy days only**; clear day 2025-05-28 excluded as mismatch-dominated |
| implied `ε`, LoFTR, day-stable mean | **1.07 %** | ±0.13 % (source also gives 2σ 0.80–1.33 %) | same | same; LoFTR has no clear-day field |
| `ε` after footprint control | **0.28 % / 0.47 %** | ±0.07 % / ±0.08 % | [order1-real.md](order1-real.md) §Variance decomposition | **footprint caveat**: descriptors collinear with the scene gradient, R² = 0.435 |
| day-stable share of the order-1 variance | **76.1 %** | — | same | 13 day-matcher points, 8 days, one site |
| matcher-invariant share of the static field's spatial variance | **84 %** (r = 0.914, R² = 0.835, 930 cells) | — | [static-field-invariance.md](static-field-invariance.md) §Verdict | one window, 2025-05-23 09:00–10:13 UTC, 211 frames |
| clear-day `u`-ramp (2025-05-28, RoMa) | **0.0550**, **5.6×** the largest cloudy day | — | [multiday-invariance.md](multiday-invariance.md) §What the eight days add | **excluded**: 12.3 LoFTR matches/frame, 0 usable cells |
| 0.84 % hypothesis | **0.84 %** (3.8 px at the crop corner) | — | [calibration-algorithms.md](calibration-algorithms.md) §4.3 | hypothesis, not a measurement |
| direct focal constant | **654 ± 11 px/rad** | 1.7 % (1σ) | [../plan/w1-calibration.md](../plan/w1-calibration.md) §W1.17 | **scale against nominal 611.15**; not `f₂/f₁` |
| direct-focal ratio to nominal | **7.01 %** | — | [order1-real.md](order1-real.md) §The implied eps | **do not quote as `ε`**; excluded at 30–45σ |

Budget context for the numbers above ([../plan/w1-calibration.md](../plan/w1-calibration.md)
§W1.17): the relative focal / scale term is budgeted at 0.84 % (W33) → 0.8 % of level and a
**4.8 px** ramp at 1.5 km against a ≤ 1 % need, and is marked "met". The real-data estimates are
0.82 % (RoMa) and 1.07 % (LoFTR) — LoFTR's central value sits just above that ≤ 1 % target,
while the footprint-controlled values sit well below it. No source says which applies to the
budget; quote the range, not one side.

## 10. What remains unmeasured, and what would be needed

| quantity | blocker | what would measure it | source |
|---|---|---|---|
| **the scene's own linear gradient** (cloud-base slope), which is summed with the focal term in the real `u`-ramp | the footprint descriptors reduce it (R² = 0.435) but are collinear with the term they are meant to remove; no descriptor is individually significant | an independent estimate of the scene gradient, or a population whose gradient is known — no document in this thread provides one; for `ε` the note names "a centred crop + symmetric occupancy" or an object at infinity | [order1-real.md](order1-real.md) §Verdict 4, §Limits; [calibration-algorithms.md](calibration-algorithms.md) §4.4 |
| **the absolute scale** — absolute `f` to ≤ 1 % and the baseline | `f` is known to 1.7 % against a ≤ 1 % need; `B` is configured, never surveyed (≤ 2.1 % implied); the Sun/Moon disc is too coarse (SuMo's published 0.14–0.38° = 1.6–4.3 px, 8–20× too coarse) | a star field or a Sun/Moon disc at ≤ 0.02°, and a baseline survey | [../plan/w1-calibration.md](../plan/w1-calibration.md) §W1.17 Budget and Conclusion |
| **the principal-point offset `δu`** | radial order 0, degenerate with the layer height: 4,298 / 5,440 m per 100 px; no infinity object at a second azimuth | the instrument owner, or an infinity object at two azimuths | [cross-talk-sweep.md](cross-talk-sweep.md) §Cross-talk matrix; [calibration-algorithms.md](calibration-algorithms.md) §8 |
| regime vs diurnal time (also unseparated) | the low/high labels follow the cloud, and the cloud follows the diurnal cycle; one window per day | a within-day regression on time and regime together | [multiday-invariance.md](multiday-invariance.md) §What the eight days add |
| the matcher prior vs the population's response to weather (also unseparated) | the gap's day-to-day scatter is shared with cloud type | the source proposes none: it records that this design shows the gap is not stable, not what drives it | [multiday-invariance.md](multiday-invariance.md) §What the eight days add |

## 11. Sources

- [calibration-algorithms.md](calibration-algorithms.md) — order decomposition, R-75 blindness,
  the corrected conclusion.
- [cross-talk-sweep.md](cross-talk-sweep.md) — synthetic identifiability, slopes, cross-talk,
  order-0 degeneracy, falsifier adjudication.
- [order1-real.md](order1-real.md) — real-data day-stable term, variance shares, footprint
  control, exclusions.
- [static-field-invariance.md](static-field-invariance.md) — one-window matcher invariance, the
  field is a mixture.
- [multiday-invariance.md](multiday-invariance.md) — eight-day verdict, the clear day.
- [clear-sky-flat.md](clear-sky-flat.md) — the clear-day field is not a removable flat.
- [../plan/w1-calibration.md](../plan/w1-calibration.md) §W1.17 — accuracy budget; §W1.11 —
  the direct focal constant and its nominal ratio.
- [../results/README.md](../results/README.md) — R-4, R-16 and R-75 register rows.

## 12. Provenance of the affine matrix (owner statement, 2026-11-26)

**The owner states: the affine calibration matrix in
[`2025-05-22_affine_old.json`](../../archive/v1/configs/calib/2025-05-22_affine_old.json) was
not produced by this project. It was produced by another group, on the same stand, at a time
different from the 22 days of observation used here.**

This is a provenance fact, not a measurement, and it settles several questions that the file
itself only hints at:

1. **No calibration exists for the observation period.** The matrix is borrowed from another
   group's session; nothing ties it to 2025-05-15 … 2025-06-09.
2. **The matrix is applied outside its documented scope.** The file records
   `applies_to_sessions: ["2025-05-22", "2025-05-23"]` with `applies_to_sessions_verified: false`;
   the pipeline applied it to all 23 days, i.e. 21 days it was never calibrated on.
3. **The drift is documented and large relative to the signal.** The file's own note puts
   inter-session drift at up to **30 px**, which the article converts to roughly **900 m** of
   height error. At 1.5 km the full stereo disparity is about **26 px**, so that drift is larger
   than the whole signal.
4. **The matrix cannot represent the rig.** It is a rotation of 90° plus a translation of
   1972.74 px, with **scale exactly 1.0** — so it assumes equal focal lengths, while the measured
   relative mismatch is **0.82 ± 0.12 %** (RoMa) / **1.07 ± 0.13 %** (LoFTR). It also cannot
   express a relative distortion or a tilt, so its error grows with radius and depends on azimuth.
5. **Therefore no claim of calibration correctness can rest on this matrix.** Self-consistency of
   the projection model is a separate, weaker statement (§1); the absolute scale depends on `f`
   and `B`, neither surveyed.

The measurement that would settle it is named in the file's own `method` field — **the Sun's
position** — and it is measurable per day from the archived frames. Until that is done, every
height in this project carries an unquantified day-dependent offset.
