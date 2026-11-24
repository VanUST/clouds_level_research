# W11 pre-registration — the two supervisor proposals that survive contact with the data

Written before any w11 code ran, per guardrail G2. The supervisor's review proposed five
methods. Three did not survive a check against this repository; §0 records where each
premise is contradicted, because those corrections change what is worth running. Two
survive as *testable* and are pre-registered here: a spectral (colour) cloud mask, and a
clear-day test of whether the static field's gradient is Sun-locked.

This file fixes the metric, the period, the config and the failure condition **before** the
measurement, so that a threshold chosen after seeing the result cannot select the outcome.

## 0. Corrections to the supervisor's premises, verified against the repository

| supervisor says | measured here |
|---|---|
| "rectifies the pair with an affine estimated from the images themselves … the feature matching will lock onto the clouds, and the rectification will warp the images to align them … subtracting the true parallax" | **the affine is a fixed 2×3 calibration matrix**, loaded once from the registry (`src/clouds/pipeline/analyze.py:176`) and applied identically to every frame (`analyze.py:215`). No `estimateAffine` call exists anywhere in `src/`. It was *derived* from imagery once (Sun position + RANSAC, 2025-05-22), then frozen. A constant matrix cannot track the clouds frame to frame. Decisively, the synthetic renderer warps camera 1 with **this same affine** and recovers a known height at 0.072 px — an affine that annihilated parallax would fail its own gate. |
| "the rig logs at a 10 s cadence, but the authors treated frames as independent spatial pairs" | **the cadence was used.** `experiments/temporal_alignment/q2_cloud_motion.py` measures cloud motion between consecutive frames (median 10.37 px, 3.27 m/s, direction 213°, with static-foreground, band-sensitivity and phase-correlation controls); `q3_q4_lag_advection.py` tests the advection model and rejects it (R² ≤ 0.10). A temporal-coherence *mask inside the matcher* is genuinely absent, but that is a much narrower gap than "the temporal domain is unused". |
| "the clear-sky day … was never analyzed for its disparity field" | **it was.** `experiments/w4/matches_roma_20250522.npz` holds the clear-day field; it gives 655 m against 2242 m on the cloudy day (R-30). What is *untested* is whether the field's gradient is Sun-locked, which is pre-registered below as Part B. |
| "the cameras are almost certainly RGB, but the pipeline likely treats them as monochrome" | **correct and genuinely untested.** Frames are RGB 1920×1920; every matcher path converts to grey (`analyze.py:218`, `matching/matchers.py:78`). No colour/spectral entry exists in `docs/results/negative-results.md`. **But** the colour response is not what a Rayleigh mask assumes — see §0.1. |
| "the raw data is a full vertical backscatter profile … parse the raw DOL-2 backscatter profiles" | **no profile exists in this dataset.** The log carries exactly four fields per 15 s slot — `H1`, `H2`, `L`, `Q`. The single backscatter scalar `L` is populated in **2 of 5,759** slots and **0** in the validation window (already tested and rejected: `docs/results/negative-results.md:40`). The manual confirms the instrument *measures* an optical-density profile, but no profile is exported into the delivered logs or archives. This is a data-acquisition task, not an analysis task, and is out of scope here. |

### 0.1 The colour premise does not hold as stated, and the mask is re-posed because of it

The supervisor's mask assumes Rayleigh sky is blue and Mie cloud is white, so a fixed
blue/red threshold separates them. Measured on the delivered data (mean Blue/Red at the
matched points, camera 1, pipeline preparation):

| frame | mean BGR | median B/R | note |
|---|---|---|---|
| 2025-05-22 08:00 (cloudless control) | [136, 86, 127] | **1.10** | sky is **magenta** (B > R > G), not blue |
| 2025-05-22 09:24 (cloudless control) | [143, 94, 135] | **1.10** | same cast |
| 2025-05-23 08:00 (broken cloud) | [142, 115, 96] | **1.66** | sky is genuinely blue (B > G > R) |
| 2025-05-23 09:22 (broken cloud) | [162, 133, 114] | **1.56** | blue sky with white clouds |

The cloudless control is *less* blue than the broken-cloud day. A fixed B/R threshold
calibrated on "blue sky" would therefore mask more of the cloudy frames than of the clear
day — it would encode the frame's exposure/white-balance state, not sky-versus-cloud.
**Consequence, fixed before measuring:** the mask may not use an absolute colour threshold.
It is defined per frame and relative to that frame's own colour distribution, and it is
reported as a **family of three rules** (§2.1) so that no single threshold can select the
outcome. The possibility that colour on this rig is not a usable sky/cloud separator is
itself a reportable result.

## 1. Part A — the spectral mask (supervisor proposal 4)

### 1.1 Hypothesis

**H_A.** In the high (broken) regime a substantial population of RoMa matches lies on
Rayleigh-scattered sky between cloud edges. Those matches do not obey solid-body stereo
geometry, and removing them removes the between-regime *shape* signature (median +17.5 %,
1–99 span ×2.2, skewness −84 %). If H_A holds, the anomaly is a matching artefact on sky
and the "inversion" is partly explained.

**H_A0 (null).** The shape signature is a property of the cloud match population and
survives removal of sky-like matches.

### 1.2 Data, period, config

- `experiments/w4/matches_roma_20250523.npz` — 386 frames, 08:00–10:13 UTC, RoMa
  (`grid_stride: 8`, `certainty_threshold: 0.0`), prepared byte-identically to the pipeline
  (`experiments/w4/dump_matches.py`: same affine warp, same 1.5° roll correction, same
  640×640 centre crop). Per frame it carries `uv` (camera-1 crop coordinates), `kp2`,
  `conf`, `stamps`.
- Camera-1 BGR is re-derived for each frame from the raw JPEG with the **same** warp and
  crop, and the colour is sampled at `uv` (3×3 mean). No matcher is re-run: the test is a
  re-analysis of the field the pipeline already saw.
- Config: `configs/paper_dlcp2026_roll.yaml` (affine `2025-05-22_affine_old`, roll 1.5°,
  crop 640). Ceilometer `Zve_Sci_250523.txt` is used **only** to split the regime, after the
  field exists (guardrail G1).
- Regime split, identical to W10: `ref < 2750 m` = low, `ref > 3500 m` = high, on 300 s bins.

### 1.3 Pre-registered metric

For the full field and for each mask rule:

- **sky fraction per regime** — the share of matches removed, low and high (direct test of H_A's premise);
- the **shape signature**, identical to W10's (`experiments/w10/w10_signal.py:stats_of`):
  per 300 s bin, median, mode, skewness, kurtosis, std, p10, p25, p75, p90, and the
  1–99 percentile span;
- the two primary scalars:
  - `median_shift_px` = median(high) − median(low);
  - `span_ratio` = span99(high) / span99(low), span99 = p99 − p1.

### 1.4 Mask rules (family, fixed before measuring)

Each rule is computed per frame from the colour sampled at the matched points:

- **M1 blue-dominance:** sky ⇔ `B − G > 0`.
- **M2 relative blue/red:** sky ⇔ `B/R > median_frame(B/R)`.
- **M3 Otsu:** sky ⇔ `B − G` above the Otsu threshold of that frame's match values
  (between-class variance maximised; no free parameter).

### 1.5 Null — count-matched random removal

For each rule and each frame, remove the same *fraction* of matches at random
(Bernoulli thinning at the frame's masked rate), recompute the signature, and repeat 200
times. The null band is the 2.5th–97.5th percentile of `median_shift_px` and `span_ratio`
under count-matched chance removal. A mask effect is only real if it moves the signature
outside that band.

### 1.6 Pre-registered outcome

- **SUPPORTED** if for at least one rule the masked `span_ratio` falls below the null 2.5th
  percentile **and** the masked `median_shift_px` falls below the null 2.5th percentile.
- **REFUTED** if under every rule the masked signature stays inside or above the null band.
- **INCONCLUSIVE / not testable on this data** if the per-frame sky fraction is < 2 %
  (nothing to remove) or if the three rules disagree in sign on the primary scalars.

The W8 injection-3 result is the prior: a sky-like population selected by *disparity* is
2.6–3.6 % and cannot move the median. A colour-selected population is a different set and is
what this test measures.

## 2. Part B — clear-day solar test of the static gradient (supervisor proposal 3)

### 2.1 Hypothesis

**H_B.** The residual static disparity field's dominant gradient is a Sun-locked
instrumental effect (lens-stress/polarisation, sensor thermal gradient, or veiling glare).
If H_B holds, the gradient's orientation in image coordinates tracks the Sun's image
azimuth, and Sun-relative coordinates explain the field better than image coordinates.

**H_B0 (null).** The gradient is fixed in image coordinates — the signature of the affine /
horizontal-scale error already identified (R-16, `docs/results/README.md:71`). Fixing the
instrument is not Sun-locked.

### 2.2 Data, period, config

- `experiments/w4/matches_roma_20250522.npz` — 244 frames, **08:00–09:26 UTC**, same
  preparation. Cloudless control.
- Sun ephemeris: `experiments/w1/sun_reference.py:sun_position` (validated to < 0.5° on this
  rig).
- Sun image position in the **warped, cropped** frame: ephemeris (zenith, azimuth) →
  image azimuth → raw devID1 position (principal point 960,960; equidistant radius
  `r = f·θ` with the cubic term inverted) → the shipped affine → crop offset (640) →
  principal point in the crop is `(374.1, 325.0)`, not the crop centre (this is the known
  54.34 px affine residual, `docs/results/negative-results.md:70`).

### 2.3 Pre-registered metric

- 15-minute blocks (≈5–6 over the window). Per block, the mean disparity field on a
  16×16 grid of the 640 crop (cells with ≥ 20 matches), fit `du = a·u + b·v + c` by least
  squares; gradient orientation `φ = atan2(b, a)`, magnitude `g = hypot(a, b)`.
- Sun image azimuth `ψ` at the block midpoint.
- **Primary:** circular correlation between `φ` and `ψ` across blocks; the circular standard
  deviation of `φ`; and the sweep of `ψ` across the window.
- **Secondary:** on the session-mean field, `R²` of the image-coordinate plane (A) against a
  model that adds Sun-relative terms (B): `du = a·u + b·v + c + d·cos(ψ) + e·sin(ψ)`
  evaluated on the pixel displacement from the principal point. Report `ΔR² = R²_B − R²_A`.

### 2.4 Pre-registered outcome and its power limit

- **SUPPORTED** if `ΔR² > 0.10` **and** the `φ`–`ψ` circular correlation exceeds the null
  97.5th percentile (null: `ψ` circularly shuffled across blocks).
- **REFUTED** if `ΔR² < 0.05` **and** the `φ`–`ψ` correlation is inside the null band
  **and** the circular std of `φ` is < 10° while `ψ` sweeps.
- **Power limit, stated before the result:** the window is 08:00–09:26 UTC, over which the
  Sun's image azimuth sweeps only ≈20°. A partial solar dependence of the gradient is
  therefore not detectable at this lever arm. A null here is **"not detectable at 20° of
  solar sweep"**, not "absent", and extending the window is the follow-up if the bounded test
  is suggestive.

## 3. What would falsify each part

| part | falsifier |
|---|---|
| A | the shape signature survives all three colour masks at the count-matched null band |
| B | the gradient is fixed in image coordinates (`circular std φ < 10°`) while the Sun's azimuth sweeps, and Sun-relative terms add `ΔR² < 0.05` |

Both outcomes are results and are recorded either way (G10). No correlation here uses the
ceilometer to build an estimate (G1), and no parameter is selected on the result (G3).

## Addendum — two corrections made during execution, and why they are not tuning

Both corrections were forced by the pre-registered design failing to reproduce a *published*
baseline, or by a logic error in the pre-registered decision rule. Neither was informed by the
direction of the new result, and both are recorded so a reader can check that.

### A1. Regime basis in Part A (300 s bins → per-frame)

The pre-registration fixed the regime split on 300 s bin medians, following W10's correlation
design. On execution that basis gave a **baseline span ratio of 0.71**, against the published
R-41 value of **2.21** (`low 37.04 px, high 81.74 px`). The cause is that transition bins
straddle the 2750/3500 m thresholds, diluting the heavy high-regime tail. Per-frame
nearest-reference assignment — the basis W4 and W8 used — reproduces R-41 exactly.
The experiment was re-run on the per-frame basis; the three mask rules, the count-matched
null, and the decision rule are unchanged. The baseline in `w11_spectral_mask.json` is
therefore the same field R-41 reports, which is what makes the mask test interpretable.

### A2. Sign of the Part B spatial test, and the axis statistic

The pre-registration wrote "SUPPORTED if `ΔR² > 0.10`" where `ΔR² = R²_free − R²_sun-forced`.
That is backwards. A Sun-locked field's free gradient already lies along the Sun's azimuth
(or its opposite), so forcing the direction costs nothing and `ΔR² ≈ 0`; a positive `ΔR²` is
evidence *against* Sun-locking. The corrected rule is in `w11_clear_sun.py`.

Related: a gradient direction and its opposite are the same axis, so the primary temporal
statistic is the **doubled-angle** (axis) correlation `corr(2φ, 2ψ)`, with `φ` measured
modulo 180° against `ψ`. Both the signed and the axis statistics are reported.

### A3. A physical caveat found on execution, stated before the Part B result is read

The clear-day disparity field is RoMa's *hallucination* on a textureless sky, not a
measurement: its per-match disparities run from −151 px to +357 px (median 31 px) while the
physical cloud signal at this geometry is ~10–20 px (and the cloudless null W5.1 quotes is
44.9 px). It is therefore a weak instrument reference, and Part B is reported with that
limit as well as the 29° solar sweep.
