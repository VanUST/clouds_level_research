# Response to the supervisor's five proposals

**Date:** 2026-10-15 · **Paper:** `paper/main.pdf` (branch `dev`, `b59d948`) ·
**New work:** `experiments/w11/` (pre-registered; see `experiments/w11/PREREGISTRATION.md`)

The review's five proposals were each checked against the repository, the measurement data
and the project's own negative-results record before anything was run. **Three of the five
rest on premises the repository contradicts**; the other two are genuinely testable and were
pre-registered and run. This document records the verdicts and the new measurements. Nothing
here uses the ceilometer to produce an estimate (G1), and no threshold was chosen after
seeing a result (G3).

## Summary

| # | Proposal | Premise | Action taken | Outcome |
|---|---|---|---|---|
| 1 | Epipolar rectification trap | **False** — the affine is a frozen calibration matrix, not per-pair | audited | mechanism impossible; the renderer disproves it independently |
| 2 | Spatio-temporal coherence on the 10 s cadence | **Mostly false** — the cadence was used; motion was measured and advection rejected | audited | a temporal *mask* is the only narrow gap; prior evidence is against it |
| 3 | Clear-sky control vs solar ephemeris | **Half-wrong** — the field exists; the solar regression was untested | **ran it** (W11-B) | INCONCLUSIVE: suggestive co-variation at 9° axis offset, p = 0.13 over a 29° sweep, collinear with time |
| 4 | Spectral (Rayleigh) masking | **Correct** — RGB is discarded | **ran it** (W11-A) | REFUTED for the tail-growth signature; the colour premise itself does not hold |
| 5 | Raw DOL-2 backscatter profiles | **False** — no profile exists in the data | audited | not runnable without a new instrument export |

---

## 1. "The epipolar rectification trap" — refuted by construction

> *"If the affine transform is estimated from the images containing the clouds, the feature
> matching will lock onto the clouds, and the rectification will warp the images to align
> them. This effectively subtracts the true parallax."*

**The affine is not estimated from the images at run time.** It is a fixed 2×3 calibration
matrix read once from the registry at [`analyze.py:176`](../../src/clouds/pipeline/analyze.py#L176)
and applied identically to every frame at [`analyze.py:215`](../../src/clouds/pipeline/analyze.py#L215).
No `estimateAffine` call exists anywhere in `src/`. The matrix was derived from imagery
*once* — Sun position plus RANSAC, on 2025-05-22 — and then frozen
([`2025-05-22_affine_old.json`](../../configs/calib/2025-05-22_affine_old.json)). A constant
matrix cannot track the clouds frame to frame, so the described annihilation cannot occur.

The paper's sentence "rectifies the pair with an affine estimated from the images themselves"
is loose wording; it describes how the matrix was *calibrated*, not that it is re-estimated
per pair. That is worth fixing in the text.

**Independent disproof.** The synthetic renderer warps camera 1 with *this same affine* and
recovers a known cloud height with ρ(true, recovered) = +1.000 and a median absolute error of
0.072 px (paper §5, Table 4). An affine that subtracted the true parallax would fail its own
gate. The instrument's front end is validated by construction, and the affine is part of it.

**What is fair in the proposal.** The affine is worth auditing — but the repo has already done
much of it, and the answer is not the one proposed:

- The affine carries a **54.34 px residual** at the principal point, and the "triangulate
  about the crop centre" variant of this idea was **tested and rejected on measurement**: the
  proposed correction makes the static field *worse*
  ([`negative-results.md:70`](../../docs/results/negative-results.md#L70)).
- The residual static field's dominant term is a **+16.6 % horizontal scale error**
  (linear-in-u, 41.9–66 % of its variance) — see
  [`results/README.md:75`](../../docs/results/README.md#L75) and
  [`research-workplan.md`](../../docs/plan/research-workplan.md#L1130). That, not a
  parallax-subtracting warp, is the lived defect.

---

## 2. "The unused 10 s cadence" — the cadence was used

> *"the authors treated frames as independent spatial pairs. Clouds move. By utilizing
> Temporal Parallax (Structure from Motion), we can track features over time."*

The cadence was used, and thoroughly:

- [`q2_cloud_motion.py`](../../experiments/temporal_alignment/q2_cloud_motion.py) measures
  motion between consecutive frames on the sky disc: median image displacement **10.37 px**,
  cloud speed **3.27 m/s** (p10 2.02, p90 6.03), image-frame direction 213.3° ± 9.0°, with
  three controls — the static foreground gives (−1, −1) px, the result is invariant to the
  filter band (3.23–3.26 m/s across four kernels), and an independent phase-correlation
  estimator agrees in magnitude.
- [`q3_q4_lag_advection.py`](../../experiments/temporal_alignment/q3_q4_lag_advection.py)
  then tests the advection lag and it **fails**: a fixed-baseline model explains R² ≤ 0.10
  (p = 0.18), the shift sequence is random against a smooth wind, and it moves 168 s on
  average under a 2 px calibration change. See
  [`temporal-alignment.md`](../../docs/plan/temporal-alignment.md) §2–4.

So the proposal's premise — that the temporal domain is unused — is wrong, and its main
predicted payoff (a wind-speed measurement immune to calibration) has already been obtained
and then used to *reject* the advection explanation.

**What survives.** A temporal-coherence *mask inside the matcher* is genuinely absent
(`matching/filters.py` has no temporal term). But the paper's refutation #2 already showed the
field is *more* coherent in the high regime, not less, which removes the stated reason to
expect the mask to help. The suggested RAFT/DeepFlow upgrade would refine a flow field that is
already measured; it would not change the advection conclusion.

---

## 3. "Clear-sky polarisation/thermal map" — tested (W11-B)

> *"The clear-sky day was used only to reject hallucinating matchers. It was never analyzed
> for its disparity field."*

Half right, and the half that is wrong matters. The clear-day field **was** computed
([`matches_roma_20250522.npz`](../../experiments/w4/matches_roma_20250522.npz); 655 m against
2242 m on the cloudy day, R-30). The narrow untested part — *is the static gradient
Sun-locked?* — was pre-registered and run.

**Result (6 blocks of 15 min, 08:00–09:26 UTC, 244 frames):**

| quantity | value |
|---|---|
| block-mean field planarity | median free-plane R² = **0.653** |
| gradient axis vs Sun's image azimuth | median difference **8.9°** |
| axis correlation corr(2φ, 2ψ) | **+0.696**, null 95 % = 0.872, **p = 0.131** |
| Sun image-azimuth sweep | **29.0°** over the window |
| time collinearity | ρ(block, ψ) = **−1.00** |
| gradient magnitude | 0.18–0.40 px px⁻¹ |

**Verdict: suggestive, NOT significant, and confounded.** The gap is that the gradient axis
sits ~9° from the Sun's azimuth and co-varies with it, but over six monotonic blocks in 1.4 h
the Sun's azimuth is *perfectly* collinear with time, so a slow instrument drift and a solar
dependence are not separable. The solar sweep is also only 29°.

**A caveat the proposal did not anticipate, found on execution.** The clear-day disparity
field is a *hallucination*, not a measurement: its 1st–99th percentile range is
**−151 px to +357 px (median 31 px)** while the physical cloud signal at this geometry is
~10–20 px and the cloudless null is 44.9 px (W5.1). RoMa is inventing a dense field on a
textureless sky (which is exactly why DIS optical flow and StereoSGBM were rejected for doing
the same). The gradient of that field is therefore a weak proxy for an *instrument* artifact.

**What would make this decisive:** extend the clear-day dump to 08:00–12:00 UTC. That breaks
the time collinearity and raises the solar sweep to roughly 90°, at which point the hypothesis
is falsifiable rather than merely suggestive.

---

## 4. "Spectral masking" — tested (W11-A), refuted for the signature

> *"Masking out high Blue/Red ratio pixels would force the matcher to only compute disparity
> on Mie-scattering cloud droplets."*

The premise that the pipeline discards colour is **correct**: frames are RGB 1920×1920, and
every matcher path converts to grey
([`analyze.py:218`](../../src/clouds/pipeline/analyze.py#L218),
[`matchers.py:78`](../../src/clouds/matching/matchers.py#L78)). No colour mask exists in the
negative-results record.

**Two problems, both measured.**

**(a) The colour premise does not hold on this rig.** A fixed Rayleigh threshold assumes
blue sky and white cloud. Measured, the *cloudless control* is magenta
(mean BGR [136, 86, 127], median B/R = **1.10**) while the *broken-cloud day* is genuinely
blue ([142, 115, 96], median B/R = **1.66**; the frames are in
[`w11_colour_basis.png`](../../docs/report/w11_colour_basis.png)). The clear day is *less* blue
than the cloudy day, so an absolute threshold would encode exposure/white balance, not
sky-versus-cloud. The mask was therefore re-posed as a family of three per-frame relative
rules and scored against a **count-matched random-removal null** (200 draws), fixed in the
pre-registration.

**(b) The tail growth survives every mask.** Baseline on the same dump reproduces R-41 exactly
(span 37.04 → 81.74 px, ×2.21; median shift +1.80 px). Under all three rules:

| rule | removed | median shift (null) | span ratio (null) | outcome |
|---|---|---|---|---|
| M1 `B − G > 0` | 92.8 % | +1.756 (+2.384…+2.425) | **2.235** (1.512…1.667) | span persists |
| M2 `B/R >` frame median | 50.0 % | +2.013 (+1.792…+1.804) | **2.662** (2.185…2.235) | span persists |
| M3 Otsu on `B − G` | 45.3 % | +1.435 (+1.874…+1.883) | **2.478** (1.333…1.371) | span persists |

**The reshape signature — the ×2.2 tail growth that is the anomaly's most diagnostic feature
— is not removed by any colour mask; it sits at or above the count-matched null in every
case.** The mechanism is refuted for the signature.

Two further diagnostics explain the partial median-shift reductions: the matches the colour
rules remove carry **near-zero RoMa certainty** (median 0.005 / 0.001 / 0.002 against
0.403 / 0.107 / 0.117 for those kept), and the M3 mask removes a **regime-dependent** share
(36 % low vs 57.5 % high). So the median reduction is confounded with low-certainty removal
(already refuted as the cause, refutation #1) and with subsampling that differs by regime. The
removed population is also not the infinity sky: its median disparity is 12–14 px, against
the 44.9 px cloudless null.

This is consistent with the earlier W8 injection-3 result, which selected the sky population
by *disparity* and found it 2.6–3.6 % and unable to move the median
([`W8_INJECTION3_TEST.md`](../../experiments/w8/W8_INJECTION3_TEST.md)). The colour-selected
population is a different set, and it too fails to carry the signature.

---

## 5. "Lidar backscatter profiling" — not runnable on this dataset

> *"the raw data is a full vertical backscatter profile … parse the raw DOL-2 backscatter
> profiles to identify all aerosol and cloud layers."*

The delivered DOL-2 logs carry exactly four fields per 15 s slot — `H1`, `H2`, `L`, `Q`.
There is **no vertical profile**. The single backscatter scalar `L` is populated in
**2 of 5,759** slots and **0** in the validation window — already tested and rejected
([`negative-results.md:40`](../../docs/results/negative-results.md#L40)). The instrument
manual confirms the DOL-2 *measures* an atmospheric optical-density profile, but no profile
is exported into the logs or the archives (`Zve_Sci_25.zip`, `Звенигород.zip` contain the same
`H1/H2/L/Q` text). This proposal needs a **new raw export from the site**; it is a
data-acquisition task, not an analysis task, and it should be raised as a request to the
instrument owner rather than run against what exists.

The constructive part of the idea — that the stereo camera may be tracking a valid lower
layer the ceilometer's algorithm ignored — is genuinely open, and it is already on the
project's list (research-workplan M2 and R1). It simply cannot be tested with the current
export.

---

## What the review did not propose, and what would actually move the needle

The paper's own boundary statement is that the experiment is **sample-limited**: n_eff = 18,
a critical |ρ| of 0.466, and ~7.5 h of binned data for a decisive test. None of the five
proposals changes that. Ranked by expected reduction of the dominant unexplained error (the
~1000–1400 m within-frame scatter), the cheapest real moves are:

1. **Extend the session** to the ~7.5 h that makes ρ = 0.37 detectable — the only move
   here that converts "below the detection floor" into a detection or a genuine absence.
2. **A footprint-matched reference** (co-located radar or scanning lidar) to remove the 200:1
   sampling mismatch that makes a level comparison between a point column and a 2 km area
   hard to interpret at all.
3. **Finish the affine/scale diagnosis** already flagged as the project's gating measurement:
   separate the three candidate causes of the +16.6 % scale term — wrong principal point,
   differing focal lengths, or a cloud-occupancy confound — which
   [`research-workplan.md`](../../docs/plan/research-workplan.md#L1130) names as distinguishable.
4. **Then** the solar test at a 90° sweep, which is cheap once the clear-day dump is extended.

## Artefacts for this response

| item | file | reproduce |
|---|---|---|
| W11 pre-registration + addendum | [`experiments/w11/PREREGISTRATION.md`](../../experiments/w11/PREREGISTRATION.md) | — |
| spectral-mask experiment | [`w11_spectral_mask.py`](../../experiments/w11/w11_spectral_mask.py) | `python experiments/w11/w11_spectral_mask.py` |
| spectral-mask result | [`w11_spectral_mask.json`](../../experiments/w11/w11_spectral_mask.json) | — |
| clear-day solar experiment | [`w11_clear_sun.py`](../../experiments/w11/w11_clear_sun.py) | `python experiments/w11/w11_clear_sun.py` |
| clear-day solar result | [`w11_clear_sun.json`](../../experiments/w11/w11_clear_sun.json) | — |
| colour-basis diagnostic | [`w11_colour_basis.py`](../../experiments/w11/w11_colour_basis.py) | `python experiments/w11/w11_colour_basis.py` |
| figures | `docs/report/w11_spectral_mask.png`, `docs/report/w11_clear_sun.png`, `docs/report/w11_colour_basis.png` | written by the scripts |
