# Response to the supervisor's second-round proposals

**Date:** 2026-10-16 · **Paper:** `paper/main.pdf` (branch `dev`, `b59d948`) ·
**New work:** `experiments/w28/` (Pivot 3), `experiments/w29/` (Pivot 2), `experiments/w30/`
(Pivot 4). Each was pre-registered before it ran, per guardrail G2.

The review's framing is right where it matters most: the pipeline reduces a rich
spatio-temporal-radiometric tensor to a 1D geometric scalar and scores it against a
footprint-mismatched point sensor, and the binding constraint is the sample size. Three of the
five stereo pivots are testable with the data already on disk and were run; two are audited against the record
and not run, because the record already decides their premise. Both out-of-domain proposals are
audited.

## Summary

| # | Proposal | Premise | Action | Outcome |
|---|---|---|---|---|
| 3 | Extend to the full daylight log | **True, and the cause is a script argument** | **ran W28** | `n_eff` **fell** as bins doubled; dynamics absent; level inversion large and `n_eff`-significant in the declared-window arm — §1 |
| 2 | Zenith streamline + lower-envelope reference | **Half-true** — the lower-envelope half is untested; the corridor half is new | **ran W29** | **REFUTED** on both arms; the corridor is real but tracks worse, and gap-shoot-through holds in 13 % of bins — §2 |
| 4 | 3D spherical rotation instead of the affine | **False** — the objective is blind to the term it targets | **ran W30** | **REFUTED** — §3 |
| 1 | Virtual baseline via temporal optical flow / ERA5 | **False** — the motion was measured and its use rejected | audited | §4 |
| 5 | Time-lagged cross-camera stereo | **False** — the model and the desync premise are refuted | audited | §5 |
| A | Physics-informed multimodal estimator | Open as a combination, but every input already has a null | audited | §6 |
| B | Pivot to zenith-hit / irradiance nowcasting | Open as a target, but its stated targets are contradicted | audited | §7 |

Two factual corrections that apply to several pivots at once are in §8.

---

## 1. Pivot 3 — the extended window

The proposal's reading of the paper is exact: *"The logged daylight window is longer, but this is
the analysed span"* (`paper/main.tex:164-165`). The reconnaissance then found the cause is not a
physical limit at all but **two arguments of the dump script**:
`experiments/w4/dump_matches.py:53-54` select `names[::stride][:limit]`, and
`400 × 2 × 10 s = 8000 s = 2.22 h` reproduces the dump's last stamp (`10-13-06`) exactly. The
image archive holds **359–360 devID1 frames in every hour of 2025-05-23** and the ceilometer log
holds valid `H1` in every hour of daylight.

**What ran.** The pre-registered window was 08:00–16:00 UTC (8 h) at stride 1. The dump was
interrupted at frame ~1950 by a co-tenant process taking 14 GiB of the shared GPU. The checkpoint
holds **1544 frames, 08:00:00–12:26:42 UTC = 4.42 h** — 2.0× the paper's basis — and that is what
was analysed. The dump sidecar marks it `partial: true`; the checkpoint is retained and a resume
job is parked. A CPU fallback was measured and rejected (52.7 s/pair, 19.5 h for the remainder).

**Nothing dynamic appeared, and the paper's power model is falsified.** The statistics are on
**disparity**, the reference is a **height**, so a **positive** `ρ` is the inversion.
`p_eff` = p at the effective sample size (the project's own rule, Addendum A2); Bonferroni
threshold 0.00227.

| statistic | 2.17 h (shipped) | **4.42 h (full)** | 3.42 h (09:00–12:26) |
|---|---|---|---|
| median `du`, level ρ | +0.542 | **+0.741** | **+0.791** |
| median `du`, p / p_eff | 0.0063 / 0.441 | 1.7e−9 / **0.0075** | 5.7e−9 / **0.0005** |
| mean `du`, level ρ | +0.308 | +0.541 | +0.614 |
| `n_eff` | 18.0 | **16.1** | **13.3** |
| `|ρ|_crit` | 0.468 | 0.496 | 0.546 |
| any dynamics statistic | none | none | none |
| verdict at `n_eff` | below the floor | below the floor | **INVERSION CONFIRMED (`median`)** |

Three findings matter:

1. **`n_eff` does not grow with duration.** The paper's §11 extrapolates `n_eff = 18` over 2.22 h
   to "~7.5 h". Measured, the longer window is *more* autocorrelated (lag-1 of the binned
   reference 0.14 → 0.50) and `n_eff` **falls**: 18.0 → 16.1 over 4.42 h, even as bins rise
   24 → 48. Duration is not the currency; independent excursions of the reference are.
2. **No dynamic signal appears in any arm.** No first-difference correlation reaches the
   Bonferroni threshold anywhere; the largest are the mode (+0.25, p = 0.09) and kurtosis
   (−0.27, p = 0.06), with no consistent sign. The extension did not find what the pivot hoped
   for.
3. **The level inversion is large, stable in sign, and significant once `n_eff` is accounted for**
   — `median` ρ = +0.791, p_eff = 0.0005 in the declared-window arm. The full arm misses the
   Bonferroni line (p_eff = 0.0075) while its effect size is 37 % larger than at 2.22 h. The
   effect is not marginal in magnitude; it is marginal in independent samples. Both arms are
   reported, and the pre-registered primary arm (full window) reads `below the floor`.

**The proposed solar-aureole mask is a no-op for this crop** (Addendum A1): measured, the Sun is
never inside the 640×640 central crop in 08:00–16:00 UTC; its minimum distance to the crop centre
is **442 px against a 320 px half-width**.

**Stride check.** On the intersection with the shipped 386 stamps the stride-1 basis reproduces
W10's median level correlation (+0.542 vs +0.542), so the stride-2 selection the whole W-series
rests on is not distorting the level result.

## 2. Pivot 2 — zenith streamline and the lower-envelope reference

**Both arms are refuted, and the corridor arm is refuted in a way the record had not anticipated:
the corridor is a real selection, but it tracks the reference *worse*.**

**Control.** The motion direction was measured independently in the *rectified* frame (phase
correlation between consecutive camera-1 crops, 60 pairs): **124.1°**. q2's raw-frame 213.3°
rotated by the affine's 89.92° gives **123.2°** — a 0.9° agreement, so the corridor is not
misplaced.

**The corridor is real, and it does not help.** The zenith corridor (40 px wide) shifts the
median `du` by **0.347 px** (p90 ≈ 1.05 px) against the pre-registered 0.2 px no-op line, so it
genuinely selects a different population. But every correlation moves *away* from the correct
sign:

| reference | whole field | corridor 20 px |
|---|---|---|
| median height ρ vs `median H1` | **−0.631** | −0.600 |
| median `du` ρ vs `median H1` | **+0.742** | +0.594 |
| median height ρ vs `p10 H1` | **−0.697** | −0.655 |
| median `du` ρ vs `p10 H1` | **+0.810** | +0.649 |

The pre-registered "CORRIDOR HELPS" rule (magnitude larger by ≥ 0.15) fails in every width and
reference; the reading is **CORRIDOR DOES NOT HELP**. The corridor sits on the axis of *least*
static leverage (R-16/R-45), not the axis of the signal.

**The lower envelope strengthens the inversion and destroys its own power.**

| reference rule | median height ρ | `n_eff` |
|---|---|---|
| median `H1` | −0.631 | 16.1 |
| p10 `H1` | **−0.697** | 8.2 |
| min `H1` | **−0.703** | 8.3 |

A running minimum is a monotone envelope, hence maximally autocorrelated: the arm that was meant
to remove the disagreement both enlarges it and collapses `n_eff` from 16.1 to 8.2. The
pre-registered rule required a **positive** height correlation; the measured sign is the opposite.
**Not supported.**

**Gap-shoot-through is present in 13 % of divergent bins.** In the 23 bins where the reference
median exceeds 3500 m while the stereo is below 3000 m, the reference's own **p10 is 3717 m** — it
is high too — and only **13 %** have a lower deck (<2750 m) in the reference at all. So the
divergence is not the point sensor missing a low cloud the stereo sees; the two instruments are
reporting **different physical layers**, exactly as **R-55** (H1 alternates between 2410 m and
3880 m) and **R-70** (no 3.9 km population in the camera's field) already found. The one part of
the pivot with a concrete physical prediction is falsified on its own numbers.

**A correction to the 2026-10-15 response.** That response judged the corridor pre-empted by
R-25/R-65 ("fixed grid", "mean `u` differs by 0.02 px"). That was too strong: those results
concern sampling bias of the *whole field* and do not prevent a spatial subset from being
selected — the measured 0.35 px shift shows it is. The measured statement, which the earlier
audit could not make, is that the subset is real but **not better**.

## 3. Pivot 4 — the spherical fit is blind to the static field

The proposal claims that fitting `R(α,β,γ)` and `φ_B` to the 3D epipolar residual *"will
simultaneously eliminate the linear u-gradient (66 % of static variance) and the +1.69 px
vertical disparity offset."* **It cannot, by construction, and the measurement shows why.**

**No model beats the shipped geometry out of sample.** Held-out RMS epipolar residual, models
fitted on one half/regime and scored on the other (`experiments/w30/w30_spherical_fit.py`):

| split | M0 shipped | M1 rotation | M2 scale |
|---|---|---|---|
| temporal first→second | **0.1624 m** | 0.2065 (−27 %) | 0.1786 (−10 %) |
| temporal second→first | **0.7151 m** | 0.7121 (+0.4 %) | 0.7023 (+1.8 %) |
| regime low→high | **0.4362 m** | 0.4917 (−13 %) | 0.4682 (−7 %) |
| regime high→low | **0.9356 m** | 1.1410 (−22 %) | 0.9678 (−3 %) |

Three of four splits are worse under every fitted model; the fourth is inside the fit's noise.
The bootstrap rotation components and the scale all cover their shipped values.

**The objective is blind to the parameter that carries the field.** One-sided perturbations of a
baseline RMS of 0.51155 m (`w30_sensitivity.json`):

| perturbation | RMS | Δ |
|---|---|---|
| yaw 0.008 rad = **5.2 px** | 0.51108 m | **−0.09 %** |
| horizontal scale 1.006 = R-16's measured term | 0.51136 m | **−0.04 %** |
| pitch 0.008 rad | 0.66452 m | **+29.9 %** |
| baseline azimuth 0.5 rad | 0.60384 m | +18.0 % |

A yaw that shifts `u` by 5.2 px — eight times the 0.6 px regime step the paper is about —
moves the epipolar residual by 0.09 %. Moving `d2` horizontally moves it nearly within the
epipolar plane, and `b·(d1 × d2)` measures only the out-of-plane miss. **The linear-in-`u` term
is a horizontal rectification/scale term, so the objective cannot see it, identify it or remove
it** — whatever it converges to. The within-frame linear-in-`u` content of the shipped residual
is 3–10 % of its variance, against the 66 % that gradient carries in the static *disparity*
field (R-45); the proposal conflates the two.

This sharpens **R-16/R-45** (the static field is a horizontal scale) and the project's own
declaration that the essential-matrix pose is *"not well-posed"*
(`docs/plan/research-workplan.md:1377`). It also agrees with **R-69**: the `dv` regime step is a
matcher offset, and a rotation fitted on pooled data does not transfer across regimes.

**Limit.** The fit is on the shipped 386-frame dump. The blindness is a property of the
coplanarity residual and does not depend on the window, but parameter stability over the full 8 h
is untested here.

## 4. Pivot 1 — virtual baseline via temporal flow, and ERA5 (audited, not run)

**The temporal domain is not unused, and its use as a lag/height estimator is already refuted.**

- The motion is measured to publication standard: median image displacement 10.37 px, cloud speed
  **3.27 m/s** (p10 2.02, p90 6.03), direction **213.3° ± 9.0°**, with three controls — the static
  foreground gives (−1, −1) px, the result is invariant across four filter bands, and an
  independent phase-correlation estimator agrees in magnitude
  (`docs/plan/temporal-alignment.md:115-139`).
- Using it as a fixed-baseline/advection estimator **fails**: R² = 0.099 (filtered) / 0.018
  (raw), p = 0.18 / 0.71, and the fitted lag swings 168.5 s under a 2 px calibration change
  (`docs/plan/temporal-alignment.md:175-206`).
- The cross-camera version of the same idea is **R-31**: ρ(speed, dv) = +0.002 (p = 0.97) against
  ρ(regime, dv) = +0.447, and the exposure offset that would be needed is **18.14 s** against an
  archive maximum of 5 s.
- Calibrating wind against the low-regime stereo height rests on an agreement (111 m, **R-29**)
  whose within-regime correlation is still **−0.473**.

**The lat/lon inversion is moot and its premise is contradicted.** The proposal says to invert the
solar ephemeris to recover the site coordinates. No such fit exists anywhere in the repository:
the ephemeris **assumes** the coordinates, hardcoded with no provenance source at
`experiments/w1/sun_reference.py:38` (`SITE_LAT, SITE_LON = 55.70, 36.80`), while three documents
assert the opposite — `docs/results/README.md:105`, `docs/plan/temporal-alignment.md:168,256-258`
and `docs/plan/research-workplan.md:681` all state that **no site coordinates exist** for the
session. Which is authoritative cannot be decided from the repository, and the forward ephemeris
is already validated to <0.5° over 14 h (**R-12**).

**ERA5 is the one genuinely useful half, and it is a data-acquisition task.** It would supply an
independent wind profile and break the wind–height ambiguity that Pivot 1's self-contained
variant cannot. But there is no download code, no credential path, no stated product or level,
and — the binding point — the coordinates whose provenance is in conflict. Internet access exists
for this project (spec `internet-access`), so this is feasible; it is not a result that can be
produced by analysis, and it cannot create a dynamic signal that the extended session shows to be
below its floor (§1).

**Verdict: (b). The measurement exists; the inference it is used for is refuted; the new element
is gated on a provenance conflict the proposal assumes away.**

## 5. Pivot 5 — time-lagged cross-camera stereo (audited, not run)

No such code exists: every devID2 read is at the same stamp (`experiments/w4/dump_matches.py:72`,
`w4_desync.py:80`, `w4_gate4.py:73`). More decisively, the model it rests on is the one already
rejected:

- `B_eff = B − v_wind·Δt` **is** the fixed-baseline advection model whose fit gives R² ≤ 0.10 at
  p = 0.18 (`docs/plan/temporal-alignment.md:183-186`).
- The desync premise is **R-31**: the cameras are synchronised to 0 s (median 0, p90 0, maximum
  5 s; 95 % of pairs share a stamp) against the 18.14 s the hypothesis requires.
- A global baseline-like geometry term is excluded by **R-54** (the Δv–du coupling is strongly
  position-dependent and session-half unstable, r = −0.105) and **R-69** (the `dv` step is a
  matcher offset at matched disparity).

The honest reading is not that the construction is absurd — at 3.27 m/s a ±10 s lag changes the
effective baseline by ±33 m against B = 45 m, a 37 % change on the baseline-projected component —
but that it is a **more sensitive way to re-measure a relation that has already failed**, and the
sign structure it needs is already measured against it (R-68: the jump flips sign with the
transition direction, J_LH +0.806 vs J_HL −0.408).

**Verdict: (b). Construction untested; model and premise refuted.**

## 6. Out-of-domain A — the multimodal estimator (audited, not run)

Untested **as a joint model**: the repository contains no Ridge/RandomForest/Lasso of any kind,
and the closest relative — the cross-validated correction search — is negative (**R-46**: six
correction families × three estimators leave the dynamics ρ in [−0.166, +0.168] with no
consistent sign).

But every proposed input already carries a null or a refutation in this repository:

| proposed feature | existing result |
|---|---|
| optical-flow speed ‖ω‖ | **R-31**: ρ(speed, dv) = +0.002 (p = 0.97) |
| FFT texture scale | **R-56**: within-regime correlations nil (−0.009, +0.074), partial +0.022 |
| spectral R/B and colour | **R-50**: the tail signature survives every colour mask; and the colour premise itself fails — the *cloudless* day is magenta (B/R 1.10) and the cloudy day blue (1.66) |
| disparity quantiles | **R-65**: the regime change is a near-rigid location shift, shape component 0.204 px RMS |

The CV harness is reusable and estimator-agnostic (`src/clouds/validation/provenance.py:83`,
called at `experiments/w9/w9_cv.py:269-280`), so the proposal is implementable. It is not
logically refuted — features that are individually nil can still combine — but its prior is low,
and **it should not be attempted before §1 settles whether the target variation is above the
detection floor at all**: with `n_eff = 18`, no model of any capacity can be validated.

**Verdict: (b). Implementable, low prior, and gated on §1.**

## 7. Out-of-domain B — pivot the target to nowcasting (audited, not run)

The proposal's own targets are contradicted by this project's measurements:

- *"ceiling drops"* is a **reporting-state switch**: the DOL-2's `H1` alternates 44 times between
  a 2410 m and a 3880 m layer across 12:00–17:00 MSK (**R-55**), and the estimator does not switch
  layers — the reference does (**R-71**).
- *"the 2 km field"* does not contain the reference's high cloud: **R-70** finds no 3.9 km
  population in the high regime, which is unimodal at ≈2.1 km.
- Dynamics are below the floor (paper §11; **R-49**).
- There is **no 2025 irradiance instrument** — the auxiliary meteorology covers 2023–2024 only
  (`docs/plan/research-workplan.md:531`) — and no arrival/ramp code exists.

The one defensible reframing is the one the record already supports: the instrument separates
clear from cloud at KS p = 0.000 (**R-30**), and the *zenith-arrival* question is exactly what the
W29 corridor arm and the W28 extension start to address. A forecast product would need a 2025
co-located irradiance or cloud-fraction target that does not exist; this is again
data acquisition, not analysis.

**Verdict: (c). Untested as a forecast; its stated targets rest on premises the record
contradicts.**

## 8. Two corrections that apply across the pivots

**(a) The affine is frozen, not estimated per pair.** The review and the paper's §2 both say the
pair is rectified with *"an affine estimated from the images themselves"*. That wording is loose
and was already flagged in the 2026-10-15 response: the matrix is a fixed 2×3 calibration record
read once from the registry (`src/clouds/pipeline/analyze.py:176`) and applied identically to
every frame (`:215`). No `estimateAffine` call exists in `src/`. The proposed per-pair warp
annihilation cannot occur.

**(b) The `n = 27` bins and the 5 h figure.** The paper's detection-floor table states *"27 bins
of 300 s = 2.25 h"* (`paper/main.tex:872`), matching the nominal 386-frame span; the current
artefact scores **24** bins after the provenance-corrected binning (`w10_signal.json`
`n_bins = 24`, `n_eff = 18.05`, and `|ρ|_crit = 0.468` against the paper's 0.466). The paper's
Figure 3 is the 5 h configured window (`docs/report/comparison.json`, 20 windows), while the
scored anomaly series is the 2.22 h of raw matches. The two spans are not the same, which is
itself part of why §1 matters: the extension brings the figure and the scored series into one window.

## 9. What would move the needle now, ranked

1. **The extended window (§1, started here)** — still the right first move, but for a different
   reason than the paper gives. Duration did not raise `n_eff`; a **longer, less monotonically
   trending reference excursion** is what would. The 8 h dump should be finished from the
   retained checkpoint and the analysis re-run deliberately (never re-run silently against a
   changed dump), and any future session should be chosen for reference variability (regime
   changes), not length.
2. **Resolve the coordinate-provenance conflict** (`sun_reference.py:38` vs three documents that
   deny coordinates exist). This is a one-line question to the instrument owner, and it unblocks
   ERA5, the Dolgoprudny sounding, and Pivot 1's independent wind — the only external check on
   cloud motion and layer identity the paper lists as missing.
3. **A footprint-matched reference** (scanning lidar or radar) — unchanged from the 2026-10-15
   ranking; no analysis on this dataset substitutes for it.
4. **The multimodal estimator (§6)** — worth one pre-registered run once §1 reports, with the
   harness above and the feature priors as its baseline.

## Artefacts

| item | file | reproduce |
|---|---|---|
| W28 pre-registration (+ A1, A2) | [`experiments/w28/PREREGISTRATION.md`](../../experiments/w28/PREREGISTRATION.md) | — |
| W28 dump (partial: 4.42 h of 8 h) | `experiments/w28/matches_roma_full_20250523.npz` | `python experiments/w28/w28_dump_full.py`, then `python experiments/w28/w28_finalize_ckpt.py` |
| W28 detection floor | `experiments/w28/w28_detection_floor.json` | `python experiments/w28/w28_detection_floor.py` |
| W29 pre-registration | [`experiments/w29/PREREGISTRATION.md`](../../experiments/w29/PREREGISTRATION.md) | — |
| W29 corridor + envelope | `experiments/w29/w29_corridor_envelope.json` | `python experiments/w29/w29_corridor_envelope.py` |
| W30 pre-registration (+ A1) | [`experiments/w30/PREREGISTRATION.md`](../../experiments/w30/PREREGISTRATION.md) | — |
| W30 spherical fit | `experiments/w30/w30_spherical_fit.json` | `python experiments/w30/w30_spherical_fit.py` |
| W30 sensitivity | `experiments/w30/w30_sensitivity.json` | `python experiments/w30/w30_sensitivity.py` |
| W28/W29/W30 results | `experiments/w28/W28_RESULT.md`, `experiments/w29/W29_RESULT.md`, `experiments/w30/W30_RESULT.md` | — |
| figures | `docs/report/w28_detection_floor.png`, `w29_corridor_envelope.png`, `w30_spherical_fit.png` | written by the scripts |
