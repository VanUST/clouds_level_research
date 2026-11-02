# W33 result — synthetically removing the static u-gradient flattens the field and leaves the inversion untouched

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md) (+ Addendum A1). Reproduce:
`python experiments/w33/w33_synthetic_calibration.py` and
`python experiments/w33/w33_validate_matcher.py`.

## 1. Verdict

**NULL.** A horizontal scale of **k\* = −8.382 × 10⁻³ (−0.838 %)** applied to camera 1's rectified
frame nulls the measured static linear `u`-gradient: the fitted ramp goes from **4.796 px to
0.0005 px** across the crop. It also flattens the height field, from a **714 m edge-to-edge tilt**
to **17 m**, while moving the scalar level by only **−13 m** out of fold (**−10 m** in the full-session profile).

It does **not** change the retrieval's failure mode. The level inversion is still there, and
slightly stronger: out of sample, the 300 s-binned median-disparity correlation with DOL-2 `H1`
is **ρ = +0.673** (baseline **+0.663**, Δ **+0.010**; p_eff **0.0011** against the baseline's
0.0019). No dynamic signal appears (ρ_dyn **+0.243**, p_eff **0.30**). The low-regime level moves
by **−0.3 m** (2235.5 → 2235.2 m; bias against the reference −184.5 → −184.8 m); the high-regime
level moves by **−5.9 m** and remains **1910 m** below the reference's high layer.

The gradient is a **static β term**. The inversion is a **temporal α term** — a **+2.04 px** shift
of the whole disparity distribution between regimes — and a static calibration change cannot
remove it.

## 2. The calibration that nulls the gradient

The static field is fitted from image coordinates only (G1): per frame the median disparity is
removed, the frame-demeaned matches are pooled into 20 px cells, and the cell medians are regressed
on `(u − 320)` and `(v − 320)`.

| quantity | value |
|---|---|
| static `u` slope `b_u` | **+7.494 × 10⁻³** (a **4.796 px** ramp over 640 px) |
| static `v` slope of `du` | −7.690 × 10⁻⁴ (−0.492 px) |
| `du` linear-model R² | 0.394 |
| one-step scale `k1 = −b_u` | −7.494 × 10⁻³ |
| **fixed-point scale `k\*`** | **−8.382 × 10⁻³ (−0.838 %)** |
| post-correction `u` span | **+0.0005 px** |
| residual static `sd` | 2.216 → **2.071 px** |

The one-step fit leaves 0.55 px because the frame demeaning is applied after the correction and the
corrected coordinates change the cell assignment. The operational scale is the fixed point
`k ← k − b_res(k)` (Addendum A1), which converges in three iterations. The full-frame matrix is
`M' = A·M` with `A` a horizontal scale about `x = 960`; it is written to
[`w33_calibration_u_null.json`](w33_calibration_u_null.json):

```
[[ 0.00140888, -0.99161714, 1964.24812],
 [ 0.99999899,  0.00142079,    3.67086]]
```

**The magnitude is within the calibration uncertainty.** The measured focal constant is
654 ± 11 px rad⁻¹ (1.7 %); the nulling scale is 0.84 %. The data therefore cannot say whether the
shipped calibration or the nulled one is closer to the truth — the synthetic test bounds the
*consequence* of the hypothesis, not its provenance.

### End-to-end validation: the analytic transform is faithful

The main analysis applies `A` to the stored matches. `w33_validate_matcher.py` re-rectifies **140
frames** with `M'`, re-runs RoMa, and re-fits the static field:

| quantity | shipped `M` | `M'` (u-null) |
|---|---|---|
| static `u` slope | 0.007407 px/px | **0.000228 px/px** (3.1 % of baseline) |
| static span across crop | 4.740 px | **0.146 px** |
| level ρ (140-frame subset) | 0.5653 | **0.5733** (Δ +0.008) |
| median `du` | 14.571 px | 14.730 px (Δ +0.160 px) |

Both pre-registered validation criteria pass: the corrected slope is below 0.0015 px/px, and the
subset level ρ is within 0.10 of the subset baseline. The re-rectified per-frame median shift is
larger than the analytic one (+0.160 px against +0.074 px) and more variable (std 0.62 px against
0.35 px), because re-warping changes which pixels the matcher samples. That is the precision of the
proxy, not a change of sign: the level correlation moved by +0.008 under the real re-rectification.

## 3. What the correction does to the field

The linear term is removed exactly, but the static map does not disappear. The baseline `u`-profile
is a tilt plus a sharp **non-linear left-edge feature**: −5.6 px at `u = 0`, then −0.6 px across the
middle, rising to +2.2 px at `u = 640`. After correction the middle is flat (≈0) but the left edge
is still −4.8 px. The linear model's R² falls **0.394 → 0.004**, as it must, while the static
**sd** falls only **2.216 → 2.071 px (−6.5 %)** because the residual variance is that edge, not the
ramp. A single global scale cannot remove a non-linear static feature.

The height field shows the same split. From the fitted profile, exact triangulation:

| `u` (px) | 0 | 160 | 320 | 480 | 640 |
|---|---|---|---|---|---|
| shipped height (m) | 2485 | 2185 | 2011 | 1854 | 1771 |
| u-null height (m) | 2069 | 1996 | 2001 | 1995 | 2052 |

The **edge-to-edge tilt** is **714 m → 17 m**. The **centre level** is **2011 → 2001 m (−10 m)**.
This is the whole effect in one line: the correction redistributes height across the image without
moving the level.

## 4. What the correction does to the retrieval

Primary endpoint is the **out-of-fold** correction: five contiguous time folds, 300 s embargo, the
scale for each frame fitted on the other four folds. The baseline reproduces R-72 exactly (85 bins,
`n_eff = 28.5`, ρ = +0.663, p_eff = 0.0019).

| variant | level ρ | p_eff | dyn ρ | p_eff | median `du` | median H | low-regime H | high-regime H | shift (px) |
|---|---|---|---|---|---|---|---|---|---|
| baseline (shipped) | **+0.663** | 0.0019 | +0.240 | 0.32 | 14.632 | 2011 | 2235.5 | 1935.5 | +2.040 |
| **u-null, out of fold (primary)** | **+0.673** | **0.0011** | +0.243 | 0.30 | 14.727 | 1998 | 2235.2 | 1929.6 | +2.085 |
| full affine (also nulls `v`) | +0.677 | 0.0010 | +0.236 | 0.31 | 14.721 | 1999 | 2233.5 | 1930.4 | +2.069 |
| anti (gradient doubled) | +0.642 | 0.0022 | +0.176 | 0.46 | 14.523 | 2026 | 2256.6 | 1956.1 | +2.003 |
| over-correct (2 k\*) | +0.650 | 0.0010 | +0.250 | 0.26 | 14.498 | 2028 | 2257.1 | 1966.5 | +1.926 |
| offset only (placebo) | +0.663 | 0.0019 | +0.240 | 0.32 | 14.682 | 2005 | 2227.1 | 1929.2 | +2.041 |

Row 2 is the **primary out-of-fold endpoint** (each frame corrected by a scale fitted on the other
four folds). Rows 3–6 are **in-sample sensitivity variants** (full-session fit); their level
correlations are for mechanism, not the primary test.

Read the table in three ways:

1. **The primary endpoint passes the pre-registered null rule.** `|Δρ| = 0.010 < 0.10`, the sign
   stays positive, and p_eff < 0.05. The inversion is not removed.
2. **The sign test goes against the gradient hypothesis.** Doubling the gradient (`anti`,
   `k = +8.38 × 10⁻³`) makes the inversion **weaker** (0.642), not stronger. If the gradient were
   causing the inversion, strengthening it should strengthen the inversion. The opposite happens,
   because the correction's per-frame effect enters with the opposite sign (see §5).
3. **The full affine variant does not help either.** Nulling both the `u` and `v` linear terms
   leaves ρ at +0.677. The `v` terms are not the lever.

**Dose–response.** Across `k ∈ {−3, −2, −1, −0.5, 0, +0.5, +1, +2, +3} k\*`, level ρ runs
**0.587–0.676** (range **0.089**, below the pre-registered 0.10) and never approaches the
`n_eff = 28.5` detection floor of **0.370**. The dynamics ρ runs 0.112–0.252 and is never
significant (best p_eff 0.246). The entire ±2.5 % scale window — three times the fitted correction —
cannot remove the inversion.

**Transfer.** The five fold scales are `−8.56, −8.27, −7.94, −8.47, −8.37 × 10⁻³`; the IQR is
`1.98 × 10⁻⁴`, **2.4 % of |k\*|** (pre-registered limit 25 %). The half-splits agree:
first-half fit applied to the second half gives k = −8.52 × 10⁻³ and ρ = **+0.606**; the reverse
gives k = −8.25 × 10⁻³ and ρ = **+0.715**. The 2.22 h consistency dump gives k = −6.79 × 10⁻³ and
ρ **+0.542 → +0.602**. Every split is positive and close; the null is not a property of one fold.

## 5. Why the inversion survives

Write the field as W32 does, `d = μ + β(u,v) + α(t) + ε`. The correction changes β and, slightly,
μ. The inversion is α: the per-frame median disparity is **+2.04 px** higher in the high-reference
regime than in the low regime. The correction's effect on that same per-frame median has
**mean +0.021 px, sd 0.350 px**, and it correlates with the reference at **ρ = +0.187**. It cannot
cancel a 2.04 px temporal shift; it can only add a small component of the same sign, which is
the order of the +0.010 change in ρ.

The geometric reason is simple. The gradient is a **spatial** 4.8 px ramp across 640 px; the level
is a **centre** statistic. The matched population's median `u` is 314.4 px, only 5.6 px from the
crop centre, so a scale about the centre changes the median disparity by `k·(314.4 − 320) ≈
+0.047 px`, not by the ramp's 4.8 px. The ramp moves the edges of the height field by ±350 m and
the level by 10–13 m. That is why a correction large enough to flatten the field is almost invisible
to the level estimator.

The residual static structure is a second reason not to expect a fix. The left-edge feature survives
the scale (static sd 2.07 px); it is not a linear rectification term, and a global affine cannot
remove it. Whatever produces it — lens/rectification residual, a non-affine calibration error, or a
cloud-occupancy confound — is outside the one-parameter family tested here.

## 6. What this rules out, and what it does not

**Ruled out under the pre-registered test.** The static linear `u`-gradient is not the cause of the
level inversion. Removing it by a synthetic calibration scale — out of sample, across five folds,
two half-splits and a ±3 k\* dose–response — leaves the inversion positive and slightly stronger.
The gradient can be 39 % of the static map's variance (the paper's 66 % is on the clustered
population) and still be irrelevant to the anomaly, because the anomaly is temporal.

**Not ruled out.** (i) A **time-varying** rectification error: this test corrects a static scale;
R-67 found a `dv` drift with time, and a `du` drift is not excluded. (ii) A **non-linear** static
field: the left-edge feature survives and may be the more important calibration term. (iii) A
**cloud-occupancy** confound: the static map is measured on the matched population, which is not a
uniform sample of the sky. (iv) A calibration error in a different parameter — baseline, principal
point, distortion, or the absolute focal constant — which would act on the level, not the shape.
(v) The **provenance** of the gradient: 0.84 % is inside the 1.7 % focal uncertainty, so the data
cannot choose between the shipped and the nulled calibration. The experiment bounds the consequence
of the rectification-error hypothesis, not its truth.

## 7. Limitations

- **Analytic proxy.** The main analysis transforms stored matches; the 140-frame re-rectified
  validation is the check. It passes, but the re-run's per-frame median shift (+0.160 px, sd 0.62)
  is larger than the analytic one (+0.074 px, sd 0.35), so the exact level numbers are proxy-level.
  The sign and the null on the inversion are robust across both.
- **In-sample sweep.** The dose–response and the variant table are fitted on the whole session;
  the primary endpoint is out of fold. The fold scales vary by 2.4 %, so this does not change the
  conclusion.
- **Static, global, one-parameter family.** A per-frame or time-varying correction is untested and
  is the natural next step if the drift route is pursued.
- **One session, one day.** The same boundary as R-72: no independent session, no second site.

## 8. Artefacts

| item | file |
|---|---|
| pre-registration (+ Addendum A1) | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| main experiment | [`w33_synthetic_calibration.py`](w33_synthetic_calibration.py) |
| result | [`w33_result.json`](w33_result.json) |
| modified calibration matrix | [`w33_calibration_u_null.json`](w33_calibration_u_null.json) |
| re-rectified validation | [`w33_validate_matcher.py`](w33_validate_matcher.py), [`w33_validate_matcher.json`](w33_validate_matcher.json) |
| figure | `docs/report/w33_synthetic_calibration.png` |
| run manifest | `experiments/w33/<timestamp>_w33-synthetic-calibration_*/run_manifest.json` |
