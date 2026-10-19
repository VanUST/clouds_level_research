# W28 pre-registration — Pivot 3: extending the analysis window past the detection floor

Written before any W28 code ran, per guardrail G2.

## 0. Why the window is the thing to change

The paper's binding constraint is not a mechanism but a sample size: `n_eff = 18.0` from
**2.22 h** of data, a critical `|ρ| = 0.466` at `p = 0.05`, and `n_eff = 60.3` needed to detect
`ρ = 0.37` at 80 % power — *"about 7.5 h of binned data"* (`paper/main.tex:1014-1016`,
`:1165-1167`). It also states the window was chosen, not forced: *"The logged daylight window is
longer, but this is the analysed span"* (`paper/main.tex:164-165`).

The reconnaissance established that the 2.22 h is a **script argument**, not a physical limit:

- `experiments/w4/dump_matches.py:53` `limit = int(sys.argv[1]) if len(sys.argv) > 1 else 400`
- `:54` `stride = int(sys.argv[2]) if len(sys.argv) > 2 else 1`
- `:60` `names = names[::stride][:limit]`

and `400 × 2 × 10 s = 8000 s = 2.22 h`, matching the dump's last stamp `10-13-06` exactly. The
image archive holds **359–360 devID1 frames in every hour of 2025-05-23** and the ceilometer log
holds valid `H1` in every hour; neither limits the window.

## 1. Question

Does moving the analysis window from the shipped 2.22 h to the full daylight span (a) raise
`n_eff` past the 60.3 required, and (b) change the sign or significance of any statistic's
correlation with the reference?

This is the project's own ranked-first experiment
([`docs/review/supervisor-proposals-2026-10.md:213-214`](../../docs/review/supervisor-proposals-2026-10.md)),
and it is the one move that converts "below the detection floor" into either a detection or a
genuine absence.

## 2. Design

**Window (pre-committed).** **2025-05-23, 08:00:00–16:00:00 UTC**, every available pair
(`stride 1`). Rationale, fixed here so it cannot be chosen after seeing a result:

- it strictly contains the configuration's declared 5 h sequence (09:00–14:00 UTC,
  `configs/paper_dlcp2026.yaml`), the paper's 2.22 h, and the 5 h `63dbc1` pipeline run;
- it is **8 h**, which exceeds the 7.5 h the paper's own power calculation requires;
- it is fully daylight (the diurnal brightness envelope brightens 00:45→18:15 UTC);
- the ceilometer holds **1,608 valid `H1` samples** inside it (my count from the raw log).

**Match dump.** RoMa, `grid_stride 8`, `certainty_threshold 0.0` — the *same preparation* as the
dump the anomaly analysis rests on (affine warp of camera 1, the measured roll on camera 2, the
central 640×640 crop: `experiments/w4/dump_matches.py:75-79`). No parameter is changed except the
window and the stride. The dump is written to a new path; `matches_roma_20250523.npz` is **not**
overwritten.

**Reference.** The median of `H1` over each bin, identical to W10 (`w10_signal.py:110-120`), so
the comparison is like-for-like. On a second arm the reference is the **10th percentile** over
the bin (Pivot 2's lower-envelope rule), using the same guard with `agg=np.percentile`; the
median arm is the primary, the p10 arm secondary.

**Statistics.** The same eleven as W10 (`w10_signal.py:61-77`): mean, median, mode, p10, p25,
p75, p90, std, skew, kurtosis, IQR-to-span ratio — computed per 300 s bin, on the pooled
per-match `du` inside the bin.

**Test.** Spearman against the binned reference, at level and on first differences (dynamics),
exactly as W10. `n_eff` from the lag-1 autocorrelation of the *binned* series. Bonferroni
threshold over `2 × 11 = 22` tests.

## 3. Pre-committed reading rules

Let `ρ_crit` be the two-sided critical `|ρ|` at `p = 0.05` for `n_eff` observations, and let
`p_B` be the Bonferroni threshold.

Because the statistics are on **disparity** while the reference is a **height**, the physically
correct sign for a location statistic (mean, median, p10, p25, p75, p90) is **negative**: a
higher cloud means less parallax. (W10's own median correlation, +0.542, is the *inversion* —
positive — and is the paper's smallest p, 0.0063.)

- **DETECTION** — some statistic reaches `p < p_B` **with the physically correct sign**, and it
  survives a linear detrend in time. Then the signal exists and Section 11's "not detectable"
  becomes a detection.
- **INVERSION CONFIRMED AT HIGHER POWER** — some statistic reaches `p < p_B` with the
  inverted sign. Then the anomaly is real at the extended window and the paper's version of it
  is strengthened rather than explained.
- **STILL BELOW THE FLOOR** — no statistic reaches `p_B`. Then the null is strengthened: the
  critical `|ρ|` has fallen from 0.466 to the new value and the data still show nothing.
- **TIME-CONFOUNDED** — a nominal detection loses significance once `t` is regressed out. The
  reading is then "an instrument drift", not an atmospheric signal. This rule exists because
  R-67/R-68 found a genuine rig drift with time and showed the earlier blocked time term was
  carried by early-session outliers.

## 4. What would falsify each claim

| claim | falsifier |
|---|---|
| the extension raises n_eff as the power calculation predicts | n_eff(8 h) / n_eff(2.22 h) ≪ 60.3/18 |
| the detector is not selection-sensitive | the stride-1 statistics restricted to the old 386 stamps differ qualitatively from the stride-2 values |
| the window is the same scene, not a different day | per-hour reference levels and cloud fraction drift monotonically without limit |
| a detection is atmospheric | it vanishes under a linear time detrend |

## 5. Constraints

G1 (the ceilometer is a comparison target only; no statistic consults it before the estimate
exists); G2 (this document precedes the run); G3 (the window, the binning, the statistics, the
sign rule and the thresholds are fixed above); `assert_bin_reference` is called on every binned
reference value; DSH LDD (a structured JSONL run log, one event per frame with counts, and a
sidecar JSON with the git revision and window).

## 6. Secondary arms (reported, not scored)

- the **09:00–14:00** subset, for comparability with the paper and with `63dbc1`;
- the **old 386 stamps** subset, to test whether the stride-2 selection the whole W-series rests
  on is stable (reconnaissance gap 11);
- the **p10 reference** arm (Pivot 2's rule);
- per-hour reference and match-count diagnostics, so a regime change across the window is
  visible rather than hidden in a single coefficient.

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w28/PREREGISTRATION.md` |
| dump script | `experiments/w28/w28_dump_full.py` |
| match dump (ignored by git) | `experiments/w28/matches_roma_full_20250523.npz` |
| analysis | `experiments/w28/w28_detection_floor.py` |
| result | `experiments/w28/w28_detection_floor.json` |
| figure | `docs/report/w28_detection_floor.png` |

## Addendum A1 — the solar-aureole mask is inapplicable to this crop (measured, not assumed)

The proposal recommends masking a **50 px disk around the Sun's ephemeris position** before
matching, to remove the solar aureole from the extended window. That step is only meaningful if
the Sun is **inside** the analysed crop.

The crop is the central 640×640 of the 1920×1920 frame: a half-width of 320 px, which at
`f = 654 px/rad` and `a = −0.30` subtends about **28° from the crop centre**. The Sun's zenith
angle over 2025-05-23 08:00–16:00 UTC runs from **35.0° (09:30 UTC) to 77.1° (16:00 UTC)**.

`w28_detection_floor.py::sun_in_crop_diagnostic` places the Sun through the ephemeris, the fisheye
mapping and the shipped affine and reports its distance to the crop centre. The **minimum over the
window is 442 px against a 320 px half-width** — the Sun is outside the crop at every sampled
time, and the mask would be a no-op. The diagnostic is stored in the result JSON.

Consequence, fixed here: **no masked arm is run**, and the primary reading is unchanged. If a
future analysis uses a wider crop, the mask becomes necessary and this diagnostic is the check to
re-run first. This is a statement about this crop, not about glare in general.

## Addendum A2 — significance is read at `n_eff`, and both p-values are reported (added while the first extended run was in progress)

The pre-registered rule said a statistic is read as significant when it *"reaches `p < p_B`"*. It
did not say whether `p` is the nominal p over the bins or the p at the effective sample size. The
project's evaluation design is explicit that **`n_eff`, not the nominal length, governs a
significance claim** (`docs/results/README.md`, method note 2), and the extended run makes the
distinction material in an unanticipated way: `n_eff` **fell** (18.0 → 16.1) although the number
of bins rose (24 → 48), because the longer window's reference is more autocorrelated
(lag-1 0.14 → 0.50). Nominal p and `n_eff`-adjusted p therefore move in opposite directions.

**Correction, fixed before the corrected run:** both are stored and printed
(`level_p`, `level_p_neff`), and the **verdict uses the `n_eff`-adjusted p**, which is the
conservative one. No statistic, model, threshold or sign rule is changed. This is a decision about
*which* of two reported numbers the pre-registered rule refers to, resolved in the direction the
project's own rules require, and recorded rather than silent.
