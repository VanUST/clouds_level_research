# The paper's decisive inversion on the adopted reference series

**Purpose.** R-72's median level correlation (**+0.663**, p_eff **0.00187**, n_eff **28.5**)
was computed against the **raw `H1`** series. The owner has since adopted the 45 s
hysteresis rule, which changes **1.53 %** of slots and removes **47 %** of the >500 m jumps —
exactly the kind of reference artefact that could move a correlation. This document re-runs
the same analysis on the same dump with **only the reference series changed**, reports both
series side by side for every statistic, compares the regime labels, and states whether the
"decisive" character survives.

**Scope.** A check on the project's headline number, not a new claim. No estimator or
pipeline work, no change to the reference logs, no re-opening of W34/W35 or the matcher
question.

## Method

- **Dump:** `experiments/w28/matches_roma_full_20250523.npz`, 2,799 frames, 08:00–15:59 UTC
  (the R-72 dump).
- **Analysis code:** `experiments/w28/w28_detection_floor.py` is **imported** and its
  `run_arm` called twice, so the window, the 300 s binning, `MIN_MATCHES=100`, the mode
  bandwidth 0.75 px, the statistics (mean/median/mode/p10/p25/p75/p90/std/skew/kurtosis/
  iqr_span_ratio), the `n_eff` estimator, the p_eff t-approximation and the Bonferroni
  threshold are literally the same code.
- **Only the series is swapped:** (a) `H1` from `parse_ceilometer_log` (as R-72), (b) the
  adopted 45 s hysteresis base (threshold 500 m, persistence 3 slots) built by the audit's
  rule.

## Equivalence of the hysteresis implementation

The rule is applied exactly as `experiments/gt/audit_ceilometer.py` applies it: over the
**concatenated** 141-day record list (the audit's `layer_stats` runs on `all_records`, so
the candidate carries across day boundaries; a per-day reset differs on 4 slots). The
re-implementation reproduces the audit's published series-wide counts:

```
$ $PY experiments/gt/hysteresis_reanalysis.py
equivalence: changed=7475/488738 (0.0153), jumps 5144 -> 2747, matches audit: True
```

| quantity | this run | audit (`docs/data/ceilometer-gt-audit.md` §4) |
|---|---|---|
| slots with a valid `H1` | 488,738 | 488,738 |
| slots changed by the rule | **7,475** (1.53 %) | 7,475 (1.53 %) |
| jumps >500 m, raw → hysteresis | **5,144 → 2,747** | 5,144 → 2,747 |

On the analysed day the two series have the same 2,341 slots; the hysteresis shifts 1.53 %
of them overall.

## Side by side — every statistic, both series

Bonferroni threshold `alpha = 0.05/22 = 0.0022727`; critical |rho| is set by `n_eff_ref`.

| statistic | level rho raw | level rho hyst. | Δrho | p raw | p hyst. | p_eff raw | p_eff hyst. | n_eff raw | n_eff hyst. | dyn rho raw → hyst. | dyn p raw → hyst. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **mean** | **+0.5450** | **+0.5355** | −0.0095 | 6.9e−08 | 1.3e−07 | **0.00118** | **0.00149** | 32.3 | 32.3 | +0.181 → +0.176 | 0.100 → 0.110 |
| **median** | **+0.6630** | **+0.6539** | −0.0091 | 4.7e−12 | 1.2e−11 | **0.00187** | **0.0022682** | 19.2 | 19.2 | +0.240 → +0.236 | 0.0276 → 0.0304 |
| mode | +0.5461 | +0.5430 | −0.0031 | 6.4e−08 | 7.9e−08 | 0.0155 | 0.0162 | 19.0 | 19.0 | +0.189 → +0.188 | 0.085 → 0.087 |
| p10 | +0.4945 | +0.4949 | +0.0005 | 1.5e−06 | 1.5e−06 | 0.0407 | 0.0405 | 17.4 | 17.4 | −0.030 → −0.033 | 0.783 → 0.763 |
| p25 | +0.6295 | +0.6263 | −0.0031 | 1.1e−10 | 1.4e−10 | 0.0215 | 0.0223 | 13.0 | 13.0 | +0.148 → +0.144 | 0.179 → 0.191 |
| p75 | +0.5319 | +0.5219 | −0.0100 | 1.6e−07 | 3.0e−07 | 0.00502 | 0.00608 | 26.2 | 26.2 | +0.234 → +0.228 | 0.0321 → 0.0370 |
| p90 | +0.3618 | +0.3518 | −0.0100 | 0.0007 | 0.0010 | 0.0690 | 0.0773 | 26.1 | 26.1 | +0.189 → +0.184 | 0.085 → 0.093 |
| std | −0.2670 | −0.2695 | −0.0025 | 0.0137 | 0.0124 | 0.1786 | 0.1726 | 27.1 | 27.1 | +0.039 → +0.036 | 0.728 → 0.744 |
| skew | −0.4797 | −0.4788 | +0.0009 | 3.6e−05 | 3.7e−05 | 0.0378 | 0.0383 | 18.9 | 18.9 | −0.053 → −0.051 | 0.630 → 0.643 |
| kurtosis | −0.0084 | −0.0012 | +0.0072 | 0.943 | 0.994 | 0.948 | 0.994 | 70.9 | 70.9 | −0.127 → −0.128 | 0.251 → 0.245 |
| iqr_span_ratio | +0.0062 | −0.0021 | −0.0083 | 0.955 | 0.988 | 0.966 | 0.991 | 50.8 | 50.8 | −0.167 → −0.165 | 0.128 → 0.133 |

Series-level changes: **`n_eff_ref` 28.52 → 31.77** (the hysteresis series is *less*
autocorrelated in its level), which lowers the critical |rho| from **0.370 → 0.351**; the
Bonferroni threshold is unchanged. Every level rho of the location statistics falls by
0.0005–0.0100 (mean, median, p75, p90 fall; p10 and skew rise marginally); `std` becomes
slightly more negative. **Every change is small and in the direction of a weaker inversion.**

**Both inversions survive, but the median by 0.2 %.** Its p_eff with the adopted series is
**0.0022682** against the Bonferroni threshold **0.0022727** — a margin of 4.5e−06. The
mean's p_eff (0.00149) is comfortably below. Two statistics pass in both series
(`inversions = ['mean','median']` in each).

## Regime labels

| series | low frames | high frames | unlabelled |
|---|---|---|---|
| raw `H1` | 1060 | 1195 | 544 |
| hysteresis (500 m / 3 slots) | 1080 | 1189 | 530 |
| **change** | **+20** | **−6** | **−14** |

**24 frames of 2,799 (0.86 %) change regime label**; the hysteresis rule moves a handful of
frames from "high" to "low" and from "unlabelled" to "low". The split the paper's regime
comparisons use is therefore stable to <1 % of frames under the adopted series.

## Dynamics

The paper's "dynamics absent" claim is unchanged: in **both** series no first-difference
statistic reaches the Bonferroni threshold, and the best dynamics p_eff is 0.249 (raw,
p75) → **0.261** (hysteresis, p75). The median's dynamics correlation moves +0.240 → +0.236
(p 0.0276 → 0.0304, p_eff 0.319 → 0.328).

## Verdict

**The decisive inversion survives the adopted reference series.** Median level rho
**+0.6630 → +0.6539** (−0.0091, −1.4 %), mean **+0.5450 → +0.5355** (−0.0095); both remain
above the critical |rho| (0.351) and below the Bonferroni threshold on the n_eff-adjusted p.
Nothing strengthens; everything moves slightly toward the floor.

**The material caveat is the margin, not the sign:** the median's p_eff goes
0.00187 → 0.0022682 against a threshold of 0.0022727. With the adopted series the paper's
decisive number sits **0.2 % inside** the Bonferroni line, and the mean carries the claim
more comfortably. Two consequences for the write-up: (a) quote the p_eff values for both
the mean and the median, not the median alone; (b) do not describe the median as "comfortably
below" the threshold — under the adopted series it is not.

## Reproduce

```
$ PY=/home/iustimov/miniconda3/envs/clouds/bin/python
$ $PY experiments/gt/hysteresis_reanalysis.py     # rc=0, writes experiments/gt/hysteresis_reanalysis.json
```

JSON keys: `equivalence` (the audit counts and example slots), `series` (per series: bins,
n_eff_ref, critical |rho|, Bonferroni alpha, every statistic with level_p, level_p_neff,
n_eff, dynamics_rho/p/p_neff, inversions), `side_by_side` (one row per statistic),
`regimes`, `verdict`.
