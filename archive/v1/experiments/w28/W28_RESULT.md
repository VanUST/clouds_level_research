# W28 result — Pivot 3: at the full window the inversion is confirmed, the dynamics are not

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md) (+ Addenda A1, A2). Reproduce:
`python experiments/w28/w28_dump_full.py` (resumes from a checkpoint) then
`python experiments/w28/w28_detection_floor.py`.

## 0. The pre-registered window was reached

**2799 frames, 08:00:00–15:59:53 UTC = 7.92 h**, 32,624,203 matches at stride 1. The sidecar
[`w28_dump_full.json`](w28_dump_full.json) records `partial: false`, `n_names_in_window: 2878`,
`window_covered_hours: 8.0`; the 79-frame difference is pairs dropped because `devID2` is missing or
unreadable (logged as `skip` events, not silently).

> **An earlier version of this file reported a 4.42 h partial window** (1544 frames, 08:00–12:26)
> after a co-tenant GPU OOM. That partial run gave `n_eff = 16.1` and a *below-the-floor* verdict.
> **Both are superseded by the completed run**, and the difference is the point of §3: the partial
> window ended in a monotone segment of the reference, and its `n_eff` does not describe the full
> day. Closing the dump as a negative on the partial evidence would have been wrong.

## 1. Verdict

**INVERSION CONFIRMED AT HIGHER POWER.** At the pre-registered 08:00–16:00 UTC window the level
inversion reaches the Bonferroni threshold **at the effective sample size**, survives a linear time
detrend, and is large (median `du` ρ = **+0.663**). **No dynamic signal appears**: the largest
first-difference correlation is +0.240 nominal (p_eff = 0.32) and nothing survives correction.

Sign rule, fixed in the pre-registration: the statistics are on **disparity** and the reference is a
**height**, so a **positive** `ρ` is the inversion. `p_eff` is the p-value at the effective sample
size (Addendum A2); the Bonferroni threshold over 22 tests is **0.00227**.

## 2. The three arms

| statistic | 2.17 h (shipped 386 stamps) | **7.92 h (full, primary)** | 4.92 h (09:00–14:00) |
|---|---|---|---|
| bins | 24 | **85** | 55 |
| `n_eff` | 18.0 | **28.5** | 17.0 |
| `\|ρ\|_crit` at p=0.05 | 0.468 | **0.370** | 0.482 |
| median `du`, level ρ | +0.542 | **+0.663** | **+0.774** |
| median `du`, p_eff | 0.441 | **0.0019** | **0.0001** |
| mean `du`, level ρ | +0.308 | **+0.545** | **+0.685** |
| mean `du`, p_eff | 0.148 | **0.0012** | **0.0010** |
| p25 / p75 `du`, p_eff | 0.545 / 0.056 | 0.0215 / 0.0050 | 0.0081 / 0.0036 |
| skew, p_eff | 0.051 | 0.0378 | 0.1122 |
| median `du`, **detrended** ρ | — | **+0.722 (p 6e−15)** | +0.736 (p 2e−10) |
| dynamics: any surviving | none | **none** (best p_eff 0.25) | none |
| verdict at `n_eff` | below the floor | **INVERSION CONFIRMED (`mean`, `median`)** | **INVERSION CONFIRMED (`mean`, `median`)** |

Full per-statistic tables and both p-values are in
[`w28_detection_floor.json`](w28_detection_floor.json).

## 3. What the full window established

**(a) `n_eff` grows with duration — sub-linearly, and the paper's projection is optimistic by more
than 2×.** The paper's §11 scales `n_eff` linearly: `2.25 h × (60.3/18) ≈ 7.5 h`. Measured,
7.92 h delivers **`n_eff = 28.5`, not 60**. The effective-sample rate falls from 8.3 h⁻¹ at 2.17 h
to 3.6 h⁻¹ at 7.92 h, because the reference is autocorrelated and the extra hours are not
independent excursions. A two-point linear extrapolation of the measured growth reaches `n_eff = 60`
at roughly **25 h** — more than a single daylight day. **The decisive-session target is not
reachable by lengthening one day; it needs multiple sessions.**

> This is the correction to the earlier partial-window reading. Duration *does* buy power; it buys
> it at about 0.4 of the rate the paper assumed. The 4.42 h partial window's `n_eff = 16.1` was a
> property of where it stopped, not a bound.

**(b) The level inversion is real, large, and not a time trend.** `median` ρ = +0.663 with
p_eff = 0.0019, and it **strengthens** under a linear detrend (+0.722, p = 6e−15), so it is not the
session drift R-67/R-68 measured. The pre-registered "TIME-CONFOUNDED" rule does not fire. The
physically correct sign is negative and no statistic reaches it: the inversion is the result.

**(c) The dynamics are still absent.** The best first-difference correlation is the median's
+0.240, nominal p = 0.028 — but at `n_eff = 28.5` that is p_eff = 0.32, and the Bonferroni
threshold is 0.00227. p75 (+0.234) and the mode behave the same way. The extension did not reveal
the signal the pivot hoped for; it made the *level* anomaly decisive, not the dynamics.

**(d) The stride-1 basis reproduces the shipped stride-2 result.** On the intersection with the
shipped 386 stamps, the median level correlation is +0.542 against W10's +0.542. The stride-2
selection the whole W-series rests on does not distort the level result.

## 4. The solar-aureole mask (Addendum A1)

Measured, not assumed: the Sun is **never inside** the 640×640 analysis crop at any sampled time in
08:00–16:00 UTC — minimum distance to the crop centre **442 px against a 320 px half-width** (its
zenith angle runs 35.0°–77.1°, the crop subtends ≈28°). The proposed 50 px mask would be a no-op;
none was run.

## 5. Limit

One session, one day, contiguous. `n_eff = 28.5` gives a critical `|ρ|` of 0.370: the level result is
now decisive, but a dynamic signal below that level would still be invisible. The paper's §11
should be revised to the measured growth curve in §3(a), not to a duration scaling.

## Artefacts

| item | file |
|---|---|
| pre-registration (+ A1, A2) | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| dump script | [`w28_dump_full.py`](w28_dump_full.py) |
| dump sidecar (`partial: false`) | [`w28_dump_full.json`](w28_dump_full.json) |
| detection-floor analysis | [`w28_detection_floor.py`](w28_detection_floor.py) |
| result | [`w28_detection_floor.json`](w28_detection_floor.json) |
| figure | `docs/report/w28_detection_floor.png` |
