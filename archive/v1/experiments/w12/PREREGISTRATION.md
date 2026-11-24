# W12 pre-registration — replication of the scale-error source separation (supervisor Test A/B/C)

Written before any w12 code ran, per guardrail G2.

## 0. What this is, and what it is not

This runs the supervisor's `separate_scale_error_sources` (Tests A/B/C) and
`test_dv_depth_dependence` **exactly as specified**, on the existing data. It is framed as an
**independent replication**, not a new separation, because the same three candidates were
already pre-registered in [`experiments/w2/PREREGISTRATION.md`](../w2/PREREGISTRATION.md)
(H1 wrong principal point, H2 relative focal length, H3 cloud-climatology confound) and two
of them have already been measured:

| candidate | already recorded | where |
|---|---|---|
| A. wrong principal point | **rejected** — the fix makes the static field worse (r 0.912 → 0.939, spread 92 → 115 m); the linear-in-u disparity term is independent of the centre choice because `du = kp1 − kp2` cancels a common centre | `docs/plan/research-workplan.md:1180-1230` |
| B. relative focal length | **confirmed** — 0.30–0.39 % by two independent methods; applying it reduces the static field ~22 %, and the pattern survives | `docs/plan/research-workplan.md:1232-1260` |
| C. cloud occupancy/climatology | **partial** — the static pattern is 66 % instrumental / 34 % regime-dependent (cross-regime r = +0.371 against a within-regime ceiling +0.718) | `experiments/layers/w3_h3_test.py` (R-20) |

The purpose is therefore **adjudication**, not discovery: does the supervisor's design
reproduce the recorded verdicts, and in particular does its Test B branch rule (a significant
`a1` ⇒ principal-point shift) agree with the direct centre-invariance measurement? The
supervisor's Test B predicts *principal point* for a linear-in-u field; the repository holds
that linear-in-u is the **scale/focal** signature and that the centre is irrelevant to it.
Both are scored, and the disagreement is reported whichever way it falls.

## 1. Data, period, config

- Scale tests (A/B/C): `experiments/w4/matches_roma_20250523.npz` — 386 frames,
  08:00–10:13 UTC, RoMa (`grid_stride: 8`, `certainty_threshold: 0.0`), prepared
  byte-identically to the pipeline. Per frame it carries `uv` (camera-1 crop coordinates),
  `kp2`, `conf`.
- Centre-invariance adjudication: `experiments/layers/heights.npz` — 167 frames carrying
  `uv`, `kp2`, `heights`, `f = 654`, `baseline = 45`, `centre`.
- Config: `configs/paper_dlcp2026_roll.yaml` (affine `2025-05-22_affine_old`, roll 1.5°,
  crop 640, `distortion_a = −0.30`). Regime labels come from the ceilometer, used only to
  *sort* frames (G1).
- Regime basis: **per-frame** nearest reference within 120 s, the basis W11-A established
  reproduces the published baseline.

## 2. Pre-registered metrics (the supervisor's rules, verbatim in intent)

### 2.1 `scale_by_frame` and Test A (time stability)

Per frame, least-squares slope `s_f` of `du` on `u` (with intercept); skip frames with <50
matches. Test A statistic: coefficient of variation `CV = std(s_f)/mean(s_f)`.
- Supervisor's rule: `CV < 5 %` ⇒ time-stable ⇒ occupancy confound not dominant.

### 2.2 Test B (spatial symmetry) — the pooled scale model

Pool all matches with the frame mean removed from `du` and from the regressors (frame fixed
effects), and fit `du_res = a0 + a1·u + a2·v + a3·r` with `u, v` taken about the crop centre.
Report each coefficient with its standard error and the model R².
- Supervisor's rule: `a1` significant and `a2 ≈ 0` ⇒ **principal-point shift in u**;
  `a1 ≈ 0, a2 ≈ 0, a0 ≠ 0` ⇒ **uniform focal-length mismatch**; `a3` dominant ⇒
  **distortion residual**.

### 2.3 Test C (certainty stratification)

Split matches at the median `conf`; refit `a1` (within-frame-demeaned, as Test B) for each
half.
- Supervisor's rule: scale differing by more than 2× between halves ⇒ correlated with match
  quality ⇒ occupancy or matcher bias rather than geometry.

### 2.4 Adjudication (added, and fixed before measuring)

Reproduce the recorded centre-invariance table on the real 167-frame field: recompute
per-match heights with `heights_from_matches` for centre = crop centre `(320,320)` and
centre = the alignment-condition `c2 = (374.10, 325.03)`, with and without the cubic
distortion, and report (i) the correlation `r` of the per-cell static height map between the
session's two halves and (ii) the spatial spread (std of per-cell heights, metres).
- **Adjudication rule:** the supervisor's Test B branch is **confirmed** if using `c2`
  reduces the static field (higher `r`, lower spread) *and* the principal point is the
  dominant term; it is **contradicted** if `c2` makes the field worse or leaves it unchanged,
  in which case the branch rule misattributes the field.

### 2.5 `test_dv_depth_dependence`

Pool all matches; Pearson r between `|dv|` and `du`, computed three ways: (i) pooled across
all frames, (ii) within the low regime, (iii) within the high regime; plus a
**regime-demeaned** pooled value. Fit the pooled slope of `|dv|` on `du`.
- Supervisor's rule: a significantly positive correlation in **both** regimes ⇒
  depth-dependent calibration error; absent or regime-specific ⇒ physical or matcher-driven.
- **Confound, named before measuring:** the paper's gate3 already shows the high regime has
  both the larger `du` and the larger `|dv|`, so the *pooled* correlation is expected to be
  positive from the between-regime difference alone. Only the within-regime and
  regime-demeaned values bear on depth dependence. The competing physical explanation is 3-D
  relief, which R-38 cleared in the renderer only up to 2× physical relief; it is not
  excluded here, so a positive within-regime result is a *candidate*, not a cause.

## 3. Pre-registered expectations (from the repository) and what would change them

| quantity | repository value | source |
|---|---|---|
| static field, crop centre, distortion | r = +0.912, spread 92 m | workplan:1225 |
| static field, c2, distortion | r = +0.939, spread 115 m | workplan:1226 |
| static field, crop centre, no distortion | r = +0.981, spread 173 m | workplan:1227 |
| static field, c2, no distortion | r = +0.982, spread 169 m | workplan:1228 |
| linear-in-u coefficient | +0.00394 px/px (+16.6 % across the crop) | workplan:1130 |
| relative focal ratio | 0.30–0.39 % | workplan:1248-1253 |
| Δv across regimes | 0.866 → 1.885 px (KS p ≈ 0) | `experiments/w4/gate3_result.json` |

A replication is **successful** if it reproduces these within stated tolerance (r within
±0.05; spread within ±20 %; the linear coefficient within ±20 %). A deviation is a finding
and is reported rather than reconciled away.

## 4. What would falsify each claim

| claim | falsifier |
|---|---|
| A (principal point) rejected | using `c2` reduces `r`-instability or the spread relative to the crop centre |
| B (focal ratio) real | the within-frame linear-u coefficient changes sign or vanishes when the centre changes |
| Supervisor Test B branch rule | the direct centre-invariance test contradicts the branch outcome — then the rule is wrong |
| Δv depth dependence | the within-regime `|dv|`–`du` correlation is absent while the pooled one is positive (a between-regime artefact) |

No correlation here uses the ceilometer to build an estimate (G1); no threshold is chosen
after seeing a result (G3); no correction is fitted to a field whose cause is unseparated
(workplan:1158).
