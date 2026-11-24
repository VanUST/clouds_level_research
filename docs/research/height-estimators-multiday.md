# Height-estimation families the dataset makes available, and their minimal experiments

**Status:** research note, read-only. No code, no data, no runs.
**Task:** task-mwtddjbe-on9s2i. **Inputs read:** `docs/research/calibration-algorithms.md`,
`docs/research/static-field-invariance.md`, `docs/data/ceilometer-gt-audit.md`,
`docs/data/dataset-2025-05.md`, `docs/plan/evaluation.md` §5, `docs/plan/w1-calibration.md` §W1.17,
`docs/plan/research-workplan.md` §R1, `experiments/w32/W32_RESULT.md`, `experiments/matchers/REPORT.md`,
`experiments/w34_motion/W34B_RESULT.md`, `experiments/w34_advection/W34C_RESULT.md` (headlines).

**Symbols.** `f` focal constant, px/rad (654 ± 11). `B` baseline, m (45, unsurveyed). `h` layer
height, m. `ρ` correlation. `n_eff` effective sample size. `R-nn` a repository result row.

---

## 0. Premise check: there is no 24-day dataset

**Correction (orchestrator, 2026-11-23).** The check below is right about `images/` and
wrong about the dataset. The 23 days are not *extracted*: they are the daily archives
`~/clouds_data/snapshots-*.7z` — 2025-05-15..05-24 and 05-28..06-09, 393,582 frames,
110.58 GB, stored uncompressed (`Method = Copy`), inventoried on 2026-11-23 — plus
2025-05-27 as a single nested archive inside `CBH_Archives_…zip` (a partial evening,
16:52–23:59 UTC). `images/` holds only the two days that were extracted earlier.
`tools/sample_archives.py` takes one stereo pair per 60 s grid stamp straight out of an
archive (481 pairs/day, 3.4 s extraction per day, 574 MB for two days, re-paired and
verified), so the data-production cost is seconds per day of extraction plus the matching
this note already estimates — not a 64,000-pair block. The F4 verdict below should
therefore read "blocked on a matcher run", not "blocked on data". Everything else in this
note stands, including every number that does not depend on the day inventory.

The brief states that "the 24-day dataset now allows day-level replication, hold-out by day". **The
data on disk does not support this, and no repository document states it.**

| check | result |
|---|---|
| `glob /home/iustimov/clouds_data/images/*.jpg` | 34,529 paths, **all named `img-2025-05-22…` or `img-2025-05-23…`** — two calendar days |
| `docs/data/dataset-2025-05.md:14-17` | 2025-05-22: 17,264 frames; 2025-05-23: 17,265 frames. "The sequence is continuous for 48 hours." |
| `docs/data/dataset-2025-05.md:33-61` | 2025-05-22 is **cloud-free** (single-digit correspondences per hour); "**There is one usable session**", "session-level hold-out is impossible" |
| match dumps (`static-field-invariance.md` §census) | RoMa 2025-05-23 (2,799 frames), RoMa 2025-05-22 (244), LoFTR 2025-05-23 (240). **No other day** |
| ceilometer logs (`ceilometer-gt-audit.md` §3) | **141 days** of 2025 for the *reference*; 26-day window 2025-05-15..06-09 |
| `docs/plan/evaluation.md:281` | "**Twenty-three days** split by date into tune / validate / test (8 / 7 / 8)" — a **protocol target**, not present data |

**Therefore: `n_days = 1` usable for stereo, not 23 or 24.** This does not invalidate the catalogue —
it changes what each family can be *tested on today* versus *tested once the day inventory exists*.
Every family below therefore carries two verdicts: **now** (one usable day, 09:00–14:00 UTC window)
and **at 23 days** (the evaluation §5.5 design). The gap is a data-production cost, not a research
question: 23 days × ~2,800 frames/day ≈ **64,000 frame-pairs** through the matcher, of which one day
(2,799 frames) already exists (`experiments/w28/matches_roma_full_20250523.npz`).

---

## 1. The budget every family is judged against

From `docs/plan/w1-calibration.md` §W1.17 (`f = 654`, `B = 45`, `f·B = 29 430 px·m`):

| height | disparity | m per px | **% of height per px** |
|---|---|---|---|
| 1,500 m | 19.6 px | 76.4 m | **5.1 %** |
| 3,000 m | 9.8 px | 305.8 m | **10.2 %** |

So a **5 % target at 1.5 km needs 0.98 px**; a **10 % target at 1.5 km needs 1.96 px**; a 10 %
target at 3 km needs **0.98 px** as well. Everything below is measured in those units.

**The two numbers that already spend the budget.** The static field's own scatter is **2.07 px**
(mid, `static-field-invariance.md` §raw: static sd 2.264 px RoMa / 0.878 px LoFTR; population-matched
0.946/0.878) — call it 2.1 px, i.e. **10.6 % of height at 1.5 km and 21 % at 3 km**. A single-frame
estimator that does not remove the static field cannot reach the 10 % target at 1.5 km *even with a
perfect matcher and a perfect reference*. That single fact closes more families than any accuracy
argument.

**Resolvability of layers.** A height gap `Δh` is resolvable when `Δh/h` exceeds the relative field
error: `2.1/19.6 = 10.6 %`, i.e. **Δh ≥ 158 m at 1.5 km and ≥ 633 m at 3 km**. Any family that
claims to separate layers closer than that is claiming sub-field precision.

---

## 2. Estimator families

Verdict legend: **go** = runnable and can meet the budget; **partial** = runnable, cannot meet the
budget alone; **no-go** = closed by arithmetic or by data; **blocked** = needs an artefact that does
not exist.

| # | family | input required | identifies vs assumes | accuracy claimable under the budget | reference at runtime? | verdict |
|---|---|---|---|---|---|---|
| F0 | **Shipped chain**: matches → disparity clusters → order statistic (`lowest`) → optional Kalman filter | existing matches/height dumps | *assumes* the plane-parallel layer, the flatness criterion and the static field; *identifies* one scalar per frame | level is a measurement (~2000 m), but scatter 114–365 m and static 108–325 m (`W32_RESULT.md` §three populations); the reported series moves 297 m against a reference 1540 m (ratio 0.19, R-13) | no | **partial** — this is the baseline every other family must beat |
| F1 | **Per-cloud segmentation** with within-cloud height distributions | per-match heights + a segmentation of the cloud field (connected components / SLIC / a matched-point density map) | identifies the *within-frame distribution* and its low tail; assumes clouds are separable by texture density | cannot beat the field: within-cloud IQR is 1.69–2.11 px (`W32` scatter IQR 114–365 m), so a per-cloud median is no better than a per-frame median unless segmented regions are far apart | no | **go for the diagnosis, no-go for accuracy** — its value is to test R1's M1 (order-statistic selection) |
| F2 | **Multi-layer mixture models** keyed to the reference's layer count/identity | the reference's layer count (H1/H2) and the audited 45 s hysteresis series | identifies whether two modes exist in the disparity distribution; assumes the layer identity rule | layers resolvable only if **≥158 m apart at 1.5 km**; 158,392 two-layer slots exist in 2025 and **554 promotions** corrupt identity (`ceilometer-gt-audit.md` §4) | **yes, for identity** | **partial / research-only** — a layer-count claim is a *description*, not an absolute height; the reference must supply identity |
| F3 | **Temporal / advection** | image-derived motion field + the reference advected | *settled*: **W34B** finds the height/wind degeneracy — a static error cancels and the model is degenerate in one direction (`experiments/w34_motion/W34B_RESULT.md` §Verdict, §"The static error cancels"); **W34C** is a **NULL** (physical advection ρ = +0.091 [−0.001, +0.168] over 09–14 UTC) | none above the null | yes | **no-go, closed** — do not re-litigate |
| F4 | **Hierarchical / random-effects across days** | ≥8 days with matches + per-day reference series | identifies a *distribution of slopes* across days, separating between-day level from within-day response | the only family that can convert "the level inverts" into a rate; requires the day inventory that does not exist | yes (T3–T5 tiers) | **blocked** — 1 usable day; the design is specified in §3–§4 |
| F5 | **Learned monocular/stereo depth as a prior** | an image pair + a depth model | assumes metric scale it does not have | **Depth Anything 3: median residual 5.11 px** = **26 % of height at 1.5 km, 52 % at 3 km**; not metric (`is_metric` empty), vertical field unrealistically smooth (0.02 px) — `experiments/matchers/REPORT.md:35-36,176-186`; DA3 is a DINOv2-transformer depth-ray model, SOTA on its benchmark ([arXiv 2511.10647](https://arxiv.org/abs/2511.10647), [project page](https://depth-anything-3.github.io/)) | no | **no-go** — 2.6× the 10 % budget at 1.5 km, before any cloud-specific error |
| F6 | **All-sky multi-camera network** | ≥3 cameras with a surveyed network geometry | identifies height by network triangulation, assumes the baseline and the network | published networks report CBH with camera counts this site does not have; the 2026 network paper maps CBH/CTH with "all cameras available" ([Herrero del Barrio et al., AMT 19:5785](https://amt.copernicus.org/articles/19/5785/2026/)); Crispel & Roberts give the scaling law `σh ≈ 0.01·h²/b`, which at b = 45 m and h = 1.5 km is **500 m** ([AMT 11:593](https://amt.copernicus.org/articles/11/593/2018/)) | no | **no-go** — needs a second/third baseline, i.e. an **acquisition**, not an analysis |
| F7 | **Bayesian fusion with the reference** | prior + likelihood + the reference series | identifies a posterior over height; *assumes* the reference's error model, which the audit shows is unknown (footprint 200:1) | cannot claim anything the reference does not have: the reference's own spatial error is 108–325 m (`ceilometer-gt-audit.md` §5) | **yes** | **research-only** — never a runtime estimator; G1 forbids the reference entering an estimate |
| F8 | **Frame-level vs filtered** series | per-frame estimates | identifies the temporal term `α(t)` if the filter is not applied | `n_eff` for the raw per-frame series is **881** against **18.8** filtered (briefing §5): the filter destroys the variability a comparison needs | no | **go, with a restriction** — any claim must target the per-frame series, not the smoothed output |

**Read the table as a sequence of eliminations.** F5, F6 and F3 are closed before the data question
arises (accuracy, equipment, and a settled null respectively). F7 is barred at runtime. F0 and F1 are
the same estimator at two resolutions. What is left is **F4, the across-day question**, and it is
blocked on a data artefact, not on method.

---

## 3. Between-day and within-day: why pooling produces a correlation out of nothing

Write the per-frame observation as in `W32_RESULT.md`:

```
d(u,v,t) = μ + β(u,v) + α(t) + ε(u,v,t)
```

and split a multi-day series into a per-day mean `m_d` and a within-day deviation. The pooled
covariance between the estimate and the reference decomposes exactly:

```
Cov_pooled = E_d[ Cov_within(d) ]  +  Cov_between(m_estimate, m_reference)
```

The **between** term is non-zero whenever the days differ in mean level — which they will, because
the distribution of cloud base across days spans hundreds of metres (the 26-day window's median `H1`
runs from 257 m to 5060 m, `ceilometer-gt-audit.md` §3). So a pooled correlation can be produced
**entirely** by between-day level differences, with every within-day slope exactly zero. This is the
between/within confusion `docs/plan/evaluation.md:283-285` already names, and the project has hit it
once.

**What a hierarchical model buys.** It estimates `β_d` (a per-day intercept) and `γ` (a common slope)
separately, and reports the *distribution* of per-day slopes. Concretely:

- it makes the claim falsifiable at the day level ("≥ 70 % of days with ρ > 0") instead of at the
  sample level, where `n_eff` is 18.8 and the smallest detectable correlation is ≈ 0.49
  (briefing §5);
- it exposes a day whose slope has the opposite sign, which pooling averages away;
- it costs `k` parameters instead of 1, which is why `k` must be large enough.

**The arithmetic that the current plan has not done.** `evaluation.md:291` pre-registers "≥ 70 % of
days with ρ > 0 **and** sign test p < 0.05" on an **8-day test split**. With 8 days, 70 % means 6 of
8, and the one-sided sign test gives `P(X ≥ 6 | n = 8, p = 0.5) = 37/256 = 0.145` — **not
significant**. Significance at n = 8 needs **7 of 8** (`9/256 = 0.035`). The threshold and the split
size are inconsistent as written; either the threshold becomes 7/8 or the day count must rise. This
is decision-relevant before any run, not after.

---

## 4. Minimal experiment per surviving family

Common frame: `docs/plan/evaluation.md` §5 rules R1–R7 (freeze before the reference, one claim one
pre-registration, hold-out by day with embargo, a null per metric, negative controls, no unpaired
maximisation, `n_eff` first). Tiers T1 (no reference) may be tuned; T2–T5 only after the freeze, and
all of them read the **hysteresis series** (`ceilometer-gt-audit.md` §4, owner decision 2026-11-23).

### E1 — Order-statistic selection (F0/F1), runnable now

- **Days and frames**: 2025-05-23, 09:00–14:00 UTC, the 2,799-frame RoMa dump
  (`experiments/w28/matches_roma_full_20250523.npz`) — exists.
- **Artifact**: `experiments/layers/heights.npz` (167 frames, clustered) exists; a per-match height
  dump with the roll-corrected config **must be produced** (the existing dump is the shipped roll = 0
  config — `research-workplan.md` R1 "a limitation to state").
- **Metric**: T1 — does replacing `lowest` by a fixed-fraction quantile / mode change the
  within-frame height IQR without changing the match set? T3 — the level ρ against the hysteresis
  series at `n_eff`.
- **Null**: circular shift of the reference, same statistic (R6); and a **match-count-matched
  subsample** null (R1's M3).
- **Decision rule**: if the quantile estimator reduces the regime inversion from −105 m to within the
  block-bootstrap CI of zero **and** leaves the match set untouched, M1 is alive; otherwise M1 is dead
  and M2/M3 survive.
- **Verdict it can support**: F1 as a *diagnosis*, never as an accuracy gain.

### E2 — Layer resolvability (F2), runnable now, research-only

- **Days and frames**: the subset of 2025-05-23 frames with **two** valid reference layers and a
  reference gap ≥ 158 m (at 1.5 km) — a few hundred frames at most.
- **Artifact**: the reference layer table already exists in `experiments/gt/ceilometer-audit.json`
  (`layers`), the hysteresis series in the same file; the disparity distribution per frame exists in
  the caches.
- **Metric**: per frame, is the disparity distribution **bimodal** at a separation corresponding to
  the reference gap? Statistic: the gap between the two largest modes vs a unimodal null.
- **Null**: the same statistic on frames where the reference reports **one** layer, and on shuffled
  frames within the day.
- **Decision rule**: if the two-mode separation on two-layer frames is not distinguishable from the
  one-layer frames' by more than the field's 2.1 px, the estimator cannot resolve layers and F2 is
  closed as a height method. **This is the cheapest decisive test in the list.**

### E3 — Across-day hierarchy (F4), blocked on data

- **Days**: the 8/7/8 tune/validate/test split of `evaluation.md:281`, with a one-day embargo.
- **Artifact that must be produced**: RoMa matches for ≥23 days (~64,000 frame-pairs). Nothing else
  is missing; the reference covers 141 days.
- **Metric**: per-day `ρ(median du, H1_hysteresis)` at `n_eff`; the distribution of the 8 test-day
  slopes; a sign test on that distribution.
- **Null**: **permutation of day labels** (`evaluation.md:275`) — the correct null for the between-day
  term, and the one that cannot be constructed with a single day.
- **Decision rule**: replace "≥ 70 %" with a threshold that is significant at the chosen `k` (§3):
  7/8 at k = 8, or more days. Pre-register the signed effect size per day, not only the sign.
- **Verdict it can support**: the only claim that a reader of the paper cannot get from one day.

### E4 — DA3 as a prior (F5), closed, with one cheap remainder

- **Already measured**: median residual 5.11 px, non-metric, near-zero vertical variation
  (`experiments/matchers/REPORT.md:186`). At 1.5 km that is 26 % of height — 2.6× the 10 % budget.
- **The only remainder worth running**: DA3 as a *relative* field to be **scaled** by the stereo
  level (a shape prior, not a height source). Decision rule: it must reduce the static-residual
  scatter below 2.1 px on held-out frames; if it does not, close it permanently.
- **Verdict**: no-go as a height estimator; do not spend a run on it.

### E5 — Frame-level vs filtered (F8), runnable now

- **Days and frames**: 2025-05-23, full usable window; per-frame series exists.
- **Artifact**: per-frame heights exist (`heights.npz`); the filtered series is a config option.
- **Metric**: `n_eff` of both series (lag-1 autocorrelation), and the correlation of each against the
  hysteresis series at the *larger* decorrelation time (R7).
- **Null**: circular shift, on **both** series, with the shift count reported (R6 — the withdrawn
  windowed correlation is the anti-pattern, `evaluation.md:299`).
- **Decision rule**: any comparison that quotes the filtered series' correlation without stating
  `n_eff ≈ 18.8` is invalid by R7; report per-frame only.

---

## 5. What no estimator can deliver here, and the number that closes it

| limit | number | why it is closed |
|---|---|---|
| **Baseline sensitivity** | 1 px = **5.1 %** at 1.5 km, **10.2 %** at 3 km (`W1.17`) | a 45 m baseline gives 19.6 px of disparity at 1.5 km; the height error is `σ_D/D = σ_Δξ/Δξ`, so accuracy is bought only in px |
| **The static field alone** | **2.1 px = 10.6 % at 1.5 km, 21 % at 3 km** | exceeds the 10 % target at 1.5 km *before* any estimator error; only a correction or an averaging scheme changes this |
| **Footprint vs the reference** | **1956 m camera footprint vs ~10 m column = 196:1** at the median 1837 m (`ceilometer-gt-audit.md` §5) | the reference samples one draw from a field whose own static spread is 108–325 m; no estimator can make a point measurement represent an area |
| **Layer resolvability** | **≥ 158 m at 1.5 km, ≥ 633 m at 3 km** | below that gap the field error exceeds the signal (§1) |
| **The absolute level** | `δu` (principal point along baseline) and `h` share radial order 0 (`calibration-algorithms.md` §3.3); `f` is ±1.7 % | the level carries an unquantifiable multiplicative and additive term without instrument metadata; no estimator removes it |
| **Above ~3 km** | 10 % needs 0.98 px, the field is 2.1 px | the structural limit is the baseline |
| **Learned priors** | DA3 **5.11 px = 26 % at 1.5 km** | 2.6× the budget, and non-metric |
| **Across-day claims** | **n_days = 1 usable** | not an arithmetic limit but a data one: 23 days × ~2,800 frames must be matched first |

---

## 6. Sources and verification status

| claim | source | verified how |
|---|---|---|
| budget 5.1 % / 10.2 % per px | `docs/plan/w1-calibration.md` §W1.17 (line 570 onward) | read |
| static field 2.264 / 0.878 px, 84 % matcher-invariant | `docs/research/static-field-invariance.md` | read in full |
| reference trust, 554 promotions, 45 s hysteresis, 200:1 footprint | `docs/data/ceilometer-gt-audit.md` | read in full |
| two days of imagery, one usable | `docs/data/dataset-2025-05.md`; `glob /home/iustimov/clouds_data/images/*.jpg` | read; glob returned 34,529 paths, all 2025-05-22/23 |
| 23 days, 8/7/8 split, tiers T1–T5, nulls | `docs/plan/evaluation.md` §5 (lines 225–304) | read |
| level/static/temporal/scatter decomposition | `experiments/w32/W32_RESULT.md` | read |
| DA3 5.11 px, non-metric, smooth | `experiments/matchers/REPORT.md:35-36,71,91,186` | read (grep) |
| W34B degeneracy, W34C null | `experiments/w34_motion/W34B_RESULT.md`, `experiments/w34_advection/W34C_RESULT.md` | grep of section headings and the verdict table; **not** read in full |
| Depth Anything 3 architecture and claims | [arXiv 2511.10647](https://arxiv.org/abs/2511.10647), [project page](https://depth-anything-3.github.io/) | abstract/claims from search text; **paper not read** |
| all-sky network CBH | [AMT 19:5785 (2026)](https://amt.copernicus.org/articles/19/5785/2026/), [AMT 11:593 (2018)](https://amt.copernicus.org/articles/11/593/2018/) | titles/abstracts; the `σh ≈ 0.01 h²/b` law is from search-result text of the 2018 article |
