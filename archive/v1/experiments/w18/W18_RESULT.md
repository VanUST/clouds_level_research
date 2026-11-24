# W18 result — two mode defects, and R-47 does not survive correction

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md). W9's cross-validation was re-run
with **only** the mode statistic changed; schemes, folds, seed, corrections and the other
estimators are untouched. The recorded artefacts were backed up and restored
(`git status` reports zero changes to `experiments/w9/w9_cv.json` and `docs/report/w9_cv.png`).

## 1. The two defects

**D1 — the mode's sign convention is inverted.** [`w9_cv.py:198`](../w9/w9_cv.py#L198) states the
contract — *"the statistic is therefore negated here … every reported rho now has the
conventional sign: positive = correct"* — and negates for `median` and `p25` but **not** for
`mode` ([:214](../w9/w9_cv.py#L214)). The correlation consumes `estimate()` directly under the
banner *"POSITIVE rho is the correct sign"*.

**D2 — the mode's bandwidth floor is in metres and W9/W10 pass pixels.**
[`analyze.py:96`](../..//src/clouds/pipeline/analyze.py): the floor is a hard-coded `25.0` in a
parameter named `bandwidth_m`. Correct for production, which runs on **heights in metres**;
applied by W9/W10 to **disparity in pixels**, where 25 px near-totally smooths a ~37 px-wide
distribution.

## 2. D2 measured: Table 10's "mode moves 1.5 %" is the smoothing

Reproducing W10's own bin computation:

| bandwidth passed to `lowest_prominent_mode(du)` | low mode | high mode | change |
|---|---|---|---|
| default (25-unit floor) | **12.828** | **13.017** | **+1.5 %** — Table 10 exactly |
| 0.75 px | 11.560 | 14.217 | **+23.0 %** |
| 2.0 px | 12.252 | 14.677 | +19.8 % |

With any reasonable bandwidth the mode moves in the same direction and by a comparable
magnitude to the median's +17.5 %. **The "mode moves 1.5 % while the median moves 17.5 %, an
elevenfold difference" is the bandwidth floor, not the atmosphere.**

## 3. D1 measured: R-47 does not survive

W9 re-run, blocked+embargo, best mode level ρ over the six correction families:

| variant | mode best level ρ | median range | pre-registered outcome |
|---|---|---|---|
| recorded (as shipped) | **+0.217** | −0.347 … −0.246 | *"mode correctly signed"* |
| v1 — negation fixed, default bandwidth | **−0.053** | −0.347 … −0.246 | **convention artifact** |
| v2 — negation fixed, 0.75 px bandwidth | **−0.229** | −0.347 … −0.246 | **convention artifact** |

Both corrected variants put the mode on the **same side as the median and p25**: the mode is
**inverted**, not correctly signed. The best correction is `none` in both, i.e. no correction
family rescues a positive sign.

**R-47 — *"the inversion is estimator-dependent: the mode estimator is correctly signed out of
sample (+0.217, blocked+embargo) while the median is inverted"* — is a sign-convention artifact.**

## 4. What this does to the paper

- **§9 / R-47**: the estimator-dependence claim does not hold on the corrected statistic.
- **§10 / Table 10**: the mode row (+1.5 %) is bandwidth-generated; the "shape mechanism"
  argument — *"the median (cumulative mass) moves while the mode (bulk) does not, an elevenfold
  divergence"* — loses both of its inputs. The skewness collapse itself (1.669 → 0.483) is
  computed with an ordinary moment skewness, no bandwidth, and **survives untouched**; so does
  the median shift (+17.5 %) and the pooled/per-frame span distinction (W14).
- **The production estimator is unaffected.** `lowest_mode` runs in height space, where the
  25 m floor is correct; nothing shipped changes.
- These are two more instances of the paper's own §13 pattern — *a quantity read from somewhere
  other than where it was claimed to come from* — and they are the seventh and eighth. Unlike
  the first six, one of them inverted a headline sign.

## 5. Consequence for the planned mode decomposition

The decomposition is still the right next test, but it cannot be scored against the current mode
statistic. It must be pre-registered **after** the two fixes, with an explicit bandwidth in the
correct units and one sign convention across estimators — otherwise it would repeat the W15 §6
failure mode (a null that does not compute the same functional as the observation).

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| re-run | [`w18_mode_rerun.py`](w18_mode_rerun.py) |
| summary | [`w18_mode_rerun.json`](w18_mode_rerun.json) |
| per-variant results | `w18_mode_v1.json`, `w18_mode_v2.json` |
| protected copies | `w9_cv.recorded.json`, `w9_cv.recorded.png` |

Reproduce with `python experiments/w18/w18_mode_rerun.py` (back up → patch → run → restore).
