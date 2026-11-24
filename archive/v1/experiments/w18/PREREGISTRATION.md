# W18 pre-registration — two mode defects, and the W9 re-run

Written before any W18 code ran, per guardrail G2.

## 0. The two defects this corrects

**D1 — the mode statistic's sign convention is inverted in W9's analysis.**
[`w9_cv.py:198`](../w9/w9_cv.py#L198) documents the contract: *"The statistic is therefore
negated here (a monotone transform of height in disparity space), and every reported rho now has
the conventional sign: positive = correct."* The `median` and `p25` branches negate; the `mode`
branch returns `lowest_prominent_mode(du)` **un-negated**, and the correlation consumes
`estimate()` directly under the printed banner *"POSITIVE rho is the correct sign"*. Verified at
per-frame level on the 372-frame basis:

| statistic | negated? | Spearman ρ vs reference |
|---|---|---|
| median(du) | yes | −0.414 |
| p25(du) | yes | −0.298 |
| mode(du), default bw | **yes (contract)** | **−0.159** |
| mode(du), default bw | no (as shipped) | +0.159 |
| mode(du), 0.75 px bw | **yes (contract)** | **−0.315** |
| mode(du), 0.75 px bw | no (as shipped) | +0.315 |

**D2 — the mode's bandwidth floor is in metres and W9/W10 pass pixels.**
[`analyze.py:96`](../..//src/clouds/pipeline/analyze.py): `bandwidth_m = max(1.06*sd*n_eff**(-0.2), 25.0)`.
The function is correct for its **production** use on **heights in metres**; W9/W10 call it on
**`du` in pixels**, where the floor is 25 px on a distribution ~37 px wide. Reproducing Table 10's
own computation: default bandwidth gives 12.828 → 13.017 (+1.5 %, exactly Table 10); a 0.75 px
bandwidth gives 11.560 → 14.217 (**+23.0 %**).

Neither defect is in the production estimator, which runs in height space. Both are in the
analysis uses that produced the paper's estimator-dependence result (R-46/R-47) and the Table 10
mode row.

## 1. Hypothesis and pre-committed outcome

R-47 claims *"the mode estimator is correctly signed out of sample (+0.217, blocked+embargo)
while the median is inverted (−0.347 to −0.246)"* and §10 builds the shape mechanism on that
divergence.

**The re-run corrects the mode statistic only** — negated (D1) and with an explicit bandwidth
(D2) — and recomputes the identical cross-validation.

- **R-47 survives** iff the corrected mode's `blocked+embargo` level ρ remains **> 0**.
- **R-47 is a convention artifact** iff the corrected mode's `blocked+embargo` level ρ is **< 0**,
  i.e. the mode is inverted like the median and p25.

## 2. Design (faithful re-run, nothing else changed)

- `w9_cv.main()` is imported and executed unchanged except that `w9_cv.estimate` is replaced.
- CV schemes, folds, RNG seed, corrections and the other estimators are untouched.
- **V2 (primary):** mode negated **and** `bandwidth_m = 0.75` px (pre-registered).
- **V1 (isolating D1):** mode negated, **default** bandwidth — so the sign defect is separated
  from the unit defect.
- The recorded artefacts (`experiments/w9/w9_cv.json`, `docs/report/w9_cv.png`) are **backed up
  and restored**; the patched outputs are written to `experiments/w18/`.

## 3. What would falsify each claim

| claim | falsifier |
|---|---|
| D1 is a real sign-convention defect | negating the mode leaves its ρ unchanged |
| D2 is a real unit defect | the default and 0.75 px bandwidths give the same mode |
| R-47 survives correction | corrected mode `blocked+embargo` level ρ < 0 |

## 4. Constraints

No change to the production pipeline; no change to any recorded artefact; the paper's §9/§10
claims are reported against these numbers, not rewritten. G1/G3 apply as usual.

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w18/PREREGISTRATION.md` |
| re-run | `experiments/w18/w18_mode_rerun.py` |
| corrected output | `experiments/w18/w18_mode_rerun.json` |
| recorded (protected) | `experiments/w18/w9_cv.recorded.json`, `w9_cv.recorded.png` |
