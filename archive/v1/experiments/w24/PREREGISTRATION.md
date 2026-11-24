# W24 pre-registration — the de-aliased regime step, and an instrument channel that can see the rig

Written before any W24 code ran, per guardrail G2.

## 0. What the pre-run measurements already establish

Taken to check the premises of the proposed design; recorded here rather than in the result.

- **The aliasing diagnosis is refuted.** `corr(time, regime)` across runs is **−0.002**: the regime
  label is uncorrelated with run time, so a 300 s bin has no composition trend to alias into a
  time trend.
- **The run count is 17, not 28.** Excluding the 11 unlabelled (`.`) runs from the run-length
  encoding leaves **17 labelled runs over 350 frames**.
- **The first-difference contrast separates the two effects cleanly**, and the jumps flip sign
  with the transition direction:

| statistic | `J_LH` | `J_HL` | regime estimate `(J_LH−J_HL)/2` | drift `(J_LH+J_HL)/2` |
|---|---|---|---|---|
| `b` (intercept) | +0.967 | −0.894 | **+0.930 px** | +0.037 px |
| `median du` | +0.806 | −0.408 | **+0.607 px** | +0.199 px |
| `median dv` | +0.512 | −0.308 | +0.410 px | +0.102 px |

- **The clear-sky `dv` control is uninformative.** The 2025-05-22 field is the W11-B
  hallucination (mean `du` **+37.5 px** against the cloudy day's ~13; slope R² = 0.011). A
  hallucinating matcher cannot report the instrument's state.

## 1. Question

With the aliasing explanation removed, **how much of the apparent regime difference is a discrete
step and how much is slow drift** — and does the instrument channel independently drift with time?

## 2. Design

### 2.1 Primary — the assumption-free contrast

For the 17 labelled runs, per statistic `y ∈ {b, median du, median dv}`:

- `J_LH`, `J_HL` — mean change across adjacent run pairs with **differing** regime labels;
- **regime estimate** `(J_LH − J_HL)/2`, **drift estimate** `(J_LH + J_HL)/2`;
- a **bootstrap CI (10 000 resamples over the 16 transition pairs)** for the regime estimate, and
  a **sign test** on the direction agreement (L→H positive, H→L negative).

A monotonic drift adds the same sign to both directions and cancels in the contrast; the contrast
requires no functional form for the time drift.

### 2.2 Secondary — run-level OLS

`y ~ time + regime` on the 17 run means, reported with the caveat that it assumes a *linear* time
drift.

### 2.3 Instrument control — the rigid-geometry channel

The clear-sky control cannot work (hallucination), so the instrument is measured **inside the
cloudy day** on the channel that is structurally blind to cloud height: **`dv`**. A rigid rig
change (relative translation/rotation of the cameras) appears as a **low-order spatial field**,
whereas cloud-matching error appears as scene-shaped structure.

Per run, fit `dv ≈ c0 + c1·u + c2·v` over the run's matches and track `c0, c1, c2` against time.
A rigid instrument change must move these low-order coefficients with time; scene noise will not.

The clear-sky day is reported as a **declared-uninformative** control.

## 3. Pre-committed reading rules

- **regime step confirmed** if the contrast regime estimate is positive with a bootstrap 95 % CI
  excluding 0 **and** the sign test rejects symmetry at p < 0.05, for `b` or `median du`;
- **drift dominates** if the regime estimate's CI covers 0 while the run-level time coefficient
  implies `|Δy| ≥ 1 px` over the session;
- **instrument channel active** if any of `c0, c1, c2` shows a time slope with R² ≥ 0.3;
- **step fraction** = regime estimate ÷ the unconditional mean difference, reported (not
  thresholded), because it is the quantity the inversion's interpretation depends on.

## 4. What would falsify each claim

| claim | falsifier |
|---|---|
| a regime step exists | the contrast CI covers 0, or `J_LH ≈ J_HL` |
| time drives the apparent difference | the contrast estimate ≈ the unconditional difference |
| the rig drifts | `c0, c1, c2` show no time structure |

## 5. Constraints

G1 (ceilometer labels only); G3 (all thresholds fixed here); 17 runs are the independent samples,
not 372 frames and not 27 bins. No mechanism claim (thermal vs mechanical) is made.

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w24/PREREGISTRATION.md` |
| experiment | `experiments/w24/w24_run_contrast.py` |
| result | `experiments/w24/w24_run_contrast.json` |
| figure | `docs/report/w24_run_contrast.png` |
