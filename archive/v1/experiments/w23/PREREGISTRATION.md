# W23 pre-registration — the bulk inversion is a time drift, and `dv` drifts with it

Written before any W23 code ran, per guardrail G2. Pre-run measurements that motivate it are
recorded in §0; they were taken to check the premises of the proposed design, not to score it.

## 0. Pre-run measurements (premise checks, before this pre-registration)

**The proposed spatial gate is a no-op.** `IQR(u)` is **314–317 px in all 372 frames** — RoMa
emits a fixed grid across the whole crop (R-25), so no frame is spatially localised. A
pre-registered `IQR(u) > 100 px` filter would retain **372/372** frames and create a false
impression of a robustness check. It is not adopted as a gate.

**The regimes are interleaved, not a time block.** Run-length encoding the regime sequence gives
**28 runs over 372 frames, median run length 10 frames** (~100 s). Time and regime are therefore
separable — which is what makes the confound testable rather than circular.

**The median `du` drifts with time, and the regime effect collapses when time is controlled.**

| model (per-frame median `du`) | coefficient | R² |
|---|---|---|
| regime only | `regime_H` = **+1.339 px** (se 0.231) | 0.092 |
| time only | **+2.044 px/h** (se 0.136) | **0.405** |
| time + regime | time +1.922 px/h, `regime_H` = **+0.615 px** | 0.423 |

Blocked to 27 five-minute bins: `corr(du, time) = +0.781`, `corr(du, regime) = +0.292`; joint
OLS gives time **+2.205 px/h** and `regime_H` = **+0.344 px**.

**`dv` drifts too** — and `dv` is insensitive to cloud height, so this is rig-level evidence:
per-frame `dv` slope **+0.518 px/h** (R² 0.051); blocked joint model **+0.650 px/h**.

## 1. Hypothesis

The bulk inversion is a **time-dependent instrument drift** in the rig's relative alignment,
manifesting as a near-rigid offset in `du` that correlates with the cloud regime only because the
regime label is itself time-varying.

## 2. Design

Per frame, on the 372-frame aligned basis:

- `b` — the intercept of `du = a·(u − 320) + b`, the uniform offset of the disparity field;
- `a` — the `u`-slope (reported, to show the fit is stable);
- `median du`, `median dv` — non-parametric controls;
- `t` — hours from the session start; the regime label (ceilometer, sort only, G1).

Models: (i) `y ~ regime`; (ii) `y ~ t`; (iii) `y ~ t + regime`; each per-frame **and** blocked to
five-minute bins (the blocked form is authoritative, because the 10 s cadence makes per-frame
standard errors optimistic). `y ∈ {b, median du, median dv}`.

A **solar position** covariate is reported but is **not** treated as separable: over a single
2.2 h morning, solar azimuth and time are near-collinear, so a solar correlation cannot
distinguish thermal from solar-geometric causation. That is stated before measuring.

## 3. Pre-committed reading rules

- **time drift dominates** if, in the blocked joint model on `b` (or `median du`), the time
  coefficient is significant with `|Δt| ≥ 1 px` over the session **and** the regime coefficient is
  `< 50 %` of its block-1 value;
- **regime effect survives** if the blocked regime coefficient stays `> 50 %` of its block-1 value;
- **rig-level drift** is supported if `dv` itself shows a blocked time drift `≥ 0.3 px/h`.

## 4. What would falsify each claim

| claim | falsifier |
|---|---|
| the inversion is a time drift | the blocked regime coefficient survives time control |
| the drift is rig-level | `dv` shows no time drift |
| the drift explains the regime difference | the blocked time term is smaller than the regime difference |

## 5. Constraints

G1 (ceilometer labels only); G3 (thresholds fixed here); per-frame functional with the blocked
reduction as the authority. No claim is made about the *mechanism* (thermal vs mechanical vs
electronic) — only about the time dependence, which is what the data can decide.

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w23/PREREGISTRATION.md` |
| experiment | `experiments/w23/w23_time_drift.py` |
| result | `experiments/w23/w23_time_drift.json` |
| figure | `docs/report/w23_time_drift.png` |
