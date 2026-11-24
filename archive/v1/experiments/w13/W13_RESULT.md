# W13 result — the Δv coupling splits, and the reference's "rise" is a layer change

Both items were pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md) before any code
ran. The result is one split verdict and one strong candidate.

## Part A — the Δv–du coupling: persistence, but not a global term

| estimator | low regime | high regime | n (low / high) |
|---|---|---|---|
| `r_raw` | +0.2580 | +0.2562 | 2,505,848 / 1,398,695 |
| `r_partial` (controls linear `u, v`) | +0.2527 | +0.2409 | — |
| `r_res` (out-of-sample per-cell subtraction) | **+0.2190** | **+0.2187** | — |

**The pre-registered §2.2 reading rule fires `depth_dependent_geometric_candidate`** — both
`r_res` and `r_partial` stay at or above 0.15. The coupling is *not* the flat static field:
subtracting the per-cell `(du, dv)` field out of sample removes only ~15 % of it
(0.258 → 0.219), and a purely linear control leaves essentially all of it.

**But the two secondary tests override that reading for the "global term" interpretation:**

| test | result | pre-committed rule |
|---|---|---|
| per-cell slope homogeneity (8×8 cells) | median slope +0.160, **IQR 0.279** (1.74× the median), ρ(slope, u) = −0.13, **ρ(slope, v) = +0.39** | strongly position-dependent ⇒ residual rectification/distortion, **not a global baseline term** |
| Amendment B (session halves) | cross-half r = **−0.105** | < 0.7 ⇒ not a stable/geometric term |

So the honest verdict is a **split**: the coupling survives both corrections (it is not the
static pattern re-expressing itself), but its slope is strongly position-dependent and its
per-frame value is not time-stable. **A vertical-baseline term predicts one constant slope
everywhere and at all times; the data show neither.** The surviving coupling is consistent with
a spatially structured residual-rectification/calibration error with some depth-correlated
component, i.e. the **position-dependent** branch, and it stays a candidate.

**Pre-registration gap, recorded:** §2.2 and §2.3 were written as separate rules and were not
composed. They fired in opposite directions, and the resolution above (§2.3 and Amendment B
govern the "global" reading, §2.2 governs the "is it the static field" question) is a *post-hoc*
reading. It should have been specified before the run.

## Part B — the reference's "rise" coincides with its own second layer

Pre-registered verdict: **LAYER-SWITCH CANDIDATE.** The numbers are sharper than the rule
required:

| quantity | value |
|---|---|
| low-regime H1 (reported base) | median **2410 m**, IQR 2340–2500, n = 367 |
| low-regime H2 (second layer, same slots) | median **3880 m**, IQR 3230–4720, n = 185 |
| high-regime H1 (reported base) | median **3900 m**, IQR 3780–3980, n = 492 |

- `\|high H1 − low H2\|` = **20 m**; `\|high H1 − low H1\|` = **1490 m**.
- **71.7 %** of high-regime H1 samples lie within ±150 m of the low-regime H2 median;
  **0 %** lie within ±150 m of the low-regime H1 median.
- KS(low H1, high H1) = **1.000** (p = 1.7e−253) — the two reported bases are *completely
  disjoint*. KS(low H2, high H1) = 0.317 (p = 1.7e−12) — overlapping but not identical
  (the high-regime base is the tighter distribution).

**The reference's "high regime" base is the layer it was already reporting as H2 while the base
was low.** The apparent 1540 m rise is, at the level of the reported series, the instrument
ceasing to report the low layer and returning the persistent upper layer instead.

**A framing correction, forced by the data.** The regimes are not a one-way transition: the
window contains **44 runs** of low/mid/high alternating, with both regimes present in every hour
from 12:00 to 17:00 MSK. This is *repeated layer-identity switching*, not a passage from one
regime to another. The paper's §2/§6 description ("a transition from a low, thick, overcast
regime to high broken cloud") describes the aggregate composition, not the time series.

### What Part B does not decide

1. **Why the low layer stops being reported.** H1/H2 alone cannot separate "the low cloud
   dissipated" (a genuine rise) from "the algorithm stopped reporting it" (a reference
   failure). Only the raw DOL-2 backscatter profile could — which is exactly the artefact
   proposal 5 asked for and the reason it was recorded as not runnable
   ([`docs/results/negative-results.md`](../../docs/results/negative-results.md)).
2. **The within-regime dynamics inversion is untouched.** R-29 remains: inside the low regime
   the levels agree to +111 m while the correlation is still −0.473. A layer-identity effect
   reframes the *level* comparison across regimes; it does not explain the wrong sign *within*
   one.

## What this changes

- The Δv–du coupling is **real but not a clean depth term**: it is position-dependent and
  time-unstable, so the vertical-baseline reading is disfavoured and a residual-rectification
  reading survives. It stays a candidate.
- **The reference-level comparison across regimes is confounded by layer identity.** Any
  statement of the form "the reference rises by 1540 m while the estimate falls by 297 m" is
  comparing two different reported layers, not one rising base. The regime labels are a
  *reporting* state, and the correct between-regime comparison needs a layer-resolved reference
  or a footprint-matched one.

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| Part A | [`w13_dv_coupling.py`](w13_dv_coupling.py) · [`w13_dv_coupling.json`](w13_dv_coupling.json) |
| Part B | [`w13_h2_layer.py`](w13_h2_layer.py) · [`w13_h2_layer.json`](w13_h2_layer.json) |
| figures | `docs/report/w13_dv_coupling.png`, `docs/report/w13_h2_layer.png` |

Reproduce with `python experiments/w13/w13_dv_coupling.py` and
`python experiments/w13/w13_h2_layer.py`.
