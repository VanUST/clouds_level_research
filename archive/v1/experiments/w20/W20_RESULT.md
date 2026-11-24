# W20 result — the tail is anomaly-like but not per-match detectable, and it does not explain the inversion

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md). Ran on the W4 dump with the
**production** triangulation convention (centre 320, f = 654, B = 45, a = −0.30) and a
**normalised** ray residual.

## 1. The separation test: the tail is anomaly-like in aggregate

Median per-frame values, top-1 % of `du` versus the body:

| regime | metric | tail | body |
|---|---|---|---|
| low | `conf` | **0.0017** | 0.0056 |
| low | `\|dv\|` | **2.41 px** | 1.37 px |
| low | angular residual | **2.11 px** | 1.25 px |
| high | `conf` | **0.0009** | 0.0123 |
| high | `\|dv\|` | **2.49 px** | 2.09 px |
| high | angular residual | **2.25 px** | 1.91 px |

The tail is lower-certainty and higher-residual in both regimes — consistent with a
mismatch-enriched population.

## 2. The detection test: it is not identifiable per match

Top-1 % budget, recall and lift against the `du`-defined tail:

| score | low recall / lift | high recall / lift | pre-registered criterion |
|---|---|---|---|
| `−conf` | 0.00 / 0.0 | 0.01 / 0.9 | fails |
| `\|dv\|` | **0.06 / 6.0** | **0.06 / 6.0** | fails (recall ≪ 0.5) |
| angular residual | 0.03 / 2.6 | 0.01 / 0.9 | fails |
| combined rank | 0.00 / 0.0 | 0.00 / 0.0 | fails |

**Verdict: NOT MATCHER-DETECTABLE.** No matcher-internal score recalls more than **6 %** of the
tail at a 1 % budget. `|dv|` is the only score with real lift (6×), but it selects a
6 %-enriched set, not the tail. Because the pre-registered criterion failed, **no deployable
filter was applied** and the count-matched null was not needed.

The aggregate separation and the per-match detection therefore disagree — the tail *is*
mismatch-like in distribution but is *not* separable match by match. That closes the "filter the
mismatches in production" route: production cannot remove this tail selectively from the
matcher's own outputs.

## 3. Correction to the "smoking gun" framing

W19 explains the **skewness collapse**. It does **not** explain the **inversion**, and the two
are different observables:

| anomaly | statistic | regime change | tail-sensitive? |
|---|---|---|---|
| skewness collapse | third moment | +1.669 → +0.483 | **yes** — top 1 % carries 110 % → 31 % of it |
| **the inversion** | **median `du`** | **12.40 → 14.19 px** | **no** — a 50th-percentile shift cannot be produced by the top 1 % |

The reported wrong-sign is a **median** (bulk) effect: the reported height is lower in the high
regime because the whole bulk moves (du 12.40 → 14.19 px), while the reference moves the other
way. Removing the top 1 % of matches would not change that. W18 already showed the mode is
inverted too — and the mode, correctly computed, is a bulk statistic.

So the exact position after W19+W20:

- **Explained:** the skewness collapse is an extreme-tail dominance change in a
  mismatch-enriched (but not per-match separable) population.
- **Unexplained:** the inversion is a **bulk** displacement of the disparity distribution —
  the median and the corrected mode both move the wrong way. That is where the central anomaly
  still lives, and it is not a tail phenomenon.

## 4. What this leaves

- No deployable filter: the tail cannot be excised by matcher-internal signals at the required
  precision. A production statistic robust to it can still ignore it (the bulk-basis statistics
  are regime-stable), but that changes the reported *shape*, not the *inversion*.
- The inversion returns to the bulk: the W13 geometry→disparity line (position-dependent,
  regime-dependent), the +16.6 % u-scale (R-16), and the layer-identity confound (R-55) are the
  remaining bulk-facing leads.
- The twelve refutations' scope note stands: #1 (certainty) and #2 (coherence) are bulk
  statistics and do not cover the tail — but W20 now shows the tail is not separable anyway, so
  their verdicts are not rescinded by it.

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| experiment | [`w20_tail_detection.py`](w20_tail_detection.py) |
| result | [`w20_tail_detection.json`](w20_tail_detection.json) |
| figure | `docs/report/w20_tail_detection.png` |

Reproduce with `python experiments/w20/w20_tail_detection.py`.
