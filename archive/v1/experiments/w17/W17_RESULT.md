# W17 result — Part B: the edge widening is not a disparity-magnitude effect

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md). Part B ran on existing data
(W15 cache + match dump); no renderer, no GPU. Part A (the W8 superposition re-score) remains.

## 1. The premise, measured

| regime | measured median du |
|---|---|
| low | **12.27 px** |
| high | **14.07 px** |

The high regime has the **larger** measured disparity, the opposite of the "7–10 px vs
13–15 px" premise. A "spread grows at small disparity" resolution confound therefore predicts
*narrower* high-regime spread, which makes this a two-sided falsifier.

## 2. Matched-disparity comparison (non-circular metric)

`R_bin = median|dv|_high / median|dv|_low` at matched `du` bins. `|dv|` is the perpendicular
residual — an error proxy independent of `du` — so neither quantity is binned by the thing whose
spread is measured.

| stratum | per-bin R | median R | pre-registered verdict |
|---|---|---|---|
| `mag2` (top gradient tercile) | 6–9: **1.39**, 9–12: 1.12, 12–15: 1.16, 15–20: 1.04 | **1.137** | **mixed** |
| `ap2` (aperture-limited) | 9–12: 1.06, 12–15: **1.26**, 15–20: 1.06 | **1.059** | **mixed** |

At matched disparity the high-regime error proxy is only **6–14 % larger** (medians), with one
bin at 1.26–1.39. The pre-committed rule (≥ 1.2 ⇒ regime-specific; ≤ 1.1 with no bin > 1.2 ⇒
magnitude-driven) returns **mixed** for both strata.

**Read against W15, this is the informative part:** W15's edge-stratum span difference is
**~3×** (per-frame span 26.9 → 85.7 px at 3 px scale), while the matched-disparity error proxy
differs by **~6–14 %**. A disparity-magnitude resolution effect is therefore **far too small to
account for the W15 widening.**

## 3. Stratum-specific slopes — and an inconsistency

Within-regime slope of `|dv|` on `du`, restricted to each stratum:

| stratum | low | high |
|---|---|---|
| `mag2` | **+0.2334** ± 0.0008 | +0.1381 ± 0.0011 |
| `ap2` | +0.0560 ± 0.0006 | **+0.0979** ± 0.0011 |

The two "edge" definitions order the regimes **oppositely**: the gradient-tercile edge has the
steeper slope in the *low* regime, the aperture-limited edge in the *high* regime. Pooled over
all matches (W13) the slopes are +0.198 (low) and +0.169 (high), so both strata differ
significantly from the pooled value, in opposite directions. There is no single "edge stratum
slope" to report, and the pre-registered slope-consistency check therefore does **not** pass
cleanly.

## 4. Verdict and its limit

- **Not a disparity-magnitude effect.** At matched disparity the high-regime error proxy is only
  6–14 % larger against a ~3× span difference, and the direction of the naive confound is
  inverted by the measured disparity values.
- **Limit, stated:** `|dv|` is the *perpendicular* residual; W15's span is the spread of `du`
  (along-epipolar). A matcher can widen `du` without widening `dv` — e.g. along-epipolar
  ambiguity — so `|dv|` is an imperfect proxy for resolution error in the `du` direction. The
  test therefore bounds the *perpendicular* error channel, and does not exclude a matcher bias
  that acts purely along the epipolar line.
- **W15's regime-dependent geometry→disparity mapping survives this control**, still unexplained.

## 5. Part A, still to run

The W8 superposition re-score is unchanged in plan: re-run `w8_superposition.py` with the
per-(H, α) per-frame disparity retained, report the **α = 1 skewness as the reachability gate**
before scoring any α, and record the result as *inconclusive by reachability* if the procedural
cloud layer is not at least as skewed as the observed low regime (1.669).

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| Part B | [`w17_disparity_magnitude.py`](w17_disparity_magnitude.py) · [`w17_disparity_magnitude.json`](w17_disparity_magnitude.json) |
| figure | `docs/report/w17_disparity_magnitude.png` |

Reproduce with `python experiments/w17/w17_disparity_magnitude.py`.
