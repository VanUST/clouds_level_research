# W19 pre-registration — extreme-tail decomposition of the skewness collapse

Written before any W19 code ran, per guardrail G2.

## 0. What W19 targets, and what it deliberately does not

W18 removed the paper's mode/median "shape mechanism". The surviving distributional fact is the
**skewness collapse** (per-frame 1.669 → 0.483). A pre-run measurement re-aims the test away from
mode-finding:

| quantity | low | high |
|---|---|---|
| ceilometer H1 (2410 m) → du / H2 (3880 m) → du | 12.21 / 7.59 px | — |
| layer separation vs per-frame sd | **4.63 px / 4.03 px = 1.15** | — |
| per-frame p99 du → height | 18.30 px → 1608 m | 19.90 px → 1479 m |
| top-1 % share of the third moment | **105.3 %** | **69.3 %** |
| skew after clipping at p99 | −2.300 | −2.670 |

Two consequences, fixed before measuring:

1. **Mode decomposition is not the primary test.** separation/σ = 1.15 is far below the ≈ 2
   needed for a two-component mixture to be bimodal, so a KDE returns one mode even if both
   layers are present; and the skewness signal is carried by the **top 1 % of matches**, which a
   density-mode statistic on the bulk is blind to by construction.
2. **The tail is on the low-height side, not at H2.** Positive skewness is a large-`du` (low
   height) tail at ~1.6 km, *below* H1, and the high regime's tail is absolutely **larger**
   (p99 19.90 vs 18.30), so no component disappears in absolute terms. The collapse is relative.

## 1. Hypothesis

The skewness collapse is a change in the **dominance of the extreme right tail** over a
persistently left-skewed bulk, not the disappearance of a second layer.

## 2. Primary metrics (bandwidth-free)

Per frame, with `z = (du − mean) / sd`:

- `tail_share(r)` = Σ z³ over the top `r` % of matches ÷ Σ z³ over all matches, for
  `r ∈ {0.5, 1, 2, 5}`;
- **clipped skewness** at p99 / p95 / p90 (winsorised);
- **absolute tail location**: p99 and p99.9 of `du`, and the paraxial height `f·B/du`
  (`f = 654`, `B = 45`; documented as a monotone conversion — tail *comparison* is unaffected by
  the paraxial bias).

All reduced by the median across frames within each regime.

## 3. Pre-committed reading rules

- **tail-dominance change** if `|Δ tail_share(1 %)| ≥ 15` percentage points **and**
  `|Δ clipped skew (p99)| ≤ 0.5` — i.e. the extreme tail loses dominance while the bulk is
  stable;
- **bulk change** if `|Δ clipped skew (p99)| > 0.5`;
- **layering** only if the low-regime p99 sits at H2's expected `du` (7.59 px, i.e. a *smaller*
  disparity) — the pre-run measurement says it does not (18.30 px), so this branch is expected to
  fail and is reported for completeness.

## 4. Secondary (descriptive, not scored)

The KDE mode family with a pre-registered bandwidth set `{0.5, 0.75, 1.0, 1.5, Silverman}` on
`du` in **pixels** (fixing W18's unit defect), using the existing `lowest_prominent_mode` (which
already returns every prominent mode in `info["modes"]`). Report the fraction of frames with
≥ 2 prominent modes per regime and per bandwidth. This is expected to be ≈ 0 and is recorded as
the descriptive answer to the layering question, not as the primary test.

## 5. What would falsify each claim

| claim | falsifier |
|---|---|
| the collapse is extreme-tail dominance, not a bulk change | clipped skewness moves by > 0.5 |
| the tail is a single-layer phenomenon | the low-regime p99 sits at H2's expected du (layering branch passes) |
| the modes are unresolvable | ≥ 2 prominent modes appear in a material fraction of frames at a sane bandwidth |

## 6. Constraints

G1 (the ceilometer is used only to *label* regimes and layer heights, never inside a statistic);
G3 (every threshold above is fixed here); the paraxial height conversion is documented as
approximate.

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w19/PREREGISTRATION.md` |
| experiment | `experiments/w19/w19_tail_decomposition.py` |
| result | `experiments/w19/w19_tail_decomposition.json` |
| figure | `docs/report/w19_tail_decomposition.png` |
