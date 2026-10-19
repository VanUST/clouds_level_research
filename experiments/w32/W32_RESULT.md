# W32 result — what produces the measured height

Descriptive decomposition, no hypothesis test. Reproduce:
`python experiments/w32/w32_decomposition.py`.

§8 reports that a linear `u`-gradient "accounts for 66 % of the variance". That number has been
read as a share of the field. It is not: it is the fraction of the **static map's** variance, and
the static map is itself a small part of the level. W32 makes the denominators explicit, adds the
height equivalents, and reports the population dependence.

## Decomposition

```
d(u,v,t) = μ + β(u,v) + α(t) + ε(u,v,t)
```

`μ` level · `β` static spatial · `α` temporal · `ε` within-cell scatter. Every term is a median or
an IQR: the per-match disparity is heavy-tailed (R-63, the top 1 % carries 110 % of the third
moment), so a second-moment ANOVA is dominated by a few mismatches and is not well-posed.

## The three populations

| term | clustered (R-16 basis) | raw grid, 2.22 h | raw grid, 8 h |
|---|---|---|---|
| frames / cells | 161 / 863 | 386 / 1024 | 933 / 1024 |
| level `μ` | 14.74 px / **1865 m** | 13.04 px / **2258 m** | 14.68 px / **2005 m** |
| static `β` sd | 0.85 px / **108 m** | 1.87 px / **325 m** | 2.23 px / **304 m** |
| — of which `u`-ramp | 2.55 px / 323 m | 4.35 px / 753 m | 4.80 px / 656 m |
| — `u`-ramp `R²` within `β` | **0.633** | **0.448** | **0.387** |
| temporal `α` sd | 0.76 px / **96 m** | 2.23 px / **386 m** | 1.71 px / **233 m** |
| scatter `ε` IQR | 0.90 px / **114 m** | 2.11 px / **365 m** | 1.69 px / **231 m** |

## Findings

1. **The 66 % is population-specific.** On the clustered pipeline output the `u`-ramp explains
   **63 %** of the static map, reproducing R-16 (0.663). On the raw RoMa grid it explains
   **39–45 %** — still the largest single spatial term, but not two thirds.
2. **The static map is 2.4× larger on the raw grid** (0.85 px → 1.87–2.23 px). The paper's 0.84 px
   and the refutations' match population are not the same object.
3. **The level is an order of magnitude above every perturbation**: ~2000 m against 100–750 m.
4. **The three perturbations are comparable to each other** — static 108–325 m, temporal 96–386 m,
   scatter 114–365 m. No single term dominates by an order of magnitude.
5. **The temporal term is suppressed, not absent.** The reported height moves 297 m against the
   reference's 1540 m (ratio 0.19), consistent with 0.24 raw and 0.12 delivered (R-13).

## What this corrects

The paper's §8 sentence, and this project's own summaries, implied that the static field dominates
the variance. It dominates the **spatial pattern** of the frame statistic; it does not dominate the
field. The correct statement is:

> The level is a measurement, the spatial structure is calibration, the response is a suppressed
> signal, and the scatter is the mismatch tail.

## Limit

One session, one day, three populations of the same imagery. The decomposition is descriptive: it
has no threshold and cannot be "refuted", only re-measured on other data. The `heights.npz` basis is
a 167-frame clustered subset; W32 uses the 161 frames that supply ≥200 matches per cell.

## Artefacts

| item | file |
|---|---|
| experiment | [`w32_decomposition.py`](w32_decomposition.py) |
| result | [`w32_decomposition.json`](w32_decomposition.json) |
| figure | `docs/report/w32_decomposition.png` |
| paper | `paper/main.tex` §8.1, Table 9 |
