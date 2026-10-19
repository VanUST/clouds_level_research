# W21 pre-registration — decomposing the bulk displacement (location vs population)

Written before any W21 code ran, per guardrail G2.

## 0. Why this test, and why not the centroid

The bulk inversion is now a single hard fact: the stereo's own **median** `du` moves
**12.40 → 14.19 px** between regimes (paraxial height ~2373 → ~2075 m) while the reference rises.
The W21 centroid/sampling hypothesis is **refuted by measurement before coding**: the matched
points' mean `u` differs by **+0.02 px** between regimes (median `u`: identical), so the `+16.6 %`
`u`-scale can carry at most ~0.08 px of the +1.785 px shift (≤ 4.5 %). R-25 explains why — RoMa
emits a fixed grid over the whole crop, so the sampling is spatially identical by construction.

What remains is to ask **what kind of displacement it is**.

## 1. Question

Is the +1.785 px bulk shift a **rigid location shift** of the whole disparity distribution, or a
**population/shape change** (mass moving between components)?

## 2. Method — the shift function

For each frame, the quantile vector `Q(q)` of `du`, `q ∈ {0.05, 0.10, …, 0.95}`. Reduced by the
median across frames within each regime, giving `Q̄_low(q)`, `Q̄_high(q)` and

```
Δ(q) = Q̄_high(q) − Q̄_low(q)
```

`Δ(q)` constant in `q` is a rigid translation; `Δ(q)` varying is a population/shape change.

Supporting statistics:

- `flatness` = `max_q |Δ(q) − mean_q Δ(q)|` over `q ∈ [0.10, 0.90]`;
- `shape_rms` = RMS of `Δ(q) − Δ(0.50)` over the same range;
- `mid_mass_rms` = the same computed only over `q ∈ [0.25, 0.75]`, which is insensitive to the
  W19/W20 tail;
- the **low-height mass fraction** per frame, `P(du ≥ 16 px)` (apparent height ≲ 1.8 km), by
  regime — a direct population probe that needs no mode resolution.

The ceilometer is used **only to label regimes** (G1).

## 3. Pre-committed reading rules

- **rigid location shift** if `flatness ≤ 0.5 px`;
- **population/shape change** if `flatness > 1.0 px`;
- otherwise **mixed**, reported with the profile.

If the shift is rigid, the mechanism is a **uniform bias in the disparity field** between
regimes, and the candidates narrow to the R-55 layer-identity confound and a within-population
displacement. If the shift is a population change, the mechanism is a change in which matches are
present.

## 4. What would falsify each claim

| claim | falsifier |
|---|---|
| the shift is rigid | `Δ(q)` varies by > 1.0 px across the mid-quantiles |
| the shift is a population change | `Δ(q)` is flat and `P(du ≥ 16)` is unchanged |
| the tail explains the bulk | `mid_mass_rms` is comparable to the full `shape_rms` |

## 5. Constraints

G1 (ceilometer used only as a regime sort); G3 (all thresholds fixed here); the per-frame
functional (per-frame quantiles, median across frames), never the pooled basis.

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w21/PREREGISTRATION.md` |
| experiment | `experiments/w21/w21_shift_function.py` |
| result | `experiments/w21/w21_shift_function.json` |
| figure | `docs/report/w21_shift_function.png` |
