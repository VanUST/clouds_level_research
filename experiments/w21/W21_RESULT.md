# W21 result — the bulk inversion is a near-rigid displacement of the whole disparity distribution

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md). Ran on the W15 cache (372 frames,
215 low / 120 high); the per-frame quantile functional, median across frames.

## 1. The shift function

`Δ(q) = Q̄_high(q) − Q̄_low(q)`:

| q | 0.05 | 0.10 | 0.20 | 0.30 | 0.40 | **0.50** | 0.60 | 0.70 | 0.80 | 0.90 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Δ(q) px | +1.00 | +0.82 | +1.65 | +1.82 | +1.89 | **+1.79** | +1.53 | +1.46 | +1.40 | +1.29 | +1.21 |

| statistic | value |
|---|---|
| `flatness` (max deviation over q ∈ [0.10, 0.90]) | **0.727 px** |
| `shape_rms` | 0.362 px |
| `mid_mass_rms` (q ∈ [0.25, 0.75]) | **0.204 px** |
| IQR (q75 − q25) | 3.373 → **3.026 px** |
| `P(du ≥ 16 px)` | 0.064 → **0.196** |

**Pre-registered verdict: MIXED (flatness 0.727 px, between the 0.5 rigid and 1.0 population
thresholds).** Read against the magnitude of the shift, the mixed verdict is dominated by
location: across the mid-quantiles the whole distribution moves **+1.4 to +1.9 px**, while the
shape component is only **0.204 px RMS** (≈ 11 % of the +1.785 px bulk shift).

The residual shape has a systematic structure — Δ(q) is hump-shaped, largest near q ≈ 0.45 and
smaller at both ends — and the IQR **tightens** (3.373 → 3.026 px) while the p1–p99 span widens
(20.14 → 22.69, W14). So the change is a **rigid displacement plus a mild core-tightening with
heavier extreme tails**, which is consistent with W19's tail result and does not require a
population change.

Two readings are explicitly **not** supported:

- **A population change in the ordinary sense.** `P(du ≥ 16)` triples (0.064 → 0.196), but that is
  a CDF value and moves under a location shift by construction — it is not shape-free evidence.
- **A tail-driven bulk shift.** `mid_mass_rms` (0.204) is *smaller* than the full `shape_rms`
  (0.362), so the tails contribute some shape and essentially none of the location (W19/W20).

## 2. What this constrains

The bulk inversion is a **near-uniform +1.6 px displacement of the entire disparity
distribution**, i.e. the high regime's disparity sits ~14 % higher across all quantiles. A
mechanism is now required to produce a **regime-dependent uniform disparity offset**.

It is **not**:

| candidate | closed by |
|---|---|
| spatial sampling on the `u`-scale | W21 §0: Δcentroid `u` = +0.02 px, ≤ 4.5 % explained |
| a tail/mismatch effect | W19/W20 + `mid_mass_rms` < `shape_rms` |
| a mode/median estimator artefact | W18 |
| texture, colour, LRC, slant-path, disparity magnitude | W14–W17 |
| per-pair affine error | R-1 (renderer disproves) |

It **is** consistent with a **scene-dependent matcher bias**: a systematic disparity offset whose
size depends on the scene's texture character (dense overcast vs sparse broken cloud) would move
every quantile together, exactly as measured.

## 3. The decisive next test

The one remaining instrument that can separate *matcher bias* from *physical difference* is the
validated renderer ([`w7_renderer.py`](../w7/w7_renderer.py)): render a cloud at a **known,
fixed height** while varying only the **coverage/opacity** (the overcast → broken axis), and
measure the recovered `du` bias.

- If the recovered `du` shifts uniformly with coverage while the true height is constant, the bulk
  inversion is a **matcher bias**, and the instrument carries a regime-dependent offset that must
  be stated (and can be corrected).
- If the recovered `du` is coverage-invariant, the bias is excluded and the bulk displacement is a
  genuine scene difference — returning the question to the layer-identity confound (R-55).

This is the W16 Part A re-aimed at the right physical variable: **coverage**, not slant path, and
the fixed height is what makes it a bias measurement rather than a mechanism imitation.

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| experiment | [`w21_shift_function.py`](w21_shift_function.py) |
| result | [`w21_shift_function.json`](w21_shift_function.json) |
| figure | `docs/report/w21_shift_function.png` |

Reproduce with `python experiments/w21/w21_shift_function.py`.
