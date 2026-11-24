# W15 result — local geometry modulates the shape, but the regime change is not a mixture shift

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md). 372 frames, four
Gaussian-derivative scales (σ = 0.5, 1.5, 5.5, 10.8 px), per-frame strata reduced by the
median across frames, permutation null that maximises across the same four scales.

## 1. Both stratifications are significant — the first positive local result

| stratification | `M_span` | null 97.5 % | `M_skew` | null 97.5 % |
|---|---|---|---|---|
| gradient-magnitude terciles | **21.61** | 0.92 | **2.04** | 0.82 |
| aperture bins | **29.91** | 0.97 | **1.66** | 0.80 |

Both exceed the null by more than 20×. The per-match shape **does** depend on local geometry —
unlike W14's global texture null and W6's 3 px orientation null, which this extends.

## 2. The stratum contrast is regime-dependent and flips sign

`Δ` = top stratum minus bottom stratum (top = highest gradient / most aperture-limited),
median across frames, in px:

| scale | magnitude Δspan (low / high) | aperture Δspan (low / high) |
|---|---|---|
| 3 px | −17.41 / +7.05 | −17.25 / +3.33 |
| 9 px | −21.61 / +0.33 | −20.41 / +2.04 |
| 33 px | −17.50 / +2.61 | −24.13 / +5.92 |
| 65 px | −16.18 / +6.68 | **−26.10 / +29.91** |

In the **low** regime, high-gradient and aperture-limited matches are **much tighter** than
interiors (−16 to −26 px of span). In the **high** regime that contrast collapses or reverses,
reaching **+29.91 px** for the aperture axis at 65 px. The aperture effect grows monotonically
with scale and peaks at S4, so by the pre-registered rule it is **morphological**, not a
noise-scale artifact. `Δskew` follows the same pattern (edges less skewed in the low regime).

## 3. The pre-registered mixture account fails

The regime span change on the per-frame basis is **+2.54 px** (20.14 → 22.69; note the pooling
aside below). Predicting it from the change in stratum **fractions**, holding each stratum's
low-regime span:

| scale | predicted Δspan from the mixture | fraction of observed |
|---|---|---|
| 3 px | −0.17 | −7 % |
| 9 px | +0.03 | 1 % |
| 33 px | −0.18 | −7 % |
| 65 px | −0.54 | −21 % |

The mixture predicts **at most 1 %** of the regime span change, against the pre-registered
threshold of 50 %. **The regime shape change is not a shift in the mixture of local
geometries.** Since the stratum *contrast* is large and regime-dependent while the stratum
*fractions* barely move, the change must be in **how local geometry maps to disparity**, not in
which geometries are present.

### A percentile subtlety, checked and stated

The regime-median **overall** span (20.1 / 22.7 px) is *smaller* than every stratum's median span
(3 px, low: 44.3 / 39.0 / 26.9 px). That is not an error: `p99 − p1` is an **order statistic,
not a range**, and mixing populations with different tail densities can move the union's 1st and
99th percentiles *inside* a stratum's. Verified per frame — frame 0: overall 43.6 px against
strata 59.8 / 44.3 / 28.0 px. The same reasoning is why the mixture prediction is near zero
even though the strata differ so much: the fractions do not move.

## 4. A basis point that repeats W14's lesson

On the per-frame median basis the regime span grows ×1.13 (20.14 → 22.69). The paper's
"span ×2.2" (37.0 → 81.7) is the **pooled** statistic, and W14 already showed pooling reverses
the skewness sign. So the ×2.2 tail growth, like the skewness collapse, is a pooled-basis
quantity; on the per-frame basis the regime span change is small. Any mixture account phrased
against ×2.2 is comparing a pooling artifact to a per-frame decomposition.

## 5. What this leaves

- **Established:** local geometry (gradient magnitude and the aperture coordinate) strongly and
  significantly modulates the per-match disparity shape, at every scale tested, with a
  regime-dependent sign; the aperture effect is scale-monotonic (morphological).
- **Falsified:** the shape change is a mixture shift over those local geometries.
- **Open:** why the geometry→disparity mapping itself differs between regimes. That is now the
  sharpest unresolved question, and it is a within-stratum effect: the same edge type produces a
  tight distribution in the low regime and a wide one in the high regime.

## 6. Method note (recorded before the numbers are read as final)

The first rewrite of this script computed its permutation null by maximising over **frames**
rather than reducing each stratum by the regime median across frames, inflating the null to
~30 px and returning "not significant". The corrected null applies the *same* statistic as the
observation (regime median across frames, then top minus bottom, maximised across scales) and
reproduces the earlier magnitude numbers. The null is only a null if it computes the same
functional of the data.

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| experiment | [`w15_local_geometry.py`](w15_local_geometry.py) |
| geometry cache (regenerable) | `w15_geometry_cache.npz` |
| result | [`w15_local_geometry.json`](w15_local_geometry.json) |
| figure | `docs/report/w15_local_geometry.png` |

Reproduce with `python experiments/w15/w15_local_geometry.py` (cache rebuild ~3 min; analysis
~6 min).
