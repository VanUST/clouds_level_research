# W19 result — the skewness collapse is extreme-tail dominance, and the tail is not a cloud layer

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md). Ran on the W15 cache (372 frames);
bandwidth-free by design, so it is not exposed to either W18 defect.

## 1. The verdict

| quantity | low | high | change |
|---|---|---|---|
| raw skewness | **+1.669** | **+0.483** | −71 % |
| top-1 % share of the third moment | **110 %** | **31 %** | **−78.6 pp** |
| clipped skewness at p99 | −2.300 | −2.670 | −0.37 (stable) |
| clipped skewness at p90 | −2.869 | −3.131 | −0.26 (stable) |

**Pre-registered verdict: EXTREME-TAIL DOMINANCE CHANGE** — the top-1 % share falls 78.6 pp while
the winsorised bulk skewness is essentially unchanged. The bulk is **persistently and strongly
left-skewed** in both regimes; the positive raw skewness is an extreme **right** tail
overwhelming it, and the collapse is that tail losing its dominance.

The full profile shows the effect is monotone in how extreme the tail is:

| top r % | 0.5 % | 1 % | 2 % | 5 % |
|---|---|---|---|---|
| low share | 105 % | 110 % | 114 % | 119 % |
| high share | 21 % | 31 % | 48 % | 83 % |

The more extreme the cut, the larger the collapse — which is what a tail-dominance change looks
like and what a bulk change does not.

## 2. Where the tail sits

| regime | p99 du → height | p99.9 du → height |
|---|---|---|
| low | 18.30 px → **1608 m** | 55.05 px → **535 m** |
| high | 19.90 px → **1479 m** | 57.12 px → **515 m** |

The extreme tail (0.1 % of matches, ~12 per frame) sits at **~500 m** — far below any cloud the
ceilometer reports (H1 2410 m, H2 3880 m). That is a **mismatch-like** population, not a layer.
And the layering branch of the pre-registered rule fails as predicted: the low-regime p99 is
18.30 px, not H2's expected 7.59 px.

## 3. The mode decomposition answers the layering question — negatively, and for the predicted reason

| bandwidth (pixel units) | low, % frames with ≥ 2 modes | high |
|---|---|---|
| 0.5 px | 14.4 % | 15.0 % |
| 0.75 px | 7.0 % | 5.8 % |
| 1.0 px | 3.3 % | 4.2 % |
| 1.5 px | 0.0 % | 1.7 % |
| Silverman (≈ 0.66–0.75 px) | **0.0 %** | **0.0 %** |

No bandwidth shows a regime difference, and at any sane bandwidth the distributions are
overwhelmingly unimodal. This is the pre-registered expectation: separation/σ = 1.15 is well
below the ≈ 2 a two-component mixture needs to be bimodal, so the KDE cannot see a second layer
even if one is present. **The layering explanation of the skewness collapse is not supported by
the mode statistics**, and — critically — it also fails on the independent, bandwidth-free
evidence: the tail is at ~500–1600 m, on the *opposite side and the opposite height* from H2
(3880 m, du 7.59 px), and the high regime's tail is absolutely *larger* (p99 19.90 vs 18.30).

## 4. What this establishes, and where it points

- **Established:** the surviving anomaly is a **change in the extreme right tail's dominance
  over a persistently left-skewed bulk**. It is not a second cloud layer, not a mixture shift,
  and not a mode/median estimator artefact (W18).
- **Where it points:** the extreme tail is a large-`du`, very-low-apparent-height population
  (~500–1600 m) carried by the top ~1 % of matches — the classic signature of **matcher
  mismatches / spurious correspondences**, not of cloud geometry.
- **Against the paper's record:** refutation #2 ("incoherent noise") was tested with *coherence
  filters*, which are bulk statistics; a top-1 % mismatch tail survives them. Refutation #1
  (certainty) was tested on the *certainty* distribution, also bulk. **The top-1 % tail has not
  been the target of any of the twelve refutations.**
- **Cheapest next measurement:** does RoMa certainty or the ray-intersection residual separate
  the top-1 % tail from the rest, and does that separation differ between regimes? If the low
  regime's tail is separable as mismatches, the "shape change" is a matching-quality change and
  can be filtered — which would remove the last distributional anomaly without invoking any new
  physics.

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| experiment | [`w19_tail_decomposition.py`](w19_tail_decomposition.py) |
| result | [`w19_tail_decomposition.json`](w19_tail_decomposition.json) |
| figure | `docs/report/w19_tail_decomposition.png` |

Reproduce with `python experiments/w19/w19_tail_decomposition.py`.
