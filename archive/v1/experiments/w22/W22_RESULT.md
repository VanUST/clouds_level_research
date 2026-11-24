# W22 result — coverage does bias the estimate slightly, but in the wrong direction to explain the inversion

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md). The renderer passed its own
`validate()` gate (H = 1000/2000/4000 → du 29.428 / 14.715 / 7.357 px, positive and falling as
1/H).

## 1. The sweep

Fixed known height; only coverage `c` varies; `bias = median(du) − median(gt)` on matches inside
the cloud in **both** views:

| H (m) | c = 1.0 | 0.75 | 0.50 | 0.25 | 0.10 | `\|bias(0.25) − bias(1.0)\|` |
|---|---|---|---|---|---|---|
| **2400** | **+0.095** | −0.209 | −0.264 | **−0.369** | −0.404 | **0.464 px** |
| 2000 | +0.067 | +0.167 | +0.149 | +0.096 | +0.103 | 0.029 px |
| 3500 | +0.090 | −0.176 | −0.293 | −0.405 | −0.476 | 0.495 px |

**Pre-registered verdict: MIXED.** Rule 1 (coverage-dependent bias) requires ≥ 0.5 px *and* a
consistent direction — 0.464 px and 0.495 px both fall **below** 0.5, and the H = 2000 row shows
**no** effect at all. Rule 2 (no bias) requires every `c` within 0.25 px — violated at H = 2400 and
3500. So the effect is real but small, and not consistent across heights.

## 2. The decisive observation is the sign

The measured bias is **negative** wherever it appears: as coverage falls, the recovered `du`
becomes *smaller* than the truth. The observed regime shift is **positive** (+1.785 px — the high
regime, which is the *lower*-coverage one, has the **larger** `du`).

| | direction | magnitude |
|---|---|---|
| coverage bias measured (fixed H) | **−0.46 / −0.50 px** | ≤ 0.5 px |
| regime shift to explain | **+1.785 px** | — |

**The coverage bias points the opposite way.** Applied to the real regime difference it would
*reduce* the disparity in the high regime, moving the estimate in the wrong direction. A
scene-dependent matcher bias of this kind therefore **cannot produce the inversion** — it would
produce its mirror image.

## 3. A strong positive by-product: the instrument is accurate

At **full coverage** the recovered height is correct to **+0.067 to +0.095 px** on `du` at three
heights spanning 2000–3500 m, with IQR 0.44–0.87 px. This is an independent confirmation of the
renderer and of RoMa on the production convention — and it is the *only* condition under which the
pipeline's assumption (a textured cloud filling the field) actually holds.

The IQR shrinks monotonically with coverage (0.87 → 0.18 px at H = 2400), i.e. lower coverage
tightens the recovered distribution around a slightly biased centre.

## 4. Verdict and limits

- **Not the inversion's cause.** The effect is ≤ 0.5 px, inconsistent across heights, and
  **opposite in sign** to the observed +1.785 px.
- **Declared limit (pre-registered):** the renderer's cloud texture is **procedural**, so a bias
  that depends on real texture statistics could be invisible here. A positive would have been
  strong evidence; this null is weaker than an ideal null, and that is stated rather than hidden.
- **Run caveat:** the GPU was contended (six processes, 17.9/24.6 GB in use) and RoMa emitted OOM
  warnings during the sweep. The full-coverage biases are sub-0.1 px against known truth across
  three heights, so the measurements are sound, but the contention is recorded.

## 5. Where the inversion stands

Every candidate is now closed: spatial sampling (W21, ≤4.5 %), the extreme tail (W19/W20),
estimator artefacts (W18), texture/colour/LRC/slant-path/disparity magnitude (W14–W17), per-pair
affine (R-1), and now **scene-dependent matcher bias (W22, wrong sign)**.

What remains is a **near-rigid +1.6 px disparity offset in the high regime** that is reproducible
on real data, is not reproduced by the renderer under any coverage, and is not a sampling or
estimator artefact. The three bulk-facing leads are unchanged and are all *physical*: the R-55
layer-identity confound, the W13 position-dependent geometry→disparity mapping, and the `+16.6 %`
`u`-scale acting on the *matched population* rather than the centroid.

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| experiment | [`w22_coverage_bias.py`](w22_coverage_bias.py) |
| result | [`w22_coverage_bias.json`](w22_coverage_bias.json) |
| figure | `docs/report/w22_coverage_bias.png` |

Reproduce with `python experiments/w22/w22_coverage_bias.py` (needs CUDA and a free GPU).
