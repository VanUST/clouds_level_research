# W14 result — texture does not drive the shape, and LRC is inapplicable to a dense grid

Both vectors were pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md). Vector 1 ran
to completion; Vector 2 was executed and **refuted as a method** by a Step-0 measurement, with
the quantitative reason below.

## Part 1 — the shape change is not texture-coupled (Vector 1)

372 frames, camera-1 crops rebuilt exactly as the matcher sees them, FFT high-frequency
threshold 0.1 cycles/px (fixed before measurement).

### The basis question, resolved

| basis | low skew | high skew | direction |
|---|---|---|---|
| W10 bin-median (recomputed here, W10's own `ref_bin`) | **2.583** | **0.421** | −83.7 % — reproduces the paper exactly |
| W14 per-frame **median** | 1.669 | 0.483 | −71 % — same direction |
| W11 per-frame **pooled per regime** | 4.642 | 10.370 | +123 % — opposite |

So the collapse is real at the frame/bin level, and the reversal I flagged is specifically a
**pooling artifact**: computing the skewness of all matches pooled across frames inside a
regime builds a heavy tail that the per-frame and per-bin bases do not. Addendum A3 is
vindicated; the paper's number is not an artifact of its binning.

### The texture test

| predictor | pooled r | partial r \| regime | within low | within high |
|---|---|---|---|---|
| skewness vs `hf_frac` | −0.055 (p 0.29) | +0.022 | −0.009 (p 0.89) | +0.074 (p 0.42) |
| span vs `hf_frac` | +0.020 (p 0.71) | −0.069 | +0.106 (p 0.12) | −0.185 (p 0.043) |
| skewness vs `hf_abs` (secondary) | −0.003 (p 0.96) | −0.000 | +0.026 (p 0.71) | −0.053 (p 0.57) |

**Pre-registered verdict: not matcher-texture coupling.** Neither the within-regime
correlations (the pre-committed test) nor the partial correlation controlling regime reaches
the threshold; the shape does not move with normalised texture inside either regime. The one
nominal hit (span, high regime, p 0.043) is sign-opposite to the low regime and fails the
"both regimes" rule.

**A surprise that weakens the collinearity worry rather than the test:** the regime
high-frequency fractions are nearly identical (low 0.0898, high 0.0974). The broken-cloud
regime is *not* higher-frequency than the overcast regime under this metric, so the
partial-correlation design was less necessary than assumed — and the null is not explained by
the two predictors being identical (they are close, but the shape difference is large).

**Limit.** `hf_frac` is a **global scalar per frame**; a spatially resolved texture metric
(edge density inside the matched region, or the local gradient at each match) is not tested. A
coupling could exist locally and cancel globally. That is the natural follow-up.

## Part 2 — LRC on a dense grid is not a mismatch filter (Vector 2)

Step 0, before the 372-frame run, measured the forward grid and the retention curve of the
existing `filter_matches_cycle_consistency` on a real frame:

| quantity | value |
|---|---|
| forward matches per frame | 11,650 |
| nearest-neighbour grid spacing | median **5.93 px**, p90 5.93 (a regular grid) |
| LRC 1.0 px | kept **3** (0.03 %) |
| LRC 2.0 px | kept 420 (3.6 %) |
| LRC 3.0 px | kept 1,708 (14.7 %) |
| LRC 4.0 px | kept 6,958 (59.7 %) |
| LRC 6.0 px | kept 9,467 (81.3 %) |
| LRC 8.0 px | kept 10,386 (89.2 %) |

**Retention is governed by the tolerance relative to the 5.93 px grid pitch, not by
correspondence error.** Because RoMa emits a fixed regular grid in each direction, the nearest
reverse-direction grid point to a forward match is on average ~3 px away — a third of the grid
pitch. Any tolerance small enough to reject sub-pixel mismatches (1–2 px) also rejects almost
the entire field; any tolerance that retains a usable field (4–8 px) is too loose to detect the
errors it is meant to find. There is no operating point.

This is a property of the **filter**, not of the data:
`filter_matches_cycle_consistency` ([filters.py:176](../../src/clouds/matching/filters.py#L176))
was written for sparse keypoint matchers, where both directions return the *same* keypoints and
the round-trip error is a meaningful geometric residual. Applied to a dense grid matcher it
measures grid coincidence. **The dead code is not merely unwired; it is unusable as written for
the default matcher.**

Alternatives, none of which is the pre-registered test:

1. interpolate the reverse flow at the forward-match location (the correct dense LRC), which
   needs flow access the RoMa wrapper does not expose — a code change;
2. run LRC on a sparse matcher (LoFTR is the project's control), which is a different matcher
   and needs its own pre-registration;
3. drop LRC.

The tail therefore remains unexplained by the geometric-mismatch route; that route is closed
*for RoMa* by this measurement rather than by a null result.

## Infrastructure note (recorded so it is not rediscovered)

RoMa could not construct because its DINOv2 ViT-L/14 backbone was absent and
`dl.fbaipublicfiles.com` served the body at ~130 B/s (HTTP 206, 8 parallel connections
aggregated ~2 KB/s — effectively blocked). **HuggingFace is fast here (~42 MB/s)** and
`huggingface.co/Dominoc/Dinov2_vitl14_pretrain` hosts the byte-identical checkpoint
(1,217,586,395 bytes, matching the origin's `content-length`). It was placed at
`~/.cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth`, which is where `torch.hub` looks,
and RoMa then constructs in 12 s and matches in 2.9 s/frame on the RTX 3090.

## Artefacts

| item | file |
|---|---|
| pre-registration + addenda A1–A3 | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| Vector 1 | [`w14_texture_fft.py`](w14_texture_fft.py) · [`w14_texture.json`](w14_texture.json) |
| Vector 1 figure | `docs/report/w14_texture.png` |
| Vector 2 | not produced — refuted at Step 0 by the measurement in Part 2 |

Reproduce Vector 1 with `python experiments/w14/w14_texture_fft.py`.
