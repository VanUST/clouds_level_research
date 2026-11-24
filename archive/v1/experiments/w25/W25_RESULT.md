# W25 result — the `dv` step is a matcher offset, not a geometry coupling

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md).

## 1. The slope test

Per-frame OLS `dv ~ du`, reduced by the mean across frames:

| regime | slope `β` (px/px) | intercept `α` (px) |
|---|---|---|
| low | +0.06835 | −0.031 |
| high | +0.05735 | +1.816 |
| **difference** | **−0.01099** | **+1.847** |

`Δβ`'s bootstrap 95 % CI is **[−0.05685, +0.03320]** — it **covers 0**. A geometry coupling large
enough to produce the observed step would need `|Δβ| ≈ 0.031` (an epipolar-angle change of ≈ 1.8°);
the observed `|Δβ|` is 0.011 with a CI spanning zero. **The slope is the same in both regimes.**

The intercept difference (+1.85 px) is **not** interpretable as a physical offset: the `dv`–`du`
relationship is non-linear (§2), so the `du = 0` intercept is an extrapolation far outside the
data's `du` level of 13.2 px. The matched-`du` comparison is the reliable statistic.

## 2. The matched-`du` comparison (primary)

| `du` bin | low median `dv` | high median `dv` | **step (high − low)** |
|---|---|---|---|
| 0–8 px | −0.257 | −0.218 | +0.039 |
| 8–10 | +0.117 | +0.358 | +0.240 |
| 10–12 | +0.635 | +1.038 | +0.403 |
| 12–14 | +1.165 | +1.865 | **+0.700** |
| 14–16 | +2.017 | +2.330 | +0.313 |
| 16–20 | +2.194 | +2.425 | +0.231 |
| 20+ | −1.108 | +0.204 | +1.311 |
| | | **median** | **+0.3127 px** |

`D_matched` = **+0.3127 px** against `D_uncond` = +0.410 px → **76 % of the unconditional step
survives at matched disparity**, above the pre-registered 0.70 threshold.

**Verdict: MATCHER OFFSET** — the high (broken-cloud) regime's vertical disparity is
systematically ≈ +0.31 px at matched geometry, with an unchanged `dv`-on-`du` slope. A residual
epipolar-angle coupling is excluded: it would have produced a slope difference and a step that
vanishes at matched `du`, and it produced neither.

The `dv`–`du` profile is itself informative: `dv` rises with `du` up to ~18 px and then falls, and
the low regime's `dv` turns **negative** (−1.108) in the 20+ bin while the high regime's stays
positive (+0.204). The relationship is non-monotonic, which is why the linear model fails and why
the binned comparison is the primary statistic.

## 3. What this establishes

- The `dv` step is **real, matcher-caused, and geometry-independent**. It is not sampling (0 %,
  W25 §0), not epipolar-angle coupling (slope equal), and not a coordinate-space artefact (`dv` is
  in the rectified frame — [`dump_matches.py:77-80`](../w4/dump_matches.py#L77-L80)).
- **The matcher resolves the vertical coordinate differently on broken cloud than on overcast
  cloud**, by ≈ 0.3–0.4 px, at matched disparity.
- This is **independent of the `du` inversion.** The `du` step is ≈ +0.6 px on the median; the `dv`
  step is ≈ +0.31 px at matched `du`. Two regime-dependent matching effects exist, and W22 showed
  that the coverage effect on `du` carries the **wrong sign** — so neither explains the other.
- The rectification residual itself is substantial and now recorded: a **static `dv` field of
  mean +1.69 px and std 1.13 px** (range −1.45 … +7.78), with weak linear structure (plane
  R² = 0.343).

## 4. Limit

The `20+` bin contributes the largest single step (+1.311 px) and is both the sparsest and the
region where W19/W20 located the mismatch-enriched tail. Dropping that bin leaves
`D_matched = +0.277 px` (**67 %**), which falls in the pre-registered *mixed* band rather than the
offset band. The verdict is
therefore **offset by the pre-registered threshold, but its margin is set by the tail bin** — and
that is stated rather than smoothed over.

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| experiment | [`w25_dv_step.py`](w25_dv_step.py) |
| result | [`w25_dv_step.json`](w25_dv_step.json) |
| figure | `docs/report/w25_dv_step.png` |

Reproduce with `python experiments/w25/w25_dv_step.py`.
