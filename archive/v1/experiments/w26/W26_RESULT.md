# W26 result — the shadow-screen hypothesis is falsified on its sharp prediction

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md). Intensity sampled in the same frame
as `uv` (crops rebuilt exactly as `dump_matches.py` builds them); within-frame quartiles.

## 1. The stratification

| regime | Q1 dark | Q2 | Q3 | Q4 bright | **Δ(dark − bright)** | `r(du, I)` |
|---|---|---|---|---|---|---|
| low | 12.75 | 11.86 | 12.22 | 12.34 | **+0.41 px** | −0.167 |
| high | 15.73 | 14.85 | 14.08 | 13.49 | **+2.24 px** | −0.214 |
| **predicted if shadows** | **14.0** | | | **7.6** | **+6.4 px** | |

**Pre-registered verdict: MIXED** — the high-regime separation (+2.24 px) is in the predicted
direction and 5.5× the low-regime value (+0.41 px), but falls short of the pre-registered
`+3.0 px`.

## 2. The mechanism's decisive consequence is falsified

The hypothesis is not "dark and bright differ" — it is that the parallax distribution is
**bimodal at the two surfaces**: dark shadowed haze at the **2.08 km screen** (14 px) and bright
sunlit cloud tops at **3.9 km** (7.6 px). That is what the pre-registration recorded as the
literal shadow prediction, and it fails:

- the **bright** quartile sits at **13.49 px (2050 m)** — not 7.6 px (3.9 km);
- the dark-quartile `du` histogram is **unimodal**, peaked at 14–16 px, with almost no mass at
  7–8 px (bins: `8:4457, 9:7680, 10:10536 … 14:42302, 15:54169, 16:41786`, against `7:3317,
  8:4457`).

**There is no 3.9 km population in the high regime.** If sunlit cloud tops at 3.79 m (the
ceilometer's high-regime median) were being matched at all, the brightest quartile — 25 % of
matches — would sit near 7.6 px. It does not. So the shadow/screen mechanism cannot be what
produces the +2.24 px, and the small brightness coupling that *does* exist is not the mechanism.

## 3. What the failure leaves, and a striking incidental finding

**The high regime's disparity field is unimodal at ≈ 2.1 km, with no trace of the 3.79 km cloud
the lidar reports.** That is the inversion restated in its sharpest form, and it now carries an
additional constraint: **the passive camera cannot match the high cloud at all** — it contributes
no visible texture, bright or dark. That is consistent with a very thin high cloud that a lidar
detects by backscatter but a passive grey-scale camera sees through, and it is *inconsistent* with
a solid cloud deck at 3.9 km.

So the surviving picture is:

| fact | status |
|---|---|
| the high regime's matches sit at ≈2.1 km, unimodally | measured (W21, W26) |
| the ceilometer's high-regime base is 3.79 km | measured |
| no bright (7.6 px) population exists | **falsifies the shadow-screen mechanism** |
| a weak brightness→disparity coupling exists (dark at larger `du`), 5.5× stronger in the high regime | real, small, unexplained |
| 2.08 km screen is untestable with this lidar (no backscatter field, `0/2341`) | measured |

The brightness coupling is worth recording as a real effect — it is the *only* photometric
quantity in eleven rounds that separates the regimes in the predicted direction — but with the
sunlit population absent it cannot be a shadow projection, and it explains +2.24 px of a
displacement whose bulk is ~13.5–15.7 px in *both* quartiles.

## 4. Limit

The intensity quartiles are computed **within frame**, so they cannot separate "dark because
shadowed" from "dark because the surface is darker". That is unavoidable in a grey-scale,
uncalibrated, auto-exposed JPEG sequence, and it is why the pre-registration made the *bimodality*
the decisive test rather than the quartile difference. The bimodality test does not depend on that
distinction, and it failed.

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| experiment | [`w26_shadow_intensity.py`](w26_shadow_intensity.py) |
| result | [`w26_shadow_intensity.json`](w26_shadow_intensity.json) |
| figure | `docs/report/w26_shadow_intensity.png` |

Reproduce with `python experiments/w26/w26_shadow_intensity.py`.
