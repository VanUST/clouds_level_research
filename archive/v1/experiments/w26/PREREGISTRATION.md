# W26 pre-registration — shadow-modulated haze, or sunlit cloud?

Written before any W26 code ran, per guardrail G2.

## 0. What is already established

- The high regime's median `du` is **14.19 px → 2075 m**, while the ceilometer reports **3790 m**
  (median `H1`, high regime). The low regime's stereo height **2373 m** agrees with its
  ceilometer base **2410 m** to 40 m.
- The **2.08 km screen has no lidar support**: in the high regime `H1` min is 3510 m, `H2` values
  are 4100–7230 m, `H2` never falls below 2500 m anywhere in the session, and the backscatter
  field `L` is empty in **0 / 2341** samples — so "the haze is sub-threshold" is **untestable
  here**, not merely unobserved.
- `dv` carries a separate **matcher offset** of +0.31 px at matched geometry (W25), and spatial
  sampling is excluded at 0 % for both channels (W21, W25).

The screen itself is therefore not testable. **Its consequence is.**

## 1. Hypothesis

In the high regime the matcher locks onto **shadow-modulated haze** rather than sunlit cloud tops.
Since a shadow's parallax is set by the **screen** it falls on, not by the object casting it:

- **dark** (shadowed haze) matches sit at the **screen's** parallax, `du ≈ 14 px` (2.08 km);
- **bright** (sunlit cloud top, or directly-scattered haze) matches sit at the **cloud's**
  parallax, `du ≈ 7.6 px` (3.9 km).

This is a **sharp, bimodal prediction**, not a statistical difference — which is what makes it
worth running.

## 2. Design

- **Crops** rebuilt exactly as [`dump_matches.py`](../w4/dump_matches.py) builds them: camera 1
  warped by the configured affine, centre-cropped to 640², grayscale — so the intensity is sampled
  in the **same frame as `uv`**.
- Per match, the intensity `I` at `(u, v)`.
- **Within-frame** intensity quartiles (Q1 darkest → Q4 brightest), which removes exposure and
  cloud-cover differences between frames.
- Per frame and quartile: the median `du`, reduced by the **median across frames** within each
  regime.
- Also: Pearson `r(du, I)` per frame, and the position of the dark-quartile mode.

## 3. Pre-committed reading rules

Let `Δ_regime = du(Q1 dark) − du(Q4 bright)`.

- **shadow hypothesis supported** if in the **high** regime `Δ_high ≥ +3.0 px` (dark matches at
  larger disparity) **and** in the **low** regime `|Δ_low| < 1.5 px`;
- **falsified** if `|Δ_high| < 1.5 px`, or `Δ_high ≤ 0` (dark matches not at larger disparity);
- otherwise **mixed**, reported with the profile.

Secondary, reported not scored: whether the dark-quartile `du` distribution is **bimodal** with a
mode near 7.6 px and another near 14 px (the literal shadow prediction), and `r(du, I)` per regime.

## 4. What would falsify each claim

| claim | falsifier |
|---|---|
| dark matches track a lower screen | `Δ_high < 1.5 px`, or dark matches at *smaller* `du` |
| the effect is shadow-specific (not a general brightness artefact) | `Δ_low` is as large as `Δ_high` |
| the prediction is bimodal, not a shift | the dark quartile is unimodal |

## 5. Constraints

G1 (ceilometer labels only); G3 (thresholds fixed here); the per-frame functional with the median
across frames. Intensity is used only as a *stratifier*, never as a height estimate.

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w26/PREREGISTRATION.md` |
| experiment | `experiments/w26/w26_shadow_intensity.py` |
| result | `experiments/w26/w26_shadow_intensity.json` |
| figure | `docs/report/w26_shadow_intensity.png` |
