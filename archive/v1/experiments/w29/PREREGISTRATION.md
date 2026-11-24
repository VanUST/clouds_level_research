# W29 pre-registration — Pivot 2: zenith-streamline colocation and a lower-envelope reference

Written before any W29 code ran, per guardrail G2.

## 0. The two mechanisms, and what the record already decides

The supervisor proposes (a) to restrict the comparison to a **narrow corridor through the zenith
principal point along the measured cloud-motion vector**, because that is the sky that physically
passes over the ceilometer, and (b) to replace the **300 s median** of the ceilometer with a
**rolling 10th percentile / minimum**, because in broken cloud a 10 m zenith pencil beam
"gap-shoots" through to an upper deck while the 2 km stereo field still sees the persistent lower
layer.

The record already constrains the framing:

- **R-55 / R-71**: the reference's regime "rise" is a **layer-identity switch** — `H1` alternates
  44 times between a 2410 m and a 3880 m layer across 12:00–17:00 MSK — and the stereo's
  high-regime level (2016 m) is 1774 m below anything the reference reports. So "the reference
  jumps and the stereo does not" is already measured; what is missing is whether a **lower-envelope
  reference removes the disagreement**, which is a statement about the *comparison target*, not
  about the stereo.
- **R-25 / R-65**: the *sampling* of the matched population is not regime-dependent (fixed RoMa
  grid, mean `u` differs by 0.02 px). Those results test whether the **shift** is a sampling bias;
  they do **not** test whether a **zenith-colocated subset** tracks the reference better. The
  corridor arm is therefore genuinely untested, and is run as such.
- **R-16 / R-45**: the static field is a linear-in-`u` term, so the zenith corridor deliberately
  sits on the axis of *least* static leverage — a fair test of the colocation idea, not a way to
  dodge the static term.

## 1. Questions

**A. Corridor.** Does restricting the matched population to the zenith streamline (the sky that
advects over the ceilometer) change the reported level, and does that subset track the reference
better than the whole field?

**B. Lower envelope.** Does a 10th-percentile (and minimum) reference, instead of the median,
agree with the stereo's level across the whole window — and does the median's disagreement behave
as the "gap-shoot-through" sampling artifact the supervisor describes?

## 2. Design

**Data.** The extended raw-match dump `experiments/w28/matches_roma_full_20250523.npz`
(08:00–16:00 UTC) when present, else the shipped `experiments/w4/matches_roma_20250523.npz`.
The dump is chosen by argument; the two are reported separately and never mixed.

**Motion direction (measured, not assumed).** Phase correlation between consecutive rectified
camera-1 crops, on `NMOT = 60` pairs spread evenly over the window, using the production
preparation. The direction is the **circular median** of the pair displacements and is measured in
the **rectified** frame that `uv` lives in. As a control, q2's independently measured 213.3° (raw
devID1 frame) is rotated by the affine's linear part and required to agree within 15°; a larger
disagreement is reported as a control failure rather than hidden.

**Corridor.** All points within `w = 20 px` of the line through `(320, 320)` (the crop's principal
point) with direction `±θ̂` — a 40 px-wide band. Secondary widths 10 and 40 px are reported.

**Statistics per 300 s bin**, on the exact production triangulation (`f = 654`, `B = 45`,
`centre = (320, 320)`, `a = −0.30`):

| arm | quantity |
|---|---|
| whole field | median height; median `du` |
| corridor | median height; median `du` |
| reference, median arm | `median(H1)`, `median(H1,H2 minimum)` over the bin |
| reference, lower-envelope arm | `p10(H1)`, `min(H1)`, `p10(lowest)` over the bin |

All reference arms are built through `assert_bin_reference(..., agg=...)`, so each value is
provably the claimed aggregate of the in-bin samples.

**Correlations.** Spearman at level and on first differences, with `n_eff` from the binned series'
lag-1 autocorrelation and a Bonferroni threshold over the arms reported.

## 3. Pre-committed reading rules

Height and disparity have opposite senses, so a **positive** correlation of a *height* statistic
with a *height* reference is the correct sign, and a positive correlation of a *`du`* statistic
with a height reference is the inversion.

**A. Corridor.**
- **CORRIDOR HELPS** if the corridor's height–reference correlation is positive, significant after
  correction, and larger in magnitude than the whole field's by **≥ 0.15**.
- **CORRIDOR IS A NO-OP** if the corridor and whole-field statistics differ by **< 0.2 px** in
  median `du` across the session.
- **CORRIDOR DOES NOT HELP** if the corridor statistic changes the level but its correlation with
  the reference is not more positive than the whole field's.
- **INCONCLUSIVE** otherwise.

**B. Lower envelope.**
- **LOWER ENVELOPE HELPS** if the stereo's median height correlates **positively** with the p10
  (or minimum) reference at the corrected threshold, while the median-reference correlation is not
  positive.
- **DESCRIPTIVE ONLY** if the lower-envelope agreement appears but the two do not separate below
  the floor; in that case the gap-shoot-through counts are reported, not a significance claim.

**Gap-shoot-through, descriptive.** A bin is "divergent" when `median(H1) > 3500 m` while the
stereo's median height is `< 3000 m`. For those bins the fraction in which the reference's own
`p10(H1) < 2750 m` is reported. A high fraction is direct evidence that the divergence is the
point-sensor sampling the upper deck, which is the supervisor's mechanism; a low fraction means
the two instruments genuinely disagree.

## 4. What would falsify each claim

| claim | falsifier |
|---|---|
| the corridor tracks the ceilometer better | corridor correlation ≤ whole-field correlation after correction |
| the lower envelope removes the disagreement | p10(H1) still jumps to the upper deck in divergent bins |
| the divergence is a sampling artifact | divergent bins have p10(H1) at the upper deck too |
| the motion direction is usable | the rectified-frame measurement disagrees with q2's rotated value by > 15° |

## 5. Constraints

G1 (the ceilometer is a comparison target only; no corridor, width or statistic may consult it);
G3 (widths, direction estimator, statistics, arms and thresholds fixed here); the earlier
lag-scan style of maximising over a shift is **not** used without a null that maximises the same
way, and no lag scan is part of the primary reading.

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w29/PREREGISTRATION.md` |
| experiment | `experiments/w29/w29_corridor_envelope.py` |
| result | `experiments/w29/w29_corridor_envelope.json` |
| figure | `docs/report/w29_corridor_envelope.png` |
