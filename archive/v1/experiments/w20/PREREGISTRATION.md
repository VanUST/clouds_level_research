# W20 pre-registration — is the extreme tail detectable from matcher-internal signals?

Written before any W20 code ran, per guardrail G2.

## 0. Corrections carried in

1. **The ray residual is in metres and range-dependent.** `triangulate` returns
   `residual = ||p1 − p2||` ([triangulation.py:92](../..//src/clouds/geometry/triangulation.py#L92)),
   so a ~500 m tail match has a *small* absolute residual for the same angular miss. It is
   therefore used **only normalised**: `angular = residual / range`, and reported in pixels as
   `f · residual / range`. The raw metre residual is not used as a score.
2. **`conf < 0.05` is not a mismatch threshold.** 62.1 % of matches fall below it (measured); it is
   the shipped config's interior-discarding defect. No filter uses it as a boundary.
3. **Removing the `du`-defined tail is circular.** W19 already measured it (winsorised skew
   −2.300 → −2.670). It is reported here as a **control**, never as the primary test.

## 1. Question

Is the top-1 % `du` tail — the driver of the skewness collapse (R-63) — **identifiable from
matcher-internal signals alone**, without using `du`? That is the difference between a
descriptive finding and a correction deployable in production (G13: runtime has calibration and
photographs only).

## 2. Design

Matcher-internal scores, each computed per match without reference to `du`:

| score | definition |
|---|---|
| `s_conf` | `−conf` (mutual pattern: most suspicious first) |
| `s_dv` | `\|dv\|` |
| `s_ray` | `residual / range` (normalised closest-approach residual) |
| `s_comb` | the mean of the three scores' within-frame ranks |

For each frame and each score, select the **top 1 %** and **top 5 %** of matches by that score
and score the selection against the **top-1 % `du`** matches (the target tail):

- `recall` = fraction of the target tail selected;
- `precision` = fraction of the selection in the target tail;
- `lift` = recall / budget (chance = 1).

Reduced by the median across frames within each regime. `du` is used **only** to define the target
for scoring, never to build a score.

### 2.1 Pre-committed detection criterion

The tail is **matcher-detectable** if, for at least one score, at the **1 % budget**:
`recall ≥ 0.5` in **both** regimes **and** `lift ≥ 3`.

Otherwise the tail is **not matcher-detectable**, and the finding stays descriptive.

## 3. Deployable filter (conditional, scored with a null)

If §2.1 passes, apply the winning score at the 1 % budget and recompute:

- per-frame skewness (median across frames, per regime);
- the regime **median shift** of `du`.

Every filtered statistic is compared against a **count-matched random-removal null** (200 draws
per frame), because any 1 % removal changes the shape slightly by construction. The filter counts
as a correction only if the filtered skewness lies inside the null band (i.e. the change is
attributable to removing the tail, not to removing mass) and the median shift is materially
reduced relative to unfiltered.

## 4. Control, reported not scored

Removal defined **by `du`** (W19's winsorisation at p99) — the circular version, on the record.

## 5. What would falsify each claim

| claim | falsifier |
|---|---|
| the tail is matcher-detectable | no score reaches recall ≥ 0.5 at 1 % in both regimes |
| the tail is a mismatch population | the tail's `conf` is not lower and `|dv|` not higher than the body |
| the filter is a correction | the filtered skewness lies outside the count-matched null band |

## 6. Constraints

G1 (the ceilometer is used only to label regimes); G3 (all thresholds fixed here); the angular
residual uses the **production** triangulation convention — `centre = (320, 320)`, `f = 654`,
`B = 45`, `distortion_a = −0.30` — so it matches `package_matches`.

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w20/PREREGISTRATION.md` |
| experiment | `experiments/w20/w20_tail_detection.py` |
| result | `experiments/w20/w20_tail_detection.json` |
| figure | `docs/report/w20_tail_detection.png` |
