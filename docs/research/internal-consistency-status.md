# Internal consistency of the CBH method — status 2026-11-27

No independent cloud base exists, so the method cannot be validated against a
ceilometer. What can be checked is whether it is consistent with itself and
with physics. This note records what the repository already measures, quotes
the code that decides each verdict, and states the one cheap test that decides
whether a height is a measurement at all.

## Verdict already in the code

`experiments/v2/internal_consistency.py:27,136` requires: the share of
split-half differences above 186 m below 5 %, the same for temporal pairs, and
median ring, sector and matcher differences below 186 m.
`experiments/v2/internal_consistency.json:447-470` concludes
**"not internally consistent"**:

| check | measured | verdict |
| --- | --- | --- |
| split half, 1 633 frames | median 35 m, 13.9 % above 186 m | fail (share ≥ 5 %) |
| temporal pairs ≤ 120 s, 6 952 pairs | median 221.4 m, 53.5 % above 186 m, 20.8 % above 1 000 m | fail |
| rings 0–100–200–300 px, 18 days | median spread 1 313 m | fail |
| 8 azimuth sectors | median spread 3 663 m | fail |
| matcher agreement, 5 days | median 84 m, max 360 m | pass |

`docs/research/v2-final-report.md:140` calls the split-half check "passes"
because the median is 35 m, while the script fails it on the 13.9 % share. The
script is what produced the verdict; both are recorded here rather than
reconciled by hand.

## The motion model as implemented

- One plane per frame at height `H`; only `H` is fitted
  (`src/cbh/geometry/model.py:62-97`, `src/cbh/geometry/fit.py:27-93`;
  `f, k1, B, c1, c2, M` are fixed in `src/cbh/geometry/params.py:19-22,46-58`).
- The production series adds one radial nuisance `a·(r/300)²`
  (`experiments/v2/radial_profile.py:85-125`, called at
  `experiments/v2/evaluate_23days.py:247`).
- Motion: one advected rigid layer, constant wind over the window, angular
  velocity `ω = speed/f`, and **`H = B/(ω·Δt)`**
  (`experiments/v2/temporal_baseline.py:93-96,110-135`).
- Measured scale: `H` = 4 446 / 5 257 m on the two test days against
  2 570 / 2 660 m, i.e. **1.73× and 1.99× too high**; baseline projection and
  the local fisheye scale change the answer by less than 1 %
  (`experiments/v2/baseline_projection.json:24,44`;
  `docs/research/v2-final-report.md:344-347`).
- Resolution: the lag sits on the first 10 s grid step, the quoted
  4.07 / 4.24 s values are parabolic extrapolation, and the phase estimator
  disagrees with itself (+19.1 s vs −114.3 s) against a surrogate null spread
  of 161–236 s (`docs/research/v2-final-report.md:381-394,403-420`). The native
  cadence is 10 s; 1 s does not exist in the archive
  (`docs/research/v2-final-report.md:367-377`).

## Height series and layer structure

- 60 s series: median jump 221 m, 53.5 % of pairs above the declared 186 m
  physical threshold; split-half floor 35 m.
- The field is genuinely layered: 84.0 % of frames carry at least two
  one-dimensional disparity modes against a 3.9 % unimodal null (21.5×), 48.4 %
  carry two two-dimensional planes, 303 layers are tracked and 239 cross the
  beam (`docs/research/disparity-modes.md:150-166`;
  `experiments/v2/layer_tracking_real.json:281199-281227`).
- Layer level and reference level anti-correlate (Spearman −0.1731), so one
  reference does not follow one layer.

## Anomalies a physical method must explain

- DOL-2 `H1` reaches 7 010 m on 2025-05-23 against the stated 10–3000 m range;
  across 2025, 12.5 % of valid `H1` exceed 3 000 m
  (`docs/data/dataset-2025-05.md:82`, `docs/data/ceilometer-gt-audit.md:82-84`).
- Whole days with no usable estimate: 2025-05-28 has 0 fitted frames from 481
  attempts; 2025-05-22 has 15 fitted from 481
  (`docs/research/geometry-v2.md:216-224`).
- The azimuth height profile is stable over tens of seconds (ρ = 0.905) and is
  not explained by match count (ρ = −0.036), but a camera-fixed artifact would
  also be stable in image coordinates — that alternative was never excluded
  (`docs/research/v2-final-report.md:849-873`).

## Gate coverage gap

The five-check gate calls `fit_height` (height only), while the shipped series
calls `fit_ring` (height plus radial nuisance). `radial_profile.json` leaves
`v2_check` empty, so **the production estimator has never been through the
gate**. A gate result on one estimator is not a gate result on the other.

## The decisive test (pre-registered, never run)

Compare `H(t)` with `H(t+10 s)` on one textured hour — 2025-05-15,
11:00–12:00 UTC, 360 pairs, existing 10 s frames, existing estimator, LoFTR.

- **Pass**: median |ΔH| ≤ 35 m, the estimator's own split-half floor. The 60 s
  jumps then belong to cloud evolution, not to estimator noise.
- **Falsify**: median |ΔH| ≥ 186 m, the declared physical jump threshold. The
  per-frame height is then not a measurement at any cadence.
- Between the two: the estimator is marginal and no per-frame height may be
  quoted as a measurement.

The comparison is named in `docs/research/v2-final-report.md:190` and was never
run. It costs about one matcher hour on one day — cheaper than a 1–2 s
acquisition (does not exist), a co-located lidar (new hardware) or fitting the
calibration to DOL-2 (forbidden by the guardrails).

## A second cheap test, answering a different question

Azimuth dependence can be separated from instrument artifacts without any
matcher: compute the azimuth height profile in each camera's native frame. A
camera-fixed artifact moves with the camera; a real scene property stays fixed
in world azimuth. This does not test the height scale and must not be conflated
with the 10 s test above. Not run.

## Unknown, stated as unknown

- The cause of the 1.73–1.99× motion-model scale error.
- Whether LoFTR or RoMa correspondences are the trustworthy ones; a
  matcher-independent distinctiveness audit is the current check.
- Whether the 60 s jumps are cloud evolution or estimator noise — the 10 s test
  decides.
- Whether the azimuth profile is scene or camera — the two-camera test decides.
