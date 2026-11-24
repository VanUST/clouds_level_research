# Matcher invariance across eight days: is the u-ramp's matcher dependence stable?

**Purpose.** The single-window test (`docs/research/static-field-invariance.md`) found the
static disparity field's `u`-ramp moving with the matcher (6.3× its 2σ bound raw, 3.1×
after population matching) and moving across reference regimes in both matchers — an
occupancy / matcher-prior verdict from one 73-minute window. This document repeats the
measurement on **eight days**, sampled from the archives by a rule fixed before the first
frame, to learn whether that dependence is a stable property of the matched population or a
one-window accident.

**Scope.** Provenance of the static field only. No estimator runs, no cloud-height claim,
no calibration, config or registry change, and the matcher default is untouched.

## Pre-registration (before the first frame)

| item | value, fixed in advance |
|---|---|
| days | every third archive day: 2025-05-15, 05-18, 05-21, 05-24, 05-28, 05-31, 06-03, 06-06 |
| exclusion | 2025-05-27 is inside `CBH_Archives_…zip`, not a `snapshots-*.7z`, so the archive rule excludes it |
| window | 08:00–16:00 UTC (filename clock) |
| cadence | one stereo pair every **180 s** → 161 grid stamps per day, both cameras |
| sampler | `tools/sample_archives.py` (not a new extractor) |
| matchers | RoMa (cuda, `grid_stride 8`, `certainty_threshold 0.0` — the parameters of the existing 2025-05-23 dump) and kornia LoFTR (cached checkpoint) |
| preprocessing | the pipeline's own: `configs/paper_dlcp2026_roll.yaml` affine `M`, roll correction 1.5°, 640 px centre crop, grayscale |
| field | R-16: 20 px cells, per-cell median `du`, fit `c0 + c_u·u_c + c_v·v_c + c_r·r + c_r2·r²/320 + c_r3·r³/320²` |
| regime | the adopted 45 s hysteresis series of `docs/data/ceilometer-gt-audit.md` §4 on `H1`; low ≤ 2750 m, high ≥ 3500 m; per-frame label from the reference at the frame stamp (+3 h MSK, nearest sample within 60 s), assigned **after** both fields are defined and symmetrically for both matchers (G1) |
| budget rule | if the budget is exceeded, cut days, never frames per day — not needed: 8 days, 1,286 pairs, 17.7 min of matching |
| **criterion** | **instrument field iff** the matcher gap (RoMa − LoFTR `u`-ramp) is consistent with zero across days — `|mean| ≤ 2·SEM` **and** at most **1 of 8** days outside its own 2σ — **and** the regime effect is consistent with zero in both matchers. Otherwise **mixture / occupancy**. Primary quantity: the population-matched gap; the raw gap is reported alongside. |
| regime statistic | the pre-registered form was the ratio high/low. A ratio whose denominator lies inside its own noise is undefined: on 2025-06-06 the RoMa low-regime ramp is −1e-5 and the ratio explodes to −622. A **resolvability guard declared with the statistic** (`|low| ≥ 1e-3`, else n/a) is applied, and the effect-size test is the **difference high − low**, which survives a near-zero denominator. The verdict does **not** rest on the regime axis: the matcher-gap test fails on its own. |

Rule and criterion are stored in `experiments/gt/multiday_invariance.json` under `rule` and
`criterion`.

### Sampling (tools/sample_archives.py, 180 s, 08:00-16:00 UTC)
## Sampling — `tools/sample_archives.py`, 180 s, 08:00–16:00 UTC

| day | pairs / grid stamps | files | bytes | skipped stamps | reason |
|---|---|---|---|---|---|
| 2025-05-15 | 159/161 | 318 | 88,074,020 | 2 | 13:54:00: no devID2 within +-2.0 s of img-2025-05-15T13-53-55devID1.jp; 15:27:00: no devID2 within +-2.0 s of img-2025-05-15T15-26-59devID1.jp |
| 2025-05-18 | 161/161 | 322 | 77,461,575 | 0 | — |
| 2025-05-21 | 161/161 | 322 | 97,909,852 | 0 | — |
| 2025-05-24 | 161/161 | 322 | 97,736,702 | 0 | — |
| 2025-05-28 | 161/161 | 322 | 87,194,542 | 0 | — |
| 2025-05-31 | 161/161 | 322 | 92,357,103 | 0 | — |
| 2025-06-03 | 161/161 | 322 | 80,047,290 | 0 | — |
| 2025-06-06 | 161/161 | 322 | 83,838,805 | 0 | — |
| **total** | **1286/1288** | **2572** | **704,619,889** | **2** | |

Two stamps are missing on 2025-05-15 because devID2 has no frame within 2 s (camera
dropout); the sampler reports them instead of dropping them silently.

## Matching — one dump per (day, matcher)

| day | matcher | frames | matches | matches/frame | failures | wall s |
|---|---|---|---|---|---|---|
| 2025-05-15 | roma | 159 | 1,851,869 | 11647.0 | 0 | 99.3 |
| 2025-05-15 | kornia_loftr | 159 | 253,520 | 1594.5 | 0 | 21.7 |
| 2025-05-18 | roma | 161 | 1,875,883 | 11651.4 | 0 | 98.4 |
| 2025-05-18 | kornia_loftr | 161 | 193,533 | 1202.1 | 0 | 21.0 |
| 2025-05-21 | roma | 161 | 1,875,939 | 11651.8 | 0 | 99.5 |
| 2025-05-21 | kornia_loftr | 161 | 327,591 | 2034.7 | 0 | 22.2 |
| 2025-05-24 | roma | 161 | 1,876,209 | 11653.5 | 0 | 99.6 |
| 2025-05-24 | kornia_loftr | 161 | 311,737 | 1936.3 | 0 | 22.5 |
| 2025-05-28 | roma | 161 | 1,875,614 | 11649.8 | 0 | 100.6 |
| 2025-05-28 | kornia_loftr | 161 | 1,975 | 12.3 | 0 | 20.6 |
| 2025-05-31 | roma | 161 | 1,876,357 | 11654.4 | 0 | 100.3 |
| 2025-05-31 | kornia_loftr | 161 | 275,710 | 1712.5 | 0 | 22.0 |
| 2025-06-03 | roma | 161 | 1,874,625 | 11643.6 | 0 | 98.6 |
| 2025-06-03 | kornia_loftr | 161 | 109,166 | 678.0 | 0 | 20.5 |
| 2025-06-06 | roma | 161 | 1,873,181 | 11634.7 | 0 | 99.3 |
| 2025-06-06 | kornia_loftr | 161 | 173,980 | 1080.6 | 0 | 20.9 |
| **total** | | | | | | **967.0** |

`/tmp/multiday/dumps/<day>_<matcher>.npz` holds `stamps`, `kp1`, `kp2`, `conf`. **No
match failure occurred** on any of the 1,286 pairs. RoMa returns ~11,650 matches per frame
on every day, *including the clear day 2025-05-28*; LoFTR returns 678–2,035 per frame on
cloudy days and **12.3 per frame on 2025-05-28** (1,975 matches over 161 frames), too
little to populate the 1,024-cell field (0 cells above the 50-match floor).

## Per-day field fits

| day | raw RoMa | raw LoFTR | raw gap ± SE | matched RoMa | matched LoFTR | matched gap ± SE | regime ratio RoMa | regime ratio LoFTR | frames | cells RoMa/LoFTR |
|---|---|---|---|---|---|---|---|---|---|---|
| 2025-05-15 | 0.00983 | 0.00606 | 0.00378 ± 0.00029 | 0.00704 | 0.00605 | 0.00099 ± 0.00017 | 1.58 | n/a | 159 | 1024/918 |
| 2025-05-18 | 0.00214 | 0.00436 | -0.00223 ± 0.00032 | 0.00120 | 0.00434 | -0.00314 ± 0.00029 | n/a | n/a | 161 | 1024/919 |
| 2025-05-21 | 0.00759 | 0.00851 | -0.00092 ± 0.00028 | 0.00496 | 0.00850 | -0.00354 ± 0.00019 | 0.58 | n/a | 161 | 1024/929 |
| 2025-05-24 | 0.00956 | 0.00392 | 0.00565 ± 0.00031 | 0.00629 | 0.00392 | 0.00237 ± 0.00009 | 1.12 | 0.95 | 161 | 1024/929 |
| 2025-05-28 | 0.05500 | n/a | n/a ± n/a | n/a | n/a | n/a ± n/a | 3.65 | n/a | 161 | 1024/0 |
| 2025-05-31 | 0.01081 | 0.00478 | 0.00603 ± 0.00031 | 0.00739 | 0.00479 | 0.00261 ± 0.00018 | 1.75 | 0.60 | 161 | 1024/921 |
| 2025-06-03 | 0.00029 | 0.00120 | -0.00091 ± 0.00040 | -0.00124 | 0.00123 | -0.00247 ± 0.00036 | 2.36 | n/a | 161 | 1024/891 |
| 2025-06-06 | 0.00236 | 0.00500 | -0.00264 ± 0.00028 | 0.00261 | 0.00490 | -0.00229 ± 0.00030 | n/a | n/a | 161 | 1024/919 |

Frames are identical for both matchers; the cell counts differ because the dumps do. Several
days have `n/a` regime ratios because one regime has no labelled frames or the low-regime
ramp is inside its own noise:

| day | low/high/unlabelled frames | RoMa cells | LoFTR cells | LoFTR matches |
|---|---|---|---|---|
| 2025-05-15 | 63/19/77 | 1024 | 918 | 253,520 |
| 2025-05-18 | 154/1/6 | 1024 | 919 | 193,533 |
| 2025-05-21 | 103/4/54 | 1024 | 929 | 327,591 |
| 2025-05-24 | 37/75/49 | 1024 | 929 | 311,737 |
| 2025-05-28 | 7/29/125 | 1024 | 0 | 1,975 |
| 2025-05-31 | 46/42/73 | 1024 | 921 | 275,710 |
| 2025-06-03 | 70/37/54 | 1024 | 891 | 109,166 |
| 2025-06-06 | 105/12/44 | 1024 | 919 | 173,980 |

`2025-05-28` is the clear-sky day (the reference audit counts 219 valid `H1` slots). LoFTR
finds almost nothing; RoMa still returns a full field and its `u`-ramp reaches **0.0550**,
5.6× the largest value on any cloudy day. That day alone shows that RoMa's field on a
featureless sky is a prior, not the instrument.

## Cross-day aggregate

| quantity | value |
|---|---|
| matched gap (RoMa − LoFTR), mean over 7 days | **−0.00078** (SD 0.00267, SEM 0.00101) |
| raw gap, mean over 7 days | **+0.00125** (SD 0.00377, SEM 0.00142) |
| days whose matched gap is outside its own 2σ | **7 of 7 measurable** (05-28 not measurable) |
| sign of the matched gap | + on 05-15, 05-24, 05-31; − on 05-18, 05-21, 06-03, 06-06 |
| regime difference (high − low), RoMa, mean over 7 days | **+0.00759 ± 0.00051**, dominated by 05-28 (+0.0391); without 05-28 **+0.00234** over 6 days |
| regime difference (high − low), LoFTR, mean over 2 measurable days | **−0.00149 ± 0.00020** (05-24 −0.00025, 05-31 −0.00273) |
| regime ratio RoMa (6 resolvable days) | mean 1.84, SD 1.07, SEM 0.44, range 0.58–3.65 |
| regime ratio LoFTR (2 resolvable days) | 0.95 and 0.60 |

**Verdict against the pre-registered criterion: mixture / occupancy.** The matcher gap is
**not** consistent with zero across days: every measurable day lies outside its own 2σ, the
day-to-day scatter (SD 0.00267) is 3.4× the mean, and the sign alternates. The regime
effect is not consistent with zero either: RoMa's high-regime ramp exceeds its low-regime
ramp by +0.0076 ± 0.0005 on average, and LoFTR's two measurable differences have the
opposite sign. `gap_zero=False`, `regime_difference_zero=False`.

One nuance the aggregate carries: the **mean** matched gap *is* consistent with zero
(|−0.00078| ≤ 2·0.00101). There is no systematic RoMa-versus-LoFTR bias averaged over days.
What fails is **stability**: the gap is a per-day property of the matched population, not a
constant of the instrument.

## What the eight days add, and what they still cannot separate

- **The single-window magnitude was not an accident.** Its raw gap 0.00362 and matched gap
  0.00048 sit inside this distribution, and the gap is outside its own 2σ on every
  measurable day. The one-window *sign* happened to be positive; across eight days the sign
  alternates, so the direction is not stable.
- **The mechanism is visible in one day.** On 2025-05-28 LoFTR returns 12 matches per frame
  while RoMa returns 11,650 with a `u`-ramp five times larger than on any cloudy day. A
  field that grows when there is nothing to match is an occupancy / matcher prior.
- **The regime effect is real but matcher-dependent.** RoMa's high-regime ramp exceeds its
  low-regime ramp on 6 of 7 measurable days (+0.0009 to +0.0391), while LoFTR's two
  measurable differences are negative. A fixed calibration/lens term cannot depend on which
  matcher or which reported cloud layer is used.
- **Cannot separate regime from diurnal time within a day.** The low/high labels follow the
  cloud, and the cloud follows the diurnal cycle; with one window per day the two are
  confounded. A within-day regression on time and regime together would be needed.
- **Cannot separate the matcher prior from the population's response to weather.** The gap's
  day-to-day scatter is shared with cloud type; this design shows it is not stable, not what
  drives it.
- **Sampling limit.** 180 s cadence leaves ~7 frames per cell per regime in the sparsest
  splits — enough for the reported fit SE, but the regime counts are small on several days.
- **G1 respected.** The reference is used only to label frames after both fields are
  defined; it selects no day, cell, matcher or parameter, and the same labels are applied to
  both matchers.

## Reproduce

```
$ PY=/home/iustimov/miniconda3/envs/clouds/bin/python
$ $PY experiments/gt/multiday_invariance.py --stage sample   # tools/sample_archives.py per day
$ $PY experiments/gt/multiday_invariance.py --stage match    # dumps in /tmp/multiday/dumps
$ $PY experiments/gt/multiday_invariance.py --stage fit      # JSON + the per-day table
```

JSON keys behind each section: `sample`, `match`, `per_day` (raw, population-matched,
regimes, labels), `cross_day` (gaps, aggregates, regime differences and ratios), `verdict`,
`criterion`, `rule`.
