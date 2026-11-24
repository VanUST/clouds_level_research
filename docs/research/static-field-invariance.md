# Is the static disparity field an instrument field or an occupancy field?

**Purpose.** R-16 decomposes the static disparity field into a linear-in-`u` term
plus radial terms and reports that the `u`-ramp explains 41.9 % of the static map.
That leaves the provenance of the field open: a **calibration/lens (instrument)
field** is fixed to the image and must survive a change of matcher; an
**occupancy / matcher-prior field** follows where the matcher puts its points and
must move. This document runs that discriminator on the two correspondence dumps
that cover the same 2025-05-23 morning — RoMa and kornia LoFTR — and states the
verdict against a criterion fixed before the fit.

**Scope.** One property of one day: what the static field is. It says nothing about
cloud height, changes no calibration, re-runs no matcher, and acquires no data.

## Verdict

**The static field is an occupancy / matcher-prior field by the pre-registered
criterion — but it is a mixture, not a pure prior.** The `u`-ramp coefficient
moves with the matcher far beyond its fit uncertainty, and it moves across
reference regimes inside *both* matchers:

| test | RoMa | kornia LoFTR | difference | 2σ bound | moves? |
|---|---|---|---|---|---|
| `u`-ramp, raw population | **0.00746 ± 0.00029** (R² 0.44) | **0.00384 ± 0.00004** (R² 0.95) | 0.00362 | 0.00058 | **yes, 6.3×** |
| `u`-ramp, population-matched (541 matches/cell) | **0.00431 ± 0.00007** (R² 0.86) | **0.00383 ± 0.00004** (R² 0.95) | 0.00048 | 0.00015 | **yes, 3.1×** (11.7 % relative) |
| `u`-ramp, low regime | 0.00375 ± 0.00030 | 0.00142 ± 0.00013 | — | — | — |
| `u`-ramp, high regime | 0.00833 ± 0.00027 | 0.00476 ± 0.00007 | — | — | **yes in both, 2.2× / 3.4×** |

What survives the matcher change is large and real: the two static maps correlate
**r = 0.914 (R² = 0.835)** over 930 common cells, so **84 % of the field's spatial
variance is matcher-invariant** and is the candidate instrument/geometry component.
What does not survive is specifically the `u`-ramp — the term that turns the field
into a height gradient: it spans **4.77 px** across the crop under RoMa and
**2.46 px** under LoFTR, and thinning RoMa to LoFTR's sampling removes **42 %** of it.

## Criterion (fixed before the fit)

> An **instrument field** is invariant to both the matcher and the cloud regime: the
> `u`-ramp coefficient agrees between matchers within twice its combined fit
> uncertainty `2·sqrt(se_roma² + se_loftr²)`, **and** the low/high-regime coefficients
> agree within `2·sqrt(se_low² + se_high²)` inside each matcher.
> An **occupancy / matcher-prior field** moves by more than that.

Both conditions fail, so the classification is *occupancy/prior*. The criterion is
recorded in `matcher_invariance.json` under `criterion` with `fixed_before_fit: true`.

## Dump census

Every `*.npz` under `experiments/`, from `census()` in the script
(`python3 experiments/gt/matcher_invariance.py`, `census` key):

| file | matcher | frames | date | first .. last stamp | keys |
|---|---|---|---|---|---|
| `experiments/layers/heights.npz` | unknown (clustered pipeline output) | 167 | 2025-05-23 | 09-00-03 .. 13-58-37 | baseline, centre, f, heights, kp2, stamps, uv |
| `experiments/w1/matches_cache_2025-05-23.npz` | unknown (R-14 cache) | 38 | 2025-05-23 | 09-01-03 .. 10-19-07 | frames, kp1, kp2, stamps |
| `experiments/w15/w15_geometry_cache.npz` | unknown (geometry cache) | 372 | — (no stamps) | — | ap0-3, du, mag0-3, ref, u, v |
| `experiments/w28/matches_roma_full_20250523.npz` | RoMa | 2799 | 2025-05-23 | 08-00-00 .. 15-59-53 | conf, kp2, stamps, uv |
| `experiments/w4/loftr_matches.npz` | kornia LoFTR | 240 | 2025-05-23 | 09-00-03 .. 10-23-07 | kp2, stamps, uv |
| `experiments/w4/matches_roma.npz` | RoMa | 386 | 2025-05-23 | 08-00-00 .. 10-13-06 | conf, kp2, stamps, uv |
| `experiments/w4/matches_roma_20250522.npz` | RoMa | 244 | 2025-05-22 | 08-00-02 .. 09-26-27 | conf, kp2, stamps, uv |
| `experiments/w4/matches_roma_20250523.npz` | RoMa | 386 | 2025-05-23 | 08-00-00 .. 10-13-06 | conf, kp2, stamps, uv |
| `experiments/w4/motion_cache.npz` | unknown (motion cache) | 385 stems | — | — | dx, dy, stems |

No dump failed to load (`census[*].error` is null for all 9). **LoFTR does cover
2025-05-23**, so no new matcher run was made — the allowed 60-frame kornia run was
not needed.

**Frame intersection:** **211 frames**, `img-2025-05-23T09-00-03` …
`img-2025-05-23T10-13-06` — the whole overlap of the 386-frame RoMa dump and the
240-frame LoFTR dump. Every number below is computed on these 211 frames for both
matchers: 2,459,601 RoMa matches and 554,354 LoFTR matches.

## Method (the R-16 extraction, applied twice)

Per `experiments/layers/r8_static_field.py`: 640 px centre crop, 20 px cells
(32 × 32), per-cell **median** disparity `du = u1 − u2`, cells with ≥50 pooled
matches kept, then a least-squares fit of

```
du(u,v) = c0 + c_u·u_c + c_v·v_c + c_r·r + c_r2·r²/320 + c_r3·r³/320²
```

with `u_c, v_c` relative to the crop centre and `r = hypot(u_c, v_c)`. Reported for
every fit: `u`-ramp coefficient, its OLS standard error, R², rms residual and the
static map's sd. **Population matching** subsamples each cell to the same number of
matches (541, the median of the poorer matcher) with a fixed seed, then refits on the
930 cells present in both. **Regimes** label each frame by the DOL-2 at the frame
stamp (+3 h to MSK, nearest sample within 60 s): low ≤ 2750 m, high ≥ 3500 m — the
project's own thresholds (`experiments/w29/w29_corridor_envelope.py`).

## Raw population

| matcher | matches | cells ≥50 | static sd | `u`-ramp | ±SE | R² |
|---|---|---|---|---|---|---|
| RoMa | 2,459,601 | 1024 | **2.264 px** | 0.00746 | 0.00029 | 0.442 |
| kornia LoFTR | 554,354 | 930 | **0.878 px** | 0.00384 | 0.00004 | 0.955 |

The RoMa row reproduces R-16/W32 on the raw grid: sd **2.26 px** against W32's
2.23 px, and a `u`-ramp span of **4.77 px** across the crop against W32's **4.80 px**
(`experiments/w32/W32_RESULT.md`, raw grid 8 h). LoFTR reproduces neither: its map is
2.6× flatter and its ramp is half as steep.

## Population-matched

| matcher | kept matches | static sd | `u`-ramp | ±SE | R² |
|---|---|---|---|---|---|
| RoMa @ 541/cell | 553,984 | 0.946 px | 0.00431 | 0.000067 | 0.863 |
| kornia LoFTR @ 541/cell | 440,849 | 0.878 px | 0.00383 | 0.000036 | 0.955 |

Equalising the population removes **42 %** of RoMa's `u`-ramp (0.00746 → 0.00431) and
moves its R² from 0.44 to 0.86 — the dense RoMa field was substantially a *sampling*
pattern, not a geometric one. The residual matcher difference is 0.00048, i.e. 11.7 %
relative, still 3.1× the 2σ bound but **inside the frame-to-frame variation of either
matcher** (quarter fits below, range 0.0010–0.0021).

## Stability inside one matcher (four contiguous quarters of the 211 frames)

| matcher | Q1 | Q2 | Q3 | Q4 | range |
|---|---|---|---|---|---|
| RoMa `u`-ramp | 0.00717 | 0.00829 | 0.00692 | 0.00616 | **0.00213** |
| LoFTR `u`-ramp | 0.00374 | 0.00316 | 0.00347 | 0.00415 | **0.00100** |

So the matcher difference after population matching (0.00048) is smaller than the
temporal drift of the same matcher over 73 minutes. This does not rescue the
instrument hypothesis — the criterion was fixed on fit uncertainty — but it bounds
the residual matcher effect: **the robust statement is about the raw fields, where
the gap is 6.3σ and the ramp halves.**

## Regime invariance (reference used only to label frames — G1)

| matcher | low (77 frames) | high (79 frames) | ratio |
|---|---|---|---|
| RoMa `u`-ramp | 0.00375 ± 0.00030 | 0.00833 ± 0.00027 | **2.22×** |
| LoFTR `u`-ramp | 0.00142 ± 0.00013 | 0.00476 ± 0.00007 | **3.35×** |

55 of the 211 frames fall between the thresholds or have no ceilometer sample within
60 s and are excluded from this split. Both matchers' ramps rise with the regime, by
factors that differ between matchers — a pattern an instrument field cannot produce:
a lens/calibration term does not know which cloud layer the ceilometer reports.

## Map-to-map agreement

| comparison | common cells | Pearson r | R² | slope (LoFTR on RoMa) | var ratio | rms difference |
|---|---|---|---|---|---|---|
| raw | 930 | **0.914** | **0.835** | 0.847 | 0.859 | 0.472 px |
| population-matched | 930 | **0.902** | **0.814** | 0.837 | 0.861 | 0.496 px |

**84 % of the static field's spatial variance survives the matcher change**, with a
slope of 0.85: the maps are not independent, they are the same map plus a
matcher-specific part that is concentrated in the `u`-ramp. That shared part is what
a calibration correction can legitimately remove; the matcher-specific part cannot be
removed by calibration and must be treated as a matching prior.

## What this means, and what it does not

- **The field is a mixture.** A matcher-invariant component carries ~84 % of the
  spatial variance (instrument/geometry, the R-16 static field in its strict sense);
  a matcher- and population-dependent component carries the `u`-ramp, which is the
  term that becomes a height gradient. Calling the whole field "calibration" is
  wrong; so is calling it "the matcher".
- **A calibration correction fitted on RoMa will not transfer to LoFTR unchanged.**
  The `u`-ramp coefficient differs by 42 % raw, 12 % after population matching.
- **Regime dependence is the stronger signal** (2.2–3.4×): whatever produces the
  `u`-ramp follows the cloud, not the lens.
- **Not a height claim.** Nothing here says how tall the cloud is, and no estimator
  was run.
- **One day, one overlap window (73 min).** The intersection is 09:00–10:13 UTC, so
  both regimes are represented but the session's full range is not. The result is
  about this window; a second day with LoFTR coverage does not exist in the dumps.
- **G1 respected.** The ceilometer is used only to label frames *after* both fields
  are defined; it selects no cell, frame, matcher or parameter, and the regime split is
  applied symmetrically to both matchers.

## Reproduce

```
$ python3 experiments/gt/matcher_invariance.py          # rc=0, writes experiments/gt/matcher_invariance.json
```

JSON keys behind each section: `census` (dump table), `frame_intersection`,
`raw` (raw fits, map agreement, quarter fits), `population_matched`, `regimes`,
`verdict` (the pre-registered criterion and its outcome).
