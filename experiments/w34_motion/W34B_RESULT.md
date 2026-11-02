# W34 package B — synthetic identifiability of time-lag stereo: DEGENERATE

**Round:** W34 · **Package:** B · **Pre-registration:** [`experiments/w34/PREREGISTRATION.md`](../w34/PREREGISTRATION.md) §3
**Script:** [`w34b_motion.py`](w34b_motion.py) · **Figure script:** [`w34b_figure.py`](w34b_figure.py) · **Numbers:** [`w34b_motion.json`](w34b_motion.json) · **Figure:** [`docs/report/w34b_motion.png`](../../docs/report/w34b_motion.png)
**Manifest:** `experiments/w34_motion/20261019T104333Z_w34b-motion_605f90/run_manifest.json`
**Run:** `python experiments/w34_motion/w34b_motion.py`, status `ok` (the internal figure raised a KeyError after the JSON; the delivered figure is drawn by `w34b_figure.py` from the JSON).

## Verdict

**DEGENERATE.** The absolute cloud height is **not identifiable** from stereo + horizontal
motion alone on this rig. The first-order model

```
d(tau) = s(x) + (f/H)(B + W tau)
```

is linear in `s`, `a = fB/H` and `b = fW/H`; because `s(x)` carries a free constant, `a` is
perfectly collinear with the static field's offset. Only `b = fW/H` is identified. The
pre-registered H profile is **exactly flat** for every signal cell (`width_rel = inf`), not
flat by noise: the level cannot be separated from the static field. The exact-geometry
profile did **not** produce a finite RSS in this run (`error: no finite rss`), so it is not
used; the first-order flatness and the conditional recoveries carry the result.

**What the data do constrain, and how well:**

| conditional recovery | exact ground truth | RoMa |
|---|---|---|
| fixed W → H, median \|error\| | **0.85 %** | **1.06 %** |
| fixed W → H, max \|error\| | 0.98 % | 2.56 % |
| fixed H → W, median \|error\| | **0.86 %** | — |
| fixed H → W, max \|error\| | 0.99 % | — |

So the time-lag stereo is a **wind sensor conditioned on height** (or a height sensor
conditioned on wind), not a standalone height sensor. For the fusion product this is the
useful direction: **the lidar supplies H, the stereo supplies W**, and the wind is accurate
to ~1 % in this synthetic test. The alternative — the stereo supplies H — is not supported.

## The static error cancels

The W33 affine error (`k* = −8.382×10⁻³`) is injected into camera 1's warp. The time-lag
difference `d(tau=10) − d(tau=0)` is independent of it:

| quantity | value |
|---|---|
| median \|diff\|, error on vs off | **0.0031 px** |
| rms diff | **0.0731 px** |
| max \|diff\| | 0.508 px |
| static-error bias on the recovered H | **max 0.0137 %** |
| span off / on, H=2000, W=10 | 10.70 / 11.07 px |

This is the expected algebraic cancellation: a static image warp is τ-invariant, and the
time difference removes it. It is the reason the time dimension was worth testing at all.

## The static stereo baseline

At `tau = 0` the static stereo recovers (exact GT, median) **1494/1509 m** at H=1500,
**1991/2014 m** at H=2000 and **2984/3024 m** at H=3000 for the static error off/on. The
error is ≤ 1.6 %; the W33 scale does not bias the static-stereo **median** (it is a pure
gradient with no translation), only the height **field** at the edges.

## The null-wind cells

Twelve cells have the wind across the baseline (`W_y = 0`). Their fitted slope is
`max |b_gt| = 0.00040 px/s`; the height is undefined there **by geometry**, not by estimator
failure. They are excluded from the gate, as the pre-registration says.

## What this rules out, and what it does not

**Ruled out:** the standalone time-lag stereo as a height estimator on this 45 m rig. The
absolute scale is not in the data; a free fit can trade H against the static field's offset
with zero residual. A method that reports a height from stereo+motion without an external
scale is reporting the prior, not a measurement.

**Not ruled out:** the fusion. Given the lidar's height, the stereo's wind is recovered to
~1 %; given the wind, the height is recovered to ~1 %. The next test is whether that wind,
used to advect the lidar, produces a reference the camera's disparity field follows — package
C. The synthetic test cannot answer that; it only says the wind channel is precise enough to
try.

## Limitations

1. **Synthetic texture and geometry.** The W7 renderer is validated, but the texture is
   procedural; real cloud texture, evolution and vertical motion are not represented.
2. **Exact-geometry profile unavailable.** The exact fit returned `no finite rss` in this run;
   the profile result rests on the first-order model, whose flatness is algebraic. The
   conditional recoveries are independent of that and are the quantitative result.
3. **RoMa fixed-W H error is 1.06 % median, 2.56 % max**, larger than the exact-GT 0.85 %;
   this is the matcher's contribution, not the identifiability result.
4. **One rig, one baseline, one renderer.** The degeneracy is a property of the model
   (`s` free constant), not of the 45 m baseline; a different baseline changes the precision,
   not the rank.
5. **No real data** in this package; package C is the real-data test.

## Reproduce

`python experiments/w34_motion/w34b_motion.py` (≈6 min, 36 cells × 4 lags; writes the JSON
and the manifest), then `python experiments/w34_motion/w34b_figure.py` (writes the figure).
