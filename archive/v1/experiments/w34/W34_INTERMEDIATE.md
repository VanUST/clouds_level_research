# W34 intermediate — the first time-dimension gate does not break the trap

**Date:** 2026-10-19 · **Status:** intermediate gate, not a final result.
**Pre-registration:** [`PREREGISTRATION.md`](PREREGISTRATION.md) (+ Addenda A1/A2).
Three packages were implemented and run: cheap reference/anchor checks (A), a synthetic
identifiability test of time-lag stereo (B), and a real advection-fusion pilot (C).

## The three verdicts

| package | verdict | the number that decides it |
|---|---|---|
| **A** cheap checks | **NULL** — no cheap lever removes the inversion | A2 level ρ positive in all five arms: all **+0.663**, Q≥68 **+0.690**, Q<68 **+0.630**, H2 present **+0.597**, H2 absent **+0.643**. A3 640 **+0.539** vs 960 **+0.435** (960 r300 **+0.510**). A1 anchor: ρ **+0.4045** unchanged (a location shift cannot change ρ); it removes the low-regime level bias **−184.5 → +5.4 m** only. |
| **B** time-lag stereo | **DEGENERATE** — absolute H is not identifiable | first-order H profile **exactly flat** (`width_rel = ∞`); with W fixed H is recovered to **0.85 % median / 0.98 % max** (exact GT) and **1.06 % / 2.56 %** (RoMa); with H fixed W to **0.86 % / 0.99 %**. Static error cancels: median \|diff\| **0.0031 px**, rms **0.073 px**. |
| **C** advection pilot | **NULL** — the advected lidar does not produce the negative spatial association | physical-wind two-way correlation **+0.091** (09–11, CI [−0.055,+0.222]), **+0.071** (11–13), **+0.126** (13–14), **+0.091** (09–14, CI [−0.001,+0.168]); rotated-wind control **+0.025 / +0.085 / +0.192 / +0.071**. The predicted sign is negative; it is positive in every window. |

## What the gate established

1. **The cheap reference fixes are exhausted.** Quality (`Q`), the second layer (`H2`), the
   wider field and the 450 px mask do not remove the inversion. The central 640 crop is not
   the cause. The known-height anchor is a location shift: it can zero the low-regime level
   bias but cannot move the correlation, so it rules out an additive offset only.
2. **The stereo is a wind sensor, not a standalone height sensor.** The time-lag disparity
   identifies `fW/H`, not `fB/H`: the static field's free constant absorbs the stereo level.
   Given the lidar's height, the stereo recovers the wind to ~1 % in the synthetic test; given
   the wind, the height to ~1 %. The wind channel is precise enough to try the fusion; the
   height channel is not there.
3. **The global-wind advection does not fix the reference.** The two-way (cell + bin) spatial
   correlation is positive, not the negative the fusion requires. The reversed-time
   “anti-advection” is negative, but that is the wrong air parcel, not a pass. The rotated-wind
   control is not consistently smaller (13–14 UTC it is larger), so the global image wind is
   not organising the disparity field at this level.

## What it does not establish

- **Layer identity.** The lidar's `H1` switches between layers (44 times); the camera's high
  regime is 2016 m, below both. A correct-height but wrong-layer advection produces exactly
  the C null. This is the leading explanation and the next test.
- **Per-layer wind.** The `q2` field is a single-plane median over the sky disc. A two-layer
  scene has different winds; the global median can be a mixture. Sector-shear motion (R7) is
  the natural refinement.
- **Cloud evolution / vertical motion.** The advection assumes a frozen 2-D tracer over
  200–500 s; that is not modelled.
- **Coverage.** Only 34.3 % of matches received a valid `H_adv`; the pilot is a subset.

## The next gate (W35)

1. **Per-sector / per-layer motion.** Compute the image motion per angular sector (the R7
   sector-shear route) and cluster it into wind modes; associate each mode with `H1`/`H2`.
2. **Layer-specific advection.** Advect each candidate layer with its own wind; compare the
   camera's disparity field to the layer-specific height with the two-way metric.
3. **Gate.** A negative correlation with a 95 % CI excluding zero for at least one layer and
   a rotated-wind control near zero. If no layer passes, the fusion is not supported by this
   dataset and the honest boundary stands.

The B result says the wind measurement is not the bottleneck; the C result says the global
association is. W35 should therefore test **which layer the camera sees**, not another global
wind.

## Artefacts

| package | script | result | figure |
|---|---|---|---|
| A | `experiments/w34_anchor/w34a_anchor.py` | `W34A_RESULT.md`, `w34a_anchor.json` | `docs/report/w34a_anchor.png` |
| B | `experiments/w34_motion/w34b_motion.py`, `w34b_figure.py` | `W34B_RESULT.md`, `w34b_motion.json` | `docs/report/w34b_motion.png` |
| C | `experiments/w34_advection/w34c_advection.py` | `W34C_RESULT.md`, `w34c_advection.json` | `docs/report/w34c_advection.png` |

All three packages write a provenance run directory under their experiment folder; no shared
document or source file was edited by the packages.
