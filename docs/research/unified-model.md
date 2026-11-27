# Unified layered cloud model — design 2026-11-27

The repository has three separate things: a single-plane stereo fit with a
radial nuisance (`src/cbh/geometry/fit.py`), an advection estimate
(`H = B/(ω·Δt)`, `experiments/v2/temporal_baseline.py`), and a layer detector
(`disparity_modes.py`). They disagree with each other — 1.73–1.99× scale error,
221 m jumps, 1 313 m ring spread — because no single model binds them. This
document specifies that model.

## State

At time `t`, a scene is `K_t` layers. Layer `k` carries

- `H_k(t)` — height of the layer, metres above the same datum, `H > 0`;
- `w_k(t)` — horizontal wind vector, world frame, m/s;
- `σ_k(t)` — vertical extent (thickness), `σ ≥ 0`;
- `π_k(t)` — occupancy: the fraction of the visible field the layer covers;
- `τ_k` — world-frame tilt of the layer (a plane is not assumed horizontal).

Global nuisance: an image-frame term `S(u,v)` (low-order in `u,v`, the static
field of `static-field-invariance.md`), a per-frame outlier fraction `ε(t)`,
and the matcher noise scale `s(t)`.

The single-plane model is the special case `K=1, σ=0, τ=0, S=0, ε=0`, which is
why it must be recovered as a limit.

## Observations and likelihood

1. **Stereo.** A match `i` at time `t` gives a ray in camera 1 and a point in
   camera 2. For layer `k` the expected disparity vector is a deterministic
   function `d(H_k, τ_k, rig)` — the off-axis projection already implemented in
   `src/cbh/geometry/model.py`. Residual `r_i = d_obs,i − d(H_k, τ_k)`.
2. **Temporal.** A match or flow sample between `t` and `t+Δt` gives an image
   displacement. A rigid layer advected by `w_k` predicts
   `Δu ≈ (w_k Δt)/H_k` in the local angular scale. Residual
   `q_j = Δu_obs − Δu(w_k, H_k)`.
3. **Noise and outliers.** Every correspondence gets weight
   `π_in = f(texture, uniqueness PSR, residual)`; the complement belongs to a
   background component that is uniform in disparity and carries no layer. The
   likelihood is a mixture
   `p(r) = π_in · Student_t(r; 0, s·σ_k, ν) + (1−π_in) · U(r)`.
   Texture and PSR enter as features of `π_in`, with their thresholds
   pre-registered — the audit showed uniqueness alone does not separate
   matchers, so it is a weight, not a gate.

## Priors (physical, and falsifiable)

- `H > 0`, `σ ≥ 0`, occupancy in `[0,1]`;
- `log H_k(t)` follows a random walk with a 10 s step bounded by the declared
  physical jump (186 m at 10 s is the current threshold, `internal_consistency.py:27`);
- `w_k(t)` smooth in time, speed within a stated range (0–40 m/s);
- layer count `K_t` changes rarely: a birth/death prior;
- tilt `|τ|` small unless the data demand otherwise;
- `S(u,v)` low-order and static over a day.

## Inference

Alternating MAP/EM with three blocks, all in numpy/scipy, no new dependency:

1. **Assignment** — responsibility of each correspondence to layer `k` or to
   the background, given current parameters and weights.
2. **Update** — weighted robust fit of `H_k, τ_k` from stereo and `w_k` from
   temporal, with `H_k` shared by both.
3. **Dynamics** — a smoother over `H_k(t), w_k(t)` with the random-walk prior,
   and birth/death of layers by marginal likelihood.

Outputs per time: layer heights with credible intervals, winds, thickness,
occupancy, per-point inlier probabilities, and the diagnostics below.

## What makes it identifiable, and what is not

- One layer, one instant: stereo gives `H`; temporal gives `ω`; `w = ωH` follows.
  Nothing is over-determined — this is why a single frame plus a single lag
  cannot detect its own scale error.
- Over-determination comes from **space** (a plane must explain the whole
  disparity field), **layers** (two layers sharing one wind imply
  `ω1 H1 = ω2 H2`), and **time** (smoothness of `H` and `w`).
- The 1.73–1.99× motion-scale error is a prediction of this model: if `H` is
  fixed by stereo, the temporal block must produce `w` consistent with the
  same `H`, and the residual localises the error to one block instead of
  hiding it in a separate experiment.
- Azimuth/elevation dependence: fit both a world-frame tilt and the image-frame
  nuisance. If the world-frame term explains it, it is scene; if only the image
  term does, it is instrument. The model reports which, or declares it unknown.

## Diagnostics that must be reported, not hidden

- residual maps against radius, azimuth and time, with the calibrated budget;
- posterior predictive checks (simulated data through the same pipeline);
- held-out matches and frames;
- layer track lengths, births, deaths and switches;
- outlier fraction per frame and its correlation with texture;
- prior violations, counted, never clipped.

## Validation plan

1. **Synthetic identifiability**: known two-layer scenes with wind shear, an
   injected outlier fraction, and a camera-fixed nuisance; recover parameters
   and intervals. Falsify if the posterior does not cover the truth.
2. **Null controls**: shuffle frames in time (dynamics destroyed) and replace
   clouds with the static field; the temporal term must lose predictive power
   and the layer count must collapse to the null.
3. **One real hour**: 2025-05-15, 11:00–12:00 UTC, 10 s cadence — the
   pre-registered 10 s test (`internal-consistency-status.md`). Pass median
   |ΔH| ≤ 35 m; falsify ≥ 186 m.
4. **Extension**: the 23-day archive, only if 3 passes.

## Relationship to what exists

The stereo projection, robust fitting and the fisheye conventions are reused
from `src/cbh`; the layer modes, the static field and the hysteresis results
become diagnostics and priors rather than separate experiments. The old
single-plane series is kept as the `K=1` limit for comparison. No DOL-2 height
enters fitting, selection or calibration.

## Matcher decision (2026-11-27)

**LoFTR is the matcher of record; RoMa is dropped.** The reason is resolution,
not preference: LoFTR's coarse-to-fine transformer quantises camera-1
coordinates to an 8 px grid — the audit measured every `u1` on that lattice
(mod-8 share 1.000) — so the 8–9 px structure and the low peak-to-sidelobe
ratios are the transformer's own resolution floor, not evidence of false
matches. The same audit found only 2.6 % of LoFTR matches on texture with
variance below 1, so the "98 % pseudo on textureless sky" story is not
supported as a sky story; it is a quantisation story.

Consequences for this model:

- the disparity observation for a LoFTR match has an irreducible ±4 px
  quantisation in camera 1, which must enter `s(t)` as a floor, not as noise to
  be averaged away;
- a height from a single LoFTR match cannot be sharper than that floor implies,
  so intervals are computed from the quantised observation model;
- RoMa is not used, and the seven RoMa days are not part of the archive
  evidence; conclusions that rest on RoMa's sky share or on its smoother flow
  are retired with it;
- the figures in `figures/` still carry the older caption naming RoMa as the
  matcher of record; that caption is superseded by this section until the
  figures are re-rendered.

## Open design questions

- Whether occupancy and thickness are separable on this imagery, or must be
  reported as one "support" parameter.
- Whether the temporal block should use dense flow or tracked features; the
  audit suggests neither is trustworthy alone, so both may enter as noisy
  observations of the same displacement.
- Whether the layer count should be fixed per day or per hour; the modes are
  scene-stable over tens of seconds, which favours per-hour with births.
