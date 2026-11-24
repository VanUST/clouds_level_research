# W16 pre-registration — slant-path extinction: the radial gate, then the renderer

Written before any W16 code ran, per guardrail G2.

## 0. Corrections carried into this design

Three corrections from the review, recorded because they change the target and the plan:

1. **Basis.** The target is the **per-frame functional** (per-frame statistic, median across
   frames). Measured on that basis: skewness 1.669 → 0.483 (−71 %), span 20.14 → 22.69
   (×1.126), **std 4.032 → 4.601 (+14.1 %, not the bin basis's −8.7 %)**, Δv median
   +0.862 → +1.912, W15 aperture contrast −26.10 → +29.91 px at 65 px. The pooled ×2.207 is
   **excluded as a target**.
2. **The renderer is already a mechanism testbed** — `w8_relief.py` (3-D relief to 20 % of
   height) and `w8_superposition.py` (alpha-blending over a real clear-sky frame) — and W8's
   α ∈ {1.0 … 0.2} sweep **is already an extinction/transmission family**. What W8 lacks is the
   **slant-path** dependence: α is constant per frame, whereas extinction varies as
   `exp(−τ / cos θ)` and the corner rays are the most slanted.
3. **Δv is conditional.** Its per-frame and pooled values agree (+0.862/+1.912 vs
   +0.866/+1.885), so basis is not the obstacle. But the renderer's gate (`w7_renderer.validate`)
   checks only `du > 0` and the 1/H falloff; **`dv` is never asserted**. Δv therefore enters the
   single-τ conjunction **only if** the τ = ∞ control reproduces the low-regime Δv (0.862 px)
   within tolerance; otherwise it is a reported secondary and the gate deficiency is the reason.

## 1. Part A — the radial gate (this round)

### 1.1 Hypothesis

Slant path length through a horizontal layer grows with the ray's zenith angle, hence with image
radius `r` in a zenith fisheye. If the high-regime widening is extinction acting at cloud
boundaries in a translucent layer, the high-regime **edge-stratum** spread must **grow with r**,
while the low regime (thick, opaque — a single well-defined surface) must not.

### 1.2 Data and strata

- `experiments/w15/w15_geometry_cache.npz` (372 frames: per-match `du`, `u`, `v`, regime `ref`,
  and per-scale integer stratum labels) plus the match dump for `conf`.
- **Edge strata**, both at the S4 (σ = 10.8 px, the morphological scale):
  - `mag2` — top gradient-magnitude tercile;
  - `ap2` — aperture-limited bin (`|gy|/|g| > 0.866`).
- Radial coordinate `r = hypot(u − 320, v − 320)` about the crop centre. **Fixed** radial bins
  (not per-frame quintiles) for comparability: `[0, 113, 160, 213, 278, 453]` px.
- Per frame, per radial bin, per stratum: `span = p99 − p1`. Reduced by the **median across
  frames** within each regime.

### 1.3 Static-field control

The +16.6 % u-scale is known (R-16) and radius explains 25 % of the static field, so a radial
trend is expected from calibration alone. The control subtracts a per-cell static disparity
field (20 px cells, median over matches) **fitted on one contiguous half of the frames and
applied to the other** (both directions pooled), then recomputes the same radial profile. The
gate is scored on both the raw and the static-subtracted profile.

### 1.4 Zero-cost matcher-flag read

The `conf` array is already in the dump. Report the median RoMa certainty of `mag2` and `ap2`
matches by regime and by radial bin, so "are the wide edges *flagged* by the matcher or
*confidently wrong*" is answered before any renderer exists.

### 1.5 Pre-committed gate

Let `R_out/in = span(outermost bin) / span(innermost bin)` for the edge stratum.

**The gate PASSES** if, for **at least one** of `mag2` / `ap2`:

- `R_out/in ≥ 1.5` in the **high** regime, and
- `R_out/in ≤ 1.2` in the **low** regime, and
- after static subtraction, the high-regime `R_out/in ≥ 1.3` (the radial growth is not the
  calibration term).

**The gate FAILS** if no stratum meets all three: the slant-path mechanism dies on existing
data and the τ renderer (Part B2) is not built. A strand that passes in the low regime but not
the high regime is reported as **inverted** and also does not open Part B2.

## 2. Part B1 — re-score W8's α sweep against the corrected target (gated, cheap-ish)

W8's `w8_superposition.json` retains only summary rows (`median_du`, `iqr`, `span_1_99`,
`mode_h`), so the corrected target's **skewness** clause cannot be recovered from it.
`w8_superposition.py` will be re-run unmodified in its sweep but with the per-(H, α)
**per-match disparity retained**, then reduced by the W16 per-frame functional. This is a
re-analysis of an existing pre-registered injection, not a new mechanism.

## 3. Part B2 — the slant-path renderer (gated on Part A, deferred)

Only if Part A passes. Extends `w7_renderer.render_pair`'s single `lookup(P)` luminance
assignment to `exp(−τ / cos θ)` transmission with background-sky contribution, sweeps the
pre-registered τ family {0.25, 0.5, 1, 2, 4, ∞}, and requires **one τ to reproduce all
gate-passing quantities simultaneously**. τ = ∞ must reproduce the existing opaque renderer
within tolerance (asserted), and the gate is extended to assert `dv` before Δv may enter the
conjunction.

## 4. What would falsify each claim

| claim | falsifier |
|---|---|
| the high-regime widening is slant-path extinction | Part A gate fails (no radial growth in the high regime), or the growth vanishes after static subtraction |
| the corrected target is reproducible by a transmission family | Part B1: no α reproduces the per-frame skewness collapse at fixed core, or the required α differs across quantities |
| a single-parameter mechanism explains it | Part B2: no single τ satisfies the gate-passing quantities simultaneously |

No ceilometer enters any estimate (G1); no threshold is chosen after seeing a result (G3).

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w16/PREREGISTRATION.md` |
| Part A | `experiments/w16/w16_slant_path.py` · `w16_slant_path.json` |
| Part A figure | `docs/report/w16_slant_path.png` |
