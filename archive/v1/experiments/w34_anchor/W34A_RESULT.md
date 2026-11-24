# W34 package A — cheap reference/anchor checks (A1, A2, A3)

**Round:** W34 · **Package:** A · **Pre-registration:** [`experiments/w34/PREREGISTRATION.md`](../w34/PREREGISTRATION.md) §2
**Script:** [`w34a_anchor.py`](w34a_anchor.py) · **Numbers:** [`w34a_anchor.json`](w34a_anchor.json) · **Figure:**
[`docs/report/w34a_anchor.png`](../../docs/report/w34a_anchor.png)
**Manifest:** `experiments/w34_anchor/20261019T103902Z_w34a-anchor_a9841b/run_manifest.json`
**Run:** 2026-10-19, `python experiments/w34_anchor/w34a_anchor.py`, status `ok`, exit 0.
**Iteration records:** the earlier run directories in this folder (10:29, 10:30 UTC) are
A1/A2-only smoke runs made with `--skip-a3`; 10:32 and 10:35 are full runs superseded by
the fixes recorded here. **Only `…103902Z_w34a-anchor_a9841b` is the delivered run.**
**Data:** `experiments/w28/matches_roma_full_20250523.npz` (2799 frames, 08:00–15:59:53 UTC,
7.92 h), DOL-2 `~/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt` (MSK, +3 h),
`~/clouds_data/images`, config `configs/paper_dlcp2026_roll.yaml`.

## Verdicts

| | pre-registered prediction | verdict | the number that decides it |
|---|---|---|---|
| **A1** anchor | "the anchor does not fix the wrong sign" | **CONFIRMED — and the correlation is invariant by construction.** The anchor is an additive location shift, so it moves the **level** and cannot move the **correlation**. A1 therefore rules out an *additive offset* in the height conversion, and nothing more | ρ(Δdu, ΔH) = **+0.4045**, 95 % block CI **[+0.127, +0.630]**, identical to the baseline ρ(median du, H1) = **+0.4045**; the low-regime level bias moves **−184.5 m → +5.4 m** |
| **A2** Q/H2 | "the inversion (positive level ρ) persists in every subset" | **CONFIRMED** — positive in **all five** arms, spread 0.597–0.690 | level ρ: all **+0.663**, Q≥68 **+0.690**, Q<68 **+0.630**, H2 present **+0.597**, H2 absent **+0.643** |
| **A3** full field | "the inversion persists; the static ramp may grow" | **CONFIRMED in sign in all six arms**; significant in the 640 arms and in the 960 r300 arm, positive-but-underpowered in 960 all / r450. **The static ramp does not grow per px** — it is 43 % *weaker* in the common region when measured from the 960 crop | level ρ: 640 **+0.539** (n_eff 46.2, p_eff 1.1e−4) vs 960 **+0.435** (n_eff 11.7, p_eff 0.166); static u-span 640 **+4.85 px**, 960 **+5.74 px** over the wider crop but **+4.18 px** in the common central 640 (slope 0.00758 → 0.00435 px/px) |

**One-line summary.** None of the three cheap reference/anchor levers removes the level
inversion: it survives the quality stratification, the second-layer stratification, the
wider field, and the 450 px mask, and the anchor — the only one of the three that shifts
the level — leaves the correlation exactly where it was (it is a location shift, so it
must). The inversion is therefore **not** an additive offset, **not** a low-`Q` artefact,
**not** an `H2` layer-identity artefact, and **not** caused by the central 640 crop.

---

## A1 — known-height anchor (diagnostic; uses the ceilometer to *select* the anchor)

Low regime `H1 < 3000 m` with the nearest reference within 120 s (median gap 5 s, 129 of
2799 frames have none): **1222 frames (43.7 %)** spanning 08:00:00–15:59:53 UTC.
Anchor = the 122 frames (10.0 %) with the smallest `|H − H1|`, `H = 654·45/median du`:
`median du` 12.3896 px → **2375.4 m**, `median H1` **2370.0 m**, `|H − H1|` median
**31.6 m**, max **57.1 m**, spanning 08:30:41–14:07:57.

| quantity | value |
|---|---|
| **baseline** ρ(median du, H1) over the low regime | **+0.4045** (n 1222, p 2.6e−49, p_eff 0.0227 at n_eff 31.6; Pearson +0.264; slope of H on H1 −0.748) |
| **anchor** ρ(Δdu, ΔH) | **+0.4045**, 95 % CI **[+0.127, +0.630]** (2000 draws, 34 contiguous 10-min blocks), excludes zero |
| anchor minus baseline | **0.0** (identical to floating point) |
| sensitivity, anchor frames excluded | +0.4256 (n 1100) — unchanged in sign and size |
| low-regime level, plain | 2235.5 m vs 2420.0 m = **−184.5 m** (95 % CI [−319.7, −45.6]) |
| low-regime level, anchored | 2375.4 m vs 2370.0 m = **+5.4 m** (95 % CI [−31.6, +27.4]) |
| supplementary, *not pre-registered*: anchor applied per 10-min block | ρ **+0.1506** (p 1.2e−7, p_eff 0.170 at n_eff 84.7) |

**The invariance.** `Δdu` and `ΔH` subtract one constant each, and Spearman ρ is invariant
under any strictly increasing per-variable transform. The pre-registered statistic is
therefore *algebraically identical* to the baseline it is meant to improve on, and the
pre-registered prediction ("the anchor does not fix the wrong sign") is guaranteed before
the data are read. A1 is a **level** test: it shows the anchor removes a −184.5 m
low-regime bias entirely (by construction) while leaving the correlation at +0.4045. What
that rules out is a constant offset (a wrong `f`, a wrong `B`, a wrong anchor altitude)
being the cause of the inversion. What it cannot test is the pre-registration's stated
alternative — "the static field is the cause" — because a correlation-changing correction
must be **state-dependent** (per position, per time, per regime), not additive.

**R‑29's −0.473 is not the disparity baseline, and the pre-registration's sign note is
inverted.** ΔH is a *height*; `median du` is a *disparity*; the physically correct sign of
ρ(du, H1) is **negative**, so the measured **+0.4045 is the inversion, not the correct
sign** — and it is the same inversion that appears as **−0.4045** when the estimator's
height is correlated with H1 (ρ is exactly negated, because `H = f·B/du` is decreasing).
R‑29/W5's −0.473 is that height-domain statistic, measured with the **pipeline's
triangulated height** (not the raw median disparity) over `H1 < 2750 m` on the shipped
2.22 h window. Re-deriving its basis on `experiments/w4/matches_roma_20250523.npz`
(386 frames, 08:00–10:13 UTC) gives, at `H1 < 2750 m` on **the same 215 frames**:
ρ(height, H1) = **−0.4841** against R‑29's −0.473 (Δ 0.011), and ρ(disparity, H1) =
**+0.4841**. So the archive number reproduces, and the sentence "the baseline … is −0.473
(R‑29)" cannot be compared with an anchor on `median du` without a sign flip and a change
of estimator. The measured disparity baseline is **+0.4045** over the full day and
**+0.4841** on the R‑29 window.

---

## A2 — `Q` / `H2` stratification

Stratum definition over the 08:00–15:59:54 UTC window: 1380 reference slots,
`Q ∈ {7, 15, 22, 30, 38, 45, 53, 60, 68, 76, 83, 91, 99}`, **median Q = 68**,
`H2` present in **28.3 %** of slots, `H1` present in 100 % (`L` is dead and unused).
Frames are labelled from the nearest reference slot within 120 s (2670 of 2799 frames);
each arm bins its own frames into 300 s bins exactly as W28 does (pooled per-match median
`du`, reference median `H1` in the bin restricted to the arm's stratum, ≥100 matches,
≥3 reference samples), then reports the level ρ and the first-difference ρ with
`n_eff` from the lag-1 autocorrelation and p re-evaluated at n_eff.

| arm | frames | bins | n_eff | floor \|ρ\| | **level ρ** | p | **p_eff** | dyn ρ | dyn p | dyn p_eff |
|---|---|---|---|---|---|---|---|---|---|---|
| all frames | 2799 | 85 | 19.17 | 0.453 | **+0.6630** | 4.7e−12 | **0.0019** | +0.2404 | 0.028 | 0.319 |
| `Q ≥ 68` | 1154 | 59 | 7.02 | 0.753 | **+0.6896** | 1.5e−9 | 0.086 | +0.1579 | 0.236 | 0.735 |
| `Q < 68` | 1516 | 65 | 19.24 | 0.453 | **+0.6297** | 1.9e−8 | **0.0036** | +0.3363 | 0.0066 | 0.156 |
| `H2` present | 568 | 34 | 8.99 | 0.667 | **+0.5971** | 1.9e−4 | 0.090 | +0.3429 | 0.051 | 0.367 |
| `H2` absent | 2102 | 81 | 18.81 | 0.458 | **+0.6434** | 9.3e−11 | **0.0031** | +0.2517 | 0.024 | 0.301 |

**Reproduction of R‑72 (internal control).** The `all frames` row is byte-comparable with
W28/R‑72 and matches it exactly: level ρ **+0.6630** (W28 +0.6630), p_eff **0.001869**
(W28 0.001869), statistic n_eff **19.172** (W28 19.172), dynamics ρ **+0.2404** (W28
+0.2404), dynamics p_eff **0.31890** (W28 0.31890), 85 bins. The dynamics p_eff uses the
**level** statistic's n_eff, as W28 does. (For reference, differencing only bins that are
truly 300 s apart — 78 of the 84 differences — gives +0.2279; that variant is kept in the
JSON as `dynamics_rho_adjacent_only` and is *not* the pre-registered number.)

**Reading.** The level inversion is marginally **larger** in the higher-`Q` half (+0.690 vs
+0.630) and **larger** when no second layer is reported (+0.643 vs +0.597), but every arm
stays inside 0.066 of the all-frames value and every arm is positive. (`Q` is an
undocumented 13-level code; the direction usually quoted for a DOL-2 is "higher is
better", but nothing in this project establishes it, so the two halves are named by
comparison, not by a quality claim.) No subset removes it. The
two arms that do not reach their own n_eff-based floor (`Q ≥ 68`, `H2` present) are the
small-n_eff ones (7.0 and 9.0, floors 0.753/0.667), so they are **underpowered, not
contradictory**: their point estimates are the two highest of the five. Dynamics: the only
nominal hits (+0.336 p 0.0066, +0.252 p 0.024) die at n_eff (p_eff 0.156, 0.301),
consistent with R‑72's "no dynamic statistic survives".

---

## A3 — full-field subset (960 crop) vs the shipped 640 crop

100 frames, every 28th of the 2799 (08:00:00–15:55:22 UTC; 97 have a reference within
120 s), re-rectified at a 960×960 centre crop with the same affine and roll correction as
the dump and matched with RoMa (`grid_stride` 8, `certainty_threshold` 0.0). The 640 arm is
the **stored dump for the same stamps**, so the comparison isolates the crop.

| crop / mask | level ρ vs H1 | n_eff | p | **p_eff** | floor \|ρ\| |
|---|---|---|---|---|---|
| 640, all matches | **+0.539** | 46.2 | 1.2e−8 | **1.1e−4** | 0.290 |
| 640, r < 450 px | +0.539 | 46.2 | 1.2e−8 | 1.1e−4 | 0.290 |
| 640, r < 300 px (shipped) | +0.536 | 48.4 | 1.6e−8 | **8.1e−5** | 0.283 |
| 960, all matches | **+0.435** | 11.7 | 8.7e−6 | 0.166 | 0.585 |
| 960, r < 450 px | +0.453 | 16.3 | 3.2e−6 | 0.075 | 0.493 |
| 960, r < 300 px | **+0.510** | 22.4 | 9.8e−8 | **0.014** | 0.419 |

**Static field** (frame-demeaned 20 px cell medians regressed on `(u−c)`, `(v−c)`, `c` the
crop centre; W33/R‑45 convention):

| crop | `du_u` [px/px] | span over the crop [px] | `du_v` span | R² | cells |
|---|---|---|---|---|---|
| 640 (c = 320) | **0.00758** | **+4.85** (over 640 px) | −0.35 | 0.381 | 1024 |
| 960 (c = 480) | 0.00598 | **+5.74** (over 960 px) | −1.50 | 0.470 | 2304 |
| 960 restricted to the central 640 window | **0.00435** | **+4.18** over the 960 crop / **+2.79** over 640 px | −1.17 | 0.662 | 1024 |

**Mask retention** (fraction of a frame's matches inside the radius):

| mask | 960 crop | 640 crop |
|---|---|---|
| r < 450 px | **0.691** (8057 matches) | 0.9999 (11662) |
| r < 300 px | **0.306** (3573) | 0.691 (8057) |

**Cross-crop consistency.** Full-field median `du`: 960 − 640 = **+0.622 px** (median;
p5 −4.63, p95 +2.14), i.e. the outer field is genuinely at higher disparity. Restricted to
the **central 640 window** — the same physical region — the difference collapses to
**+0.061 px** (p5 −4.35, p95 +1.36), and the two per-frame series correlate at
**ρ = +0.860**. The preparation therefore reproduces the dump where the two crops overlap;
the per-frame scatter of a few px is the different grid node sets (11661 nodes over 640²
vs 11664 over 960², so 2.25× fewer nodes per unit area at 960).

**Reading.** Every A3 arm keeps the **positive** sign, so the central 640 crop is not the
cause of the inversion — the wider field does not flip it, and the 450 px mask does not
either. The 960 arms' lower n_eff (11.7–22.4, because a full-field median is more
autocorrelated) makes the full-field and r450 arms underpowered at 100 frames; the r300 arm
clears its floor. The pre-registered "the static ramp may grow" holds only as a **global
span** (+5.74 px over 960 > +4.85 px over 640): per pixel, and in the common central
region, the 960 measurement is **43 % weaker** (0.00758 → 0.00435 px/px, R² 0.66). That is
a **crop/matcher-context dependence of the static-ramp estimate**, not a property of the
instrument that this test can attribute: RoMa resamples every input to a fixed 864 px
upsampling grid, so the 960 run sees a coarser physical field, and the same 20 px cells are
built from 2.25× fewer nodes. It is a caveat on R‑16/R‑45's "the static field is a
horizontal scale" rather than a refutation of it — the sign and the dominant axis are
unchanged.

---

## What this rules out, and what it does not

**Ruled out (as the cause of the level inversion):**

- a **constant offset** in the height conversion or the anchor reference level — A1 removes
  the whole −184.5 m low-regime bias and leaves ρ at +0.4045;
- a **low-`Q` (poor-quality) slot** artefact — both `Q` halves carry it at nearly the same
  size (+0.630 below the median, +0.690 above), so the poor slots neither create nor
  carry it;
- an **`H2` layer-identity** artefact — the inversion is present with and without a second
  reported layer, at nearly the same magnitude;
- the **central 640 crop / disparity starvation at the field centre** — the 960 crop and
  both field masks keep the sign, and the 450 px mask (which uses more of the lens) does
  not reduce it.

**Not ruled out / not tested:**

- the pre-registration's stated alternative for A1 — "the static field is the cause". An
  additive anchor cannot test it (see the invariance). A state-dependent correction (per
  cell, per block, per regime) is the only version that could, and the supplementary
  per-block re-zeroing (ρ +0.151, p_eff 0.170) is a first look: it weakens the inversion by
  ~0.25 but does not remove it and does not survive at n_eff. That points to a
  **within-10-minute** component, not a slow drift, and is not a pre-registered result;
- the dynamics question — A2 reproduces R‑72's null at n_eff (no first-difference
  statistic survives); A3 measures the level and the static field only, not dynamics;
- anything about the **production** estimator: A1 and A2 use the ceilometer to select and
  to stratify (G1 diagnostics, as the pre-registration states), and A1 is explicitly not a
  production estimator. A3 is G1-clean (the static field is fitted from image coordinates
  only) but is 100 frames, not the session.

## Limitations

1. **A1's statistic is degenerate by construction.** Its CI [+0.127, +0.630] is the CI of
   the baseline, not of a distinct estimator. The bootstrap (34 contiguous 10-min blocks,
   2000 draws, anchor re-selected inside each draw) is reported so the number is auditable,
   but it cannot rescue a test whose statistic is invariant.
2. **A1's low-regime threshold (3000 m) and anchor fraction (10 %) are the
   pre-registration's**, not tuned here. The threshold is swept in `a1.threshold_sweep`:
   ρ(median du, H1) = +0.338 (H1<2500, n 770), **+0.324** (H1<2750, n 1135, R‑29's cut),
   **+0.405** (H1<3000, n 1222, the pre-registered cut), +0.486 (H1<3500, n 1381). The
   value depends on the cut but the sign does not.
3. **A2's arms are not independent of the binning.** Restricting a bin's reference to the
   arm's own stratum drops 4–26 bins relative to the 85-bin all-frames series, and the
   `n_eff` of each arm is measured on its own (shorter, gappier) series. Two arms therefore
   cannot be compared at the same power; the floors are in the table.
4. **`Q` is an undocumented 13-level code** and `L` (backscatter) is dead, so the
   stratification can only ask "does the instrument's own quality flag separate the
   regimes", not "which physical property does it encode".
5. **A3's static ramp is crop-dependent** (43 % in the common region), so the A3 ramp number
   is a *measurement-condition* quantity and must carry the crop and the matcher settings
   with it. The 640 arm is the stored dump, not a re-match; the central-640 check
   (+0.06 px median) is the evidence that the two preparations agree.
6. **Nothing here is a longer session.** 7.92 h gives n_eff 19.2 on the level statistic;
   the A3 960 arms run at n_eff 11.7–22.4 over 100 frames. R‑72's ~25 h requirement is
   untouched by this package.

## Reproduce

```bash
/home/iustimov/miniconda3/envs/clouds/bin/python experiments/w34_anchor/w34a_anchor.py
# writes w34a_anchor.json, docs/report/w34a_anchor.png and a provenance run directory
# under experiments/w34_anchor/ (run_manifest.json + run.log; dump and log are hashed inputs)
```

Flags: `--n-a3 100 --stride-a3 28 --boot 2000 --skip-a3` (the last exists only to smoke-test
A1/A2 without the GPU; the shipped result was produced **without** it, `a3.skipped` is
absent from the JSON). The whole script takes **2.1 min** on the RTX 3090 (manifest timestamps); A3 is ~110 s of that, i.e. ~1.1 s per 960x960 pair.
