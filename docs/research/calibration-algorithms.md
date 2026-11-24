# Identifying a static calibration field without a target — literature, theory and objective functions

**Status:** research note, read-only. No code, no data, no runs.
**Task:** task-mwtc16gu-bva7xr. **Inputs read:** `docs/briefing.md` §6, `docs/plan/w1-calibration.md`,
`experiments/w30/W30_RESULT.md`, `experiments/w33/W33_RESULT.md`,
`docs/review/instrument-owner-query.md`, `docs/plan/research-workplan.md` §R1 and §4,
`docs/runbooks/calibration.md`.

**Budget input.** The accuracy budget lives in `docs/plan/w1-calibration.md` **§W1.17**
(added 2026-11-23, after this note was drafted), not in a separate
`docs/plan/accuracy-budget.md`. The sensitivity constants used below come from the brief and
from `w1-calibration.md` §W1.9, and agree with §W1.17; §1.1 restates them.

**Symbols.** `f` focal constant, px/rad. `B` baseline, m. `h` height of the observed layer above the
camera, m. `θ` angle between a ray and the optical axis, rad. `r` image radius, px. `u`, `v` image
coordinates along and across the baseline direction, px. `ε` relative focal mismatch
`f₂/f₁ − 1` (dimensionless). `δu`, `δv` relative principal-point offset, px. `d₁`, `d₂` unit ray
vectors of a correspondence. `b` baseline vector. `τ` a stated tolerance in px.

---

## 1. Summary

1. **The epipolar residual is blind to yaw and horizontal scale for a structural reason, not a
   numerical one**: it measures only the out-of-plane component `b·(d₁×d₂)`, and both of those
   parameters move points *within* the epipolar plane. R-75's 0.09 % / 0.04 % against pitch's
   29.9 % is that geometry, and it cannot be repaired by better optimisation.
2. **Classical self-calibration does not apply to this rig at all.** It needs either ≥3 views with
   constant intrinsics (Maybank–Faugeras/Kruppa) or a non-degenerate camera motion (Sturm's
   critical motion sequences). Two stationary cameras over 23 days is *zero* motion: the most
   degenerate case in the catalogue.
3. **A single cloud layer is itself a critical configuration** (points and camera centres on a
   ruled quadric; the plane is the textbook special case, Hartley & Kahl 2007). The scene that is
   being measured is the object that would have to be the calibration reference.
4. **The static field decomposes by radial order**, and that decomposition is the whole
   identifiability argument: order 0 carries the principal-point offset *and* the layer height
   (inseparable), order 1 carries the relative focal mismatch `ε` (separable in principle), order 2
   carries the layer's own `cos²θ` parallax (separable from `ε` only if the crop is centred and
   the matched population is symmetric), order 3 carries a distortion difference.
5. **The occupation confound is static too**, so temporal invariance cannot separate it from the
   instrument. What does separate them is *dependence on scene statistics and on the matcher*: an
   instrument field is invariant to cloud regime and to matcher choice; an occupancy field is not.
6. **Only one objective in the shortlist is non-degenerate — the Sun/Moon angular congruence**,
   because it uses an object at infinity rather than the scene. It identifies the image→ray map,
   not the relative pose.

   > **Correction, 2026-11-23 — this item, the closing sentence of §7.4 and one row of §8 are
   > superseded.** `docs/research/cross-talk-sweep.md` and `docs/research/order1-real.md` show
   > that the static field's radial **order 1** is a non-degenerate objective for `ε`: its
   > coefficient recovers the injected `ε` with slope 0.981 (RoMa) / 0.882 (LoFTR) and
   > cross-talk at most 0.024 on synthetic data, and real data give a day-stable term of
   > 0.82 ± 0.12 % (RoMa) / 1.07 ± 0.13 % (LoFTR). Falsifier 1 fired on the R-16 field-model
   > residual, not on the epipolar residual it was written for: under the literal pre-registered
   > rule the route is not validated, while under the two tests the sweep calls decisive
   > (cross-talk and scene dependence) it passes by two to three orders of magnitude. What
   > survives unchanged: R-75's blindness of the *epipolar residual* to order 1, and O1's unique
   > role for the **absolute** focal constant and `δu`. The §8 row "yaw and horizontal scale"
   > is corrected the same way — horizontal scale
   > (`ε`) is identifiable from the field, yaw is not. The consolidated statement is
   > [calibration-status.md](calibration-status.md) §7.
7. **The other two objectives are a discriminator and a screening constraint**, in that order:
   matcher/regime invariance (separates instrument from occupancy) and the out-of-plane residual
   restricted to `v` (identifies `δv` and the tilt component across the baseline).
8. **A 0.84 % `ε` produces 3.8 px at the crop corner against a measured static-field scatter of
   2.07 px** — a signal-to-noise of about 2. That is why W33's five folds agree to 2.4 % yet the
   truth is undecidable against the 1.7 % focal uncertainty.
9. **Identifiability must be tested as a cross-talk matrix, not as a residual**: inject known
   perturbations, re-estimate, and check that the estimate moves with the *scene* parameters
   (height, occupancy) if and only if the method is compensating rather than identifying. §7
   specifies the sweep and its falsifier.
10. **Nothing in the literature recovers a static instrument field from a static, unknown,
   texture-only scene at the 1 px level without an object at infinity or a target.** The nearest
   analogue that works — sky flat-fielding — works because the *instrument* is what is being
   observed, not the scene.

---

## 2. Evidence (what was run)

| command | outcome |
|---|---|
| `read docs/plan/accuracy-budget.md` | **error: not found** — the brief's input does not exist |
| `glob docs/research/*` | no files — this note creates the directory |
| `glob **/*budget*` | no files |
| `glob docs/**/*.md` | 30 documents; `docs/TERMINOLOGY.md` absent, so the repository's own vocabulary is used |
| `read docs/plan/research-workplan.md` 228–257 (R1) | read; M1–M5 target-identity mechanisms, incl. M2 cloud-side geometry and M3 texture-selectivity |
| `read docs/runbooks/calibration.md` | read; the registry contract and the "no calibration for 2025-05-23" gap |
| `read docs/briefing.md` 150–349, `docs/plan/w1-calibration.md` (full), `experiments/w30/W30_RESULT.md`, `experiments/w33/W33_RESULT.md`, `docs/review/instrument-owner-query.md` | read in the previous task of this session; numbers reused here with the same citations |
| `web_search` ×4 | 2 of 4 failed with `TypeError: fetch failed` on `https://api.deepseek.com/v1/tools/search`; the retries returned the sources cited below |
| `papers_search` (`all:…` boolean) ×2 | 1 ok, 1 failed (`ECONNRESET` / timeout) |
| `web_fetch` ANU record for Hartley & Kahl | **failed** (`fetch failed`, twice) — the abstract is cited from the search result text, not from a page I parsed |
| `web_fetch` PDFs | not attempted this task; `web_fetch` refuses `application/pdf` (established last task) |

**Files changed:** this file, `docs/research/calibration-algorithms.md` (new; the directory did not
exist). No other file, no data, no code.

---

## 3. Why the epipolar residual is blind to yaw and horizontal scale

### 3.1 The residual only sees the out-of-plane component

For a correspondence with unit rays `d₁`, `d₂` and baseline vector `b` between the two optical
centres, the coplanarity (epipolar) constraint is

```
b · (d₁ × d₂) = 0
```

The left side is the **signed volume of the parallelepiped** spanned by `b`, `d₁`, `d₂`. The
Sampson residual is the same quantity divided by the gradient norm, so it inherits the structure:
it measures **how far `d₂` lies out of the plane spanned by `b` and `d₁`**, and nothing else.

Now take the geometry of this rig: baseline horizontal, both cameras pointing at the zenith, and the
baseline direction chosen as image `u`. Then `b ∥ x̂` and, near the image centre, `d₁ ≈ ẑ`. The
epipolar plane is the `x`–`z` plane, i.e. the plane containing the **`u` direction of the image**.

- A perturbation of `d₂` **within** that plane changes `d₂` but keeps it in the span of `b` and `d₁`,
  so the volume changes only at **second order**. Rotating camera 2 about the axis that maps to
  image `v` (called *yaw* in R-75) moves points along `u` — in-plane — hence second order.
- A perturbation **out of** that plane moves `d₂` along `v`, which is the direction the volume
  measures directly, so the change is **first order**. Rotating about the axis that maps to image
  `u` (called *pitch* in R-75) does this.
- A **horizontal scale** `u → u(1+k)` about the principal point moves points along the baseline
  direction — in-plane — hence second order again. A *vertical* scale would be visible.
- A **roll** about the optical axis moves points tangentially, so it has an out-of-plane component
  everywhere except on two meridians: first order for most of the field, which is why R-75 measures
  +1.0 % rather than 0.04 % for a comparable magnitude.

The measured ordering — pitch 29.9 %, roll 1.0 %, yaw 0.09 %, horizontal scale 0.04 % — is exactly
this first-order/second-order split applied to the parameter directions, and it is a property of the
constraint, not of the fit (`experiments/w30/W30_RESULT.md` §2).

### 3.2 What the literature says about the same degeneracy

- The **two-view critical configuration** is a ruled quadric containing the points and both camera
  centres; the planar scene is its degenerate special case, and this has been known "for almost a
  century" ([Hartley & Kahl, *Critical Configurations for Projective Reconstruction from Multiple
  Views*, IJCV 2007](https://dl.acm.org/doi/10.1007/s11263-005-4796-1); [ANU record](https://openresearch-repository.anu.edu.au/items/36504a1b-72a7-49e8-b016-7f7d14508c58/full)).
  A single cloud layer at unknown height is a plane, i.e. the textbook degenerate scene.
- The epipolar constraint and the reprojection error are **not interchangeable objectives**: the
  ICCV 2025 relative-pose work reports that "it is possible to obtain significantly better results
  by using reprojection errors ... due to the fact that the problem has a very commonly occurring
  degeneracy when only point correspondences are used"
  ([RePoseD, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Ding_RePoseD_Efficient_Relative_Pose_Estimation_With_Known_Depth_Information_ICCV_2025_paper.pdf)).
  That is the same phenomenon as R-75, stated for relative pose generally.
- The degeneracy is an active research topic rather than a solved one: current work still proposes
  new tests for critical two-view configurations beyond the planar and pure-rotation cases
  ([Critical Two-View Configurations via Homaloidal Parametrizations, talk, 2026](http://www.mathinstitutes.org/index.php/videos/24965)).

**Consequence for any self-calibration that minimises the residual.** Its null space contains — to
second order — the yaw direction and the horizontal-scale direction. A search over those parameters
against this objective will return whichever value the regulariser, the initialisation or the noise
happens to select, with a residual that is flat to 4 significant figures. That is *compensation*,
and it is indistinguishable from success by the objective's own value. R-74's held-out test is the
proof: three of four splits got **worse** under every fitted model, and the fourth improved by
0.4–1.8 %, i.e. inside the fit's own noise.

### 3.3 Why this is worse here than in the usual case

In an ordinary two-view self-calibration the scene is *not* planar and provides out-of-plane
structure that constrains the remaining degrees of freedom. Here the object being measured is a
horizontally stratified layer: it is planar by assumption, its texture is the only signal, and the
project's whole height relation `D = f·B/|Δξ|` already assumes the planarity. The rig therefore
sits on the degenerate configuration by construction, and the calibration must come from something
that is *not* the layer.

---

## 4. What classical self-calibration can and cannot recover here

### 4.1 The three classical routes and their preconditions

| route | precondition | what it yields | applies to a static 2-camera rig? |
|---|---|---|---|
| **Kruppa equations / dual absolute conic** | a *moving* camera with constant intrinsics, "pixel correspondences across **at least three views**" (Maybank–Faugeras, as restated in [Camera self-calibration from two views](https://ieeexplore.ieee.org/document/1173369/references#references) and [Self-calibration of a simplified camera using Kruppa equations](https://ieeexplore.ieee.org/document/1301481/metrics)) | intrinsics from correspondences alone | **No.** Two fixed cameras = two views, and the two cameras are *not* identical, so there is no shared-`K` redundancy to exploit |
| **Critical motion sequences** | classify which motions leave self-calibration ambiguous | a catalogue of degenerate motions | **No, and worse than no**: the catalogue's degenerate cases include pure rotation and sequences with no translation; this rig has *no motion at all*, so it is not a critical sequence but a single degenerate configuration ([Sturm, CVPR 1997 record](https://www.scopus.com/pages/publications/0030648918); thesis text at [theses.hal.science](https://theses.hal.science/file/index/docid/80457/filename/papers.pdf)) |
| **Absolute quadric / plane at infinity** | points at infinity, or known intrinsics, or a non-degenerate motion | the plane at infinity `π∞`, then the absolute conic `Ω∞`, then `K` | **Partly, and this is the only opening**: the Sun is a point at infinity. It fixes a *direction*, not the plane at infinity, so it constrains the image→ray map along one great circle of directions |

The Sturm thesis text also records the relevant subtlety for two-view cases: configurations that
defeat Kruppa-based methods "will in general succeed" for nonlinear methods that impose the
planarity constraint on the absolute conic — i.e. the failure is method-specific, and the constraint
that saves it is a global one on the absolute conic, not more correspondences.

### 4.2 The structural reason, stated for this rig

The measured field is a displacement field `Δu(u,v)`, `Δv(u,v)` over the crop. It is the sum of

```
Δ = Δ_instrument(ε, δu, δv, roll, tilt, a)  +  Δ_scene(cloud surface)
```

`Δ_instrument` has **6 parameters** (three relative rotations, one relative focal ratio, two
relative principal-point offsets) plus a distortion difference `a`. `Δ_scene` has as many degrees
of freedom as the cloud surface — one per matched direction — unless it is collapsed to a
plane-parallel layer at one height `h`, in which case it has **1**. The project's "flatness
assumption" is exactly that collapse, and it is what makes the problem under-determined but not
hopeless.

With the collapse, the field has 7 unknowns and 2 × N measurements, N ≈ thousands, so it is
*nominally* identifiable. The identifiability question is therefore not about counting; it is about
whether the 7 basis fields are distinguishable given the noise (2.07 px static scatter, W33 §3) and
given that two of them share a radial order (§5).

### 4.3 The instrument-vs-scene numbers

At `f = 654` px/rad, `B = 45` m, `f·B = 29 430` px·m, and a crop whose corner is at
`r = 452` px ⇒ `θ = 0.691` rad:

| cause | field it produces | magnitude over the crop | radial order |
|---|---|---|---|
| layer at height `h` | `δ(θ) = (f B / h)·cos²θ` | 19.6 px at 1.5 km at zenith; **7.7 px** of `θ²` variation to the corner | 0 and 2 |
| relative focal mismatch `ε` | `Δu = −ε·u` | **3.8 px** at the corner for `ε = 0.84 %`, 4.5 px for 1 % | 1 |
| principal-point offset `δu` | constant | **20 px** for a 20 px offset | 0 |
| distortion difference `Δa` | `∝ θ³` | the fitted cubic `a = −0.30` is ~16 % angular at the corner (briefing §6.3) | 3 |
| relative tilt across the baseline | `Δv ∝ θ`, and `Δu` at second order | the measured 2.24 px vertical disparity | 1 in `v` |
| roll | tangential, `∝ r` | 12.4 px at the corner for 1.57° (W1.12) | mixed, first order out-of-plane |

**The decisive line of this table is the top two rows against the third.** A principal-point offset
along the baseline and the layer height both enter at radial order 0: they are *the same
observable*. `Δu = const` can be "the camera is offset" or "the cloud is at a different height", and
no amount of correspondences separates them, because height *is* the interpretation of that
constant. This is the same degeneracy W31 found from the other end: a ±20 px principal point moves
the solar-azimuth solution by 3.5° of latitude and 5.4° of longitude *with a better fit*
(`docs/review/instrument-owner-query.md`).

### 4.4 Parameter-by-parameter verdict

| parameter | in the null space of the epipolar residual? | identifiable from the static field alone? | what would identify it |
|---|---|---|---|
| `ε` (relative focal) | **yes** (second order) | **in principle yes**, from the order-1 coefficient, *if* the crop origin and the population symmetry are known | a centred crop + symmetric occupancy; or an object at infinity |
| `δu` (along baseline) | **yes** | **no** — degenerate with `h` (both order 0) | nothing available on this data; needs the instrument owner |
| `δv` (across baseline) | **no** (first order in `v`) | **partly** — it competes with the tilt component and with `h` | the Sun's `v`-residual, or a known vertical |
| roll | partly (+1.0 %) | **yes**, already measured at 1.57° ± 0.10° (W1.12/13) | — |
| tilt across baseline | **no** (+29.9 %) | **partly** — well conditioned but degenerate with `δv` | a second azimuth of the Sun, or the static foreground |
| tilt along baseline (yaw) | **yes** (−0.09 %) | **no** | only an object at infinity at two azimuths |
| `a` (distortion difference) | partly | **weakly** — order 3 over a small `θ` range is collinear with order 1 over the sampled interval | a target filling the field, or the Sun at large `θ` |
| `h` | **no** (it is the signal) | **yes**, but only up to the order-0/order-1 split above | — |

---

## 5. Separating an instrument field from a scene/occupancy field

### 5.1 The flat-fielding analogue, and where it breaks

Astronomical practice is the closest working example of "measure a static field with no target":
the sky itself is the flat field. The standard caveat list is instructive — dome flats, twilight sky
flats, superflats from targets, and *"illumination correction — scattered light in flats causes
residual spatial sensitivity variations"*
([Cambridge astronomy handout](https://people.ast.cam.ac.uk/~mike/handout8.pdf)).
Two structural differences from this project:

1. In flat-fielding the **source is known to be uniform** (a dome screen, or the twilight sky, whose
   gradient is modelled). Here the "source" — the cloud layer — is the unknown being measured, and
   its non-uniformity is the signal.
2. In flat-fielding the field is a **multiplicative gain per pixel**, estimated by *ratio* over many
   frames. Here the field is a **displacement in px**, and it is estimated by *difference* against a
   geometric model — so any error in the model (layer height, planarity) enters exactly like an
   instrument error.

### 5.2 The argument that does work: invariance under scene statistics and under the matcher

Three invariances hold for an instrument field and fail for an occupancy field:

| invariance | instrument field | occupancy field | testable on the project's data? |
|---|---|---|---|
| **time** (within a session) | invariant | invariant | no — both are static; this is why the field "survives every correction" |
| **cloud regime** (height, cover, match count) | invariant | **varies** — the matched population's `u` distribution and slant distribution change | **yes** — the dataset already splits into low/high regimes (`research-workplan.md` §R1) |
| **matcher** (RoMa vs LoFTR, or RoMa at two thresholds) | invariant | **varies** — the field is a property of the prior, not the optics | **yes** — `docs/results/matcher-selection.md` and the cached correspondences make a two-matcher comparison cheap |

The third row is the sharpest and it is not in the project's record yet. The literature reason it
should work: stereo priors are known to bias toward fronto-parallel surfaces — "the smoothness prior
biases toward constant disparity (depth) over a neighborhood ... this introduces systematic errors
to the matching process for slanted or curved surfaces"
([Li & Zucker, *Differential Geometric Inference in Surface Stereo*, TPAMI 32(1):72–86](https://dl.acm.org/doi/abs/10.1109/TPAMI.2008.270)).
A cloud field is nothing but slanted and curved surfaces at the matched scale, so a
*systematic, static, texture-dependent* disparity field is an expected property of the matcher, not
an anomaly. That is the occupancy confound in the literature's own words, and it predicts exactly
what the project measured: a static field that survives calibration corrections because it was never
calibration.

### 5.3 The two-camera differential argument, and its limit

Only *relative* quantities are observable. A common-mode error in both cameras cancels in the
disparity; a differential error does not. Two consequences:

- The static field is by construction a **relative** field. "Camera 2's focal constant is 0.84 %
  high" and "camera 1's is 0.84 % low" are the same measurement. This is not a limitation of the
  method; it is the definition of disparity.
- The order-0 component is a *level*, and the level is the height. So the differential argument can
  never fix `δu` and `h` simultaneously. Any claim that it has done so is a gauge choice.

Cross-check against the project's own record: W33 §2 states the scale is "within the calibration
uncertainty — 0.84 % against 1.7 %", and "the data therefore cannot say whether the shipped
calibration or the nulled one is closer to the truth." That is the differential limit, measured.

---

## 6. Ranked shortlist of objective functions

### O1 — Angular congruence with an object at infinity (Sun or Moon disc), ranked 1

- **What it constrains.** The image→ray map along the set of directions the Sun visits: the focal
  constant, the projection shape, and the two orientation angles that the Sun's *trajectory* sweeps.
  It does not touch the scene at all, so the cloud layer cannot absorb it.
- **What it cannot constrain.** The relative pose between the cameras (the Sun is one direction, and
  each camera sees it in its own frame). Two cameras and one Sun give two independent maps, not a
  relative pose.
- **Degeneracy it suffers.** Focal constant ↔ principal point ↔ site coordinates, all along the
  same one-dimensional family: W31 measured that a ±20 px principal-point shift moves the recovered
  site by 3.5°/5.4° *while improving the fit*. Adding the disc's known angular size (0.53°)
  supplies a second, independent angular scale and is what breaks this in the published method
  family: SuMo fits intrinsics and Euler angles from Sun and Moon positions, claiming
  **sub-degree accuracy without any handwork** on five cameras and against star-based ORION
  ([Solar Energy 295:113476](https://www.sciencedirect.com/science/article/pii/S0038092X25002397);
  [DLR record](https://elib.dlr.de/214034/)). That is a qualitative claim: at `f = 654` px/rad,
  0.1° = 1.7 px and 0.5° = 5.7 px, so "sub-degree" meets a 1 px need only at ≲0.09°.
- **Observation that would falsify it.** Fitting the trajectory against equidistant, equisolid and
  stereographic laws returns residuals that differ by less than the disc-fit noise *and* the
  recovered orientation moves by more than 0.1° between laws — then the shape is not identified and
  O1 delivers orientation only.

### O2 — Matcher- and regime-invariance of the static field (a discriminator, not a calibration), ranked 2

- **What it constrains.** Whether the field is an instrument property at all. Two independent
  matchers applied to the same frames, and the field fitted separately in the low and high cloud
  regimes: an instrument field must agree across all four; an occupancy field need not.
- **What it cannot constrain.** Any parameter value. It returns a verdict (instrument / occupancy /
  inconclusive), not a number.
- **Degeneracy it suffers.** If both matchers share a prior (RoMa and LoFTR are both
  learning-based and both favour textured, contrast-rich regions) the test is inconclusive rather
  than negative — a null result cannot distinguish "instrument" from "shared prior". The regime
  split has the same problem if cloud coverage correlates with height.
- **Observation that would falsify it.** The field's order-1 coefficient (the `ε`-like term) agrees
  across matchers and regimes to within the fold-to-fold 2.4 % that W33 measured, *and* the
  order-2 term does not — that pattern would be strong evidence for an instrument origin of the
  order-1 term and an occupancy origin for the rest.

### O3 — Out-of-plane residual restricted to the observable subspace, ranked 3

- **What it constrains.** The `v`-direction field: `δv` and the tilt component across the baseline,
  plus, through the `v` residual's interaction with the baseline azimuth, a weak bound on roll.
  These are the directions in which R-75 measured first-order sensitivity (+29.9 % for pitch,
  +1.0 % for roll, +18 % for a 0.5 rad baseline-azimuth error).
- **What it cannot constrain.** `ε`, yaw, and `δu` — the three parameters that carry the horizontal
  field. It is a *screening* constraint: it can bound the tilt, and by bounding the tilt it bounds
  how much of the horizontal field could be tilt rather than `ε`.
- **Degeneracy it suffers.** `δv`, the tilt across the baseline and `h` are all order-1-in-`v` or
  order-0 effects on the same residual; and the vertical disparity is small (2.24 px measured), so
  the conditioning is poor precisely where the sensitivity is high.
- **Observation that would falsify it.** The recovered tilt moves by more than its own uncertainty
  when the assumed baseline azimuth is changed within the range the project cannot exclude — then
  the residual is measuring the assumed geometry, not the instrument.

**Rejected, and why.** A full reprojection-error bundle adjustment over `K₁, K₂, R, t` *and* the
per-frame cloud structure is attractive and the literature does prefer reprojection error to the
epipolar residual (RePoseD, above). But adding the structure back removes the very collapse that
makes the problem determined: the focal constant and the depth then trade against each other
through the gauge freedom of the reconstruction, which is the classical reason self-calibration
needs motion. It is a bigger hammer that reintroduces more degeneracy than it removes.

---

## 7. Experiment design: a synthetic sweep that proves identifiability rather than self-compensation

### 7.1 What to perturb, and over what range

Ranges are set so that every parameter spans at least ±3× the largest plausible value the project's
own measurements allow.

| parameter | nominal | sweep | why this range |
|---|---|---|---|
| `ε` relative focal | 0 | −2 %, −1 %, −0.84 %, 0, +0.84 %, +1 %, +2 % | ±2 % brackets the 1.7 % focal uncertainty (W1.8) and contains W33's −0.838 % |
| `δu` principal point, along baseline | 0 | −60 … +60 px, 15 px steps | W31's ±20 px degeneracy, and the 54 px residual the project measured |
| `δv` principal point, across baseline | 0 | −20 … +20 px | W30's 2.24 px vertical disparity scale |
| `h` layer height | 1.5 km | 1.0, 1.5, 2.0, 3.0, 4.0 km | the project's stated layer range |
| occupancy symmetry | symmetric | symmetric ↔ clustered on one half of the crop ↔ clustered at the edge | W33's surviving left-edge feature (−4.8 px at `u = 0`) |
| matcher | RoMa | RoMa ↔ LoFTR, or RoMa at two inlier thresholds | O2's discriminator |
| noise | 0 | 0, 0.5, 2.07 px | 2.07 px is W33's measured residual static `sd` |

The forward model is fully specified by the project's own geometry: rays at `θ = r/f`,
`δ(θ) = (f B / h)·cos²θ` for a plane-parallel layer, the instrument terms of §4.3 applied about the
*perturbed* principal point, and an occupancy mask that sets which directions carry matches.

### 7.2 What to score

1. **The residual**, to show that it is uninformative: for each injected `ε`, record the change in
   the epipolar residual. Prediction from R-75: ≈0.04 % per 0.6 % of `ε`, i.e. the same value to
   two decimal places across the whole ±2 % sweep. If the sweep reproduces that flatness, the
   objective is *measured* to be blind, which upgrades R-75 from one probe to a curve.
2. **The cross-talk matrix `J`**, `J[i][j] = ∂(estimate of parameter i)/∂(injected parameter j)`,
   evaluated at the nominal point. Identifiability is the statement that `J` is close to the
   identity. Each off-diagonal entry is a compensation path.
3. **The condition number of `J`** over the plausible box, and its **null space**. The specific
   number to report: the component of the null-space direction along `ε`.
4. **The recovery error** `|ε̂ − ε_inj|` as a function of the injected `ε`, against the fold-to-fold
   2.4 % stability W33 measured.

### 7.3 How to prove recovery rather than compensation — the decisive test

A method that *compensates* returns a stable estimate that is a function of the scene. So:

> **Re-estimate the same injected `ε` at every value of `h` and every occupancy mask. If `ε̂` moves
> with `h` or with the occupancy, the method is compensating.**

The formal statement: identifiability requires that the estimate be invariant to the nuisance
parameters, `∂ε̂/∂h = 0` and `∂ε̂/∂(occupancy) = 0`, while responding to the injected parameter,
`∂ε̂/∂ε = 1`. A method can pass the residual test and the recovery test and still fail this one —
that is precisely the failure mode W33 documented, where the corrected field flattened
(714 m → 17 m edge-to-edge tilt) while the level moved by only −13 m.

A second, cheaper proof of the same thing: **inject a perturbation in the null space**. If a
perturbation that the forward model says produces *no* observable change (e.g. `δu` and `h` moved
together so the order-0 term is constant) is nevertheless "recovered" by the method, the method is
fitting noise.

### 7.4 What result falsifies the whole approach

Pre-register these three, in this order:

1. **Flatness.** If the epipolar residual changes by more than 1 % across the ±2 % `ε` sweep, the
   premise of R-75 is wrong and the whole compensation argument needs re-derivation. (This is a
   *negative control on the claim itself*.)
2. **Cross-talk.** If `|J[ε][h]| > 0.2` or `|J[ε][δu]| > 0.2` at the nominal point, `ε` is not
   separable from height or from the principal point, and no objective in the shortlist identifies
   it. Report the number; do not tune the range to make it small.
3. **Scene dependence.** If `ε̂` from the real data moves by more than 0.2 % between the low and
   high cloud regimes when the perturbation is held at zero, then the field being measured is at
   least partly occupancy, and O2's verdict is "occupancy" regardless of what the calibration
   history says.

Any one of these firing kills the "recover `ε` from the static field" route. The route that
survives all three is O1, which does not use the field at all.

---

## 8. What cannot be recovered, restated for this task

| quantity | why not |
|---|---|
| `δu`, the principal-point offset along the baseline | radial order 0, shared with the layer height; no infinity object with a second azimuth |
| the absolute focal constant to better than ±1.7 % | the Sun identifies it, but its own degeneracy with the principal point and the site is unresolved (W31) |
| yaw and horizontal scale, from any scene-based objective | second-order in the epipolar constraint; the null space contains them (§3.1, R-75) |
| any common-mode (both-camera) error | disparity is a difference; common mode cancels by construction (§5.3) |
| the instrument/occupancy split, from temporal invariance | both are static; only scene-statistics and matcher invariance separate them (§5.2) |

---

## 9. Sources and their verification status

| source | claim used | verified how |
|---|---|---|
| [Hartley & Kahl, IJCV 2007](https://dl.acm.org/doi/10.1007/s11263-005-4796-1), [ANU record](https://openresearch-repository.anu.edu.au/items/36504a1b-72a7-49e8-b016-7f7d14508c58/full) | two-view critical configurations = ruled quadric; plane is the classic case | **abstract text from search result only**; both pages refused `web_fetch` |
| [Sturm, CVPR 1997](https://www.scopus.com/pages/publications/0030648918), [thesis text](https://theses.hal.science/file/index/docid/80457/filename/papers.pdf) | critical motion sequences; Kruppa vs absolute-conic methods | **search-result text only** |
| [Maybank–Faugeras, as restated](https://ieeexplore.ieee.org/document/1173369/references#references), [Kruppa self-calibration](https://ieeexplore.ieee.org/document/1301481/metrics) | self-calibration needs ≥3 views with constant intrinsics | **search-result text only**; the 1992 primary was not read |
| [RePoseD, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Ding_RePoseD_Efficient_Relative_Pose_Estimation_With_Known_Depth_Information_ICCV_2025_paper.pdf) | reprojection beats Sampson because point-only relative pose has a common degeneracy | **search-result text only** |
| [Li & Zucker, TPAMI 2010](https://dl.acm.org/doi/abs/10.1109/TPAMI.2008.270) | smoothness prior biases toward fronto-parallel, systematic error on slanted/curved surfaces | **search-result text only** |
| [Cambridge astronomy handout](https://people.ast.cam.ac.uk/~mike/handout8.pdf) | flat-field practice and the illumination-correction caveat | **search-result text only** |
| [SuMo, Solar Energy 295:113476](https://www.sciencedirect.com/science/article/pii/S0038092X25002397), [DLR](https://elib.dlr.de/214034/) | Sun/Moon calibration, sub-degree, no handwork | abstract and title verified; **numeric RMSE not read** |
| [Critical Two-View Configurations (2026 talk)](http://www.mathinstitutes.org/index.php/videos/24965) | degeneracy testing is still open | search-result text only |
| `experiments/w30/W30_RESULT.md`, `experiments/w33/W33_RESULT.md`, `docs/plan/w1-calibration.md`, `docs/review/instrument-owner-query.md` | all project numbers quoted above | read in full |
