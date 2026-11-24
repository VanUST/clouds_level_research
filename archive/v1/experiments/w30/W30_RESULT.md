# W30 result — Pivot 4: the epipolar residual is blind to what the fit is meant to remove

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md) (+ Addendum A1). Geometry:
`f = 654 px/rad`, `B = 45 m`, `centre = (320, 320)`, `a = −0.30`, the shipped affine.
Reproduce: `python experiments/w30/w30_spherical_fit.py` and
`python experiments/w30/w30_sensitivity.py`.

## Verdict

**REFUTED for its stated target.** Fitting `R(α, β, γ)` and the baseline azimuth `φ_B` to the
3D epipolar residual does **not** remove the linear-in-`u` static field, and the reason is
structural rather than a matter of convergence: **the objective is almost completely insensitive
to exactly the parameters — yaw and horizontal scale — that carry that field.**

## 1. No model beats the shipped geometry out of sample

Held-out RMS epipolar residual (metres). **M0** identity (shipped) · **M1** rotation+azimuth
(the proposal) · **M2** horizontal scale+azimuth (R-16's candidate) · **M3** both.

| split | M0 | M1 | M2 | M3 |
|---|---|---|---|---|
| temporal first→second | **0.1624** | 0.2065 (−27 %) | 0.1786 (−10 %) | 0.2285 (−41 %) |
| temporal second→first | **0.7151** | 0.7121 (+0.4 %) | 0.7023 (+1.8 %) | 0.7091 (+0.9 %) |
| regime low→high | **0.4362** | 0.4917 (−13 %) | 0.4682 (−7 %) | 0.4916 (−13 %) |
| regime high→low | **0.9356** | 1.1410 (−22 %) | 0.9678 (−3 %) | 1.1548 (−23 %) |

Three of four splits are **worse** under every fitted model; the one exception is +0.4 % to
+1.8 %, i.e. inside the fit's own noise. A model is fitted per split on the training side and
evaluated on frames it never saw.

Bootstrap over frames (95 % CI): M1's rotation components are `rx ∈ [−0.007, +0.002]`,
`rz ∈ [−0.001, +0.005]` — consistent with zero; `ry ∈ [+0.003, +0.012]` is bounded but, as §2
shows, the residual barely constrains yaw at all. M2's scale is `1.006 [0.999, 1.014]`, covering
the shipped `1.0`. **The shipped geometry is not measurably wrong in this model class.**

## 2. Why: the objective is blind to the horizontal term

One-sided perturbation of each parameter, all others at the shipped value, on 308,800 residuals
(`w30_sensitivity.json`). Baseline M0 RMS **0.51155 m**:

| perturbation | RMS (m) | Δ |
|---|---|---|
| yaw 0.008 rad = **5.2 px** | 0.51108 | **−0.09 %** |
| yaw 0.002 rad = 1.3 px | 0.51134 | −0.04 % |
| horizontal scale 1.006 (= R-16's **+0.6 %**, a ~2 px ramp) | 0.51136 | **−0.04 %** |
| horizontal scale 1.02 | 0.51095 | −0.12 % |
| roll 0.008 rad | 0.51687 | +1.0 % |
| pitch 0.008 rad | 0.66452 | **+29.9 %** |
| baseline azimuth 0.05 rad | 0.50242 | −1.8 % |
| baseline azimuth 0.5 rad | 0.60384 | +18.0 % |

A yaw that shifts `u` by **5.2 px** — eight times the 0.6 px regime step the entire paper is
about, and 2.6× R-16's measured ramp — changes the epipolar residual by **0.09 %**. The
horizontal scale R-16 identified changes it by **0.04 %**. The residual is sensitive to
**pitch** (+30 %) and to the baseline azimuth, and essentially blind to yaw and to horizontal
scale.

That is the geometry of the constraint, not an accident of this fit: moving `d2` horizontally
moves it nearly within the epipolar plane, and `b·(d1 × d2)` measures only the **out-of-plane**
miss. The linear-in-`u` static field is a horizontal (in-plane) rectification/scale term, so the
objective cannot see it, cannot identify it, and cannot remove it.

The corrected within-frame estimate of that residual's linear-in-`u` content agrees: median
per-frame `u`-R² is **0.030–0.097** across the held-out splits (Addendum A1), against the **66 %**
of variance the `u`-gradient carries in the static **disparity** field (R-45). The two quantities
are different, and Pivot 4 conflates them.

## 3. Relation to the existing record

This is consistent with, and sharpens, three earlier results:

- **R-16 / R-45** — the static field is a horizontal **scale**, not a radial law or an
  out-of-plane rotation. W30 supplies the measurement of *why* a rotation cannot repair it.
- **`research-workplan.md:1377`** — *"not well-posed: the affine is the rectification, the
  baseline enters triangulation separately, and the pipeline already triangulates with it."*
  The consequence is now quantified.
- **R-69** — the `dv` step is a **matcher offset**, not a geometry coupling. The transfer test
  is the same discriminant, and M1/M2 fail it in both regime directions.

## 4. Limit

The fit is on the shipped 386-frame dump (08:00–10:13 UTC). The **structural** blindness in §2 is
a property of the coplanarity residual and does not depend on the window; but the fitted
parameters' stability over the extended 8 h window is untested here. That is a stated limit, not
a result.

## Artefacts

| item | file |
|---|---|
| pre-registration (+ A1) | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| fit experiment | [`w30_spherical_fit.py`](w30_spherical_fit.py) |
| fit result | [`w30_spherical_fit.json`](w30_spherical_fit.json) |
| sensitivity probe | [`w30_sensitivity.py`](w30_sensitivity.py) |
| sensitivity result | [`w30_sensitivity.json`](w30_sensitivity.json) |
| figure | `docs/report/w30_spherical_fit.png` |
