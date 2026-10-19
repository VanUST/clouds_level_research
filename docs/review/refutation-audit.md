# Audit of the paper's twelve refutations against the two invalidated observables

**Scope.** A documentary audit: the paper's own refutation table (`paper/main.tex` §7,
`tab:refutations`) and the workplan's pre-registrations, read against two observables that later
rounds showed to be defective. **It is not a re-measurement** — no experiment was re-run, and the
"stands" verdict means only *"its stated criterion does not depend on the two invalidated
observables"*, not *"its result has been re-verified"*.

## 1. The two invalidated observables

| # | observable | defect | source |
|---|---|---|---|
| **O1** | the **pooled** 1–99 disparity span (the "×2.2" growth, and the `span ×≥1.8 at fixed core` trigger) | a **pooling artifact**: the correct per-frame basis gives ×1.126, and pooling reverses a skewness sign and inflates the span | W14 / R-56 |
| **O2** | the **mode/median divergence** (§10's shape mechanism: "the median moves 17.5 % while the mode moves 1.5 %") | **two defects**: the mode branch of [`w9_cv.estimate`](../../experiments/w9/w9_cv.py#L214) omits the negation the other estimators apply; and `lowest_prominent_mode`'s bandwidth floor is `25.0` in a parameter named `bandwidth_m`, applied to pixels. Corrected, the mode moves **+23 %** (not +1.5 %) and is **inverted like the median** | W18 / R-61, R-62 |

**Where O2 actually applies.** O2 invalidates **§9 and §10** — the estimator-dependence claim and
the shape mechanism. Scanning the refutation table, **no refutation's stated criterion names the
mode or the median/mode divergence**; those live in §10, not §7. So O2 does not by itself void any
of the twelve. O1 is the observable that reaches the table.

## 2. The audit

| # | hypothesis | observable its criterion uses | verdict |
|---|---|---|---|
| 1 | Certainty / hallucination | the **sign and magnitude** of the inversion under a certainty restriction, plus the certainty field's own sign | **STANDS** (interpretation weakened — see §3) |
| 2 | Incoherent noise | the inversion under coherence filters; the field's coherence | **STANDS** — and W20 reinforces it (the mismatch tail is not per-match separable) |
| 3 | Calibration geometry | the **sign** of the field–reference correlation after re-measuring `f`, roll, distortion | **STANDS** |
| 4 | Matched-population size | `R²` of reported height on the field spread and the match count | **STANDS**, with a caveat: "the field's spread" is a *regressor*, and its basis is unspecified — the null (`R² = 0.001`) is not invalidated by that, but the regressor should be named |
| 5 | Pure along-epipolar depth change | the **Δv growth** (0.866 → 1.885 px) | **STANDS** — W25 strengthens it (the Δv step has an unchanged slope at matched geometry) |
| 6 | Matcher-specific artefact | the inversion appearing with SIFT and LoFTR as well as RoMa | **STANDS** |
| 7 | **Target-identity layering** | the **sign** of the correlation *within a single cloud layer* | **RE-DERIVED, STRENGTHENED** (W27) — see §2.3 |
| 8 | Camera desynchronisation | the offset required (18 s) against the measured synchronisation (0 s) | **STANDS** |
| 9 | Fixed pipeline artefact | the synthetic control run through the identical pipeline | **STANDS** — W22 strengthens it (full-coverage bias +0.067…+0.095 px) |
| 10 | Non-Lambertian photometry | rank correlations with `Δv` (`ρS = +0.117`; `ρS(|cos θ∇|,|Δv|) = −0.000`) | **STANDS** |
| 11 | **Photometric superposition** | the **pooled 1–99 span ×≥1.8 at a fixed core** (workplan line 1833) | **VOID (O1)** |
| 12 | **Phase aliasing** | "reproduces **the anomaly** while leaving the level agreement intact" | **RE-DERIVE** |

**Counts: nine stand as written, one is void, two required re-derivation — of which #7 has now
been re-derived and strengthened (W27, §2.3), giving ten standing, one void, one outstanding.**

### 2.1 #11 is void, and it is the clear case

Its pre-registered trigger is `1–99 span ×≥1.8 with IQR ×<1.4` — the **pooled** span. W14 showed
that target is a pooling artifact: the per-frame basis gives **×1.126**, and the pooled ×2.207
exists only when frames are concatenated before the statistic is taken. The superposition was
scored against a growth factor **1.6× larger than the real one**, so its refutation is not
established. This is exactly what the pooled basis does: it manufactures an effect size that no
per-frame measurement supports.

### 2.2 #7 is the one that matters, and it is not void but *uninformative*

#7 is the refutation that bears directly on the explanation the later rounds converged on (layer
selection). Two problems, neither of which is a pooling artifact:

1. **Its criterion cannot see the mechanism.** #7 was scored on the **sign** of the correlation
   within a layer. The surviving effect is a **distribution-shape/level** change (W21/W24: a
   near-rigid step of +0.6 px on the median, +0.93 px on the intercept). A sign test is insensitive
   to a displacement that leaves the correlation sign unchanged.
2. **Its notion of "a single layer" comes from the reference whose layer identity is itself in
   question.** R-55 found the high regime's `H1` is a *different physical layer* from the low
   regime's (3900 m vs 2410 m, disjoint, KS = 1.000), with 44 interleaved runs. So "within a single
   cloud layer" was defined by the quantity under test.

W26 sharpens this: in the high regime the camera contributes **no matchable texture at the 3.9 km
parallax at all**, so the "same layer" assumption is physically violated in the high regime in a
way a correlation-sign test could not detect.

### 2.3 #7 re-derived (W27) — outcome

#7 has since been re-run on a per-frame **level** basis with the layers identified from the stereo's
own measurements ([…](../../experiments/w27/W27_RESULT.md)). Result: the low-regime level
(**2297.5 m**) matches the reported base (**2250 m**) to **48 m**, while the high-regime level
(**2016 m**) lies within 300 m of **no** layer the reference reports there (nearest 3790 m, off by
**1774 m**). The estimator does not switch layers — it is not measuring the reference's layer at
all in the high regime, which is W26's finding restated in height space. **The count becomes ten
standing, one void (#11), one requiring re-derivation (#12).**

## 3. What the abstract may claim

With the audit done, "twelve refutations" is not defensible as written. The defensible forms:

- **nine refutations stand**, one is void against a pooling artifact, and two require re-derivation
  before they can be counted; or
- the count is re-earned by re-deriving #7, #11 and #12 against the **per-frame** basis.

Two further precisions belong beside any such count:

- **#1 and #6 keep their arithmetic but not their interpretation.** Both are scored against the
  *inversion*, and the inversion's reference is now known to switch layer identity (R-55). The
  measurements stand ("certainty does not explain it", "it appears with three matchers"); the
  inference that the inversion is a genuine instrument–reference disagreement does not, because
  the two may be measuring different layers. That is W26's finding, not a defect in #1 or #6.
- **§9 and §10 must be rewritten independently of this audit** (O2). The refutation count is a
  separate question from the estimator-dependence claim, and fixing one does not fix the other.

## 4. What this audit does not do

- It does **not** re-run any refutation. A "STANDS" verdict means the criterion is *clean of the
  two known defects*, not that the original measurement was correct.
- It reads the **table** and the **workplan trigger** for each refutation, not each pre-registration
  in full. #12's target is stated only as "the anomaly" in the table; classifying it as
  RE-DERIVE is based on the workplan's separate span-based language, and a full reading of its
  pre-registration is the natural next step.
- #4's "field's spread" regressor basis is unverified. If it was the pooled span, the regressor is
  noisy — but a null `R² = 0.001` is not rescued by a better regressor, so the verdict does not
  turn on it.
