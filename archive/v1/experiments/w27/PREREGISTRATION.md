# W27 pre-registration — re-deriving refutation #7 on the correct basis

Written before any W27 code ran, per guardrail G2.

## 0. Why #7 needs re-deriving, and what "re-derive" means here

Refutation #7 (*"target-identity layering"*) states: *"The inversion persists **within** a single
cloud layer, so it is not the estimator locking onto a different layer."* The audit
([`docs/review/refutation-audit.md`](../../docs/review/refutation-audit.md)) found two independent
problems:

1. **Its criterion cannot see the mechanism.** It was scored on the **sign** of the correlation
   *within* a layer. The surviving effect is a near-rigid **+0.6 px displacement** on the median
   (W21/W24, step fraction ~100 %) — a sign test is blind to a shift that leaves the sign unchanged.
2. **Its "single layer" came from the quantity under test.** The layer labels are the ceilometer's,
   and R-55 found the high regime's `H1` is a *different physical layer* from the low regime's
   (3900 m vs 2410 m, disjoint, KS = 1.000, 44 interleaved runs).

So #7 is re-derived on a **per-frame level** basis, with the layers identified from the **stereo's
own measurements** rather than the reference's labels. This is what makes it non-circular.

## 1. Question

Does the stereo's measured population correspond to the **same physical layer** in both regimes,
or does the estimator **switch** which layer it measures?

## 2. Design

- Per frame, per-match **heights** from the production triangulation
  (`heights_from_matches`, `centre = (320, 320)`, `f = 654`, `B = 45`, `a = −0.30`), reduced to the
  frame's **median height**.
- The **reference** layers for that timestamp: `H1` and `H2` (ceilometer, used only as a comparison
  — G1: never inside a stereo statistic).
- For each regime: the stereo's median height, and the reference's `H1`/`H2` distributions.

**The layer-switch test.** For each regime, the stereo's level is matched to the **nearest
reference layer** and the residual recorded. The estimator switches layers if it matches a
*different* reference layer in the high regime than in the low regime.

Also reported: the stereo's own **mode count** per frame (the W19/W26 unimodality check, whose
bandwidth is fixed in pixel units per W18), to ask whether the stereo's population is *internally*
bimodal — i.e. whether it contains two layers at all.

## 3. Pre-committed reading rules

Let `S_regime` = the stereo's median height (median across frames), and `tol = 300 m`.

- **the estimator does not switch layers** if `S_high` lies within `tol` of **no** reference layer
  reported in the high regime, while `S_low` lies within `tol` of a reference layer — i.e. the
  estimator tracks something the reference omits rather than switching to a reported layer;
- **the estimator switches layers** if `S_high` is within `tol` of a high-regime reference layer
  that is **not** the layer `S_low` matches;
- otherwise **inconclusive**.

Secondary, reported not scored: the same test with `tol = 500 m`, and the reference-layer
**identities** across regimes (which physical layer each `H` label denotes).

## 4. What would falsify each claim

| claim | falsifier |
|---|---|
| the estimator does not switch layers | `S_high` lands within `tol` of a *different* reported layer |
| the reference switches layer identity | the low-regime `H1` height is continuous with the high-regime `H1` height |
| the stereo's population is internally single-layer | more than one prominent mode at a sane bandwidth (W18-fixed) |

## 5. Constraints

G1 (the ceilometer is a comparison target only, never inside a stereo statistic); G3 (all
thresholds fixed here, including `tol` and the bandwidth); the per-frame functional with the median
across frames.

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w27/PREREGISTRATION.md` |
| experiment | `experiments/w27/w27_layer_identity.py` |
| result | `experiments/w27/w27_layer_identity.json` |
| figure | `docs/report/w27_layer_identity.png` |
