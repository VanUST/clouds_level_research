# W27 result — refutation #7 re-derived and strengthened: the estimator does not switch layers

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md). Heights from the production
triangulation (`centre = (320, 320)`, `f = 654`, `B = 45`, `a = −0.30`), per-frame median, median
across frames. The ceilometer is a comparison target only (G1).

## 1. The levels

| regime | stereo level | IQR | reference `H1` | reference `H2` | residual vs nearest |
|---|---|---|---|---|---|
| low | **2297.5 m** | 415.8 m | **2250 m** (215 frames) | 3530 m (81) | **+47.5 m** |
| high | **2015.7 m** | 204.0 m | **3790 m** (120 frames) | 5590 m (25) | **−1774.3 m** |

**Verdict: ESTIMATOR DOES NOT SWITCH LAYERS.** In the low regime the stereo's level matches the
reported base to **48 m**. In the high regime it lies within 300 m of **no** layer the reference
reports there — the nearest is 3790 m, off by **1774 m**.

## 2. What the re-derivation fixes, and what it changes

The audit ([`../../docs/review/refutation-audit.md`](../../docs/review/refutation-audit.md))
found two independent problems with #7 as originally scored: it used the **sign** of the
correlation, which is blind to the near-rigid +0.6 px displacement that is the surviving effect
(W21/W24); and its notion of "a single layer" came from the **reference**, whose layer identity
R-55 shows is itself in question. Both are removed here: the test is on the **level**, and the
layers are identified from the **stereo's own measurements**.

**The conclusion is confirmed in a stronger form.** The original claim was *"the inversion is not
the estimator locking onto a different layer."* The re-derivation shows something sharper: the
estimator is not locking onto a different layer **because it is not measuring the reference's
layer at all** in the high regime. It tracks a level the reference does not report, 1774 m below
the base it does report — consistent with W26's finding that the camera contributes no matchable
texture at the 3.9 km parallax.

The reference's own identity shift is visible in the same table: its reported base moves
2250 m → 3790 m between regimes (a 1540 m jump), while its secondary layer moves 3530 m → 5590 m.
So the layer the stereo matched in the low regime (2250 m) is simply not reported in the high
regime at any level near it.

## 3. One incidental observation

The stereo's height IQR **narrows** (415.8 m → 204.0 m) even though its disparity span widens
(W14/W15). That is the expected consequence of `H ∝ 1/du`: at the high regime's larger `du` the
same disparity spread maps to a smaller height spread. It is a reminder that the height and
disparity bases rank frames differently, and it is why this test was run in height space rather
than on `du`.

## 4. Consequence for the paper

Refutation #7 moves from **RE-DERIVE** to **re-derived and strengthened**, which raises the
audited count from nine standing to **ten** (with #11 void and #12 still requiring
re-derivation). The paper's title, §7, §9, §10, §13 and the abstract have been updated to match,
and the PDF rebuilt.

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| experiment | [`w27_layer_identity.py`](w27_layer_identity.py) |
| result | [`w27_layer_identity.json`](w27_layer_identity.json) |
| figure | `docs/report/w27_layer_identity.png` |

Reproduce with `python experiments/w27/w27_layer_identity.py`.
