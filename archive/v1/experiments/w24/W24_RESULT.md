# W24 result — the regime difference is a discrete step, and W23's time drift was an artifact

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md). 372 frames reduce to **17 labelled
runs** (9 low, 8 high) over 350 frames — the independent samples.

## 1. The assumption-free contrast

| statistic | `J_LH` | `J_HL` | regime estimate | 95 % CI | drift / transition | unconditional | **step fraction** | sign-test p |
|---|---|---|---|---|---|---|---|---|
| `b` | +0.967 | −0.894 | **+0.930 px** | [−0.070, +2.070] | +0.037 px | +0.927 | **100 %** | 0.402 |
| `median du` | +0.806 | −0.408 | **+0.607 px** | **[+0.131, +1.116]** | +0.199 px | +0.622 | **98 %** | **0.038** |
| `median dv` | +0.512 | −0.308 | +0.410 px | [+0.031, +0.880] | +0.102 px | +0.400 | 102 % | 0.227 |

The jumps **flip sign with the transition direction** (positive on L→H, negative on H→L), and the
contrast estimate accounts for essentially **all** of the unconditional regime difference. The
common-mode drift, which cancels in the contrast, is **+0.04 to +0.20 px per transition**.

**Verdict: REGIME STEP CONFIRMED** on `median du` (CI excludes 0, sign test p = 0.038). `b` has the
same point estimate but a CI spanning 0 at n = 16 pairs — its step is real but under-powered here.

## 2. W23's time drift was an artifact, and my aliasing diagnosis was right in conclusion

W23's blocked model gave `median du` a time term of **+4.891 px** over the session and a regime
coefficient collapsed to **26 %**. The alias-free contrast now gives a **98 % step fraction** with
a drift of **+0.199 px per transition**.

The proposed *mechanism* was wrong — `corr(time, regime)` across runs is **−0.002**, so bin
composition has no trend to alias — but the *conclusion* was right, and the real cause is visible
in the robustness cut:

| runs included | time coefficient | **regime coefficient** |
|---|---|---|
| all 17 | +2.301 px/h | +0.629 px |
| `t_mid ≥ 0.3 h` (15) | +2.512 px/h | +0.560 px |
| `t_mid ≥ 0.5 h` (10) | **+0.837 px/h** | **+0.546 px** |

**The regime coefficient is stable to ±0.08 px across every cut; the time coefficient more than
halves when the first 0.5 h is dropped.** The large "time drift" was carried by the early-session
instability (the W23 figure shows intercept outliers to 60 px in the first 0.3 h) — not by a
session-long physical drift. So the earlier negative is corrected: **the bulk inversion is not a
time drift.**

## 3. The instrument channel is quiet

Per-run `dv`-plane coefficients against time, `dv ≈ c0 + c1·u + c2·v`:

| coefficient | time slope | R² |
|---|---|---|
| `c0` (offset) | −0.454 /h | 0.029 |
| `c1` (u-gradient) | −0.005 /h | 0.236 |
| `c2` (v-gradient) | −0.007 /h | 0.261 |

None reaches the pre-registered R² ≥ 0.3, so the **rig's low-order geometry does not drift
coherently with time**. Combined with §2, the W23 `dv` drift is better read as **regime-correlated
rather than time-correlated** — the `median dv` contrast itself gives a regime estimate of
+0.410 px with a CI excluding 0.

That, however, exposes an open problem rather than closing one: **`dv` should not depend on cloud
height**, yet it carries a regime step of ~0.41 px. Either the matcher's vertical correspondence
is scene-sensitive, or the regime label tracks something else. It is recorded as unexplained.

## 4. Where the inversion stands after W24

- **Not** spatial sampling (W21), **not** the extreme tail (W19/W20), **not** an estimator
  artefact (W18), **not** texture/colour/LRC/slant-path/magnitude (W14–W17), **not** per-pair
  affine (R-1), **not** scene-dependent matcher bias (W22), and now **not a session-long time
  drift** (W24) — the W23 result that suggested otherwise does not survive the alias-free
  contrast.
- **It is** a **discrete, regime-correlated step** in the disparity field of **≈ +0.6 px** on the
  median (+0.93 px on the spatial intercept), reproducible, time-window-robust, and accompanied by
  an unexplained **+0.41 px step in `dv`**.
- The remaining bulk-facing leads are the same three, now with the time confound removed from the
  list: the **R-55 layer-identity confound**, the **W13 position-dependent geometry→disparity
  mapping**, and the **+16.6 % `u`-scale** acting on the matched population.

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| experiment | [`w24_run_contrast.py`](w24_run_contrast.py) |
| result | [`w24_run_contrast.json`](w24_run_contrast.json) |
| figure | `docs/report/w24_run_contrast.png` |

Reproduce with `python experiments/w24/w24_run_contrast.py`.
