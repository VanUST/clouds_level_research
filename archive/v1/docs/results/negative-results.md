# Negative results

Recorded because a negative result is a result, and because each of these cost real
time and would otherwise be repeated. Every entry names the measurement that
established it.

## Calibration and geometry

| attempt | outcome |
|---|---|
| Brightest saturated blob as the Sun, to give an infinity reference | finds saturated **cloud** (10⁴–4×10⁴ px against ~26 px for the disc) |
| Gradient-convergence glow centring for the Sun's position | fails — r/θ scattered 492–945 px/rad; the glow has no consistent centre |
| Star-field calibration at night | impossible — the frames are pure noise, the exposure is far too short |
| The Moon as an angular reference | no Moon in the night frames |
| **A relative camera rotation as the cause of the radial trend** | the fit gave 37 % → 2.5 % but predicted **13.7 px** of vertical disparity against **2.24 px** measured — a height/rotation degeneracy, not a measurement |
| Four ideal lens laws (equisolid, stereographic, orthographic) as the radial cause | each leaves 20–26 % of the trend; only a fitted cubic distortion removes it |
| A radial scale error as the cause | removing it changes the trend from 7.2 % to 7.3 % — nothing |
| A second session as an independent period | 2025-05-22 is cloud-free and yields no stereo signal |

## Matching

| attempt | outcome |
|---|---|
| **EfficientLoFTR**, despite the literature promising a fix for LoFTR's fine-stage variance | **+204 %** on the pre-registered residual; a **30 %** gain error differentially. Faster, not better |
| **MASt3R** as the primary matcher | dense and internally consistent, and **zero differential response** — a 1.5 px change in a 20 px disparity produces no change at all |
| **RoMa and DKM for coverage** | the most accurate on the matches they return and **0 % interior coverage** at the default certainty — though for RoMa this proved a threshold, not a limit (see [matcher-selection.md](matcher-selection.md)) |
| **Depth Anything 3** | can be turned into a disparity via depth + pose, but is non-metric and inaccurate (5.11 px) |
| **StereoSGBM and DIS optical flow** | both invent a full field on a cloudless sky (6400 and 5900 per frame) |
| **DISK + LightGlue** (sparse control) | 6.6 % interior — sparse detectors concentrate on cloud edges |
| **MatchAnything / ELoFTR** | not run; its third-party tree is absent from this checkout |
| Radial flatness as a matcher-selection criterion | does **not** discriminate — every candidate gives −2.3 to −3.4 m/px, so the radial bias is geometry, not matching |
| **One-dimensional clustering** on the horizontal disparity alone | 95.66 % of match labels change versus two dimensions; not equivalent |
| HDBSCAN `algorithm` variants | `auto` == `kd_tree`; `ball_tree` 1.15× slower; `brute` 2.2× slower and 2,948 of 24,507 labels differ |
| Dropping `store_centers='centroid'` | bit-exact but 2 ms/frame **slower** |
| `np.bincount` vectorisation of the cluster statistics | differs from `np.std` by up to 2.2 × 10⁻⁶ px — rejected to keep `batch_size: 1` bit-reproducible |
| Batching the matcher end-to-end | 1.70× on the matcher stage, **~1.0× overall** — the matcher is 41 % of the time and nothing overlapped |
| Prefetch depth beyond 1 | within noise (3.98 vs 3.90 fps) |
| Per-frame JSONL logging as a bottleneck | 0.0 ms/frame — the suspicion was wrong |
| A second meteorology or wind source for the session | none exists for 2025 |
| The ceilometer's backscatter width `L` as a better reference | populated in **2 of 5,759** slots, 0 in the validation window |
| `cluster_selection_epsilon > 0` | crashes sklearn 1.9 HDBSCAN on this data, and its fallback silently returned *no clusters for the frame* — indistinguishable from clear sky |

## Geometry: an error that was compensating for another

Applying **exact triangulation without the lens distortion made the radial trend
worse, not better** — the profile's interquartile range went from 4.1 % (paraxial,
ideal lens) to 19.1 % (exact, ideal lens), against 2.4 % once the measured distortion
is applied. The paraxial formula's off-axis bias and the lens distortion's radial
effect act in opposite directions and partially cancel, so removing one alone
destroys the compensation. Two errors that cancel are still two errors, and fixing
either in isolation is a regression.

## The foreground control (W2) — the one available geometric control does not work

| attempt | outcome |
|---|---|
| SIFT on the rigid foreground (mast, building, roof panels) with the mask applied | 11 matches at ratio 0.75, 109 at 0.85 — ambiguous at any defensible threshold |
| RoMa on the foreground band | **zero** matches at certainty 0.9, 0.7 and 0.5; 35 at 0.2 |
| RoMa on the building region alone | **zero** at 0.5 and 0.3; 246 at 0.15 with a disparity IQR of **91 px**, i.e. incoherent |
| **cause** | the foreground disparity is **87–247 px**; at that displacement the cameras view the building ~20–40° apart, so local appearance changes too much to match |

Consequence: the H1/H2/H3 attribution of the static pattern could not be performed, and
the pre-registered protocol halted at its first gate. The recommendation is not to retry
with another matcher — the limit is the 45 m baseline against a close, oblique foreground.

## Candidate diagnoses that were tested and rejected

| hypothesis | outcome |
|---|---|
| **The static field is caused by the pipeline triangulating affine-warped camera-1 coordinates about the crop centre** (a "coordinate-frame bug") | **rejected on measurement.** The code fact is confirmed and the affine does carry a 54.34 px residual, but applying the proposed correction (rays about the true principal point) makes the static field **worse**, not better: r between session halves 0.912 → 0.939, spatial spread 92 → 115 m |
| A relative camera rotation explains the radial trend | the fit gave 37 % → 2.5 % but predicted 13.7 px of vertical disparity against 2.24 px measured — a height/rotation degeneracy |

## A headline that was true of the wrong configuration

The "1000–1400 m within-frame scatter" was measured on the **uncorrected** instrument
(LoFTR, no roll correction). On identical matches the corrected configuration gives
**235 m**. Both numbers are correct; quoting the first as a property of the method was
not. Any statement about field width must name the configuration it was measured on.

## R10 mechanisms

| hypothesis | outcome |
|---|---|
| The reported height is an order statistic set by the field's spread and the match count | **refuted** — R&sup2; = 0.001; both coefficients are indistinguishable from zero |
| A persistent artefact dominates the low tail the selection rule picks | partly supported — the selection is 5.5&times; more concentrated than the field, at a median radius of 350 px, but a genuinely low cloud in one part of the sky would look the same |

## Evaluation

| attempt | outcome |
|---|---|
| The windowed best-shift correlation as the validation metric | a circular-roll null that performs the same shift search scores **higher** than the observation (0.346 vs 0.189 raw) — withdrawn |
| The "±300 s boundary in ~45 % of windows" figure | wrong; measured 15–25 %, max 30 % across stored runs |
| Claiming the estimate's **dynamics** are anti-correlated | a protocol artefact — 30 of 469 differences spanned a missing epoch; gap-safe the value is −0.045, CI [−0.100, −0.007] |
| Claiming that separating the ceilometer's layers **improves** the correlation | fails the null within each regime (p = 0.758 for the lower layer); the layer *structure* stands, the improvement does not |

## References and data that cannot be used as proposed (W11)

| attempt | outcome |
|---|---|
| The **DOL-2 raw vertical backscatter profile** as an independent layer check | **not runnable on this dataset** — the delivered log carries only `H1`, `H2`, `L`, `Q`; the optical-density profile is measured by the instrument but is not exported into the logs or the archives. The single scalar `L` is dead (populated in 2 of 5,759 slots, 0 in the validation window). A new instrument export is required. |
| A **spectral (blue/red Rayleigh) sky mask** before matching, as the cause of the shape signature | **refuted as the mechanism.** No fixed threshold separates the two populations: the *cloudless control* is magenta (median B/R 1.10) while the *broken-cloud day* is blue (B/R 1.66). Three per-frame relative masks leave the 1–99 span ratio at or above a count-matched random-removal null (2.235–2.662 against a baseline 2.207, and against null bands of 1.33–2.24), and the removed matches carry near-zero RoMa certainty (0.001–0.005 against 0.107–0.403 kept), so they are RoMa's least-certain correspondences rather than an infinity-sky population (their median disparity is 12–14 px against the 44.9 px cloudless null). See [`../../experiments/w11/`](../../experiments/w11/). |

## W13 — the vertical baseline, and the transition framing

| hypothesis | outcome |
|---|---|
| The Δv–du coupling is a **vertical baseline** (`Bz`) term | **disfavoured.** The coupling survives out-of-sample per-cell static subtraction (+0.219 against +0.258) and linear partialling (+0.25), so it is not the flat static field — but the per-cell slope is strongly position-dependent (IQR/median 1.74; ρ(slope, v) = +0.39) and the session-half stability is r = −0.105. A fixed `Bz` requires one constant slope everywhere and at all times, which the data do not show. See [`../../experiments/w13/`](../../experiments/w13/). |
| The session is a **one-way low → high transition** | **wrong as a time description.** The reference's `H1` switches 44 times between the two reported layers across 12:00–17:00 MSK. The high-regime reported base is *completely disjoint* from the low-regime base (KS = 1.000) and coincides with the low-regime `H2` to 20 m. See R-55. |

## The supervisor's scale-error design (W12)

| hypothesis | outcome |
|---|---|
| **Test A** — per-frame `du`-vs-`u` slope, CV < 5 % ⇒ time-stable | **not a test of the instrument.** CV = **205 %**, and the mean slope differs **2.5×** between regimes (low +0.00821, high +0.02077 px/px). At 20 s cadence the per-frame slope measures where the cloud is and how much relief it has, so its pass/fail branch decides nothing about the principal point, the focal ratio, or occupancy. |
| **Test B** — frame-demeaned pooled fit, significant `a1` ⇒ principal-point shift | **estimator-unstable, so it cannot attribute.** `a1 = −0.00209 px/px` (negative) where R8's per-cell static-field estimator gives **+0.00394 px/px** on the same data — the opposite sign. A branch rule that flips sign under a change of estimator is not a diagnosis. |
| **Principal point** (re-tested directly) | **reconfirmed rejected.** Recomputing heights at `c2 = (374.10, 325.03)` raises the static spread 98 → 119 m (recorded 92 → 115 m); the session-halves r improves only 0.973 → 0.983. The "fix" does not reduce the field. |
| **Test C** — certainty-stratified scale differing > 2× | **no support for a quality/occupancy coupling**: high-certainty `a1 = −0.002152` against low-certainty `−0.002111`, ratio **1.019**. |

W12 also **reproduces** R8's coefficient exactly (+0.003943 px/px, +16.6 %) and the gate3 Δv
regime medians exactly (0.866 → 1.885 px), so the replication is sound; it is the supervisor's
*inference* layer that does not hold. See [`../../experiments/w12/`](../../experiments/w12/).

## W14 — matcher-texture coupling, and LRC on a dense grid

| hypothesis | outcome |
|---|---|
| The shape change is **matcher-texture coupling** | **refuted for global texture.** Against the normalised FFT high-frequency fraction, the within-regime correlations are nil (low r = −0.009, p 0.89; high r = +0.074, p 0.42) and the partial correlation controlling regime is +0.022. The shape does collapse at the per-frame and per-bin level (1.669 → 0.483; W10 basis 2.583 → 0.421 reproduced exactly); the earlier +123 % "reversal" is a **pooling artifact**, not a physical sign. A *spatially resolved* texture metric is untested. |
| **Cycle-consistency (LRC)** distinguishes RoMa mismatches from valid matches | **not applicable to a dense grid.** The forward grid's nearest-neighbour pitch is **5.93 px**, so the existing filter retains 3/11,650 matches at 1 px, 3.6 % at 2 px, 59.7 % at 4 px and 89.2 % at 8 px: retention is set by tolerance vs grid pitch, not by correspondence error. `filter_matches_cycle_consistency` was written for sparse keypoint matchers where both directions return the same keypoints; applied to RoMa it measures grid coincidence. See [`../../experiments/w14/`](../../experiments/w14/). |

**Infrastructure note:** `dl.fbaipublicfiles.com` serves RoMa's DINOv2 ViT-L/14 backbone at
~130 B/s here (effectively blocked). `huggingface.co/Dominoc/dinov2_vitl14_pretrain` hosts the
byte-identical checkpoint (1,217,586,395 bytes) at ~42 MB/s; placing it in
`~/.cache/torch/hub/checkpoints/` lets RoMa construct in 12 s on the RTX 3090.

## W15 — local geometry

| hypothesis | outcome |
|---|---|
| The shape change is a **mixture shift** over local geometry (gradient magnitude / aperture) | **falsified.** The stratum contrast is real and large (see below), but the change in stratum **fractions** between regimes predicts **≤ 1 %** of the observed regime span change, against the pre-registered 50 % threshold. The shape change is a change in how geometry maps to disparity, not in which geometries are present. |
| The aperture problem carries the tail (horizontal edges are unobservable) | **regime-dependent, not general.** Aperture-limited matches are *tighter* than well-constrained ones in the low regime (−17 to −26 px of span) and wider in the high regime (+3 to +29.9 px), peaking at 65 px. W6's 3 px *residual* null (ρ = −0.0001) is not contradicted — a stratum can differ in shape without the residual correlating linearly with orientation. |
| Global texture drives the shape (W14) and small-scale orientation does (W6) | unchanged — both remain null; W15's effect is a *distribution-shape* difference across strata, not the residual coupling W6 tested. |

**Method note:** the first rewrite of `w15_local_geometry.py` maximised its permutation null
over frames instead of reducing by the regime median across frames; that is not a null for the
observed statistic and returned "not significant" with a 30 px threshold. Corrected, the null
is ~0.9 px. See [`../../experiments/w15/`](../../experiments/w15/).

## W16 — slant-path extinction at cloud boundaries

| hypothesis | outcome |
|---|---|
| The high-regime widening is **slant-path extinction** in a translucent layer, so it grows with image radius | **closed by the pre-registered gate.** The radial growth is real and large (outer/inner span ratio 6.3–12.7) and survives static-field subtraction, but it is present **in the low regime too** (6.27 / 8.19), so it is not the high-regime signature. A regime-independent outer-field effect is the economical explanation (distortion and aperture at large zenith angle, plus the falling match count at the rim — the paper's own §3.3 corner bias). The volumetric τ/cos θ renderer was therefore **not built**. |
| The wide edges are a **confident hallucination** (the reading floated from W15) | **closed at zero cost.** In the interior, high-regime aperture-limited matches are the *most* confident population (median certainty 0.24–0.31 against the low regime's 0.03–0.06). The wide outer field is flagged low-confidence in both regimes (0.025 / 0.034). The wide edges are not confidently wrong. |

## W18 — two mode defects in the analysis layer (harness defects #7 and #8)

| claim / defect | outcome |
|---|---|
| **R-47** — *"the mode estimator is correctly signed out of sample (+0.217, blocked+embargo) while the median is inverted"* | **sign-convention artifact.** `w9_cv.estimate` negates `median` and `p25` but returns `mode` **un-negated**, against the module's printed contract *"positive rho is the correct sign"*. Re-running W9 with only the estimator corrected gives blocked+embargo best mode level ρ = **−0.229** (negation + 0.75 px bandwidth) or **−0.053** (negation only). The mode is **inverted, like the median** (−0.347 … −0.246). |
| **Table 10** — *"the mode moves 1.5 % while the median moves 17.5 %"* | **bandwidth artifact.** `lowest_prominent_mode`'s floor is a hard-coded `25.0` in `bandwidth_m` (metres) — correct for production on **heights**, but W9/W10 pass **disparity in pixels**. Default bandwidth reproduces Table 10 exactly (12.828 → 13.017, +1.5 %); 0.75 px gives 11.560 → 14.217 (**+23.0 %**). |
| The production estimator | **unaffected** — `lowest_mode` runs in height space, where the 25 m floor is correct. Nothing shipped changes; both defects are in the analysis uses. |
| What survives | the **skewness collapse** (1.669 → 0.483; ordinary moment skewness, no bandwidth), the **median shift** (+17.5 %), and the pooled/per-frame span distinction (W14). |

These are two further instances of the §13 pattern — *a quantity read from somewhere other than
where it was claimed to come from* — and unlike the first six, one of them inverted a headline
sign. See [`../../experiments/w18/`](../../experiments/w18/).

## W19 — the skewness collapse is an extreme tail, not a layer

| hypothesis | outcome |
|---|---|
| The skewness collapse is a **disappearing second cloud layer** | **not supported, on two independent grounds.** (i) Bandwidth-free: the low-regime p99 sits at 18.30 px (~1.6 km), not at H2's expected 7.59 px (~3.9 km), and the high regime's tail is absolutely *larger* (19.90 px), so nothing disappears in absolute terms. (ii) Mode statistics: **0.0 %** of frames are bimodal at Silverman bandwidth in either regime, and no bandwidth shows a regime difference — expected, since separation/σ = 1.15 is far below the ≈ 2 bimodality needs. |
| The collapse is an **extreme-tail dominance change** | **supported.** The top-1 % share of the third moment falls **110 % → 31 %** (−78.6 pp) while the winsorised bulk skewness is stable (−2.300 → −2.670). The bulk is persistently left-skewed; the positive raw skewness is a right tail overwhelming it. |
| The extreme tail is cloud geometry | **disfavoured.** The p99.9 tail sits at ~500 m (535 m low, 515 m high), far below both ceilometer layers — a mismatch-like population carried by the top ~1 % of matches. No refutation in §7 targeted the top-1 % tail: #2 used coherence (bulk) filters and #1 used the certainty distribution. |

## W20 — the mismatch tail cannot be filtered per match

| hypothesis | outcome |
|---|---|
| The extreme tail is **separable per match** by matcher-internal signals (certainty, `\|dv\|`, normalised ray residual) | **refuted.** The tail is anomaly-like in aggregate (lower `conf`, higher residual in both regimes), but at a 1 % budget no score recalls more than **6 %** of it — `s_conf` 0.00/0.01, `s_ray` 0.03/0.01, combined 0.00 — and only `\|dv\|` has real lift (6.0) while still missing 94 % of the tail. The pre-registered detection criterion (recall ≥ 0.5 and lift ≥ 3 in both regimes) fails, so no deployable filter was applied. |
| The mismatch tail explains the paper's **inversion** | **no — the inversion is a bulk effect.** The median `du` moves 12.40 → 14.19 px between regimes; a 50th-percentile shift cannot be produced by the top 1 % of matches, and W18 showed the correctly-computed mode is inverted too. The mismatch tail explains the **skewness collapse** (third moment), not the inversion. |
| `conf < 0.05` as a mismatch boundary | **not a boundary.** 62.1 % of matches fall below it (the shipped config's interior-discarding defect); it cannot select a 1 % tail. |
| The raw 3D ray residual as a mismatch score | **range-confounded.** `triangulate` returns the closest-approach distance in metres, so the ~500 m tail scores *small*; only the normalised `residual / range` is used. |

## W21 — the bulk displacement is rigid, not a population change

| hypothesis | outcome |
|---|---|
| The bulk inversion is a **spatial sampling bias** on the `+16.6 %` u-scale (broken clouds sampled at different `u`) | **refuted before coding.** The matched points' mean `u` differs by **+0.02 px** between regimes (median `u` identical), so the u-gradient carries at most ~0.08 px of the +1.785 px shift (≤4.5 %, threshold 50 %). R-25 explains why: RoMa emits a fixed grid over the whole crop, so sampling is spatially identical by construction. |
| The bulk inversion is a **population change** (mass moving between components) | **not supported.** The shift function `Δ(q)` is +1.4 to +1.9 px across the mid-quantiles with a shape component of only 0.204 px RMS (≈11 % of the shift). `P(du ≥ 16)` triples, but that is a CDF value and moves under a location shift by construction. |
| The bulk inversion is a **near-rigid uniform displacement** | **supported.** The whole distribution moves ~+1.6 px (≈+14 % in disparity) with a mild core-tightening (IQR 3.373 → 3.026 px). A mechanism is required that produces a regime-dependent *uniform* disparity offset — consistent with a scene-dependent matcher bias, not with any previously tested candidate. |

## W22 — coverage bias exists but points the wrong way

| hypothesis | outcome |
|---|---|
| A **scene-dependent matcher bias** (RoMa's offset depends on texture/coverage) causes the near-rigid +1.785 px disparity offset | **refuted on sign.** At a fixed known height, lowering coverage moves the recovered `du` by at most 0.5 px (H=2400: +0.095 → −0.369; H=3500: +0.090 → −0.405; **H=2000: 0.029 px, no effect**), i.e. **negative** — while the observed regime shift is **positive**. Coverage bias would produce the mirror image of the inversion. Pre-registered verdict: MIXED (below the 0.5 px relevance threshold and inconsistent across heights). |
| The renderer reproduces the instrument | **confirmed at full coverage**: bias **+0.067 to +0.095 px** on `du` at H = 2000/2400/3500 m, IQR 0.44–0.87 px. Declared limit: the texture is procedural, so this null is weaker than an ideal one. |

## W23 — the rig drifts with time, but that is not the inversion

| hypothesis | outcome |
|---|---|
| A **thermal/mechanical drift** of the rig produces the uniform +1.6 px `du` offset, the regime label being a time proxy | **partially supported and partly refuted.** A rig-level time drift is **confirmed** (`median dv` +0.608 px/h, +1.348 px over the session; `dv` cannot be cloud motion). But it does **not** carry the `du` offset: the `du` **intercept** drifts only +0.209 px while its regime effect (+3.120 px) survives at **99 %**; only the shape-sensitive `median du` collapses (regime → 26 %). A change moving `dv` by 1.35 px while leaving the `du` intercept fixed is *differential*, not the uniform expansion the hypothesis needs. |
| The regime effect is a pure time confound | **not established.** On the statistic aligned with W21's rigid displacement (the spatial intercept), 99 % of the regime effect survives time control. Between 26 % and 99 % survives depending on the statistic. |
| Method note | my pre-registered rule read *"on `b` (or `median du`)"*, which is **non-deterministic** — the two branches give opposite verdicts. Both are reported rather than resolving after the fact (G3). |

## W24 — the inversion is a discrete regime step; W23's time drift is corrected

| hypothesis | outcome |
|---|---|
| The regime difference is a **session-long time drift** (W23, R-67) | **corrected.** The alias-free first-difference contrast gives **step fractions of 100 % / 98 % / 102 %** of the unconditional difference: the jumps flip sign with the transition direction, and the common-mode drift is only +0.04 to +0.20 px per transition. The W23 blocked time term (+4.891 px) was carried by **early-session outliers** — under `t_mid ≥ 0.5 h` the time coefficient falls from +2.301 to **+0.837 px/h** while the regime coefficient is stable (+0.629 / +0.560 / +0.546 px). |
| The blocked binning aliased the regime into a time trend | **right conclusion, wrong mechanism.** `corr(time, regime)` across runs is **−0.002**, so there was no bin-composition trend to alias. The real cause was the early-session instability. |
| The `dv` time drift is an instrument signature | **not supported.** Per-run `dv`-plane coefficients show no coherent time drift (R² 0.029 / 0.236 / 0.261, all below 0.3), and `median dv` itself carries a **regime** step of +0.410 px (CI excludes 0). Since `dv` should not depend on cloud height, that step is **open and unexplained**. |

## W25 — the dv step is a matcher offset

| hypothesis | outcome |
|---|---|
| The `+0.41 px` `dv` regime step is a **spatial sampling** effect on a residual static `dv` field | **refuted at 0 %.** The regime centroids agree to `< 0.02 px` ((317.2, 317.3) both), so the expected step from the static field is **+0.0000 px**. RoMa's fixed grid (R-25) makes the sampling identical. |
| The step is a **residual-geometry coupling** (`dv` responds to `du` through a residual epipolar angle) | **refuted.** `\u0394\u03b2` = \u22120.0110 with a CI covering 0 (a coupling needs \u2248 0.031), and **76 %** of the step survives at matched `du`. Verdict: **MATCHER OFFSET** — the high (broken-cloud) regime's vertical disparity is systematically \u2248 +0.31 px at matched geometry. |
| The `du` inversion and the `dv` step share a cause | **not supported.** They are separate regime-dependent matching effects: `du` +0.6 px on the median, `dv` +0.31 px at matched `du`, and W22 showed the coverage effect on `du` carries the **opposite sign**. |
| Instrument residual, newly recorded | the rectification leaves a **static `dv` field of mean +1.69 px and std 1.13 px** (range \u22121.45 \u2026 +7.78), with weak linear structure (plane R\u00b2 0.343) \u2014 a previously unrecorded instrument fact. |

## W26 — the shadow-screen hypothesis fails its own bimodality test

| hypothesis | outcome |
|---|---|
| The high-regime matches are **shadow-modulated haze on a ~2.08 km screen**, while sunlit cloud tops sit at 3.9 km | **falsified on the sharp prediction.** The mechanism requires a **bimodal** parallax distribution: dark (shadowed) at 14 px and bright (sunlit, 3.9 km) at **7.6 px**. Observed: bright quartile **13.49 px (2050 m)**, dark 15.73 px, and the dark-quartile `du` histogram **unimodal** at 14–16 px with almost no mass at 7–8 px. **There is no 3.9 km population at all.** |
| A brightness→disparity coupling exists | **confirmed but small and not the mechanism**: dark matches sit at larger `du` by **+2.24 px** in the high regime against **+0.41 px** in the low (5.5×), `r(du,I)` −0.214 / −0.167. Pre-registered verdict MIXED (below the +3.0 px threshold), and with the sunlit population absent it cannot be a shadow projection. |
| Incidental, and sharpest form of the inversion | the high regime's disparity field is **unimodal at \u2248 2.1 km with no trace of the 3.79 km cloud the lidar reports** \u2014 consistent with a very thin high cloud the passive camera sees through, and inconsistent with a solid deck at 3.9 km. |

## W33 — removing the static `u`-gradient by calibration does not fix the retrieval

| attempt | outcome |
|---|---|
| The static linear `u`-gradient is a **rectification/scale error**; adjusting the calibration to null it should remove the inversion | **the correction does what it says and nothing more.** A **0.838 %** horizontal scale (fixed point `k* = −8.382 × 10⁻³`, from 4.796 px to **0.0005 px** of static `u`-span) flattens the height field from a **714 m** edge-to-edge tilt to **17 m**, but the out-of-fold level inversion stays **ρ = +0.673** (baseline +0.663; Δ +0.010, p_eff 0.0011), the dynamics stay absent (+0.243, p_eff 0.30), and the low-regime level moves by **−0.3 m** (bias −184.5 → −184.8 m). |
| The gradient *causes* the inversion, so strengthening it should strengthen the inversion | **refuted on sign.** Doubling the gradient (`k = +8.38 × 10⁻³`) **weakens** the inversion to **ρ = +0.642**; the nulling scale (removing it) slightly strengthens it. The per-frame effect of the correction is a 0.35 px shift with ρ = +0.187 against the reference, which adds a small same-sign component, not the 2.04 px regime shift. |
| The effect might be a narrow, fitted artefact | **not supported.** Five contiguous folds give `k = −8.56 … −7.94 × 10⁻³` (IQR 2.4 % of k*); the half-splits give ρ **+0.606** and **+0.715**; the 2.22 h dump gives **+0.542 → +0.602**. A ±3 k* dose–response spans only 0.089 in ρ and never reaches the 0.370 detection floor. |
| The analytic coordinate transform is a faithful proxy for a real re-rectification | **validated on 140 re-rectified frames**: the static slope falls 0.007407 → **0.000228 px/px** (3.1 %) and the subset level ρ moves 0.5653 → 0.5733 (Δ +0.008); the per-frame median shift is +0.160 px (std 0.62), larger than the analytic +0.074 px (std 0.35), but the sign and the null hold. |
| The gradient's **provenance** is thereby established as a rectification error | **not established.** 0.838 % is inside the 1.7 % focal uncertainty (654 ± 11 px/rad), and a non-linear left-edge feature survives the global scale (static sd 2.216 → 2.071 px, only −6.5 %). The experiment bounds what fixing the linear term would buy, not what produced it. |

## W34 — the first time-dimension gate is null

The workplan's first gate asked whether the cheap reference fixes, a time-lag stereo, or a
global-wind advection could break the level inversion. All three fail, and the failures are
informative rather than empty.

| attempt | outcome |
|---|---|
| Cheap reference fixes: `Q`/`H2` stratification, known-height anchor, 960 full field | **none removes the inversion.** Level ρ positive in all five `Q`/`H2` arms (**+0.597 to +0.690**); 640 **+0.539** vs 960 **+0.435** (960 r300 **+0.510**). The anchor is an additive location shift: it zeroes the low-regime level bias (**−184.5 → +5.4 m**) and leaves ρ at **+0.4045** because Spearman is invariant. It rules out an additive offset only. |
| Time-lag stereo as a standalone height sensor | **degenerate.** The first-order H profile is exactly flat: the static field's free constant absorbs `fB/H`, and only `b = fW/H` is identified. With W fixed, H is recovered to **0.85 %** median (exact GT; 1.06 % RoMa); with H fixed, W to **0.86 %**. The W33 static error cancels in `d(τ=10)−d(τ=0)` to **0.0031 px** median. The stereo is a wind sensor given height, not a height sensor. |
| Advect the DOL-2 with the global image wind | **null, wrong sign.** The two-way (cell + 300 s bin) spatial correlation is **+0.091** (09–11, CI [−0.055,+0.222]), **+0.071** (11–13), **+0.126** (13–14), **+0.091** (09–14, CI [−0.001,+0.168]); the rotated-wind control is **+0.025 / +0.085 / +0.192 / +0.071**. The predicted sign is negative; it is positive everywhere. The reversed-time anti-advection is negative, but that samples the wrong air parcel and is not a pass. |
| The next lever | **layer identity, not another global wind.** The B result says the wind is precise (~1 %); the C result says the global association is wrong. The lidar switches layers 44 times and the camera's high regime is 2016 m, below both; a correct-height but wrong-layer advection produces the C null. W35 must use per-sector/per-layer motion and `H1`/`H2` association. |
