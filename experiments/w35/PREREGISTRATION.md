# W35 — RoMa-Ω against the matchers this project already scored

**Round:** W35 · **Registered:** 2026-10-30 · **Status:** confirmatory test of a new
matcher release, on the W3 pre-registered metric battery.
**Model:** RoMa-Ω (arXiv:2609.09507), released 2026-08/09, commit
`24c693a47004ab7dda19005e8e3d0040fecda58d` of
https://github.com/davnords/RoMa-Omega. It is RoMa v2 with the DINOv3 backbone
replaced by VGGT-Ω.

## 0. Why this round exists, and what was seen before it

The project's matcher comparison (W3) is settled. A new model has been released
since; the question is whether it changes the answer for **this** task, not
whether it wins a public benchmark. The W3 metric definitions, frame grid,
calibration, decision rule and cached per-frame results are reused unchanged, so
the new model is scored like the old ones, not on a fresh metric chosen for it.

**Exploratory disclosure.** Before this file was written, one frame
(2025-05-23T08-30-01) and a second (12:00-01) were passed through the model to
check the API, memory and timing. They showed that RoMa-Ω's overlap is on a
different scale from RoMa v1's certainty: at 08:30 the 0.5 threshold retained
**1** prediction, 0.2 retained 552, and 0.05 retained 3,637; at 12:00 the 0.05
threshold retained 20,473. The 0.05 operating point is therefore fixed here,
before the grid is scored, by two things that are not its residual: the model's
own overlap distribution, and the project's existing `roma_c05` variant (W3
already scored RoMa v1 at 0.05 for exactly this reason). No W35 grid number has
been computed at registration time.

## 1. Question and hypotheses

**Question.** On the same 31 real stereo frames the W3 comparison used, does
RoMa-Ω localise the horizontal cloud disparity better than RoMa v1, without
losing the sub-pixel precision that the height estimate depends on?

- **H1 (localisation).** RoMa-Ω at overlap ≥ 0.05 has a lower per-frame
  plane-fit residual than RoMa v1 at certainty ≥ 0.05.
- **H2 (precision).** RoMa-Ω preserves the two direct precision properties:
  recovered sub-pixel translation and differential response at a 20 px working
  disparity.
- **H3 (interior coverage).** RoMa-Ω puts a larger fraction of its matches in
  the lowest-gradient tercile, where cloud-base retrieval has to work.

H1 and H2 are the decision; H3 is a secondary description, because a matcher can
be accurate and still not cover the interiors.

## 2. Candidate, environment and operating point

- **Primary candidate:** `roma_omega_c05` — dense grid, `grid_stride: 8`,
  `certainty_threshold: 0.05`, released `precise` setting (800 low-res / 1280
  high-res, refiners on).
- **Comparison arms:** the cached `roma_c05` (RoMa v1 at 0.05) and `roma`
  (RoMa v1 at 0.5) results, same frames; `kornia_loftr` as the W3 baseline; the
  other W3 candidates are reported in the context table only and are not
  re-run.
- **Environment:** the separate `3drecon` conda env (torch 2.6.0+cu124,
  torchvision 0.21, `vggt_omega` installed). The clouds package is imported from
  `src/` via `PYTHONPATH`; nothing is installed into the `clouds` env. The VGGT-Ω
  checkpoint is `/home/iustimov/tasks/3d/weights/vggt_omega/vggt_omega_1b_512.pt`;
  the RoMa-Ω checkpoint is the release asset `romaomega.pth` (478 MB).
- **Reference setting.** `precise` is the released default. If the shared GPU
  cannot hold it, the fallback is `base` (640, no high-res pass), and that
  deviation is reported with the result; it is not silently substituted.

## 3. Data (fixed, same as W3)

- **Evaluation frames:** 2025-05-23, one pair every 15 minutes from 08:30:00 to
  16:30:00, nearest frame to each grid time; the same `harness.select_frames`
  call as W3. The cached results have 31 usable frames; all paired tests use
  their intersection.
- **Clear-sky control:** 2025-05-22, the same grid.
- **Calibration:** `configs/paper_dlcp2026.yaml`, `roll_correction_deg` as it
  ships, 640×640 centre crop, `f = image_width_px / pi`, baseline 45 m.
- **G1:** the ceilometer is not read by any metric in this round. The downstream
  quantity reported is the per-frame plane height `D` from the image pair alone;
  it is a sensitivity check, not a retrieval claim.

## 4. Metrics (fixed)

All primary and secondary metrics are the W3 definitions, computed by the same
`experiments/matchers/harness.py` and `evaluate.py` code:

| # | metric | role |
|---|---|---|
| 1 | `plane.rms_full_px`, median over frames | **primary**, H1 |
| 2 | `plane.med_abs_res_px`, `plane.ray_miss_median_m` | localisation, reported |
| 3 | `epi.dv_rand_rms_px` | epipolar discipline |
| 4 | `radial.slope_m_per_px`, `radial.height_iqr_m` | radial flatness |
| 5 | `grad.low_grad_frac`, `n_matches`, `ms` | coverage / throughput, H3 |
| 6 | clear-sky `n_matches` on 2025-05-22 | hallucination control |
| 7 | `topk.plane.rms_full_px` / `topk.plane.med_abs_res_px` at TOPK=2500 | coverage-matched robustness check |
| 8 | `perturb.ddu_rms_px` | perturbation stability |

**Direct precision tests**, outside the W3 table, using the same constructions as
`experiments/matchers/subpixel_accuracy.py` and `differential_sensitivity.py`:
median absolute recovery error over 14 frames and 8 shifts; differential slope
and scatter at base 20 px over 12 frames and 6 offsets. Run only for RoMa-Ω; the
RoMa v1 rows are the cached ones from those files.

**Downstream sensitivity.** For each frame, the plane-fit height `D`; report the
paired median difference RoMa-Ω − RoMa v1 and the frame-to-frame IQR. `D` is at
the search bound for most frames in both models (the known near-zero-disparity
field), so this is reported as a sensitivity check, not as a height comparison.

## 5. Decision rule (fixed before the grid run)

1. **H1 improves** iff the paired per-frame median of
   `rms_full_px(RoMa-Ω) − rms_full_px(RoMa v1 c05)` is ≤ **−5 %** of the
   RoMa v1 c05 median **and** a two-sided paired sign test gives **p < 0.05**.
   It is **within noise** if |Δ| < 5 % or p ≥ 0.05, and **worse** if Δ ≥ +5 %
   with p < 0.05.
2. **H2 passes** iff `subpixel_bias_abs` ≤ 0.05 px, the differential slope is
   within 0.05 of 1.00, and the differential scatter is ≤ 0.10 px. These are
   10 % of the 0.5 px accuracy budget at 1.5 km. H2 failing overrides a
   favourable H1: a lower residual with worse sub-pixel response is not an
   improvement for a height estimator.
3. **H3 is supported** iff `low_grad_frac` improves by more than 5 percentage
   points with p < 0.05; otherwise it is reported as a null.
4. **Coverage failure:** if RoMa-Ω returns fewer than 100 matches on more than
   20 % of the frames, the comparison is underpowered and is reported as a
   coverage failure, not as a win.
5. **Speed is reported, never used to rank.** The 3090 is shared; a co-tenant
   can change wall time without changing the matching.

## 6. What would refute a favourable finding

- The win is only on the native threshold and disappears in the TOPK=2500
  coverage-matched comparison: then it is a population effect, not a better
  matcher.
- The win comes with a sub-pixel bias above 0.05 px or a differential slope
  away from 1.00: the height estimator consumes differential disparity, so the
  win would not transfer.
- The model returns thousands of confident matches on the clear-sky control:
  then its confidence is not a usable quality signal on this target.
- The apparent residual improvement is bought by collapsing to a near-identity
  field or by returning very few points; both are visible in `D`, `n_matches`
  and the gradient strata, and are reported.

## 7. Artefacts

- this file; the run commands and JSONs in `experiments/matchers/results/`;
- `experiments/w35/w35_result.json` — the paired comparison, direct tests and
  clear-sky numbers;
- `experiments/w35/W35_RESULT.md` — the verdict with the numbers;
- `docs/report/w35_roma_omega.png` — the comparison figure;
- one row in `docs/results/README.md` (R-79) when the round is accepted.
