# Matcher audit: are LoFTR or RoMa correspondences real? — 2026-11-27

Matcher-independent test on real frames: pixels and geometry only, no matcher
output used as truth for the other. Sample: 6 keys per matcher — LoFTR
3 124 matches (`img-2025-05-17T08-00-01`, `2025-05-22T08-00-02/08-01-02`,
`2025-05-23T08-00-00/08-01-00/08-02-00`), RoMa 5 851 matches
(`2025-05-15T09-00-01/09-03-01/09-06-01`, `2025-06-06T09-05-58/09-11-58/09-14-58`).
Frames decoded at 1920×1920; camera 1 warped by the record's matrix into the
camera-2 frame; patches at the dumps' full-frame coordinates. Thresholds were
written before any metric was read: patch NCC over 11×11, peak-to-sidelobe
ratio inside a bounded search window, PSR ≥ 3 for a distinctive match,
pseudo = PSR < 3 or NCC < 0.5, sky = local variance < 1, RANSAC inlier under
the assumed warp.

| matcher | matches | median NCC | median PSR | PSR ≥ 3 | pseudo | sky share | robust inliers |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LoFTR | 3 124 | 0.841 | 1.702 | 1.96 % | 96.6 % | 2.6 % | 66.9 % |
| RoMa | 5 851 | 0.953 | 1.627 | 3.98 % | 92.7 % | 0.0 % | 100 % |

Two findings matter more than the table.

1. **The uniqueness test does not separate the matchers.** On smooth cloud both
   matchers have low peak-to-sidelobe ratios (1.70 and 1.63 against a cut of 3),
   and the same rule labels 96.6 % of LoFTR and 92.7 % of RoMa matches
   non-distinctive. Whatever separates them is not uniqueness.
2. **The separation that does exist is patch similarity and geometric
   consistency**: NCC 0.841 vs 0.953 and 66.9 % vs 100 % inliers under the
   assumed warp. The inlier figure favours a dense matcher *by construction* —
   a smooth flow field fits a smooth warp almost by definition — so it cannot
   be read as RoMa being more correct. It says RoMa's field is consistent with
   the assumed warp, not that the warp is right or that the points are real.

## Verdicts on the earlier claims

| claim | source | verdict |
| --- | --- | --- |
| 98 % of LoFTR matches are pseudo-matches | `docs/research/v2-final-report.md:12,210` | **confirmed as a fraction** (96.6 %) |
| …because they lie on textureless sky | same lines | **not confirmed**: only 2.6 % of LoFTR matches sit below variance 1 |
| LoFTR's 8–9 px offset is its coarse grid | `v2-final-report.md:41-42` | **confirmed for the u1 grid**: every LoFTR u1 is on the 8 px lattice (mod-8 share 1.000); the offset magnitude was not measured |
| RoMa sky share 7.6–9.8 % (LoFTR 35–98 %) | `v2-final-report.md:256-257,279` | **refuted at the pre-registered cut** (0.0 % / 2.6 %); the document's own sky definition is unstated, so this is cut-dependent, not universal |
| Negative relation −0.964 on RoMa | `v2-final-report.md:254` | **unknown** — no heights or reference were used |
| Confidence separates sky from texture | `v2-final-report.md:157-158` | **unknown** — confidence was not analysed |
| u1/v1 on the 8 px grid, du continuous (no 8 px comb) | `docs/research/disparity-lattice.md` | **partially confirmed**: grid yes, du comb no (r8 0.221); the height comb was not tested |

## What this audit cannot decide

- Whether a match is physically the same cloud patch. Patch similarity on a
  smooth, self-similar surface is high for wrong correspondences too.
- The absolute scale of the heights, the calibration, or the exposure timing.
- The sky-share numbers, which depend on an undefined texture cut.
- Anything about the seven RoMa days beyond the two sampled, or about the
  23-day LoFTR cache beyond six keys.

## Decision after the audit (2026-11-27)

**LoFTR is the matcher of record; RoMa is dropped.** The 8 px lattice is the
transformer's own resolution: the audit found every LoFTR `u1` on it (mod-8
share 1.000), so the 8–9 px structure and the low peak-to-sidelobe ratios are a
resolution floor rather than a pseudo-match signature. The measured sky share
(2.6 % below variance 1) removes the "on textureless sky" attribution, which
was the weakest part of the old story. RoMa is not used further, and the
conclusions that rested on its sky share or its smoother flow are retired.

What the audit does *not* license: reading PSR < 3 as proof of a false match,
or reading the 8 px grid as proof of a correct one. The grid explains the
quantisation; it does not validate the correspondence. That validation is now
the job of the unified model's observation noise and its null controls.

## Consequence for the plan

A matcher cannot be chosen on these numbers. What the audit does establish is
that (a) uniqueness is not available on this imagery at 11×11 patches, so a
texture/contrast gate must precede any height, and (b) the earlier "RoMa sees
texture better, LoFTR sees only pseudo-matches" framing is too strong in both
directions: the pseudo fraction is similar, while NCC and warp consistency
differ. Conclusions that rest on RoMa's *sky share* must be re-derived before
they are cited again; conclusions that rest on LoFTR's *pseudo fraction* stand
as a fraction but not as a sky story.
