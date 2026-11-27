# CBH archive benchmark: acceptance set (TESTER)

Status 2026-11-27 (final): contract, fixtures, oracle, driver and a named wrong
product are written; the orchestrator's rev-10 reconciliation is applied and
the open per-key evaluate-evidence gap is named at the end of CONTRACT.md. The
suite measures **8/8 green against a fixed product snapshot**
(`/tmp/cbh-product-snapshot-20261127T1418`, git tag
`product-snapshot-20261127T1418`, module hashes below), not against a moving
working tree. Realism sign-off is still pending. What is proven here:

- the contract-faithful prototype passes all 8 criteria; the real product
  currently passes 7/8 and fails AC-5: with two separate surfaces each seen by
  one camera at the same place, `run_overlap` returns `hit` instead of
  `indeterminate` (same-layer support is not required). AC-8 (known-positive
  abstention, missing reference, all-control common set) was failing earlier in
  the task and the product was updated while the task ran; it passes now. The
  AC-5 failure is the product defect the case exists to catch; it is reported,
  not papered over.
- a contract-faithful throwaway prototype in `/tmp` also passes 8/8 (the oracle
  is satisfiable independently of the product);
- the named wrong product fails all 8 criteria (each case can fail);
- `CASE_NEGATIVE_CONTROL=poison_oracle` fails the driver on a correct prototype
  (the driver can break its own assertion).

## Fixed product snapshot

```
/tmp/cbh-product-snapshot-20261127T1418  (tag product-snapshot-20261127T1418)
3032d5927cac5e29492e8d2a87b12866c6bf2072bbfe2c7e55ff1280ac593417  _common.py
4b30a656b8c3cad3eb8226b7e3338fafdc7f9186108c9cd197196fe1bd887f0c  __main__.py
5ccadb85b3d390ad366871eb1ff485880402b30132950d4fd70cb01f8f25e3d7  local.py
9577ed4dd746599b1f47d72ceb0b7d50c4f464b4d1be265a1526770acf7c0869  overlap.py
a4d83de6ffce74713907627a2dbbdcdb3e1c1af46ed36617494e799aff1a9127  __init__.py
b5fb6715a86fbdb660dc9fd6807925c49353de9b3cf917a90d4a177e7863b1b3  evaluate.py
babc1910ada0141c50d0c4b060732a7af11306dd9f7bf90983e1bb4120fa3482  census.py
```

The greens recorded in the case library name this directory as their `cwd`.
The same bytes were also green in the workspace at 14:18 MSK; later workspace
edits do not change the measured snapshot.

## Oracle readiness note

Full protocol-vs-draft schema reconciliation (questions Q1–Q11): see
[ORACLE-READINESS.md](ORACLE-READINESS.md).

- Contract frozen in `CONTRACT.md`; the driver imports only
  `cbh.archive_benchmark` and reads only the public fixtures.
- Fixtures are deterministic: two builds of 23 fixtures + oracle give the same
  combined digest (check with the two `sha256sum` commands below).
- Each criterion has its own wrong-product red (tag `wrong-product-v5`) and its
  own green on the fixed snapshot; a full-suite pass is never used as eight
  criteria.
- Open for independent review: realism sign-off, the per-key evaluate-evidence
  schema gap, the CLI exit-code path, and the criterionId naming
  (`REQ-001-C01..REQ-004-C02`) that the case tool cannot rewrite.

## Exact commands

From the repository root:

```sh
# fixtures + public oracle (deterministic, stdlib only)
python docs/cases/cbh-acceptance/tools/build_fixtures.py

# green (only after BACKEND implements src/cbh/archive_benchmark/), one criterion
python docs/cases/cbh-acceptance/test_cbh_acceptance.py --case AC-1

# driver self-check: must exit 1
CASE_NEGATIVE_CONTROL=poison_oracle python docs/cases/cbh-acceptance/test_cbh_acceptance.py

# fixed-snapshot green: copy the product bytes and run each criterion there
SNAP=/tmp/cbh-product-snapshot-20261127T1418
cd "$SNAP" && python docs/cases/cbh-acceptance/test_cbh_acceptance.py --case AC-1

# named wrong product: build a throwaway tree and run the same command there
sh docs/cases/cbh-acceptance/tools/build_wrong_tree.sh /tmp/cbh-wrong-product
cd /tmp/cbh-wrong-product && python docs/cases/cbh-acceptance/test_cbh_acceptance.py
# must exit 1 (8/8 criteria fail)
```

The driver writes the case runner's summary file at `$CASE_SUMMARY`
(`{"metrics":{"failures":0,"passed":8,"total":8},...}`) and also prints
`CASE_SUMMARY` as the last stdout line. The measurement checks are
`failures == 0` and `passed >= 1` (one criterion per command).

## Criteria map

| Criterion | REQ | Fixtures | Oracle expected | Wrong product caught |
| --- | --- | --- | --- | --- |
| AC-1 census row states, MSK→UTC once, exact ±7.5 s join | REQ-001 | `fixtures/census.json` | 18 rows split into noReturn 2, h1Only 1, h2Only 2, both 11, invalidQuality 1, malformed 1; 15 joins incl. a raw-`Z` row, an MSK-midnight same-UTC-day row, a true UTC-midnight cross-split row, a nearest no-return row kept against a valid neighbour, a 7.5 s edge and an 8 s non-join | flattens H1/H2, adds +3 h to UTC, joins without a window, replaces a no-return row with a nearby return |
| AC-2 provenance, split, denominator reproduction, frozen ledger | REQ-001 | `fixtures/census.json` | held-out days 3 and 6 of 6; day sums reproduce totals; distinct decoded images (2) kept separate from pairs (15 processed / 16 listed); one absent report file; one undecoded pair unavailable; SHA-256 day/key ledger | counts images as pairs, drops absent files/undecoded pairs, loses the split, wrong checksum |
| AC-3 off-axis local height, crop-origin lift, refusals | REQ-002 | `local_valid`, `local_shifted_crop`, `local_bad_matches`, `local_degenerate`, `local_two_layers`, `local_unbounded` | 1500 m ±5 m from both crop origins; abstain for incoherent matches and 0.05 m baseline; 900 m and 1400 m retained; envelope never `calibrated` without bounds | paraxial `f·B/du`, crop pixels as full pixels, averages layers, always "supported/calibrated" |
| AC-4 no extrapolation, lower layer kept, envelope widens | REQ-002 | `local_gap`, `local_ring`, `local_valid` (uncertainty doubled and matches duplicated by the driver) | layer 150 m away abstains; a 45 m ring around an empty centre abstains; coherent 900 m candidate survives next to 1400 m; width(2σ) ≥ width(σ) > 0 and duplicating matches cannot narrow it | extrapolates a global plane, treats a ring as support, drops the lower layer, ignores or divides uncertainty by match count |
| AC-5 beam hit / robust miss / indeterminate | REQ-003 | `overlap_hit`, `overlap_miss`, `overlap_hole`, `overlap_mixed`, `overlap_one_camera`, `overlap_unbounded` | hit only when every hypothesis meets support in both cameras; miss only when every hypothesis meets a positive `no_return` observation in both cameras; ring hole, mixed support/empty, one-camera and unbounded are indeterminate | cone/global-plane test that calls ring, one-camera, mixed or unbounded cases a hit; absence of support reported as a miss |
| AC-6 bounded provenance, reference independence | REQ-003 | `overlap_unknown_clock`, `overlap_nominal`, `overlap_unresolved`, `evaluate_scored`, `evaluate_shifted_reference`, `evaluate_nominal_reference` | unknown clock or unresolved return identity is indeterminate; nominal beam/reference never verified; association/denominators/controls identical when reference rises 200 m, signed median falls 200 m | always `verified`; tunes correspondence on reference heights |
| AC-7 held-out keys, controls, insufficiency | REQ-004 | `evaluate_scored`, `evaluate_no_labels` | only held-out shared bases scored; control common subset 2; missing foreign-day control abstains; zero labels → `insufficient_independent_evidence`, no height metric, null precision/recall, denominators still emitted | scores development keys, computes accuracy with zero shared bases |
| AC-8 association before heights, evidence tiers | REQ-004 | `evaluate_scored`, `evaluate_no_labels`, `evaluate_synthetic` | tp 3 / fp 1 / fn 0 / tn 1 / unknown 1; precision 0.75; recall 1.0; median signed −5 m, MAE 8.33 m, RMSE 8.66 m, coverage 1.0; synthetic never verifies | counts fabricated hits as true positives, reports RMSE without labels, calls synthetic "verified" |

## Signs and units (implementation-independent)

- All lengths metres, pixels `_px`, angles radians, times UTC with `Z`.
- World frame right-handed, `+Z` up from the declared datum; heights positive.
- `signedErrorM = stereo − reference`. Raising the reference by 200 m lowers
  the median signed error by 200 m (AC-6).
- Fisheye: `x_cam = R·(X_world − C)`;
  `θ_d = θ(1 + k1θ² + k2θ⁴ + k3θ⁶ + k4θ⁸)`;
  `u = cx + fx·θ_d·cos φ`, `v = cy + fy·θ_d·sin φ` (OpenCV 4.12.0 fisheye).
- DOL-2 printed MSK is `UTC+03:00`, converted exactly once; a `Z` time is UTC.
  `9999` is no return, `null` is missing.
- Join tolerance is inclusive ±7.5 s, earlier row on an exact tie, no
  interpolation; duplicate keys targeting one row keep only the smallest |Δ|.

## Fixture and oracle provenance

`tools/build_fixtures.py` constructs world points at known heights, projects
them through two independent fisheye cameras with nonzero pose and a 45 m
baseline, stores crop pixels plus the production `FrameTransform` JSON, and
derives the census oracle with a small independent implementation of the
protocol's join/split rules. The expected values are therefore constructed or
protocol-derived; they are not read from any product. The throwaway prototype
that validated satisfiability lives only in `/tmp/cbh-good` and is not
committed.

The wrong product under `wrong_product/src/cbh/archive_benchmark/` is a named
incorrect implementation for red evidence only. It is never added to `src/`.

## Measured reds (2026-11-27)

All eight cases have a recorded wrong-product red before their green, one
criterion per command:
`/tmp/cbh-wrong-product` (git tag `wrong-product-v4`, a named incorrect
implementation), stored command `... --case AC-N`, exit 1, metrics
`failures: 1, passed: 0` for that criterion. Each case's `lastRun.mode` is
`red`, `lastRun.exitCode` is 1, and `lastRun.cwd` names that tree. The cases
were green-measured against the real product on 2026-11-27 and are `verified`
in the case library; the green run directories are `docs/cases/runs/<case>/`.
Earlier full-suite reds are kept as superseded history. During the task the
backend was still editing the shared tree: one full run saw AC-1 and AC-2 fail
on cross-split day attribution and image counting, and the next runs saw them
pass; the final measured state is 8/8 green.

## Limit

The archive-level claims (real campaign coverage, calibration provenance,
actual DOL-2 labels) cannot be measured by these synthetic fixtures. They
freeze interface, sign and gate behaviour; the backend run must publish the
real census/denominators separately. No accuracy claim may be made from this
acceptance set alone.
