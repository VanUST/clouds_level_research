# Oracle readiness and schema questions (2026-11-27, rev-10 review)

Authoritative inputs re-read for this note:
`docs/research/cbh-archive-benchmark-protocol.md` lines 22–41 and
`docs/analysis/cbh-archive-benchmark.json` lines 77–116 and 234–252. Where the
draft `CONTRACT.md` conflicts with those lines, the protocol and the Analysis
Record win; this note lists the conflicts instead of silently changing a
measured schema.

## Measurement status

Eight acceptance cases are recorded and verified against the fixed snapshot
`/tmp/cbh-product-snapshot-20261127T1418` (git tag
`product-snapshot-20261127T1418`), one criterion per command. That measurement
is valid for the **draft v1 schema** below. It is **not yet** evidence for the
full protocol schema: the gaps Q1–Q11 are exactly the parts the current fixtures
do not encode. Do not close a real archive claim on the current greens.

## Oracle paths and exact commands

Fixture root: `docs/cases/cbh-acceptance/`

```sh
# rebuild the public oracle (deterministic; two builds give one digest)
python docs/cases/cbh-acceptance/tools/build_fixtures.py

# one criterion per command, against the fixed product snapshot
cd /tmp/cbh-product-snapshot-20261127T1418
python docs/cases/cbh-acceptance/test_cbh_acceptance.py --case AC-1
# AC-2 … AC-8 likewise; full run for the whole suite

# wrong-product red for one criterion (must exit 1)
sh docs/cases/cbh-acceptance/tools/build_wrong_tree.sh /tmp/cbh-wrong-product
cd /tmp/cbh-wrong-product && python docs/cases/cbh-acceptance/test_cbh_acceptance.py --case AC-1
```

Files: `test_cbh_acceptance.py` (driver, one case per command, writes
`$CASE_SUMMARY`), `tools/build_fixtures.py` (23 fixtures + expected oracle),
`expected/oracle.json`, `fixtures/*.json`, `wrong_product/`, `docs/cases/runs/`.
Signs/units: metres, pixels, radians, seconds; right-handed world, `+Z` up;
camera `+Z` optical axis; `signedErrorM = stereo − reference`; DOL-2 printed MSK
is UTC+03:00 converted once; `9999` = no return; `null` = missing.

## Expected observations per criterion (draft v1, measured green)

| Case | Fixture(s) | Expected observation |
| --- | --- | --- |
| AC-1 REQ-001-C01 | `census.json` | 18 rows: noReturn 2, h1Only 1, h2Only 2, both 11, invalidQuality 1, malformed 1, absentFile 1; 15 joins incl. raw-Z unshifted, MSK-midnight same UTC day scored, true UTC-midnight cross-split excluded, nearest no-return row kept with raw L/Q, ±7.5 s inclusive, 8 s unmatched |
| AC-2 REQ-001-C02 | `census.json` | held-out UTC days 3 and 6 of 6; day sums reproduce totals; 30 distinct decoded images vs 15 processed / 16 listed pairs; absent report counted; one pair unavailable; SHA-256 day/key ledger |
| AC-3 REQ-002-C01 | `local_valid`, `local_shifted_crop`, `local_bad_matches`, `local_degenerate`, `local_two_layers`, `local_unbounded` | 1500 m ±5 m from both crop origins; abstain for incoherent matches and 0.05 m baseline; 900 m and 1400 m retained; no `calibrated` envelope without bounds |
| AC-4 REQ-002-C02 | `local_gap`, `local_ring`, `local_valid` (+2× uncertainty, 4× duplicate matches) | 150 m gap abstains; 45 m ring around empty centre abstains; lower layer survives; width(2σ) ≥ width(σ) > 0 and duplicates cannot narrow it |
| AC-5 REQ-003-C01 | `overlap_hit/miss/hole/mixed/one_camera/disjoint/unbounded` | hit only with same-surface support in both views for every hypothesis; miss only with positive `no_return` in both views; ring, one-camera, disjoint surfaces, mixed and unbounded are indeterminate; `verified` always false |
| AC-6 REQ-003-C02 | `overlap_unknown_clock/nominal/unresolved`, `evaluate_scored/shifted_reference/nominal_reference` | unknown clock or unresolved identity indeterminate; nominal beam/reference never verified; +200 m reference leaves association/denominators/controls unchanged and lowers median signed error by 200 m |
| AC-7 REQ-004-C01 | `evaluate_scored`, `evaluate_no_labels` | only held-out shared bases scored; common subset 2 and all-control 0; zero labels → `insufficient_independent_evidence`, null metrics, denominators emitted |
| AC-8 REQ-004-C02 | `evaluate_scored`, `evaluate_synthetic` | tp 4 / fp 1 / fn 1 / tn 1 / unknown 1; precision 0.8, recall 0.8; known-positive abstention counted; missing reference excluded from heights; median −5 m, MAE 8.333 m, RMSE 8.660 m, coverage 1.0; synthetic never verifies |

## Schema conflicts and questions (protocol wins)

**Q1 — per-key independent evidence (protocol 28, 33; analysis 242).**
Current `evaluate` takes one global `reference.provenance` plus a height map.
The protocol requires per-key evidence of return identity and of the lowest
shared physical surface in the same datum, plus applicable calibration/beam/clock;
an unresolved item stays unknown. Proposed input:
`labels[] = {key, label, evidence: {returnIdentity, lowestSurfaceKey, datum,
beamProvenance, clockBoundS, calibrationProvenance, comparableDatum}}`; the
evaluator refuses a comparison when any required evidence is missing. Reference
heights remain a separate import. Fixture and driver must gain an unresolved-
evidence key and a same-surface-but-upper-layer key.

**Q2 — per-day counts and day-block inference (protocol 33).**
Current output has no day rows. Proposed `perDay[] = {utcDay, eligible, labeled,
sharedBase, tp, fp, fn, tn, unknown, proposal/abstention counts, scored, heights}`
and `inferenceUnit: "day"`; no frame-level independence claim.

**Q3 — proposal and abstention accounting (protocol 32).**
Current association has tp/fp/fn/tn/unknown, precision/recall, proposalRate and
`abstainedKnownPositive`. Add explicit `proposals {hit, miss, indeterminate}` and
`abstentions {knownPositive, unknownKey, missingPrediction}` over all eligible
keys, and keep a known-positive `miss` distinct from an abstention (both count
against recall; only the latter is an abstention).

**Q4 — census row fields kept separate (protocol 24).**
Current output collapses each row into one of seven categories. The protocol
wants row status, return presence (H1/H2) and quality status as separate fields
and raw L/Q preserved. Proposed per-row ledger:
`{file, row, rawTime, utcTime, rowStatus, h1Present, h2Present, qualityStatus,
lM, q}`; the seven-way category stays only as a summary count. Add a conflicting-
timestamp row and a malformed row with a valid-looking H1/H2.

**Q5 — one denominator ledger across stages (protocol 24).**
Current census reports inventory only. The protocol asks for geometric
eligibility, prediction availability, labeled cases and scores at their stages.
Proposed a shared `denominators` object carried through census → local/overlap →
evaluate, with distinct counts and no implicit intersection.

**Q6 — ledger checksum enforced at evaluation (protocol 20).**
`census.ledgerChecksum` exists but evaluation does not receive or verify it.
Proposed `evaluate` input `ledgerChecksum`; a mismatch is a refusal, and the
reference heights are opened only after the checksum matches. One fixture should
carry a wrong checksum and expect exit 2 / structured refusal.

**Q7 — controls: fixed pre-declared offsets and missing predictions
(protocol 34).**
Current fixture lists keys per arm but no offset. Add `offsetS` (or arcsec)
chosen before any height error, and treat a key with no prediction as an
abstention, separately from a missing arm. Report per-arm `compared`,
`abstainedMissingArm`, `abstainedMissingPrediction` on the common subset.

**Q8 — synthetic perturbation suite (protocol 35).**
Current fixtures cover holes, ambiguity, pose/height hypotheses and one
reference shift. Missing: explicit bias, jitter/pose perturbation, occlusion,
spurious validity and timing perturbation with an assertion of which counts and
error metrics move and which do not; plus deterministic repeats in separate
output directories compared on substantive output. Needs a perturbation fixture
family and a two-directory run check.

**Q9 — overlap footprint and explicit views (protocol 27; analysis 242).**
Current overlap output carries `hypotheses[].hit` but no finite footprint radius
or per-view support. Add `footprintRadiusM` per hypothesis and
`views {c1: {support, patchId}, c2: {...}}` so “two explicit views” and
“common support belongs to the same patch of the same surface” are auditable.
Also add a fixture where the footprint is wider than the patch (partial support)
→ indeterminate.

**Q10 — interval coverage meaning (protocol 33).**
`intervalCoverage` is reported as a number. Add
`intervalCoverageMeaning` (for example “fraction of scored bases whose reference
height lies in the reported conditional envelope; not a calibrated 95 % claim”).

**Q11 — CLI contract (protocol 39).**
`python -m cbh.archive_benchmark census|local|overlap|evaluate` must be
reachable, emit structured rows/counts/reason, and exit 2 on invalid input.
No case covers it yet; add one CLI case after the schema questions settle.

## Already aligned (no question)

Metres/pixels/radians and `+Z` up; OpenCV 4.12.0 fisheye model; crop-origin
lift; MSK→UTC once; `9999` vs `null`; ±7.5 s nearest-row join and earlier tie;
whole-UTC-day split; no gap interpolation; local candidate retention and no
extrapolation; shared camera uncertainty not divided by match count; overlap
same-surface support, explicit camera views, positive exclusion for a miss,
`verified:false`; known-positive abstention against recall; missing reference
excluded from heights; all-control vs present-control common sets; zero labels →
`insufficient_independent_evidence`; synthetic evidence never verifies archive
CBH.

## Open items outside my toolset

- The four fresh REQ brief hashes in the task message cannot be rendered with
  the TESTER toolset; map them to REQ-001..REQ-004 or supply the rendered briefs.
- `case_update` has no `criterionId` field, so records still carry `AC-1..AC-8`;
  the requested `REQ-001-C01..REQ-004-C02` mapping needs re-record/supersede.
- Realism sign-off is still pending; the recorded `realismReviewedBy` is not a
  review event and must be re-confirmed by the orchestrator.

## Recommendation

Freeze the schema answers to Q1–Q11 with BACKEND before extending the driver.
Until then, the current eight cases remain valid checks of the draft v1
behaviour and the snapshot greens stand as measured evidence for that scope only.
