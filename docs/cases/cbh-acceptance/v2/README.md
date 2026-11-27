# CBH acceptance — v2 oracle (CONTRACT.md#v2-decisions)

Status 2026-11-27 (review-revised): v2 fixtures and driver are written against
the concrete review. The current product is still a v1/v1.1 shape, so **v2
measures red, not green**. No verification is claimed. The eight v1 cases remain
in the library as historical checks for the draft snapshot.

Review fixes in this revision: local complete and incomplete are separate
scenarios built from real 1500 m rays and a 45 m baseline (rejected match ids
m90/m91 must not survive as points; two locally distinct layers 900 m and
1400 m; a sampled 45 m ring around an empty centre abstains); the tautological
`abs(wide-nominal)>=0` is replaced by nominal-vs-wide envelope width and an
independently recovered off-axis height; census adds raw Q/L, duplicate-day
collapse with disjoint native keys, UTC-midnight cross-split and
conflicting-slot no-bypass, with counts 20/1/38/0/19/38; overlap adds tilted-cone, mask-edge, mixed-hypothesis,
touching-window and overlapping-window scenarios; AC-7 runs the CLI with a bad
lock plus an absent `--reference` and asserts the lock error comes first, then a
valid lock with the absent reference; AC-8 enumerates TP/FP/FN/TN, positive and
negative abstentions and the all-arm common keys from the fixture, varies the
key/slot binding and the evidence provenance, and checks that a missing selected
H2 is excluded even when H1 is supplied.

## Files

- `build_fixtures.py` — deterministic v2 fixtures, schemaVersion 2, no product
  import. 14 fixtures under `fixtures/`.
- `test_cbh_acceptance_v2.py` — one criterion per command, writes the metrics
  file at `$CASE_SUMMARY`.
- `expected/oracle.json` — constructed expectations for the priority counts.

## Exact commands

```sh
python docs/cases/cbh-acceptance/v2/build_fixtures.py
python docs/cases/cbh-acceptance/v2/test_cbh_acceptance_v2.py --case AC-1
python docs/cases/cbh-acceptance/v2/test_cbh_acceptance_v2.py   # all eight
```

Observed 2026-11-27 against the current product: exit 1, 0 passed / 8 failed.
The current product rejects the duplicate-day census fixture with
`InvalidInput: day 2025-06-01 is listed twice` although CONTRACT.md:212 says
duplicate day entries carrying disjoint native keys collapse to one day; it also still validates v1-shaped patches
(`patches[].camera`) and expects a top-level `keys` list rather than the v2
ledger. These are observed product/contract gaps, reported not repaired. The
same command in the fixed v1 snapshot
`/tmp/cbh-product-snapshot-20261127T1418` is the previous-version red.

## Priority coverage (refusal / denominators / finite overlap)

- **AC-1 census rows** (independent conflict count from the raw rows): `reportRows[]` with `rowStatus`, separate
  `h1Present`/`h2Present`/`qualityStatus`, raw L/Q; same-slot disagreement is
  `conflicting_slot` (5 rows in the fixture); declared missing file separate;
  `ledgerChecksum` equals the canonical digest of the published `ledger`; no
  labels or predictions in the ledger.
- **AC-2 denominators/refusal**: listed pairs, cache membership, tested decodes,
  decode failures, processed pairs and distinct decoded images reported
  separately; a cache entry is not a decode; duplicate decoded-image identity is
  invalid input (refused).
- **AC-5 finite overlap**: hit needs the finite footprint, the same observed
  disc in both explicit cameras; partial `observed_empty` is indeterminate, a
  full empty patch covering the footprint in both views is a miss, disjoint
  same-name patches are indeterminate; a tilted beam's footprint must be wider
  than the untilted one by the cone-section geometry (>1.15x here), a mask-edge
  patch is not visible, mixed hypotheses and a touching-only acquisition window
  are indeterminate, and an overlapping window is a hit.
- **AC-6 acquisition gate**: unknown windows still tabulate
  `geometricVerdict` but gate `verdict` to indeterminate; `verified` is always
  false; one camera is invalid input.
- **AC-7 lock/refusal**: bad `lockChecksum` refused with a message that names
  the integrity/lock/checksum check and does not name the absent reference path
  (so a path error cannot masquerade as a lock check); archive inline reference refused; duplicate label identity refused;
  zero shared bases → `insufficient_independent_evidence`, `heights:null`; per-day
  counts, `inferenceUnit:"day"`, proposal counts including missing.
- **AC-8 association before heights**: wrong-surface hit is a false proposal and
  one missed positive (not double-counted); positive abstention reduces recall;
  negative abstention is not a TN; unknown label is not a negative; heights only
  on correct comparable hits; `intervalCount` + meaning; +100 m bias shifts
  median/MAE/RMSE and leaves association unchanged; synthetic never verifies.

## Schema points the v2 text does not spell out (agreed output names)

These are the field names the driver reads; BACKEND may change them only by
updating this note and the driver together:

- census: `denominators {listedPairs, cacheMembers, testedDecodes,
  decodeFailures, processedPairs, decodedImages}`, `missingFiles[]`.
- local: `sensitivity[] {id, heightM, complete}` and
  `envelope.incomplete` (the text requires the nominal estimate and the
  sensitivity separately and an incomplete envelope, not narrower numbers).
- overlap: `hypotheses[].footprintRadiusM`, `hypotheses[].views.{c1,c2}`
  with `support`, `exclusion`, `visibility`, `patchIds`.
- evaluate: `perDay[]`, `inferenceUnit`, `association.proposals`,
  `association.negativeAbstentions`, `heights.intervalCount`,
  `heights.intervalCoverageMeaning`.

## Not measured / open

- No v2 product exists yet; nothing is green. Run the v2 driver once the v2
  module lands, then record v2 cases (new records; TEST-002..009 are v1 history).
- The local v2 fixture is deliberately small; it tests identity retention and
  the incomplete-envelope rule, not a full perturbation family.
- The four REQ brief hashes cannot be rendered with the TESTER toolset.
