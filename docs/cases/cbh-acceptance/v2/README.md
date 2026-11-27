# CBH acceptance — v2 oracle (CONTRACT.md#v2-decisions)

Status 2026-11-27 (candidate; product present at `src/cbh/archive_benchmark/`;
no case registered): measured AC-1..AC-7 pass, AC-8 fail 4/225 — clock
availability 11/8 vs 12/9 and foreign 11/6 vs 12/7 at
`2025-06-03T06:55:00Z`; `CASE_SUMMARY {"total": 8, "passed": 7, "failures": 1}`.
The product is moving; this run is not acceptance evidence. Do not register v2
greens until fixed source bytes are named. The eight v1 cases remain historical.

Review fixes in this revision: local complete and incomplete are separate
scenarios built from real 1500 m rays and a 45 m baseline (rejected match ids
m90/m91 must not survive as points; two locally distinct layers 900 m and
1400 m; a sampled 45 m ring around an empty centre abstains); the tautological
`abs(wide-nominal)>=0` is replaced by nominal-vs-wide envelope width and an
independently recovered off-axis height; census adds raw Q/L, duplicate-day
collapse with disjoint native keys, a held-out dedup case recomputed from raw
candidate joins (winner keeps the slot, loser duplicate_slot with its own
reason and no height scoring), UTC-midnight cross-split and conflicting-slot
no-bypass, with counts 20/1/38/0/19/38; overlap adds tilted-cone, mask-edge, mixed-hypothesis,
touching-window and overlapping-window scenarios; AC-7 runs the CLI with a bad
lock plus an absent `--reference` and asserts the lock error comes first, then a
valid lock with the absent reference; AC-8 enumerates TP/FP/FN/TN, positive and
negative abstentions and the all-arm common keys from the fixture, varies the
key/slot binding and the evidence provenance, and checks that a missing selected
H2 is excluded even when H1 is supplied.

## Files

- `build_fixtures.py` — deterministic v2 fixtures, schemaVersion 2, no product
  import. 33 fixtures under `fixtures/`, including the frozen raw report-slot
  sidecar `report_slots.json` (built before any stereo target).
- `test_cbh_acceptance_v2.py` — one criterion per command, writes the metrics
  file at `$CASE_SUMMARY`.
- `expected/oracle.json` — constructed expectations for the priority counts.

## Exact commands

```sh
python docs/cases/cbh-acceptance/v2/build_fixtures.py
python docs/cases/cbh-acceptance/v2/test_cbh_acceptance_v2.py --case AC-1
python docs/cases/cbh-acceptance/v2/test_cbh_acceptance_v2.py   # all eight
```

Observed 2026-11-27 against the moving product: exit 0, 8/8 passed. This is a
local observation only, not acceptance: the product bytes are not pinned, no
v2 case is registered, and no green is claimed. The earlier v1-schema failure
is historical and is not a red for this oracle.

Earlier product gaps retained as history: the product rejected the duplicate-day
census fixture with `InvalidInput: day 2025-06-01 is listed twice` although
CONTRACT.md:212 says duplicate day entries carrying disjoint native keys
collapse to one day; it also still validates v1-shaped patches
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

## Frozen report-slot catalog and donor map

`fixtures/report_slots.json` is the raw slot sidecar: 42 `{reportTimeUtc,
utcDay, state}` records with `state` in `valid`, `no_return`, `invalid`,
`conflict`, built independently of the stereo targets. Targets select the
nearest existing slot within ±7.5 s regardless of state; a nearer unusable slot
is not bypassed (key `2025-06-03T06:40:00Z` selects the `no_return` slot
`06:39:58Z` although `06:40:02Z` is also 2 s away, earlier slot winning the
tie). Donors are re-selections from the same catalog:

- zero-lag arms (direct, footprint, spatially shifted) keep the **selected**
  ledger slot, including an unusable one: the timestamp is retained, the row is
  `indeterminate` with the slot state as reason. Only clock and foreign donors
  are recomputed from the stereo key and schedule (clock = key+10 s,
  `offsetS: 10.0`; foreign = previous UTC day same clock time, nearest catalog slot). A missing donor is
  null; an existing cross-midnight donor retains its timestamp with
  `reason:"invalid_cross_midnight"` / `"donor_crosses_midnight"`. Availability
  per arm = donor slot exists; usability = that arm has a valid donor and a
  hit/miss proposal. Neither marginal is gated by the direct arm;
- a real midnight-crossing clock query (`23:59:55Z`) is in the catalog and its
  clock donor is refused;
- a UTC-midnight clock donor is refused explicitly with
  `reason:"invalid_cross_midnight"` and null donor time; the query is not
  looked up and the row is not available;
- foreign donors are existing slots on the actual previous UTC day
  (`2025-06-02`), with a missing donor and a `no_return` donor kept explicit and
  unusable (instrument absence is not turned into a geometric miss);
- every nominal arm has one row per held-out target; the direct arm rows equal
  the locked direct predictions including height and interval; sparse and
  invalid controls are separate mutations (`benchmark_sparse_control`,
  `benchmark_invalid_control`); per-arm availability {13,13,13,12,12} and
  usability {8,9,8,9,7} are asserted independently from the frozen rows, then
  against the product's published `controls.availability` (including per-day),
  before the six-key all-arm intersection; the independent 06:55:00 clock-only
  key and the footprint-usable/direct-indeterminate key must not enter it;
- one genuine development decoy (`2025-06-01T06:00:00Z`) has a valid
  independent label, reference and correct hit; it would change TP and heights
  if the split were ignored, and the assertions require it to stay unscored.

## Report-slot ledger and donor record (contract ambiguity, recorded)

The v2 text fixes the semantics but not the donor record field names. The
fixture uses the minimum representation below; BACKEND should confirm it or
change it here and in the driver together:

- `ledger.keys[]` carries `{key, utcDay, disposition, reportTimeUtc}`: the
  normalized report slot joined to that stereo key. `reportTimeUtc` is `Z`,
  within the inclusive ±7.5 s window; a key without a slot stays in the ledger
  and remains available through any arm that has its own donor slot (the
  clock-only key `06:55:00` has no nominal slot but a usable clock donor).
- `controls.<arm>.definition` carries the frozen arm parameters:
  `{kind, offsetS?, shiftWorldM?, donorUtcDay?}`. `shiftWorldM` is a three
  component world-frame vector in metres; `offsetS` is a signed offset in
  seconds from the stereo key, not from the zero-lag slot.
- `controls.<arm>.rows[]` is one row per target key with
  `{key, reportTimeUtc, proposal, surfaceId, heightM, intervalM, reason}`.
  Here `reportTimeUtc` is the **donor** time: the same UTC time on
  `donorUtcDay` for the foreign-day arm, or the shifted slot for the clock arm.
  `null` means no donor slot exists. An existing unusable donor keeps its
  timestamp and carries the state as `reason` (`no_return`, `malformed`,
  `conflicting_slot`, `invalid_quality`, `unknown_quality`,
  `invalid_cross_midnight`). The clock-crossing row is the exception: it is
  `null`, unavailable and not looked up; only an existing clock donor that is
  unusable for another state keeps its timestamp.
- A row is available when its key is a held-out target and that arm's donor
  slot exists; usable when the donor is valid and the arm's proposal is `hit`
  or `miss`. Availability does not depend on the direct arm's donor or
  proposal. Present-but-unusable rows stay explicit and never enter the common
  set.
- Open question: whether a no-return donor should be a `miss` proposal, an
  `indeterminate` proposal with a reason, or a separate donor-status field. The
  fixture keeps `indeterminate` with the state as `reason` (`no_return`); it is
  never turned into a geometric miss or common-usable.

## Frozen fingerprints and expected assertions

Fingerprints are the SHA-256 of each file; run the same two commands to check.
The builder emits the fixture count and the combined digest below.

- `build_fixtures.py`, `test_cbh_acceptance_v2.py`, `expected/oracle.json`,
  fixtures: see the byte-level quote in the closing report.
- Eight stable criteria and their expected assertions are the table above plus:
  association TP 4 / FP 2 / FN 2 / TN 1 / unknown 5, positive abstention 1,
  negative abstention 1 (missing prediction), missing prediction 1; precision
  4/6, recall 4/6; heights n 2 on a zero-error base: median 0 m, MAE 0 m, RMSE 0 m, interval
  fraction 1.0; +100 m bias gives exactly 100/100/100; balanced jitter gives
  median 0 and MAE/RMSE 5 m; attrition base is MAE 25 m, median -15 m and one
  scored key is MAE 10 m, interval
  count 2; the wrong-surface positive contributes one FP and one FN, counted
  once in the key denominator; selected H2 null with valid H1 and selected H2
  absent from the reference mapping are both not scored; the unknown false hit
  changes only the unknown proposal count.
  Local hole, timing/pose loss, false hit, jitter, bias and attrition are
  separate assertions, not campaign claims.

## Same-schema wrong-product plan (credible, not yet built)

A conforming-bytes wrong implementation would keep `schemaVersion:2` and make
one defect at a time, so each red is attributable: (1) census dedupes by file
name and counts a cache entry as a decode; (2) overlap accepts a partial
`observed_empty` or two camera records with one patch each; (3) a shifted beam
is a scalar, the clock donor crosses UTC midnight, or a foreign donor uses the
same day; (4) evaluate opens `--reference` before the lock, accepts a bad
`lockChecksum`, or counts a wrong-surface positive as TP; (5) association counts
a negative abstention as TN or a positive abstention as a hit; (6) heights use
H1 when the selected return is H2, or score a key without a comparable value;
(7) controls intersect every present row instead of common-usable rows;
(8) bias/jitter/attrition assertions are satisfied by returning the nominal
metrics. Each defect must fail its own criterion.

## Not measured / open

- No v2 green; AC-8 measures 4 failures against the moving product (see the
  Status block). Run the v2 driver once fixed v2 bytes are named; the v2
  module lands, then record v2 cases (new records; TEST-002..009 are v1 history).
- The local v2 fixture is deliberately small; it tests identity retention and
  the incomplete-envelope rule, not a full perturbation family.
- The four REQ brief hashes cannot be rendered with the TESTER toolset.
