# Archive benchmark: public interface (TESTER ↔ BACKEND)

**Implement the [v2 decisions](#v2-decisions) at the end of this file.** The v1 examples below describe the historical draft snapshot where they differ from v2. That snapshot cannot verify archive CBH. Behaviour comes from
`docs/research/cbh-archive-benchmark-protocol.md` and the requirements in
`docs/analysis/cbh-archive-benchmark.json` (REQ-001..REQ-004). The executable
oracle is the fixture set in this directory; this page is the handoff both
sides implement against. Fixture values are synthetic and fix signs, units and
edge cases, not campaign accuracy.

## Module and CLI

Additive module `cbh.archive_benchmark` with four pure functions and one CLI:

```python
run_census(inventory: dict) -> dict
run_local(scene: dict) -> dict
run_overlap(scene: dict) -> dict
run_evaluate(benchmark: dict, reference: dict | None = None) -> dict
```

```sh
python -m cbh.archive_benchmark census   --input F [--out DIR]
python -m cbh.archive_benchmark local    --input F [--out DIR]
python -m cbh.archive_benchmark overlap  --input F [--out DIR]
python -m cbh.archive_benchmark evaluate --input F --reference R [--out DIR]
```

Each stage prints one JSON object to stdout, equal to the function return, and
writes `DIR/<stage>.json` when `--out` is given. Exit 0 when the stage ran,
including an empty/insufficient result; exit 2 for invalid input. A missing
input, reference or declared file is invalid input, not an empty result.
The functions are pure: no file reads except what is passed in, no environment
or clock reads, deterministic for identical input.

## Shared vocabulary (owner: `src/cbh/conventions.py`)

- Metres everywhere (`_m`), pixels (`_px`), radians (`_rad`), seconds (`_s`).
- One right-handed world frame, `+Z` vertical from the declared datum.
- Height is a positive optical height above that datum, not CBH.
- `signedErrorM = stereoHeightM - referenceHeightM` (stereo minus reference).
- Camera parameters: principal point px, two focal scales px, four OpenCV
  fisheye coefficients `[k1,k2,k3,k4]`, world-to-camera rotation `R` (3×3 rows),
  aperture centre m. Projection is `x_cam = R·(X_world − C)`, fisheye
  `theta_d = theta·(1 + k1θ² + k2θ⁴ + k3θ⁶ + k4θ⁸)`,
  `u = cx + fx·theta_d·cos(phi)`, `v = cy + fy·theta_d·sin(phi)`.
  (Checked against OpenCV 4.12.0 `modules/calib3d/src/fisheye.cpp`.)
- Matches in a fixture are **crop pixels**. The `frameTransform` record is the
  production `cbh.data.transform.FrameTransform` JSON; the consumer lifts crop
  pixels with its `crop_origin_px` before building rays and refuses a record
  whose version, matrix direction or mask version it does not read.
- A DOL-2 printed time is MSK (`UTC+03:00`) and is converted exactly once; a
  time ending in `Z` is already UTC. `9999` is the no-return sentinel, not a
  height. Missing is `null`, never a sentinel.
- Split: the sorted unique UTC days (the protocol's listed order, each day
  once), one-indexed, every third day held out; a day with no returns or no
  cache stays in its assigned split. The nearest-timestamp slot drives the
  join; the report row is evidence, not the split unit.

## census

Input: `{datum, days[], pairs[], reports[], assumptions[]}`.
`days[]`: `{utcDay, archives[], listedPairs[], cache[], decodeFailures[]}`.
`pairs[]`: `{key, devID1, devID2, decoded, cached}`; `key` is
`YYYY-MM-DDTHH:MM:SS[.fff]Z`.
`reports[]`: `{file, missing?, rows[]}`; a row is
`{rawTime, h1M, h2M, lM, q, quality}` with `quality ∈ {"ok","invalid","unknown"}`
and `h1M/h2M` a number, `9999` or `null`; `lM` and `q` are the raw L and Q
values and are preserved. A report file declared but absent is
`{file, missing: true}` and is counted, not silently dropped.

Output keys:
- `schemaVersion`, `stage: "census"`, `assumptions[]` (echoed with provenance).
- `split: {order[], heldout[]}`.
- `days[]`: `{utcDay, split, archives, listedPairs, decodedImages,
  decodeFailures, processedPairs, cachedPairs, unavailable,
  reportRows: {total, noReturn, h1Only, h2Only, both, invalidQuality,
  malformed, absentFile}}`. Every row is counted once, first matching:
  `malformed` > `invalidQuality` > `noReturn` > `h1Only` > `h2Only` > `both`.
  `absentFile` counts report files, not rows. A row is counted on the UTC day
  of its converted time; a malformed row (no usable time) is counted on the day
  in its report file name. `decodedImages` is the number of distinct camera
  images read, never the number of pairs.
- `joins[]`: one per processed pair key, in input order:
  `{key, utcDay, split, disposition, reportFile, reportRow, rowState,
  reportTimeUtc, deltaSeconds, raw}`. `rowState` is the chosen row's census
  category and `raw` echoes its input values (H1/H2/L/Q). A key must keep the
  nearest row even when it is a no-return row; a nearby valid row does not
  replace it. `disposition ∈ {"scored_candidate","duplicate_slot",
  "unmatched","cross_split_excluded"}`. Cross-split is decided on the UTC day of
  the converted report row against the key's split, never on the report file
  name. Join the nearest existing row within inclusive ±7.5 s, earlier row on
  exact tie, across UTC midnight, with no interpolation. If several keys target
  one row, only the smallest |delta| (earlier key tie) is `scored_candidate`;
  the others are `duplicate_slot`.
- `counts`: totals of archives, listed pairs, decoded images, processed pairs
  and the same `reportRows` object, so totals reproduce from the days.
- `ledgerChecksum`: `"sha256:" + sha256(canonical JSON of
  {"days": sorted utcDays, "keys": sorted processed keys})`, computed before
  any reference height is read.

## local

Input: `{datum, frameTransform, cameras[2], matches[], queryWorldM,
support, calibrationUncertainty}`. `matches[]`:
`{id, camera1CropPx, camera2CropPx}`. `support`:
`{maxRadiusM, minPoints}`. `calibrationUncertainty`:
`{focalRelative, rotationRad, apertureM}` or `null` (unbounded).

Output keys: `stage: "local"`, `points[]` (`{id, worldM, cameraDepthsM,
intersectionAngleRad, reprojectionErrorPx}`), `candidates[]` (`{heightM,
supportRadiusM, spanM, nPoints, cameras, reason}`), `verdict ∈
{"supported","abstain"}`, `reasons[]`, and
`envelope: {kind ∈ {"conditional","uncalibrated","none"}, lowM, highM,
widthM}`. `conditional` is a conditional height envelope, never a calibrated
95 % interval. Candidates are retained, never averaged into one height. A
candidate must bracket `queryWorldM` with `minPoints` support points that bracket the query; a dense
ring at the outer support radius that encloses a hole is not support at the
query. The fixtures use a half-radius neighbourhood as the concrete test of
"bracket the query"; that is a fixture-level reading of the protocol's finite
support rule, not a new physical constant. Duplicating the same matches may not divide a shared
camera error and narrow the envelope.

## overlap

Input: `{datum, beam, heightHypothesesM[], posePerturbationsRad[],
surfaces[], queryWorldM}`. `beam`: `{apertureM, halfAngleRad,
source ∈ {"surveyed","nominal","map"}, clockBoundS | null,
returnIdentity ∈ {"resolved","unresolved"}}`. `surfaces[]`: `{id, heightM,
patches[]}`; a patch is `{camera, centerWorldM, radiusM, state}` with
`state ∈ {"support","no_return"}`, a finite spherical region seen by that
camera; a footprint point meets it when the 3-D distance is at most `radiusM`.
A footprint inside a `no_return` patch is positive evidence of an observed gap.

Output keys: `stage: "overlap"`, `verdict ∈ {"hit","miss","indeterminate"}`,
`hypotheses[]` (`{heightM, hit: true|false|null, reason}`), `reasons[]`,
`verified: false` (a geometric overlap is observability, not verification;
only `evaluate` with independent labels can verify shared CBH).
`hit` requires the finite beam footprint to meet patches of the **same surface**
in both cameras, with explicit camera identities, for every declared
acquisition/height/pose/clock hypothesis; support from one camera of one
surface and the other camera of another surface is not common local support,
and a surveyed geometric hit is still not verified shared CBH. `miss` requires the footprint to be
inside a `no_return` patch in both cameras for every hypothesis (positive
exclusion, not merely absence of support). A mixed set, a hole enclosed by
patches, support in one camera only, an unbounded height set, an unknown clock
or an unresolved return identity is `indeterminate`.
The function never reads reference heights and has no reference argument.

## evaluate

Input: `{datum, source ∈ {"synthetic","archive"}, split, keys[], labels[],
predictions[], controls, reference}`. `keys[]`: `{key, utcDay, split,
processed}`. `labels[]`: `{key, label ∈ {"shared_base","not_shared",
"unknown"}}` from independent evidence. `predictions[]`: `{key, proposal ∈
{"hit","miss","indeterminate"}, heightM, intervalM}`. `controls`: maps each of
`direct_zero_lag`, `footprint_zero_lag`, `spatially_shifted_beam`,
`foreign_day_reference`, `fixed_same_day_clock_shift` to a list of keys or
`null` (missing). `reference`: `{provenance ∈ {"independent","nominal"},
heightsM: {key: m}}`.

Output keys: `stage: "evaluate"`, `result ∈ {"scored",
"insufficient_independent_evidence"}`, `denominators` (eligible, labeled,
sharedBase, heldoutEligible, scoredKeys[]), `association` (`tp, fp, fn, tn,
unknown, precision|null, recall|null, proposalRate, abstainedKnownPositive`),
`heights` (`n, medianSignedErrorM, maeM, rmseM, intervalCoverage`) or `null`,
`controls` (`commonKeys` over present controls, `commonKeysAll` over all five
controls, per-control `{compared, abstained}`),
`verifiedSharedCBH`, `evidenceTier ∈ {"synthetic","archive_nominal",
"archive_independent"}`.

Rules:
- Association is reported before heights; precision/recall only where their
  denominators exist, otherwise `null`. A known positive (`shared_base`) that
  is not proposed `hit` counts as a false negative whether it abstained or
  called a miss; `abstainedKnownPositive` reports the abstention separately.
  `unknown` counts only unlabelled keys.
- `denominators.missingReference` counts labelled shared bases proposed `hit`
  that have no reference height; they stay in association and are excluded from
  `heights.n` and `scoredKeys`.
- Open contract gap recorded from the orchestrator's rev-10 note: the current
  schema still carries reference provenance globally, not per-key evidence of
  return identity, lowest shared base, applicable calibration/beam/time and a
  comparable datum. The fixtures test only the global form; a per-key evidence
  schema remains to be agreed before a real archive claim.
- Heights are reported only for held-out keys labeled `shared_base` with an
  independent reference and a non-abstaining prediction; zero such keys means
  `result: "insufficient_independent_evidence"`, `heights: null`, and no
  accuracy metric. A nominal reference never yields `verifiedSharedCBH`.
- Controls compare on the explicit common subset; a missing control is an
  abstention (`null` value and `abstained > 0`), never an interpolation.
- Changing reference heights must not change `association`, `denominators` or
  `controls`; it changes only `heights`.
- Synthetic evidence never yields `verifiedSharedCBH` and never stands in for
  absent archive independent evidence.

## Acceptance driver

`docs/cases/cbh-acceptance/test_cbh_acceptance.py` runs AC-1..AC-8 against a
fixture set and prints `CASE_SUMMARY` as its last line. One criterion per
command: `python docs/cases/cbh-acceptance/test_cbh_acceptance.py --case AC-1`
(no flag runs all eight). The driver also writes the runner's summary file at
`$CASE_SUMMARY` with `{"metrics":{"failures":...,"passed":...,"total":...}}`. `CASE_NEGATIVE_CONTROL=<name>` makes the driver fail its own assertion;
the wrong product is a copy of the tree whose `src/cbh/archive_benchmark/` is
replaced by `docs/cases/cbh-acceptance/wrong_product/cbh/archive_benchmark/`.

## v2 decisions

These specify the records for the [frozen protocol](../../research/cbh-archive-benchmark-protocol.md). Keep the four public functions and CLI. Do not adapt a v1 claimed match or height to v2 by supplying invented evidence. `schemaVersion: 2` marks the new records. Null evidence means unavailable. Malformed types, duplicate identities that would overwrite evidence, and contradictory key or split declarations are invalid input.

### Census (Q4–Q6)

- Sort and deduplicate archive UTC days independently of spans, cache and returns. `days[].listedPairs` carries native keys; `pairs[]` carries supplemental pair provenance and is not the native denominator. Use a `decodedImages[]` input of actually decoded `{utcDay, camera, imageId}` records. Count distinct `(camera,imageId)` identities; ensure each belongs to one UTC day. A cache entry can establish match availability but does not contribute a decode. Per-day and total counts report listed pairs, cache membership, tested decodes, decode failures and processed match pairs separately. Where a decode was not attempted, do not report it as a failed decode.
- Publish `reportRows[]` with `{file,row,rawTime,reportTimeUtc,rowStatus,h1Present,h2Present,qualityStatus,raw}`. `rowStatus` is `parsed`, `malformed` or `conflicting_slot`; `qualityStatus` is `ok`, `invalid` or `unknown`, independent of presence (`true`, `false`, `null` if not known). Preserve both printed H values and raw L/Q; `9999` means no return, null does not. A timestamp that can be normalized but has malformed contents remains an existing slot. Collapse identical copies for joining, not for raw row accounting. Disagreement in normalized measurement/quality content at a UTC slot is a conflict; expose all member row identities and do not choose a valid-looking member. A line with no recoverable time cannot establish a slot. Track declared missing files independently from absent slots in present files.
- One native join row per listed key. Keep cache-only keys as a separate explicitly identified population, not estimates of native decode coverage. Compute joins against all timestamped slots (also adjacent UTC days when present). No bypass for quality/conflict/sentinel. Retain unmatched and excluded rows with reasons. A report UTC day outside the cohort is not eligible. Among joinable keys in the same split use one key per normalized report instant, smallest `|deltaSeconds|` then earlier stereo UTC instant. Do not key deduplication by log filename or line. Run this rule separately for the native availability ledger and the predeclared experiment target keys; state which denominator is used.
- Census emits `ledger` and `ledgerChecksum`. The ledger carries `split:{order,heldout}`, sorted target `keys[]:{key,utcDay,disposition,reportTimeUtc}` and all join exclusions. The experiment can carry a separate census ledger for its fixed target population. `ledgerChecksum` is `sha256:` plus the lowercase SHA-256 of UTF-8 JSON of `ledger` with sorted object keys, `ensure_ascii=False`, `allow_nan=False` and separators `(',', ':')`. Arrays have fixed order; canonical UTC keys and joined slots use `Z`. No H values, labels, or predictions in this ledger. Publish the full ledger with the checksum; the checksum is an integrity check, not proof of when it was made.

### Local height and direct overlap (Q9)

- Restore crop pixels to the native cameras via the recorded transform. Use spatially distinct triangulated samples; cluster and measure heights, span and support locally, not from all points on a broad layer. Keep indices through pixel/ray filtering. Reapply all gates and local support on the common distinct match IDs in each declared perturbation. Missing valid solutions make the envelope incomplete, not narrower; separately expose the nominal estimate and sensitivity. A support radius that describes contributing samples never becomes a filled patch. A broad estimator may be measured as a baseline but is not a local estimate.
- `overlap.cameras` is exactly two explicit camera records, with stable IDs, the local model's fisheye intrinsics and pose, and declared usable image masks (`maskRadiusPx` about the principal point for the present inputs). `overlap.hypotheses[]` enumerates `{id,heightM,apertureM,direction,halfAngleRad,windowsS}` in the common datum. `windowsS`, when known, maps both camera IDs and `beam` to `[startS,endS]` on one time origin relative to the stereo key, with all allowed offsets represented by separate hypotheses. A scalar clock bound alone is not a window. Require a common acquisition interval; if only a boundary touches, abstain unless an instantaneous common exposure is independently established. Use the cone section at the declared height; slant-distance times tangent alone is not the section of a tilted cone at a horizontal plane. An implementation may prove intersection/exclusion using conservative inner/outer bounds and return indeterminate when those bounds cannot decide.
- `surfaces[]:{id,heightM,patches[]}`; a patch record is `{id,centerWorldM,radiusM,state,views[]}`, where `state` is `support` or `observed_empty`. A patch describes one measured horizontal disc at that surface height and `views` lists which camera observations support that **same disc**, not separate discs with the same surface name. Patches are explicit finite observations; historical point matches alone may support a local optical estimate, but do not prove a filled disc or an observed empty region. V2 does not combine disjoint regions into a filled disc. Project into both native masks; untested visibility or coverage is unknown. A non-tangent section that meets the same observed support area in both masks can yield an edge hit. An empty patch yields exclusion only if it covers the **entire** finite footprint in both views with no conflicting support. A partial empty patch, one-view visibility, an uncovered lower surface that could be in the beam, or changing shared surface ID across scenarios cannot prove a shared base. No assumed vertical extension of a patch to another height; declared scenarios may carry different measurements of the same surface and patch when justified. An invalid or unknown allowed scenario cannot be discarded.
- Emit `geometricVerdict` and acquisition-gated `verdict`, per-hypothesis footprint and per-camera support/exclusion/visibility and patch IDs, and reasons. All hypotheses must support a consistent, unambiguous surface for a robust proposal. Geometry may still be computed and tabulated under map assumptions when timing is unknown, but the acquisition-gated verdict is then indeterminate. Unresolved return identity and absence of independent lowest-surface evidence cannot verify a shared base; they do not prevent publishing geometric diagnostics. `verified` is always false in this stage.

### Locked evaluation (Q1–Q3, Q5–Q7, Q10–Q11)

- The locked `benchmark` contains `{schemaVersion, datum, source, ledger, ledgerChecksum, labels, predictions, controls, lockChecksum}`. Compute `lockChecksum` by the same digest rule as the ledger over the full benchmark minus `lockChecksum`. Sort records by identity; reject duplicate labels/predictions and invalid split/slot records. Archive source does not accept inline `reference` or a loose top-level global provenance string as evidence. Validate the lock before the CLI opens `--reference`; for the pure function validate before examining the reference mapping. For real runs save the chronological command/output provenance as well as the digests. The reference input `{datum, heightsM}` maps normalized report instants to DOL-2 heights; `heightsM[reportTimeUtc]` maps return identity `H1` or `H2` to a finite height in the benchmark datum or `null`. Explicit `null` and absence both mean no value for the specified return, with no fallback to the other return. Datum conversion, if any, must come from documented independent records before scoring.
- `labels[]:{key,label,evidence}`. For `source:archive`, a known label requires independent applicable evidence bound to that key (including its report slot): `evidence:{source:'independent',datum,reportTimeUtc,returnIdentity,surfaceId,rigRecord,beamRecord,timingRecord,surfaceRecord}`. IDs point to the reviewed calibration, survey/pointing, acquisition-window and surface/return observations; one global string is not an observation. `shared_base` also requires the surface record to identify the lowest shared physical base, with `lowestSharedBase:true`; `not_shared` requires the surface record to establish exclusion, with `excludesSharedBase:true`. Missing, nominal, misbound or disputed evidence is `unknown`, with a reason. The synthetic branch uses known-scene labels and IDs and never verifies archive CBH. `predictions[]:{key,proposal,surfaceId,heightM,intervalM}` is the direct arm; a hit on the wrong surface cannot contribute a verified error and is a wrong association. No labels may be derived from residuals or from the predictions.
- Report per-day and pooled stage counts, `inferenceUnit:'day'`, and association before height errors. Keep experiment targets (including missing predictions and unknown labels) separate from comparison-eligible report slots, and emit per-key reasons through each gate. Use held-out targets for association and comparison-eligible held-out slots for CBH metrics. Association reports `proposals:{hit,miss,indeterminate,missing}` and abstentions by truth status; a positive abstention reduces recall but stays distinct from a proposed miss. A negative abstention is not a TN. A wrong-surface hit on a positive counts as both one false proposal and one missed positive; do not count it twice in the key denominator. Unknown labels are not negatives. Precision and recall are null when undefined.
- On positive held-out keys with a correct locked hit, finite prediction and comparable reference return, report median signed error, mean and median absolute error, RMSE, and the fraction of reference heights inside the available conditional intervals. Publish `intervalCount` and `intervalCoverageMeaning`; absent intervals are separately counted and are not measured misses. Do not present this fraction as calibrated 95% coverage. Numeric height changes leave lock, association and control availability unchanged when presence/finite status is fixed. No shared base eligible for a height comparison yields `insufficient_independent_evidence`, `heights:null`, `verifiedSharedCBH:false`. Distinguish independently known association labels from keys that also have comparable height values.
- `controls` maps all five named arms to `{definition, rows[]}` with one row per target key (`{key,reportTimeUtc,proposal,surfaceId,heightM,intervalM,reason}`). Direct and footprint use the locked zero-lag slot; shifted beam uses a fixed world-frame shift in metres and the same slot; foreign day remaps to a fixed donor UTC day and same UTC time; same-day shift has a fixed signed `offsetS` and cannot cross UTC midnight. Each remap uses the frozen no-bypass/no-fill rule. Store definitions, donor schedule and actual rows before seeing residuals. Missing arms and rows remain explicit abstentions. Report availability per arm, per day and reason, and the explicit intersection of all five arms on held-out keys with usable predictions and reports. Any comparative error summaries use that one common set and independently known target labels; shifted-reference heights never become truth or a substitute label. If the common set is empty, comparative metrics are null. Availability intersections are diagnostics, not verified comparability.
- Exit `0` for a valid run even when it abstains or lacks independent evidence; `2` with an explicit error for invalid input or integrity check. The evaluator is the only stage that reads the reference-height artifact; summaries of raw row presence in census are not heights scored against stereo.

### Measurement (Q8)

In known-scene data with the same identities, predeclare additive +100 m height bias, symmetric zero-mean height jitter, camera-pose or timing-window loss, an unsupported local hole and a false hit. Vary one at a time. With initially exact height predictions, bias changes median signed/absolute error and RMSE by 100 m without changing association; balanced jitter can leave the median signed error zero while raising absolute error/RMSE. Holes and clock/pose loss increase abstentions; demonstrate the scope where height metrics can improve merely because fewer keys are scored. A false hit on a known negative reduces precision; on an unknown key it changes proposal counts only. Compare two deterministic runs in separate output directories. Fixture data prove geometry, accounting and metric sensitivity, not photometric matching or archive accuracy.
