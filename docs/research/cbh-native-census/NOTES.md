# Native stereo / DOL-2 availability census (v2 ordering)

Independent tally of native timestamp/report availability for the 2025 campaign. It runs
the v2 census order in docs/cases/cbh-acceptance/CONTRACT.md:210-215, applies the
half-open campaign window [08:00, 16:00) UTC, and makes no acquisition, overlap or CBH
claim.

## Reproduce from this directory

    sha256sum -c checksums.sha256
    python3 native_census.py --selftest
    run_dir=$(mktemp -d)
    python3 native_census.py --data-root ~/clouds_data --out "$run_dir/outA" --ledger "$run_dir/ledgerA.json"
    python3 native_census.py --data-root ~/clouds_data --out "$run_dir/outB" --ledger "$run_dir/ledgerB.json"
    diff -r "$run_dir/outA" "$run_dir/outB"
    cmp "$run_dir/ledgerA.json" "$run_dir/ledgerB.json"

The self-test and both full runs exited 0. Both runs produced identical CSVs, summaries
and full ledgers. The listed archive cohort is fixed at 23 UTC days.

Dependencies: python3 (stdlib), 7z on PATH, ~/clouds_data/snapshots-*.7z headers,
~/clouds_data/Звенигород/scilometer/Zve_Sci_YYMMDD.txt. No decode, no extraction.
The runner writes only to --out and --ledger; --out defaults to its own directory and
--ledger defaults to /tmp/rev-census-4/ledger.json, so pass both explicitly (as above).

## Rules

1. Key = native devID1 UTC filename timestamp, devID2 by the project +-2 s one-to-one
   nearest-unused rule.
2. Join = nearest existing slot within inclusive +-7.5 s, earlier on exact tie, adjacent
   UTC days. The nearest slot is chosen first: timed-malformed or conflicting nearest
   slots REFUSE the key (no fallback to a good adjacent row).
3. Report rows: parsed / malformed (timed or untimed) / conflicting_slot. Identical
   duplicates collapse for joining but are counted raw. A timed malformed line is an
   existing slot but never a usable join.
4. Classify then dedup: out-of-cohort and cross-split counted and excluded; among
   joinable same-split keys one key per normalized report instant, smallest |delta| then
   earlier key.
5. Window [08:00,16:00) UTC filters stereo keys only; selected slots outside the window
   are counted (window population only).
6. Grid: CHAINED from each report file's own accepted instants. A step is one cell when
   within 2 s of 15 s; a skip of k cells when within 2+2k s of 15k; skipped cells are
   interiorGaps. Duplicates fill one cell; off-grid instants fill none. nominalCells is
   the ideal 5760 cells per 24 h; nominalMissing = 5760 - observedSlots includes day-edge
   cells and is NOT the interior gap count.
7. Split: sorted unique listed UTC days, one-indexed, every third held out.

## Accounting

keys = unmatched + rejected_malformed_slot + rejected_conflicting_slot + cross_split +
out_of_cohort + joinable; joinable = eligible + deduplicated; eligible = h1_only + h2_only
+ both + no_return = quality_ok + quality_invalid + quality_unknown. The runner asserts
these for both populations.

## The 2025-05-27 archive

CBH_Archives_2025-20261110T124227Z-1-021.zip contains ONE member,
CBH_Archives_2025/snapshots-2025-05-27.7z (1,587,540,046 bytes, stored). The inner 7z is
a normal snapshots archive (listed: 5,128 JPEG members, 2,564 per camera, 16:52:20-23:59:52
UTC). It is NOT listed by the archive discovery used here (23-day cohort); the day is
reported as outside the cohort, not as a different format.

## Publication bundle

native_census.py (runner), per_day.csv (per UTC day, both populations, row categories,
chained-grid and nominal columns), exclusions.csv (unmatched, rejected malformed/
conflicting, cross-split, out-of-cohort), summary.json (totals, split totals, grid,
canonical ledger digests, ledger documentation), checksums.sha256 (relative names; verify
from the bundle directory with: sha256sum -c checksums.sha256), NOTES.md. No raw DOL rows
and no key ledger are included.

Keep the full per-key ledger outside the bundle. The two runs produced the file SHA-256
`a2b57cca4d39f3ef51b6aaf0aec0e537b468f932d58d2a83f17ff30dfc173de2`.
`summary.json` records the canonical population digests. The full ledger is not in the
checksum manifest.

## Result

| Stereo population | Listed pairs | Joined report slots before deduplication | Selected after exclusions and deduplication | Selected with a return | Held-out selected |
| --- | ---: | ---: | ---: | ---: | ---: |
| All day | 194,191 | 194,113 | 129,733 | 59,776 | 40,307 |
| [08:00,16:00) UTC | 66,176 | 66,161 | 44,155 | 24,514 | 13,438 |

The report grid has one interior gap by the chained rule. The difference of 32 from
an ideal 5,760 slots per day includes day edges; it is not 32 observed gaps.

## Limits

- Archive availability comes from headers. No image decode was attempted.
- A joined slot is a 15 s report within +-7.5 s of a filename time; it does not bound the
  camera/ceilometer clock, beam, sampling volume or surface.
- Row state uses raw printed H1/H2 (9999 = absent); quality is the explicit policy that a
  reported return with Q < 1 is invalid.
- 05-25/05-26 have DOL-2 logs but no archive day.

