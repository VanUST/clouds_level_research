# Native stereo / DOL-2 availability census (v2 ordering)

Durable, independent tally of native timestamp/report availability for the 2025
campaign. It runs the v2 census order fixed in docs/cases/cbh-acceptance/CONTRACT.md
lines 210-215 and applies the half-open campaign window [08:00, 16:00) UTC. It makes no
acquisition, beam, overlap or cloud-base-height claim.

## Run

    python3 docs/research/cbh-native-census/native_census.py \
      --data-root ~/clouds_data \
      --out docs/research/cbh-native-census \
      --ledger /tmp/rev-census-3/ledger.json

Exit status 0 on success (the script asserts its own sums). Dependencies: python3
(stdlib only), 7z on PATH, archive headers in ~/clouds_data/snapshots-*.7z and DOL-2
logs in ~/clouds_data/Звенигород/scilometer/Zve_Sci_YYMMDD.txt. Nothing outside --out
and --ledger is written; no archive member is extracted or decoded.

## Rules applied

1. Keys: native devID1 UTC filename timestamps, devID2 chosen by the project +-2 s
   one-to-one nearest-unused rule (src/cbh/sources/archive.py semantics).
2. Join: nearest existing DOL-2 slot within inclusive +-7.5 s, earlier on exact tie,
   against all timestamped slots including adjacent UTC days. MSK printed time is
   converted once as UTC+03:00; 9999 means no return.
3. Classify before dedup: report UTC day outside the cohort is out_of_cohort; a report
   day in the other split is cross_split; the rest are joinable.
4. Dedup only joinable same-split keys: one key per normalized report instant,
   smallest |deltaSeconds| then earlier stereo UTC instant.
5. Split: sorted unique listed UTC days, one-indexed, every third held out.

Two populations are reported: allDay (every listed key, continuity with the earlier
draft) and window (keys in [08:00,16:00) UTC). The window population is the campaign
population.

## Files

| file | content |
|---|---|
| native_census.py | standalone runner implementing the rules above |
| per_day.csv | per UTC day: keys, joined, unmatched, cross-split, out-of-cohort, eligible, H1-only/H2-only/both/no-return, quality, report-slot gaps, for both populations |
| exclusions.csv | every unmatched, cross-split and out-of-cohort key (small; dedup rows are counted, not listed) |
| summary.json | totals, split totals, ledger checksums, provenance |
| checksums.sha256 | digests of persisted files and the out-of-tree ledger |

The full per-key ledger (all listed and window keys with dispositions) is regenerated at
--ledger and its canonical sha256 is published in summary.json; the 20+ MB ledger is
deliberately not checked in.

## Limits

- Archive availability is a header listing. 7z l -slt proves member names and sizes;
  decoded identities in this census are 0. No member is reported as decoded or as a
  failed decode.
- Per-key observation limit. A joined slot means an existing 15 s DOL-2 report within
  +-7.5 s of a filename timestamp. It does not bound the camera/ceilometer clock, the
  beam, the sampling volume or the surface; the protocol calls this reporting
  availability, not independently bounded simultaneity.
- Report row states use raw printed H1/H2 (9999 = absent); quality is an explicit input
  policy (a reported return with Q < 1 is invalid), not evidence about return identity.
- 05-25/05-26 have DOL-2 logs but no archive; the zip-only 05-27 archive is not listed by
  the archive discovery used here (23-day cohort).

