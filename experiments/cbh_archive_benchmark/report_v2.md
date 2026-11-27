# Archive campaign v2: census, local sample, direct overlap, locked evaluation

Run: python experiments/cbh_archive_benchmark/run_campaign.py --stage all

This is NOMINAL archive evidence. The archive has no session calibration, no surveyed
DOL-2 aperture/pointing/clock, no measured filled patches or observed-empty regions
and no independent labels, so nothing here verifies a shared cloud base.

## Census v2: two populations

The all-day population and the half-open [08:00,16:00) UTC campaign window are
separate census runs; a window key can lose a report instant to an out-of-window
key only in the all-day population. Availability is a header listing: decoded
identities and tested decodes are 0, and the cache is cache membership.

| population | keys | joinable | eligible | deduplicated | unmatched | cross |
| --- | --- | --- | --- | --- | --- | --- |
| all-day | 194191 | 194107 | 129733 | 64374 | 78 | 6 |
| window | 66176 | 66161 | 44155 | 22006 | 15 | 0 |

Native ledger checksums: all-day sha256:c5e3381e538e58a05536d2e72a973458cc81e33ae1f11cb6c72b97724b16b791, window sha256:ddb974e4b7e4c431fbee2f7550f5f0a1935a21b835847f547d55f8d7124b17ec (recomputed from the ledger bytes).
Native comparison differences: 0.

Census denominators (all-day): listedPairs=194191, cacheMembers=11060, testedDecodes=0, decodeFailures=0, processedPairs=0, decodedImages=0.
Report rows: 157734; missing files: 0; all-day ledger sha256:4abaeb7159ff959dc58937b370333f3bd096ea87d5d2cedcf56eaad12ccb0ae9.

## Per-day blockers

| UTC day | split | listed | eligible | deduplicated | unmatched | decodes |
| --- | --- | --- | --- | --- | --- | --- |
| 2025-05-15 | development | 8629 | 5758 | 2863 | 8 | 0 |
| 2025-05-16 | development | 8633 | 5759 | 2871 | 3 | 0 |
| 2025-05-17 | heldout | 8632 | 5758 | 2870 | 2 | 0 |
| 2025-05-18 | development | 8632 | 5758 | 2874 | 0 | 0 |
| 2025-05-19 | development | 8631 | 5759 | 2865 | 7 | 0 |
| 2025-05-20 | heldout | 8633 | 5758 | 2873 | 1 | 0 |
| 2025-05-21 | development | 8632 | 5759 | 2872 | 1 | 0 |
| 2025-05-22 | development | 8631 | 5759 | 2869 | 3 | 0 |
| 2025-05-23 | heldout | 8632 | 5757 | 2871 | 3 | 0 |
| 2025-05-24 | development | 8634 | 5758 | 2868 | 8 | 0 |
| 2025-05-28 | development | 8633 | 5759 | 2870 | 4 | 0 |
| 2025-05-29 | heldout | 8633 | 5758 | 2871 | 4 | 0 |
| 2025-05-30 | development | 8633 | 5759 | 2871 | 3 | 0 |
| 2025-05-31 | development | 8633 | 5759 | 2872 | 2 | 0 |
| 2025-06-01 | heldout | 8632 | 5758 | 2872 | 1 | 0 |
| 2025-06-02 | development | 8633 | 5759 | 2872 | 2 | 0 |
| 2025-06-03 | development | 8633 | 5758 | 2870 | 4 | 0 |
| 2025-06-04 | heldout | 8633 | 5759 | 2870 | 4 | 0 |
| 2025-06-05 | development | 8633 | 5759 | 2868 | 6 | 0 |
| 2025-06-06 | development | 8633 | 5758 | 2872 | 3 | 0 |
| 2025-06-07 | heldout | 8634 | 5759 | 2869 | 6 | 0 |
| 2025-06-08 | development | 8559 | 5710 | 2847 | 2 | 0 |
| 2025-06-09 | development | 4350 | 3095 | 1254 | 1 | 0 |

## Local sample (nominal model)

Slots: 184; with a cached pair: 184; supported: 21; estimates: n=21, median 3164 m.
Envelope kinds: conditional=21. The nominal and declared sensitivity entries are separate; a lost common match makes the envelope incomplete, never narrower; the sensitivity components are signed one-at-a-time and the missing exposure skew, datum and residual pixel bias are not folded into the envelope.

## Direct overlap

Overlap scenes: 184; geometric verdicts: indeterminate=184; acquisition verdicts: indeterminate; verified: 0.
No measured filled patch or observed-empty region exists in the archive; the local
optical sample support is not promoted to a patch, and no acquisition window is
invented, so the acquisition-gated verdict is indeterminate.

## Locked evaluation

Result: insufficient_independent_evidence; verified shared CBH: False; heights: None; inference unit: day.
Association: tp=0 fp=0 fn=0 tn=0 unknown=56; proposals {'hit': 0, 'miss': 0, 'indeterminate': 56, 'missing': 0}; precision None, recall None.
Control availability (rows with a donor slot / usable hit or miss): direct_zero_lag=56/0, footprint_zero_lag=56/0, spatially_shifted_beam=56/0, foreign_day_reference=56/0, fixed_same_day_clock_shift=56/0.
Explicit all-five common keys: 0.

## Reviewer native totals for comparison (not a rule)

The reviewer's independent runner reports all-day 194191 keys / 129733 eligible and
window 66176 keys / 44155 eligible; this campaign reports its own counts above and
does not bake those totals into any rule.

## Reproducibility (measured)

Two independent output directories: identical = True over 9 files (census_all_day.json, census_window.json, native_comparison.json, campaign_local.json, campaign_overlap.json, benchmark_locked.json, reference_heights.json, evaluate.json, summary.json).
