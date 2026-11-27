# Archive campaign: stereo CBH and DOL-2 direct overlap (measured)

Run: python experiments/cbh_archive_benchmark/run_campaign.py --stage all
Config: experiments/cbh_archive_benchmark/config.json

This is NOMINAL archive evidence. The archive has no session calibration, no surveyed
DOL-2 aperture/pointing/clock, no independently labeled shared bases and no
range-resolved profiles, so nothing below is a verified shared cloud base.

## Input census

Days listed: 23; held out: 7. Cache entries: 11060; unique cached pair keys: 11060.

| counter | value |
| --- | --- |
| archives | 23 |
| listedPairs | 194191 |
| decodedImages | 22120 |
| processedPairs | 11060 |
| cachedPairs | 11060 |
| decodeFailures | 0 |
| unavailable | 183131 |
| reportRows.total | 132448 |
| reportRows.both | 17693 |
| reportRows.h1Only | 43406 |
| reportRows.h2Only | 0 |
| reportRows.noReturn | 71349 |
| reportRows.invalidQuality | 0 |
| reportRows.malformed | 0 |
| reportRows.absentFile | 0 |

DOL-2 files parsed: 27; rows parsed: 154902; rows inside the 23-day UTC cohort: 132448; rows outside: 22454 (boundary files around the instrument's MSK midnight).

Join dispositions: scored_candidate=11056, unmatched=4.
Unmatched keys (nearest existing row farther than +-7.5 s): 2025-05-19T15:26:58Z, 2025-05-23T14:57:00Z, 2025-05-31T15:26:58Z, 2025-06-04T08:55:01Z.

Window 08:00-16:00 UTC: 66176 native listed pairs, 11055 cached/processed pairs. Native pairs are the declared nearest-unused-devID2 rule; the legacy 10 s grid counted 66,177 in the same window, so the difference is the pairing method.

| UTC day | split | native pairs | 08-16 pairs | cached pairs | DOL rows | both | h1 | h2 | no return | invalid | malformed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2025-05-15 | development | 8629 | 2875 | 479 | 5759 | 1100 | 2661 | 0 | 1998 | 0 | 0 |
| 2025-05-16 | development | 8633 | 2877 | 481 | 5759 | 802 | 1988 | 0 | 2969 | 0 | 0 |
| 2025-05-17 | heldout | 8632 | 2877 | 480 | 5758 | 1198 | 1997 | 0 | 2563 | 0 | 0 |
| 2025-05-18 | development | 8632 | 2877 | 481 | 5759 | 2302 | 3046 | 0 | 411 | 0 | 0 |
| 2025-05-19 | development | 8631 | 2878 | 481 | 5759 | 1923 | 3793 | 0 | 43 | 0 | 0 |
| 2025-05-20 | heldout | 8633 | 2878 | 481 | 5758 | 1735 | 2109 | 0 | 1914 | 0 | 0 |
| 2025-05-21 | development | 8632 | 2877 | 481 | 5759 | 581 | 2508 | 0 | 2670 | 0 | 0 |
| 2025-05-22 | development | 8631 | 2876 | 481 | 5759 | 12 | 427 | 0 | 5320 | 0 | 0 |
| 2025-05-23 | heldout | 8632 | 2877 | 481 | 5758 | 556 | 1795 | 0 | 3407 | 0 | 0 |
| 2025-05-24 | development | 8634 | 2878 | 481 | 5758 | 287 | 1191 | 0 | 4280 | 0 | 0 |
| 2025-05-28 | development | 8633 | 2878 | 481 | 5759 | 0 | 203 | 0 | 5556 | 0 | 0 |
| 2025-05-29 | heldout | 8633 | 2878 | 481 | 5758 | 444 | 1703 | 0 | 3611 | 0 | 0 |
| 2025-05-30 | development | 8633 | 2878 | 481 | 5759 | 1030 | 3636 | 0 | 1093 | 0 | 0 |
| 2025-05-31 | development | 8633 | 2878 | 481 | 5759 | 741 | 2459 | 0 | 2559 | 0 | 0 |
| 2025-06-01 | heldout | 8632 | 2877 | 481 | 5758 | 896 | 1844 | 0 | 3018 | 0 | 0 |
| 2025-06-02 | development | 8633 | 2878 | 481 | 5759 | 327 | 938 | 0 | 4494 | 0 | 0 |
| 2025-06-03 | development | 8633 | 2878 | 481 | 5758 | 974 | 2494 | 0 | 2290 | 0 | 0 |
| 2025-06-04 | heldout | 8633 | 2877 | 481 | 5759 | 503 | 1517 | 0 | 3739 | 0 | 0 |
| 2025-06-05 | development | 8633 | 2877 | 481 | 5759 | 84 | 427 | 0 | 5248 | 0 | 0 |
| 2025-06-06 | development | 8633 | 2878 | 481 | 5758 | 474 | 2627 | 0 | 2657 | 0 | 0 |
| 2025-06-07 | heldout | 8634 | 2878 | 481 | 5759 | 271 | 837 | 0 | 4651 | 0 | 0 |
| 2025-06-08 | development | 8559 | 2877 | 481 | 5758 | 680 | 1355 | 0 | 3723 | 0 | 0 |
| 2025-06-09 | development | 4350 | 2874 | 481 | 5759 | 773 | 1851 | 0 | 3135 | 0 | 0 |

Unavailable campaign days: 2025-05-25, 2025-05-26. Nested 2025-05-27 archive: TASK-119 census: the nested partial day starts after 16:52 UTC, so it contributes 0 pairs in 08:00 <= UTC < 16:00 (reused census evidence; not re-listed in this run).

## Local stereo sample (nominal model)

Bounded sample: 184 of 184 day-hour slots with a cached pair (of 11060 processed cache pairs in the census); the earliest cached pair at or after each whole UTC hour (08-15) on each listed day. Query at the rig zenith, then at the horizontal median of the valid points for the layer description.

| stage | supported | abstained |
| --- | --- | --- |
| site query | 21 | 163 |
| observed-patch query | 63 | 121 |

Retained layer candidates: n=65, median 1858 m, IQR 1590-2867 m, range 1035-4860 m.
Envelope kinds: conditional=63. Conditional widths: n=63, median 1625 m, max 3989 m.

The site query abstains when the observed layer is not bracketed at the rig zenith; the observed-patch query describes the layer where the matches are, not a CBH at the DOL-2 site. The envelope is a one-at-a-time sensitivity range, not a calibrated interval.

## Direct beam-overlap scenarios (map geometry)

Map estimate: 141.2 deg at 500/700/900 m (not a survey). The rig heading to the map is unknown, so eight declared heading hypotheses are reported. The beam is vertical, source nominal, clock and return identity unknown, so every stage verdict is indeterminate; the hypothesis hits below are geometry only.

Noon keys attempted: 23; with sampled joint support and scenarios: 5; without support: 18. Scenarios run: 55; with any geometric hit: 1.
- 500 m / 0.0 deg: hit=0 miss=0 indeterminate=5
- 700 m / 0.0 deg: hit=0 miss=0 indeterminate=10
- 700 m / 45.0 deg: hit=0 miss=0 indeterminate=5
- 700 m / 90.0 deg: hit=1 miss=0 indeterminate=4
- 700 m / 135.0 deg: hit=0 miss=0 indeterminate=5
- 700 m / 180.0 deg: hit=0 miss=0 indeterminate=5
- 700 m / 225.0 deg: hit=0 miss=0 indeterminate=5
- 700 m / 270.0 deg: hit=0 miss=0 indeterminate=5
- 700 m / 315.0 deg: hit=0 miss=0 indeterminate=5
- 900 m / 0.0 deg: hit=0 miss=0 indeterminate=5

## Fixed controls (availability and nominal geometric proposal)

Fixed offsets, chosen before any reference height: direct 700 m, shifted 10 deg, foreign day -1, clock shift -60 s.

| arm | available | compared (all-arm common) | abstained |
| --- | --- | --- | --- |
| direct_zero_lag | 0 | 0 | 0 |
| footprint_zero_lag | 118 | 0 | 118 |
| spatially_shifted_beam | 0 | 0 | 0 |
| foreign_day_reference | 91 | 0 | 91 |
| fixed_same_day_clock_shift | 99 | 0 | 99 |

All-arm common keys: 0 (held-out: 0). With no independent labels the comparison is availability only; there are no CBH errors and no truth status for the shifted or foreign-day arms.

## Held-out evaluation

Result: insufficient_independent_evidence; evidence tier archive_nominal; verified shared CBH False; heights None.
Denominators: eligible 184, labeled 0, sharedBase 0, heldoutEligible 56, missingReference 0; scored keys 0.
Association: tp=0 fp=0 fn=0 tn=0 unknown=56; precision None, recall None.

## Smoke test (separate, not coverage)

Single richest-match cached pair on 2025-05-22 (2025-05-22T14:36:56Z): 632 matches, 232 valid points; site verdict abstain, observed-patch verdict supported; patch envelope conditional [1771.53926, 3564.448628].

## Reproducibility

Two independent output directories: identical = True over 9 files (census.json, campaign_local.json, campaign_direct.json, locked_predictions.json, campaign_controls.json, evaluate.json, smoke_site.json, smoke_patch.json, summary.json).

## What the archive cannot supply

- No session-bound calibration including scale; the borrowed 2025-05-22 affine has a filename-inferred date and no residual record.
- No surveyed DOL-2 aperture, pointing or vertical datum relative to the rig; the map estimate is not a survey and the rig heading is unknown.
- No clock bound or integration window, so simultaneously exposed frames cannot be separated from a clock shift; a bounded scalar alone is not an acquisition window.
- No independent labels identifying the shared physical lowest surface, so precision, recall and height error have no denominator.
- No range-resolved profiles that would keep layer identity; H1/H2 are return slots, not layer identities.

The next measurement that would move beyond assumptions: a surveyed, synchronized
portable profiling ceilometer inside the stereo overlap with the DOL-2 in place,
retaining full profiles and acquisition timing.
