# CBH archive campaign: sampled stereo estimate, direct overlap and controls

Read-only experiment over the 2025 camera campaign and the DOL-2 ceilometer. It builds the
census ledger, runs a bounded deterministic sample of the cached stereo pairs through the
local estimate, projects the DOL-2 beam over the stated map geometry with declared heading
hypotheses, executes all five fixed controls and evaluates the held-out keys. It publishes
measured counts, refusals and their reasons. This is NOMINAL archive evidence; the archive
cannot verify a shared cloud base with what it holds.

## Run

From the repository root, with the project environment (`numpy`, `opencv`):

```sh
~/miniconda3/envs/clouds/bin/python experiments/cbh_archive_benchmark/run_campaign.py --stage all
~/miniconda3/envs/clouds/bin/python experiments/cbh_archive_benchmark/run_campaign.py --stage repro
```

Stages: `inventory`, `census`, `campaign`, `smoke`, `all`, `repro`. The inventory is cached
at `inputs/inventory.json` with `inputs/diagnostics.json`; delete them to rebuild. `repro`
runs the whole pipeline twice into two independent output directories and compares the
recorded stages. The acceptance driver of the frozen interface is separate:
`PYTHONPATH=src python docs/cases/cbh-acceptance/test_cbh_acceptance.py`.

Outputs: `inputs/`, `results/` (census, diagnostics, campaign_local, campaign_direct,
locked_predictions, campaign_controls, evaluate, smoke_site, smoke_patch, summary, repro)
and `report.md`. Nothing outside `experiments/cbh_archive_benchmark/` is written.

## Inputs (read-only)

- 23 top-level `~/clouds_data/snapshots-*.7z` UTC days, listed from the archive headers with
  `cbh.sources.archive.list_members`; no frame is extracted.
- `~/.cache/cbh/v2/dumps/<day>_kornia_loftr.npz`: the cached 60 s matches in camera 2's
  full frame (the columns `u1,v1` are camera 1's point in camera 2's frame).
- `~/clouds_data/Звенигород/scilometer/Zve_Sci_*.txt`: the DOL-2 logs.
- `archive/v1/configs/calib/2025-05-22_affine_old.json`: the borrowed affine.

## Frozen rules applied here

- Cohort: the 23 top-level archive UTC days in sorted order. `2025-05-25` and `2025-05-26`
  have no local archive or cache and are reported as unavailable. The nested
  `2025-05-27` archive inside `CBH_Archives_*.zip` is reported separately with the TASK-119
  evidence (only after 16:52 UTC, so 0 pairs in 08:00 <= UTC < 16:00); it is not silently
  missing and it does not change the 23-day cohort.
- Pairing rule: every devID1 frame, in time order, takes the nearest still-unused devID2
  frame within +-2 s (earlier devID2 on an exact tie). The key is the devID1 filename time,
  which the camera writes in UTC. Frames without a partner are counted as unpaired.
- Time: a printed DOL-2 time is MSK and is converted once; a row belongs to the UTC day of
  the converted time. Rows whose UTC day is outside the cohort are excluded and counted.
- Row states: each row is counted once, first matching
  malformed > invalid quality > no return > H1 only > H2 only > both. A no-return row keeps
  its return state; Q is a quality judgement only for a row that reports a return
  (`acceptedMinQ = 1`, the legacy ceilometer policy).
- Join: nearest existing report row within inclusive +-7.5 s, earlier on a tie, no
  interpolation; several keys on one row keep only the smallest |delta| as
  `scored_candidate`. A join whose row belongs to the other split is `cross_split_excluded`.
- Split: listed UTC days in listed order, one-indexed, every third day held out. A day with
  no returns or no cache keeps its assigned slot.
- Ledger: sha256 over the sorted days and sorted processed keys, computed before any
  reference height is read.

## Campaign design (fixed before the run)

- Sample: on every listed day, the earliest cached 60 s key at or after each whole UTC hour
  08-15. That is up to 184 pairs from the 11,060 processed cache pairs, chosen without any
  height. The site query is the rig zenith; the layer description uses the horizontal median
  of the valid points of the same pair.
- Direct scenarios: a vertical nominal beam at the stated map estimate of 141.2 deg and
  500/700/900 m, plus eight rig-heading hypotheses at 700 m because the rig heading to the
  map is unknown. The beam is never moved onto the observed layer.
- Surfaces: sampled joint stereo support binned into 50 m cells, with a patch radius of the
  cell half-diagonal. A cell is a sampling bin, not an observed disc; the support radius of
  the contributing points is not used as a patch.
- Controls, fixed offsets: direct zero lag (700 m map azimuth), footprint-wide zero lag
  (median of all valid point heights), spatially shifted beam (map azimuth + 10 deg),
  foreign-day reference (previous day, same time), fixed same-day clock shift (-60 s with a
  UTC-day boundary guard). The ledger and proposals are written to
  `results/locked_predictions.json` before any reference height is read; the comparison is
  on the all-arm common subset only.
- Evaluation: no independent labels exist, so the result is
  `insufficient_independent_evidence`; the DOL-2 reference is nominal, never a CBH error.

## What is nominal, what is measured

- The camera model is NOMINAL: f = 654 px, k1 = -0.30, baseline 45 m, camera 2's rotation and
  principal point from the borrowed 2025-05-22 affine. The affine's date is inferred from a
  filename and has no residual record; map displacement is explicitly not calibration.
- The local stage returns optical heights conditional on that model, with a conditional
  envelope over one-at-a-time coherent perturbations. The supported points must keep the
  same forward support under every perturbation, so a partial loss cannot silently tighten
  the envelope. It is not a calibrated 95 % interval.
- A direct-overlap hit is observability, not verification. The overlap stage never sets
  `verified`, and a bounded clock scalar is not an acquisition/integration window.

## Result (this run)

23 archive days; 194,191 native listed pairs; 11,060 cached/processed pairs; 132,448 DOL-2
rows in the cohort (71,349 no return, 43,406 H1 only, 17,693 both, 0 invalid, 0 malformed);
11,056 scored joins and 4 keys with no row inside +-7.5 s. On the 184-slot sample the site
query supports a layer in 21 slots and the observed-patch query in 63; retained layers have a
median 1,858 m (IQR 1,590-2,867 m) and conditional envelopes with a median width of 1,625 m.
Of 23 noon keys, 5 have sampled joint support; 55 map-geometry scenarios produce one
geometric hit and no verified CBH. Control availability: footprint 118, foreign day 91,
clock shift 99, direct 0, shifted 0; the all-arm common subset is empty, so no control
comparison exists. The held-out evaluation is insufficient. Two independent output
directories are identical.
