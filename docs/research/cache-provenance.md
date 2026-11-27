# Provenance of the cached stereo matches

Status 2026-11-27. Measured on the existing cache and archive; no new data.
This note answers one question: can the cached LoFTR x/y be lifted to heights,
or are they only evidence that a match existed?

## Answer

Only evidence that a match existed. **No discoverable sidecar records the
per-pair warp, the crop or a coordinate version**, so the cached coordinates
cannot be converted to a height without assuming the transform that produced
them.

## Census (measured)

Across the 23 files `~/.cache/cbh/v2/dumps/*_kornia_loftr.npz`:

| class | files | rows | what exists |
| --- | --- | --- | --- |
| original devID1 identity | 23 | 11 060 | stamp equals the devID1 archive basename minus `devID1.jpg` (`tools/cbh_sample.py:91`) |
| recorded per-pair warp / crop / coord version | 0 | 0 | npz keys are only `stamps,u1,v1,u2,v2,du,dv,conf` |
| producer-only inference | 23 + `manifest.json` | 11 060 | default `--calib-id 2025-05-22_affine_old` (`tools/cbh_sample.py:30,45`) |
| no provenance | 0 | 0 | every stamp resolves to a real devID1 member |

`manifest.json` carries the mask and the 640 crop, the window and the cadence,
and no calibration id, matrix or transform. Of the 11 060 rows, 10 477 pair
with a same-stamp devID2 member and 583 pair at `+1.0 s`; none is ambiguous
within ±2 s. All 184 hourly slots (23 days × 08–15 UTC) have a cached key.

The stale writer is not provenance: `tools/cbh_sample.py:102-106` writes a
coordinates-only NPZ and `:110` then raises `ImportError: cannot import name
'_affine' from 'cbh.data.matches'`. The one partial file left behind has a
single row and no transform key. A consumer that globs `dumps/*.npz` must
reject rows without a transform, or it will mix a failed writer run with real
sidecars.

Coordinates are full-frame camera-2 pixels, not the 640 crop: `u1/v1` is the
warped camera-1 point plus the crop origin and `u2/v2` the camera-2 point plus
the crop origin (`src/cbh/data/matches.py:1-20`); observed ranges reach about
1302 px, beyond the crop.

## Labeling rule for the 184 historical slots

Treat every one as *availability only*: a match existed on that pair under an
assumed preprocessing warp (borrowed `2025-05-22_affine_old`, crop 640 at
origin `(694,645)`, mask `radial-own-centre` radius 300), with devID1 from the
stamp, devID2 by the ±2 s rule and coordinates in the full-frame camera-2
frame. Such slots may be used for a separately labeled assumption-only
sensitivity analysis. They may not be reported as measurements, and the
preprocessing record may not be written back as though the old bytes had
recorded it.

## Reproducible regeneration (measured)

One command, from original archive members, no downloads:

```
python3 /tmp/cbh-cache-coordinate-audit/replay_pairs.py --out run1
```

saved driver sha256 `91340c38114699fa58b521b2c0551fb99fffaad2aed22f8a9f2de159ef1fb439`,
path `transform.build -> require -> matches.match_frame`.

- `2025-05-22T08:00:02` devID1/devID2: two runs, both exit 0, 18 matches each,
  coordinate arrays byte-identical, record `cbh.frame-transform/1`
  (`camera1->camera2`, origin `(694,645)`, 640×640).
- `2025-05-17T08:00:01` devID1/devID2 (CRCs `F90EE01D`/`BFB50B61`): exit 0,
  114 matches, same record.
- Frames were matched to the intended archive members by CRC and decoded at
  1920×1920.

Pinned environment for those numbers: Python 3.11.5
(`/home/iustimov/miniconda3/bin/python3`), torch 2.14.1+cu130, kornia 0.8.2,
numpy 2.0.2, opencv 4.13.0, device cpu, matcher
`K.feature.LoFTR(pretrained="outdoor")` (`src/cbh/matching/matchers.py:76`),
weights `~/.cache/torch/hub/checkpoints/loftr_outdoor.ckpt`, 46 341 978 B,
sha256 `21f5bec5968178e8bc8b7633441836fe5de4f47d861dd2cd7dc38e271b0479ec`.

The environment changes the result: the same pair under the interpreter that
`pyproject.toml` declares (`>=3.12`; `/home/iustimov/miniconda3/envs/clouds/bin/python3`,
3.12.15, kornia 0.8.3, numpy 2.5.4, opencv 5.0.0) exits 0 but yields 17
matches, with an identical transform record. Any bulk regeneration must
therefore name one interpreter and one weight digest, or its match counts are
not comparable across machines.

## What this does not establish

Which matrix and which weight version produced the old bytes is unknown; the
borrowed default is inference, not a record. The transformation is a
preprocessing warp, not a survey: the borrowed affine has scale 1.0, so it
cannot represent relative focal length, distortion or tilt
(`docs/research/calibration-status.md:302-331`). Nothing here measures field
accuracy, exposure synchronization or a shared cloud base.

One known consumer defect: `experiments/cbh_archive_benchmark/run_campaign.py:311-326`
synthesizes both filenames and writes the borrowed affine as if it had been
recorded. That implementation is rejected; any future reader must not copy the
pattern.
