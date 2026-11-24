# Dataset — 2025-05-22 / 2025-05-23

Location: `~/clouds_data/` (measurement data is never inside the code repository).

```
images/                34,529 jpg  (9.6 G)
archives/              6 rar + 2 zip, the immutable originals (12.6 G)
Звенигород/            ceilometer and auxiliary instruments (2.1 G)
matrix_2025-05-22.npy  affine calibration; byte-identical to the affine_old registry entry
```

## Image sequence

| Date | Frames | Unique timestamps | First | Last |
|---|---|---|---|---|
| 2025-05-22 | 17,264 | 9,091 | 00:00:03 | 23:59:54 |
| 2025-05-23 | 17,265 | 9,041 | 00:00:04 | 23:59:56 |

- **18,132 unique timestamps; 16,397 pair by *exact* filename match.** The
  remaining 1,735 are frames where the two cameras stamped timestamps ~1 s apart.
  Pairing by exact name silently discards about 10 % of the data; pairing must be
  nearest-timestamp within a tolerance (2 s is configured).
- **Median cadence 10 s, no gap above 20 s on either day.** The sequence is
  continuous for 48 hours.
- One frame in the archive is reported corrupt by OpenCV
  (`Corrupt JPEG data: 247062 extraneous bytes before marker 0xd9`) around
  2025-05-23T12:50. It does not stop a run.

Both days are in one directory, so **every window filter must also select a
date**. This was a live defect: the original filter ignored the date and merged
both days into a single "time series".

## Stereo usability — 2025-05-22 is cloud-free (measured 2026-10-13)

Frame count is not the same as usable data. Stereo CBH needs cloud texture for the
matcher to lock onto; a clear sky is smooth and yields almost no correspondences.
Measured with the project's own matcher (LoFTR, 640 px crop, one frame per hour):

| hour UTC | 2025-05-22 | 2025-05-23 |
|---|---|---|
| 08:00 | 12 | **1104** |
| 09:00 | 13 | **1867** |
| 10:00 | 2 | **3002** |
| 11:00 | 2 | 183 |
| 12:00 | 4 | **3719** |
| 13:00 | 1 | **1088** |
| 14:00 | 14 | **1067** |
| 15:00 | 12 | **2991** |
| 16:00 | 0 | **1442** |
| 17:00 | **1919** | **1553** |

2025-05-22 returns single digits at every hour except 17:00 UTC; its frames in the
analysis window show a smooth cloudless dome, while 2025-05-23 shows cumulus
fields (`experiments/audit/session_compare.png`). **There is one usable session.**

> **Update (2026-11-23).** That sentence is about the days that were *extracted* at the
> time, and it has been read as a fact about the dataset. The acquisition on disk now also
> holds daily archives for **2025-05-15..05-24 and 05-28..06-09** (23 days, 393,582
> frames, 110.58 GB, stored uncompressed) plus a partial 2025-05-27 inside
> `CBH_Archives_…zip`; `images/` still contains only 2025-05-22 and 2025-05-23.
> `tools/sample_archives.py` reads any of those days at a chosen cadence straight from the
> archive, without extracting the day. Their stereo usability is **not yet measured** —
> the per-day ceilometer validity counts in [`ceilometer-gt-audit.md`](ceilometer-gt-audit.md)
> are the only proxy so far. "One usable session" is therefore a statement about
> `images/`, not about what the project can analyse.

This also explains the ceilometer disparity in the table below: 610 valid readings
for 250522 against 2,341 for 250523 is what a clear day looks like.

Consequences: session-level hold-out is impossible; drift between sessions cannot
be measured; tuning and validation must be separated *in time within 2025-05-23*.
See [`../plan/w1-calibration.md`](../plan/w1-calibration.md) W1.14.

## Ceilometer coverage

| File | Valid samples (whole day) | Valid in 12:00–17:00 MSK |
|---|---|---|
| `Zve_Sci_250522.txt` | 610 | 93 |
| `Zve_Sci_250523.txt` | 2,341 | 1,025 (906 within the half-open window) |

Detection is irregular: on 2025-05-23 some hours yield 3 valid slots and others
240. `H1` for that day spans 1820–7010 m with a median near 3655 m in the
validation window, and the series switches between layers (34 samples move by
more than 500 m in one 15 s step).

## Processing window

`configs/paper_dlcp2026.yaml` uses 12:00–17:00 **MSK** — the window the written
work states. In the image clock that is 09:00–14:00, giving **1,799 stereo
pairs**, i.e. 5 hours at 10 s, which is a useful consistency check on the clock
conversion: a wrong offset would not produce an exact 5-hour run of pairs.

## What is not here

- **No calibration for 2025-05-23.** See
  [`runbooks/calibration.md`](../runbooks/calibration.md).
- **No algorithm logs.** The intermediate cluster logs produced by earlier runs
  were never archived, so published intermediate artefacts cannot be re-inspected
  — only recomputed.
- **No overlap between the image days and the auxiliary meteorology** (which
  covers 2023 and 2024), so wind and thermodynamic context for the validation day
  is not in this dataset.
