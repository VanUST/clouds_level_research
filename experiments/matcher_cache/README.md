# Frozen per-day feature-matcher dumps

One `.npz` per UTC day and matcher, holding every 60 s (or sparse) stereo pair of the
measurement campaign and the matches the matcher found on that pair. These are the frozen
inputs of every down-stream artifact in `experiments/`, and they are what the heavy
matcher runs produce. They are stored here so that a checkout does not have to recompute
them: the 23 LO-FTR days cost 1 378.8 matcher-seconds and the 7 RoMa days 655.9 more, and
every conclusion in `docs/research/` that starts from matches starts from these bytes.

They are **matcher outputs, not measurements of height**: no calibration, no filter and no
height estimator is applied here. The coordinate contract of the stored points is the one
`src/cbh/data/matches.py` declares (camera 2's full-frame 1920 px frame, camera 1 lifted
through the affine of the same frame transform, `du = u1 - u2` with the sign of
`cbh.conventions`).

## Storage: git-lfs

`*.npz` here is tracked by git-lfs (`.gitattributes` in this directory). After a clone:

```
git lfs install
git lfs pull          # fetch the objects for the checked-out ref, then check them out
```

(`git lfs pull` is `git lfs fetch` followed by `git lfs checkout`, per the 3.0.2 man page.)
If a `.npz` on disk is a 130-byte text file, the LFS objects were not fetched: run the
two commands above. `SHA256SUMS` is the check that the bytes are the ones that were run:

```
sha256sum -c SHA256SUMS
```

## Provenance

| field | value |
|---|---|
| producer, LO-FTR | `tools/cbh_sample.py` (v2 data layer) |
| producer, RoMa | `experiments/v2/build_roma_dumps.py` |
| matcher implementation | `src/cbh/matching/matchers.py` (vendored from v1 tag `v1-frozen-2026-11-24`) |
| calibration record | `archive/v1/configs/calib/2025-05-22_affine_old.json` |
| window | 08:00-16:00 UTC, cadence 60 s (one pair per minute, both cameras) |
| pair count per day | 481 expected = 8 h / 60 s + 1 |
| crop | 640 px around camera 2's principal point (origin in the frame-transform record) |
| radial mask | r = 300 px, core r = 150 px |
| mask centres | camera 1 (960.0, 960.0); camera 2 (1014.10, 965.03); gap 54.34 px |
| device | CUDA |

Command that regenerates the LO-FTR dumps (about 23 min on the campaign host, mostly frame
extraction from the 7z archives):

```
python tools/cbh_sample.py --all --matcher kornia_loftr --cadence 60 \
    --window-start 08:00:00 --window-end 16:00:00 --out experiments/matcher_cache
```

The RoMa dumps are the checkable alternative implementation: full 60 s cadence in a
09:00-15:00 UTC window for 2025-05-15 and 2025-06-06, sparse 300 s over cached frames for
the other five days.

```
python experiments/v2/build_roma_dumps.py
```

## Format

`np.savez_compressed`, one object array per key (arrays have one entry per pair, ragged):

| key | content |
|---|---|
| `stamps` | pair key, UTF-40 |
| `u1`, `v1` | camera 1's matched point lifted into camera 2's full frame (px) |
| `u2`, `v2` | camera 2's matched point (px) |
| `du`, `dv` | `u1 - u2`, `v1 - v2` (px) |
| `conf` | matcher confidence, per pair |

The arrays are object arrays, so load them with `allow_pickle=True`:

```
np.load("experiments/matcher_cache/2025-05-23_kornia_loftr.npz", allow_pickle=True)
```

**Stamp format differs by producer.** LO-FTR stamps carry the file-name form
`img-YYYY-MM-DDTHH-MM-SS`; RoMa stamps are bare `YYYY-MM-DDTHH-MM-SS` and start at 09:00,
not 08:00. Consumers that parse a stamp with the strict `img-%Y-%m-%dT%H-%M-%S` format
(several scripts in `experiments/v2/`, for example `evaluate_23days.py`) read the LO-FTR
dumps only; the ones that strip an optional `img-` prefix read both.

## LO-FTR days (23)

| day | pairs | matches | matches/frame | failures | coverage | matcher s | npz bytes |
|---|---:|---:|---:|---:|---|---:|---:|
| 2025-05-15 | 479 | 577421 | 1205.5 | 0 | partial | 61.5 | 10883775 |
| 2025-05-16 | 481 | 713817 | 1484.0 | 0 | full | 63.1 | 13540659 |
| 2025-05-17 | 480 | 343023 | 714.6 | 0 | partial | 58.1 | 6561654 |
| 2025-05-18 | 481 | 399526 | 830.6 | 0 | full | 58.8 | 7721557 |
| 2025-05-19 | 481 | 310615 | 645.8 | 0 | full | 58.2 | 6049069 |
| 2025-05-20 | 481 | 633358 | 1316.8 | 0 | full | 64.0 | 12037180 |
| 2025-05-21 | 481 | 737377 | 1533.0 | 0 | full | 64.7 | 13953178 |
| 2025-05-22 | 481 | 8997 | 18.7 | 0 | full | 56.6 | 204837 |
| 2025-05-23 | 481 | 822148 | 1709.2 | 0 | full | 65.6 | 15483466 |
| 2025-05-24 | 481 | 686053 | 1426.3 | 0 | full | 63.6 | 12891387 |
| 2025-05-28 | 481 | 3749 | 7.8 | 0 | full | 55.5 | 102925 |
| 2025-05-29 | 481 | 386607 | 803.8 | 0 | full | 60.0 | 7384925 |
| 2025-05-30 | 481 | 361226 | 751.0 | 0 | full | 58.3 | 6915555 |
| 2025-05-31 | 481 | 627355 | 1304.3 | 0 | full | 62.0 | 11863559 |
| 2025-06-01 | 481 | 523891 | 1089.2 | 0 | full | 61.0 | 9995962 |
| 2025-06-02 | 481 | 76554 | 159.2 | 0 | full | 55.6 | 1512701 |
| 2025-06-03 | 481 | 207561 | 431.5 | 0 | full | 56.4 | 4049966 |
| 2025-06-04 | 481 | 510985 | 1062.3 | 0 | full | 61.2 | 9719409 |
| 2025-06-05 | 481 | 52239 | 108.6 | 0 | full | 56.9 | 1037825 |
| 2025-06-06 | 481 | 346060 | 719.5 | 0 | full | 58.6 | 6703559 |
| 2025-06-07 | 481 | 196843 | 409.2 | 0 | full | 58.0 | 3821480 |
| 2025-06-08 | 481 | 398038 | 827.5 | 0 | full | 60.6 | 7637951 |
| 2025-06-09 | 481 | 359602 | 747.6 | 0 | full | 60.5 | 6914996 |

Totals: 11 060 pairs, 9 283 045 matches, 1 378.8 matcher-seconds, 176 987 575 npz bytes.
`manifest.json` is the producer's own record of these rows (mask description, window,
cadence, per-day counts, failures and wall time).

Two days are partial by the producer's own flag (`partial: true`): 2025-05-15 has 479 of
481 pairs and 2025-05-17 has 480 of 481. Two days carry day-long failures to match in
practice — 2025-05-22 (8 997 matches, 18.7 per frame) and 2025-05-28 (3 749, 7.8) — which is
why those days appear as "no usable matches" wherever the reports say so, not as low clouds.

## RoMa days (7)

| day | window | cadence s | pairs | matches | matcher s |
|---|---|---:|---:|---:|---:|
| 2025-05-15 | 09:00-15:00 UTC | 60 | 224 | 1717952 | 211.4 |
| 2025-05-18 | cached frames | 300 | 29 | 44118 | 46.1 |
| 2025-05-21 | cached frames | 300 | 71 | 368310 | 46.5 |
| 2025-05-24 | cached frames | 300 | 69 | 416946 | 48.6 |
| 2025-05-31 | cached frames | 300 | 65 | 296582 | 46.6 |
| 2025-06-03 | cached frames | 300 | 35 | 64805 | 46.9 |
| 2025-06-06 | 09:00-15:00 UTC | 60 | 259 | 568318 | 209.8 |

Totals: 752 pairs, 3 477 031 matches, 655.9 matcher-seconds, 62 244 298 npz bytes.
Each `<day>_roma.manifest.json` is that run's own record; it still names the absolute
cache path of the host that produced it (`/home/iustimov/.cache/cbh/v2/dumps/`), which is
history, not this checkout.

## How to consume this cache

Every consumer declares `~/.cache/cbh/v2/dumps` as its default. Either point the flag at
this directory:

```
python tools/cbh_sample.py --days 2025-05-23 --out experiments/matcher_cache   # writes here
```

or give the default path the same bytes once:

```
mkdir -p ~/.cache/cbh/v2
ln -sfn "$PWD/experiments/matcher_cache" ~/.cache/cbh/v2/dumps
```

The archive benchmark reads its cache directory from `cacheDumps` in
`experiments/cbh_archive_benchmark/config.json`. The symlink is not created by the
repository; scripts that write dumps would write through it, so prefer the explicit flag
when producing new dumps.

## What these dumps do not establish

- A match is not a cloud. The dumps contain the matcher's answer to two crops; heights,
  layers and rejection rules are down-stream and versioned separately.
- The dumps carry no frame transform record. It is reconstructed from the calibration
  record and `cbh.data.transform` at read time, so a changed crop rule would make these
  points mean something else. The calibration id above is part of the key.
- The two days with almost no matches say nothing about the sky on those days; the
  matcher failed there.
