# Instruments

## Stereo fisheye camera pair

| Property | Value | How it is known |
|---|---|---|
| Projection | fisheye, 180° field of view | `configs/*.yaml` (`camera.model`, `angle_of_view_deg`) |
| Baseline | 45 m | configured; the written work states 45 m |
| Frame size | **1920 × 1920** | measured from the files |
| Cadence | 10 s nominal | measured; median 10 s, min 1 s, max 16 s |
| Pairing | devID1 and devID2 filenames differ by ~1 s | measured over 18,132 timestamps |
| Filename clock | **UTC** | diurnal brightness envelope 00:45→18:15 matches sunrise/sunset 04:00/21:00 MSK |
| File mtime clock | MSK | filename + exactly 3 h in every sampled frame |
| EXIF | **none** | no DateTime, no Make/Model, no offset tags |
| Window | 2025-05-22 and 2025-05-23, full 24 h each | measured; zero gaps above 20 s |

The absence of EXIF matters: filename and file mtime are the only time evidence,
and they disagree by a constant 3 h. The brightness envelope is what settles
which one is UTC.

Note the written work describes 1920 × 1080 frames and a 640 × 640 centre crop;
the data is 1920 × 1920 and the shipped configuration used 320 × 320. Both
disagreements are recorded in [`repro/dlcp2026.md`](../repro/dlcp2026.md).

## DOL-2 laser ceilometer

| Property | Value | How it is known |
|---|---|---|
| Slot cadence | 15 s (240 lines/hour) | measured |
| Reported fields | `H1`, `H2`, `L`, `Q` | log format |
| Layers | up to two cloud layers | `H1`, `H2`; 9999 = no detection at that slot |
| Quality | `Q`; 0 accompanies every no-detection slot | measured over 5,759 lines |
| Stamp clock | **MSK** (labelled on every line) | log format |
| Valid rate | highly variable: 3 to 240 detections per hour | measured over 2025-05-23 |

Two on-disk dialects exist and both are handled by
`clouds.sources.ceilometer`:

```
raw serial repr  (2025-03 onward):  250523000008 MSK H1 = b'9999' H2 = b'9999' L = b'9999' Q = b'00'
exported plain   (2024-12…2025-01): 250122000007 MSK H1 = 1510 H2 = 1940 L = 9999 Q = 99
```

The parser that shipped with the project matched only the first dialect, so it
returned **zero measurements** for every file in the second. That is a silent
failure mode worth remembering: an empty ground-truth series looks exactly like a
day with no clouds.

**Discrepancy with the written work.** The work states the instrument range is
10–3000 m and the accuracy ±(5 + 0.05·H) m. Measured `H1` values on 2025-05-23
reach **7010 m**, above the stated range. Either the stated range is wrong or the
field is not a direct height. This is unresolved and is flagged rather than
assumed.

## Auxiliary data (`~/clouds_data/Звенигород/`)

Present but not used by any current analysis:

- `meteo1/`, `meteo2/` — surface meteorology, 2023 and 2024.
- `mtp/` — microwave temperature profiler.
- `rvp/` — water-vapour radiometer (WVR_02, WVR_03).
- `scilometer/` — 165 files: the 46 DOL-2 files above, plus 117 in an older
  tab-separated format (time, three layers, quality, weather) covering
  2023-08…2023-10 and 2024-06…2024-10.

Nothing here overlaps the image sessions, which is why none of it is wired in.
