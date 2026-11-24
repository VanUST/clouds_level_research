# W31 result — the site coordinates cannot be resolved from this imagery

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md). Reproduce:
`python experiments/w31/w31_coordinates.py`.

## Verdict

**NOT IDENTIFIABLE.** The solar azimuth curve is recovered cleanly (rms **0.55°** over 35 slots) and
a `(lat, lon, mount-offset)` fit converges to **(56.32 N, 35.20 E)** with a bootstrap CI of
[56.00, 56.57] × [34.47, 35.92]. But the answer is **not a property of the site** — it is a property
of the assumed principal point. A **±20 px** shift of the image centre moves the recovered latitude
by **3.5°** and the longitude by **5.4°**, with a fit that is *as good or better*; the measured
**±54 px** principal-point residual (paper §9) moves them by **6.5° / 11.9°**.

**Consequence for the review's claim.** Recovering the coordinates *"to within ~10 km"* from the
solar curve is **optimistic by one to two orders of magnitude**: even the nominal bootstrap gives
±0.3° latitude (≈33 km) and ±0.7° longitude (≈43 km) *before* any systematic, and the
principal-point uncertainty takes it to ±3.5° (≈390 km). The hardcoded pair (55.70, 36.80) lies
outside the nominal CI (56.00–56.57, 34.47–35.92) by 0.3° / 0.9°, which is **within the method's own
systematic floor** — so the pair is neither confirmed nor refuted by the imagery.

**The conflict therefore stands, and it is a metadata question, not an analysis one.**

## 1. What was measured

- **Prior-free detection.** The sun is found as the largest saturated component
  (`gray ≥ 250`, area ≥ 500 px, within 940 px of the frame centre) on 2025-05-22, one slot per
  20 min from 04:00 to 16:00 UTC, three frames medianed per slot: **35 usable slots**. No ephemeris
  position is used to find the sun, so the detection is not circular with the fit.
- **Azimuth fit.** `az_image(t) = sun_azimuth(t; lat, lon) − offset (mod 360)`, least squares on
  circular residuals. The fisheye is angle-preserving, so the image azimuth is the true azimuth up
  to the rig's mounting rotation.
- **Elevation route.** The shipped cubic `θ = (r/f)(1 + a(r/f)²)` is solved for the `a` each sample
  requires at the hardcoded coordinates.

## 2. The azimuth fit and its (in)stability

| centre shift | recovered lat | recovered lon | rms |
|---|---|---|---|
| none | 56.32 | 35.20 | 0.55° |
| +20, 0 | 54.55 | 32.71 | 0.64° |
| −20, 0 | 58.07 | 38.04 | 0.56° |
| 0, +20 | 54.65 | 37.53 | 0.65° |
| 0, −20 | 57.98 | 32.60 | **0.52°** |
| +54, 0 | 51.57 | 29.10 | 0.96° |
| 0, +54 | 51.84 | 40.97 | 0.93° |

The shift that fits **best** (0, −20, rms 0.52°) moves the site 1.7° north and 2.6° west of the
nominal answer. There is no residual-based way to choose between these solutions: the
principal-point uncertainty is not a nuisance here, it is the dominant term.

The fitted mount offset is **−44.24°**, within 1.5° of the stored `AZIMUTH_OFFSET = −45.7°`. That
agreement is *not* independent evidence: the stored offset was fitted with the coordinates held
fixed, so the two have absorbed each other's error.

## 3. The elevation route is unusable

The cubic coefficient the shipped model would need to reproduce the ephemeris zenith varies from
**−0.139 to +0.010** across the field — a spread of **0.15**, three times the pre-registered 0.05
threshold. No single `a` fits both the 640 crop (where `a = −0.30` was fitted, `r/f ≤ 0.55`) and
the full frame (`r/f` up to 1.33). The zenith-based inversion the review proposed therefore has no
valid camera model on this rig; it would need a full-field distortion calibration first.

## 4. What this means

- **The coordinates stay unresolved.** They must come from the instrument owner or the site
  records; no analysis of this archive can supply them, and ERA5 remains blocked on that.
- **A reusable measurement:** this is now the third quantity in the project whose value is set by
  the principal point rather than by the scene (with R-16's scale term and R-69's `dv` offset).
- **A correction to the review:** the "~10 km" precision is not achievable here, by one to two
  orders of magnitude, and the proposed method is degenerate with a calibration error the project
  has already measured at 54 px.

## 5. Limit

One clear day, one camera. A full-field distortion calibration (a star field, or the sun at many
elevations with an independent centre estimate) would change the verdict; with the shipped model
and an unknown principal point, it cannot.

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| experiment | [`w31_coordinates.py`](w31_coordinates.py) |
| result | [`w31_coordinates.json`](w31_coordinates.json) |
| figure | `docs/report/w31_coordinates.png` |
