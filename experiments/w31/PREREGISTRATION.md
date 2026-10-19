# W31 pre-registration — resolving the site coordinates from the imagery

Written before any W31 code ran, per guardrail G2.

## 0. Why this is open, and what the claim is

`experiments/w1/sun_reference.py:38` hardcodes `SITE_LAT, SITE_LON = 55.70, 36.80` with a comment
that the solar ephemeris was *validated against* them. Three documents say no site coordinates
exist for the session (`docs/results/README.md:105`, `docs/plan/temporal-alignment.md:168,256-258`,
`docs/plan/research-workplan.md:681`). No code fits them; the ephemeris **assumes** them.

The second-round review proposes to resolve this by *"inverting that solar azimuth/zenith curve"*,
claiming the coordinates follow *"to within ~10 km"*, and to use them for an ERA5 wind profile.

## 1. Questions

**A.** Is the site recoverable from the clear-day imagery at all, and to what precision?
**B.** Is the hardcoded pair (55.70 N, 36.80 E) consistent with the imagery?
**C.** Is the proposed zenith/elevation route usable with the shipped camera model?

## 2. Data and design

**Data.** The clear day **2025-05-22**, one slot every 20 min from 04:00 to 16:00 UTC (37 slots,
3 frames each). The cloudy day is not used: the sun must be visible.

**Sun detection, prior-free.** Connected components of `gray ≥ 250`, take the largest component with
area ≥ 500 px and centroid within 940 px of the frame centre, and median the three frames per slot.
No ephemeris position is used to find it, so the detection is not circular with the fit.

**A. Azimuth inversion.** Fit `(lat, lon, offset)` to the measured *image* azimuth,
`az_image(t) = sun_azimuth(t; lat, lon) − offset (mod 360)`, by least squares on circular
residuals (the fisheye is angle-preserving, so the image azimuth is the true azimuth up to the
rig's mounting rotation). Bootstrap over slots for a 95 % CI. This is exactly the inversion the
review proposes, minus the elevation.

**C. Elevation model check.** For each sample, solve the shipped model
`θ = (r/f)(1 + a(r/f)²)` for the `a` that reproduces the ephemeris zenith at the hardcoded
coordinates, and report its spread and the model's monotonicity limit `r/f = 1/√(3|a|)`.

## 3. Pre-committed reading rules

- **CONFIRMED** — (55.70, 36.80) lies inside the bootstrap 95 % CI **and** the recovered latitude
  moves by **< 1°** under a ±20 px principal-point shift.
- **REFUTED** — the pair lies outside the CI **and** the fit is stable to < 1° under that shift.
- **NOT IDENTIFIABLE** — a ±20 px principal-point shift moves the recovered latitude by **≥ 1°**,
  i.e. the principal-point uncertainty dominates the signal. Then the imagery cannot resolve the
  coordinates and the provenance conflict must be settled externally.
- The elevation route is **UNUSABLE** if the model is non-monotonic over the observed radius range
  (`r/f > 1/√(3|a|)` for the fitted `a`) or if the required `a` varies by more than 0.05 across the
  samples.

The ±20 px figure is chosen because the shipped affine carries a **54.34 px** residual at the
principal point (paper §9), so 20 px is a *conservative* fraction of a measured uncertainty, not an
arbitrary perturbation.

## 4. What would falsify each claim

| claim | falsifier |
|---|---|
| the coordinates are recoverable | a plausible principal-point shift moves the answer by degrees |
| 55.70/36.80 is right | the pair falls outside a stable CI |
| the zenith curve gives ~10 km | the required distortion term is not constant across the field |
| the detection is unbiased | the recovered azimuth is sensitive to the blob threshold |

## 5. Constraints

G1 (the ceilometer is not used at all); G3 (the sample grid, the detection rule, the fit, the
perturbation size and the thresholds are fixed here); the ephemeris is the NOAA routine already in
`experiments/w1/sun_reference.py`, unmodified.

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w31/PREREGISTRATION.md` |
| experiment | `experiments/w31/w31_coordinates.py` |
| result | `experiments/w31/w31_coordinates.json` |
| figure | `docs/report/w31_coordinates.png` |
