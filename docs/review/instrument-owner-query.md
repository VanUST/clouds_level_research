# Query to the instrument owner — site coordinates

**Status:** ready to send · **Blocks:** ERA5 reanalysis, the Dolgoprudny sounding, and any
independent check on cloud motion or layer identity (`docs/review/supervisor-proposals-2026-10-16.md` §4)

## Why this is being asked

`experiments/w1/sun_reference.py:38` hardcodes `SITE_LAT, SITE_LON = 55.70, 36.80`, with a comment
that the ephemeris was *validated against* them. Three documents state that **no site coordinates
exist** for the session (`docs/results/README.md:105`, `docs/plan/temporal-alignment.md:168,256-258`,
`docs/plan/research-workplan.md:681`). No code fits them, so the pair is assumed, not measured.

W31 tested whether the imagery can settle it (`experiments/w31/`). It cannot: a prior-free solar
azimuth fit returns (56.32 N, 35.20 E) at 0.55° rms, but a **±20 px** shift of the principal point
moves that by **3.5° latitude and 5.4° longitude** with a *better* fit, and the measured 54 px
principal-point residual moves it by 6.5°/11.9°. The elevation route is unusable because the cubic
coefficient the shipped model needs varies by 0.15 across the field. **The answer is set by the
principal point, not by the site**, so it has to come from metadata.

---

## Draft message

**Subject:** Metadata query — site coordinates for the 2025-05-23 cloud-base-height session

> Hello,
>
> We are finalising the statistical boundary of the 2025-05-23 stereo cloud-base-height session,
> and we need one piece of metadata to complete the atmospheric context.
>
> Our solar-ephemeris validation script currently assumes the site is at **55.70 N, 36.80 E**.
> Our internal notes say no formal site survey was available for this session, so we cannot tell
> whether that pair is a surveyed position or a regional approximation. We tried to recover it
> from the imagery itself and could not: the solar-azimuth fit is degenerate with the camera's
> principal-point offset — a ±20 px change in the principal point moves the recovered coordinates
> by more than 3° while *improving* the fit — so the imagery cannot resolve the site.
>
> Could you confirm:
>
> 1. Are 55.70 N, 36.80 E the exact surveyed coordinates of the stereo rig (and/or the DOL-2
>    ceilometer), or are they regional approximations?
> 2. If they are approximations, is a more precise position available for the 2025 deployment, and
>    what is its provenance (survey, GPS, map)?
>
> We will not use the answer to tune the estimator — the ceilometer never enters an estimate
> (guardrail G1). The coordinates are needed only as an independent covariate, for comparing cloud
> motion against ERA5 and radiosonde winds.
>
> Thank you.

---

## What to do with the answer

| answer | consequence |
|---|---|
| surveyed position, with provenance | record it in `configs/` as versioned data, retire the hardcoded constant, and unblock ERA5 (Pivot 1's independent wind check) |
| regional approximation | record that it is an approximation; do **not** use it for wind comparison, and drop the ERA5 plan until a survey exists |
| no answer | the paper's statement stands: the coordinates are unknown for this session, and any level comparison carries an unquantified geolocation term |
