# Independent cloud-base height measurements

**Status:** Evidence design only. No owner was contacted and no new field data were collected.

The 2025 DOL-2 height slots cannot, by themselves, identify the physical cloud base seen by the stereo cameras. A recovered survey could establish whether the views intersect. It cannot establish that both observed the same lowest surface. The [archive protocol](cbh-archive-benchmark-protocol.md) keeps these questions separate.

## Ask for the original campaign records

Request the following files for the 2025 deployment, with UTC validity dates, instrument serial numbers, and any changes to mounts or firmware. Accept an explicit “not recorded” instead of filling a gap from the height comparison.

| Original record | What it can establish |
|---|---|
| Survey of both camera apertures and the DOL-2 aperture; coordinate reference system, vertical datum, uncertainty, and beam azimuth, tilt and divergence | Stereo scale, common height origin, and the part of the beam visible to both cameras. The configured 45 m stereo baseline is not the DOL-2 offset. The map estimate of 500–900 m at 141.2° is not a survey. |
| Per-camera lens calibration and pose files; calibration images or observations, residuals and uncertainty, camera/lens IDs, and mounting history. Ask whether the records behind `matrix_2025-05-22.npy` survive and to which sessions they apply. | An independent bound on absolute scale and ray directions. The saved [affine record](../../archive/v1/configs/calib/2025-05-22_affine_old.json) does not verify applicability or preserve the source observations. |
| Exposure start, duration and readout convention for both cameras; trigger, GPS/PPS or clock-offset logs; DOL-2 shot aggregation, report timestamp meaning, integration windows and processing latency | A bound on relative camera exposure times and on overlap with the actual DOL-2 acquisition. Filename UTC and a ±7.5 s report join are not these bounds. |
| DOL-2 configuration, calibration or hard-target checks, log-field definitions, raw range-resolved returns if retained, detection flags and algorithm/version mapping a return to H1 or H2 | Reference range bias and uncertainty, detection limits, and which return produced the reported height. Full profiles help resolve a lower layer or a reporting switch; they do not by themselves identify the stereo texture. |
| Any concurrent independent profiles, radar or lidar scans, or time-linked observations that identify the lowest base in the stereo footprint and the DOL-2 column | Labels for shared base, not shared, or unknown. Label without the stereo height or residual. Record visibility of the lowest layer, provenance and disagreements. |

The [DOL-2 specification excerpt](../data/ceilometer-gt-audit.md#L22-L39) states a 10–3000 m range, 7.5 m resolution and 15 s update. It gives a permissible error of ±(5 + 0.05H) m above 100 m: ±80 m at 1.5 km and ±155 m at 3 km. These are manufacturer limits, not field measurements or 95% intervals. A range check against a surveyed target tests ranging, not the cloud detector or the assignment to a layer.

## Set the independent error budget before scoring

Near zenith the small-angle approximation is `d ≈ fB/H`. With the nominal `f=654 px/rad`, `B=45 m`, disparity is 19.62 px at 1.5 km and 9.81 px at 3 km. A coherent 1 px error along the disparity direction changes height by about 76 m and 306 m respectively, to first order. These are sensitivities, not measured errors. Use exact calibrated rays for off-axis estimates.

For illustration, allocating **2% of height to disparity error alone** allows about 0.39 px at 1.5 km and 0.20 px at 3 km, equivalent to 0.034° and 0.017° of relative pointing error near zenith. These are not instrument acceptance targets. Focal scale, baseline, principal point, pointing, matching and the vertical datum have their own terms. Fit both cameras on independent targets and check residuals on withheld targets over the usable field. Do not divide shared projection errors by the number of matches. Use the joint uncertainty, including cross-correlations or explicit conservative bounds, not a sum of nominal claims from different campaigns.

For inter-camera timing, at a horizontal cloud speed `v` and time skew `Δt`, motion along the baseline alone can create a relative disparity error of about `vΔt/B`. For example, 10 m/s and 0.10 s give 1 m of motion, or about 2.2% near zenith. For camera-to-profiler timing, bound `vΔt` plus both acquisition windows against the measured common support and beam footprint. Use an independent motion bound or abstain. Do not select a lag using height agreement.

## Pilot if the original records are absent

1. **Calibrate without cloud heights.** Survey all apertures and define a common vertical datum. Collect star observations on both camera mounts or use another independently surveyed angular target. Obtain the observation times and site location needed by the target model. Estimate each camera's intrinsics and pose, and test stability on independent observations over the usable field. Timestamp exposures and profiler acquisitions on a shared clock, and measure offsets and integration windows. A new calibration tests the current rig; it does not establish unchanged 2025 calibration.
2. **Validate local stereo first.** Place one range-profiling ceilometer in a surveyed part of the stereo overlap. Leave the DOL-2 in place. Check the profiler's range, pointing and near-field limits. Retain time-resolved profiles, processed returns, raw exposures, and configuration. A short session checks acquisition and labeling; sample distinct weather regimes on multiple days before claiming general CBH accuracy. Include single and multiple layers, texture holes, and observations with no detection. Do not turn a missed detection into an independently known clear column unless the profile has the needed sensitivity.
3. **Adjudicate before opening the stereo heights.** Use profiles, independent image views where available, and surveyed beam projections to label both-view support, the lowest return and whether the stereo observation represents that same surface. Reviewers record provenance and uncertainty, and return `unknown` when a plausible lower layer is occluded, the time/pose envelope crosses a support gap, or the two plausible returns cannot be distinguished. Retain unknown and negative cases in the association denominators. Compare height only at aligned, independently labeled shared bases, in one vertical datum.
4. **Test attribution to the existing DOL-2 separately.** Agreement with the in-overlap profiler validates the stereo estimate at that sampled patch only. It does not prove that a difference at the distant DOL-2 is an instrument error or a reporting switch. For that claim, obtain concurrent DOL-2 profiles with traceable return assignment and evidence connecting the sampled patches. If necessary, measure both columns with another profiler or a scanning instrument. Disagreement across the two sites is a spatial observation, not a calibration target.

Freeze geometry, timing, labels and control rules before comparing residuals. Report the number of independent days and describe any sparse strata instead of treating adjacent frames as independent. Use the science objective and the observed uncertainty budget to decide whether additional days or instruments are needed.

## What the rig and the site look like

Two photographs came with the campaign material (received 2026-11-26). They are orientation,
not survey data, and neither replaces a row of the table above.

![Sensor head on a plate bolted to the walkway railing](figures/dol2_sensor_mount.jpg)

*figures/dol2_sensor_mount.jpg* — a sensor head on a mounting plate bolted to the railing of
the observatory walkway, forest and horizon behind it. What it shows: the head sits on a
clamped plate, not on a surveyed pillar, and the surroundings are inside the field around
the beam. What it does not show: an instrument identity, serial number, azimuth, tilt,
height above the ground, or aperture position. The image is untitled and the instrument is
not identified in it; if this is the DOL-2 head, its mounting is exactly what the aperture
survey must measure.

![Google Earth view of the Zvenigorod site](figures/site_zvenigorod_googleearth.jpg)

*figures/site_zvenigorod_googleearth.jpg* — a Google Earth view of the site (imagery date
2021-10-19) with markers on the observatory buildings. What it shows: the two buildings and
the forest belt around them, enough to orient a site visit. What it does not show: the
coordinates of either camera aperture or of the DOL-2 aperture, so it does not turn the
500-900 m at 141.2° map estimate into a survey either. It is a third-party image reproduced
for orientation only.

## References

- [Beekmans et al. (2016)](https://doi.org/10.5194/acp-16-14231-2016): fisheye stereo orientation with stars, surveyed positions, and validation with independent remote instruments.
- [Crispel and Roberts (2018)](https://doi.org/10.5194/amt-11-593-2018): calibrated all-sky stereo and comparison for cloudy scenes with one and multiple layers.
- [Blum et al. (2021)](https://doi.org/10.5194/amt-14-5199-2021): ceilometer comparison across camera pairs; baseline and height affect performance. None of these studies supplies an accuracy bound for this rig.
