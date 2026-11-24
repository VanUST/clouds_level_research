# W22 pre-registration — is the disparity estimate biased by cloud coverage?

Written before any W22 code ran, per guardrail G2.

## 0. What W21 left

The bulk inversion is a **near-rigid +1.6 px (≈ +14 %) displacement of the entire disparity
distribution** (W21: shift function +1.4 to +1.9 px across the mid-quantiles, shape component
0.204 px RMS). Every previously tested candidate is excluded — spatial sampling (≤ 4.5 %), the
tail (W19/W20), estimator artefacts (W18), texture/colour/LRC/slant-path/magnitude (W14–W17),
per-pair affine (R-1).

The surviving hypothesis is a **scene-dependent matcher bias**: RoMa's disparity estimate carries
an offset whose size depends on the scene's texture character (dense overcast vs sparse broken
cloud), moving every quantile together.

## 1. Question

At a **fixed, known cloud height**, does the recovered disparity shift when only the cloud's
**coverage** changes?

Holding the height fixed is what makes this a **bias measurement** rather than a mechanism
imitation: any change in the recovered `du` at constant `H` is matcher error by construction.
This re-aims the withdrawn W16 volumetric renderer at the right physical variable — coverage, not
slant path.

## 2. Design

- **Renderer:** the validated [`w7_renderer.py`](../w7/w7_renderer.py); `validate()` must pass
  before anything is measured.
- **Height:** fixed at `H = 2400 m` (primary, the observed bulk's neighbourhood), with `H = 2000`
  and `H = 3500 m` as secondary.
- **Texture:** `cloud_texture(1024, 90.0, seed=3)`, `tex_extent_m = 4000`, as in W8.
- **Coverage sweep:** `c ∈ {1.0, 0.75, 0.5, 0.25, 0.10}`. A blobby mask (a 20×20 low-frequency
  field upsampled to 640², thresholded at the quantile giving fraction `c`) is applied
  **identically to both cropped views**; the masked-out region is set to each image's own mean, so
  no texture remains there. The height is untouched, so the ground-truth disparity inside the mask
  is unchanged across the sweep.
- **Matcher:** `create_matcher("roma", {"grid_stride": 8, "certainty_threshold": 0.0}, "cuda")` —
  the shipped configuration, and the same call W8 used.
- **Ground truth:** `gt_disparity(H, roll_deg=0.0)`, cropped identically.

### 2.1 Metrics

Per `(H, c)`: the recovered `du = k1[:,0] − k0[:,0]`, restricted to matches whose camera-1
coordinates fall **inside the mask** (the cloud population);

- `bias` = median(du_recovered) − median(gt at the same matched points);
- `du_median` = median recovered `du`;
- `iqr` = the recovered IQR;
- `n_matched`.

All reported with the same-crop `n` so a shrinking match count is visible.

## 3. Pre-committed reading rules

- **coverage-dependent bias** if `|bias(0.25) − bias(1.0)| ≥ 0.5 px` at fixed `H`, in a consistent
  direction across the secondary heights;
- **no coverage bias** if `|bias(c) − bias(1.0)| < 0.25 px` for every `c`;
- otherwise **mixed**, reported as the profile.

Calibration against the observation: the observed regime shift is **+1.785 px**, so a
coverage-dependent bias of ≥ 0.5 px is materially relevant; a bias below 0.25 px is not.

## 4. What would falsify each claim

| claim | falsifier |
|---|---|
| the disparity estimate is coverage-biased | `bias(c)` is flat across the sweep |
| coverage bias can explain the inversion | `\|bias(0.25) − bias(1.0)\|` ≪ 1.785 px |
| the renderer reproduces the instrument | `validate()` fails |

## 5. Constraints and known limits

- G1/G3 as usual; no ceilometer is involved.
- **Limit, stated before running:** the renderer's cloud texture is **procedural**. A bias that
  depends on *real* texture statistics could be invisible here. This test can therefore confirm a
  coverage bias but cannot fully exclude one; a null is weaker evidence than a positive.
- The identically-applied mask is an approximation of true occlusion (valid because the disparity
  (~13 px) is small against patch sizes (≫ 13 px)); it is stated as such.

## Artefacts

| item | file |
|---|---|
| pre-registration | `experiments/w22/PREREGISTRATION.md` |
| experiment | `experiments/w22/w22_coverage_bias.py` |
| result | `experiments/w22/w22_coverage_bias.json` |
| figure | `docs/report/w22_coverage_bias.png` |
