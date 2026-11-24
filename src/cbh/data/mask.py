# PURPOSE: The v2 radial mask. Every match is kept only if it lies within R_MASK pixels of
#          ITS OWN camera's principal point: camera 2's centre is not assumed equal to
#          camera 1's, it is carried through the calibration affine (the same matrix that
#          relates the two frames). The mask replaces the v1 square 640 crop, whose corners
#          reach 452 px, i.e. 39.6 deg, where the radial terms of the field are largest and
#          the parallax smallest (docs/plan/v2-pipeline.md, layer 1).
# INPUTS: a Calibration record (cbh.config.calibration) and the sensor size.
# OUTPUTS: per-camera centres, radii and a boolean mask for a set of points.
# KEYWORDS: radial_mask, principal_point, calibration, layer_1
from __future__ import annotations

import numpy as np

R_MASK_PX = 300.0        # the working mask
R_CORE_PX = 150.0        # the narrow core, for comparisons with the reference
CROP_PX = 640            # the matcher's square context; a detail, not the model's geometry


def camera_centres(calibration, original_size=(1920, 1920)):
    """Camera 1's principal point is the sensor centre; camera 2's is that point carried
    through the affine, so the two centres differ by the calibration, not by assumption."""
    c1 = np.array([original_size[0] / 2.0, original_size[1] / 2.0], float)
    a, b, tx = calibration.matrix_2x3[0]
    c, d, ty = calibration.matrix_2x3[1]
    c2 = np.array([a * c1[0] + b * c1[1] + tx, c * c1[0] + d * c1[1] + ty], float)
    return c1, c2


def crop_origins(c1, c2, crop=CROP_PX):
    """Top-left corners of the square crops fed to the matcher, per camera."""
    o1 = np.round(c1 - crop / 2.0).astype(int)
    o2 = np.round(c2 - crop / 2.0).astype(int)
    return o1, o2


def radius(u, v, centre):
    return np.hypot(np.asarray(u, float) - centre[0], np.asarray(v, float) - centre[1])


def mask(u, v, centre, r_max=R_MASK_PX):
    """Keep a match only if it lies inside the radius around its own camera's centre."""
    return radius(u, v, centre) <= float(r_max)


def describe(calibration, original_size=(1920, 1920)):
    c1, c2 = camera_centres(calibration, original_size)
    return {"c1_px": [float(c1[0]), float(c1[1])], "c2_px": [float(c2[0]), float(c2[1])],
            "centre_gap_px": float(np.hypot(*(c2 - c1))),
            "r_mask_px": R_MASK_PX, "r_core_px": R_CORE_PX, "crop_px": CROP_PX}
