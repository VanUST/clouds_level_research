# PURPOSE: The v2 radial mask. Every match is kept only if it lies within R_MASK pixels of
#          ITS OWN camera's principal point: camera 2's centre is not assumed equal to camera 1's,
#          it is carried through the calibration affine (the same matrix that relates the two
#          frames). The mask replaces the v1 square 640 crop, whose corners reach 452 px, i.e.
#          39.6 deg, where the radial terms of the field are largest and the parallax smallest
#          (docs/plan/v2-pipeline.md, layer 1). The centres, the radii and the predicate are the
#          conventions of cbh.conventions; this module only applies them to points.
# INPUTS: a Calibration record (cbh.config.calibration) and the sensor size.
# OUTPUTS: per-camera centres, radii and a boolean mask for a set of points, and MASK_VERSION,
#          the mask rule as a value a consumer can check against the record of the crop it reads.
# KEYWORDS: radial_mask, principal_point, calibration, layer_1
from __future__ import annotations

import numpy as np

from cbh.conventions import (  # noqa: F401  (re-exported: the names consumers already import)
    CROP_PX,
    R_CORE_PX,
    R_MASK_PX,
    camera_centres,
    crop_origin,
    keep,
    radius,
)


# The mask as a value: the rule and the radius that decide what enters the sample, in one string.
# It changes when the rule or the radius changes, and the frame-transform record
# (cbh.data.transform) carries it, so matches selected by another mask cannot be read as this
# mask's matches. Neither the crop nor the matcher's context enters it: CROP_PX is a detail of the
# matcher, not of the selection.
MASK_VERSION = "cbh.mask/radial-own-centre/1:r_mask_px=%g" % R_MASK_PX


def mask(u, v, centre, r_max=R_MASK_PX):
    """Keep a match only if it lies inside the radius around its own camera's centre."""
    return keep(u, v, centre, r_max)


def describe(calibration, original_size=(1920, 1920)):
    c1, c2 = camera_centres(calibration, original_size)
    return {"c1_px": [float(c1[0]), float(c1[1])], "c2_px": [float(c2[0]), float(c2[1])],
            "centre_gap_px": float(np.hypot(*(c2 - c1))),
            "r_mask_px": R_MASK_PX, "r_core_px": R_CORE_PX, "crop_px": CROP_PX}
