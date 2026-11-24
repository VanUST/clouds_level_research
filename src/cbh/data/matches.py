# PURPOSE: Dump matches in FULL-FRAME 1920 coordinates, each in its OWN camera's frame.
#          The matcher needs aligned images and a square context, so camera 1 is warped
#          into camera 2's frame by the calibration affine and both are cropped around
#          camera 2's principal point; afterwards every match is mapped back: camera 1's
#          point q = M^-1 (u, v) in camera-1 coordinates, camera 2's point (u, v) already in
#          its own. The radial mask is applied in each camera's own frame around its OWN
#          centre (mask.py), which is the point the v1 640 crop missed.
# INPUTS: a pair of frame paths; the calibration; a matcher from cbh.
# OUTPUTS: per-frame dict stamp, u1, v1, u2, v2, du, dv, conf.
# KEYWORDS: matches, full_frame, radial_mask, affine_inverse
from __future__ import annotations

import numpy as np

from .mask import CROP_PX, R_MASK_PX, camera_centres, mask


def _affine(calibration):
    a, b, tx = calibration.matrix_2x3[0]
    c, d, ty = calibration.matrix_2x3[1]
    return np.array([[a, b, tx], [c, d, ty]], float)


def preprocess(path1, path2, calibration, crop=CROP_PX):
    """Warp camera 1 into camera 2's frame and crop both around camera 2's centre."""
    import cv2
    M = _affine(calibration)
    c1, c2 = camera_centres(calibration)
    origin = np.round(c2 - crop / 2.0).astype(int)
    i1 = cv2.imread(str(path1), cv2.IMREAD_GRAYSCALE)
    i2 = cv2.imread(str(path2), cv2.IMREAD_GRAYSCALE)
    if i1 is None or i2 is None:
        return None, None, origin
    w1 = cv2.warpAffine(i1, M, dsize=(i1.shape[1], i1.shape[0]))
    x, y = int(origin[0]), int(origin[1])
    p1 = w1[y:y + crop, x:x + crop]
    p2 = i2[y:y + crop, x:x + crop]
    if p1.shape != (crop, crop) or p2.shape != (crop, crop):
        return None, None, origin
    return p1, p2, origin


def match_frame(matcher, path1, path2, calibration, r_max=R_MASK_PX, stamp=""):
    import cv2
    M = _affine(calibration)
    c1, c2 = camera_centres(calibration)
    p1, p2, origin = preprocess(path1, path2, calibration)
    if p1 is None:
        return {"error": "crop out of frame", "stamp": stamp}
    out = matcher(p1, p2, return_conf=True)
    a = np.asarray(out[0], float).reshape(-1, 2)
    b = np.asarray(out[1], float).reshape(-1, 2)
    conf = np.asarray(out[2], float).reshape(-1) if len(out) > 2 and out[2] is not None \
        else np.zeros(len(a))
    empty = {"stamp": stamp, "u1": np.zeros(0), "v1": np.zeros(0), "u2": np.zeros(0),
             "v2": np.zeros(0), "du": np.zeros(0), "dv": np.zeros(0), "conf": np.zeros(0)}
    if len(a) == 0 or len(a) != len(b):
        return empty
    # camera 2's point: crop coordinates -> full frame
    u2 = b[:, 0] + origin[0]; v2 = b[:, 1] + origin[1]
    # camera 1's point: crop coordinates (warped frame) -> full warped frame -> camera-1 frame
    Minv = cv2.invertAffineTransform(M)
    uw, vw = a[:, 0] + origin[0], a[:, 1] + origin[1]
    u1 = Minv[0, 0] * uw + Minv[0, 1] * vw + Minv[0, 2]
    v1 = Minv[1, 0] * uw + Minv[1, 1] * vw + Minv[1, 2]
    # The mask is applied in each camera's OWN frame (camera 1 at q, camera 2 at u2,v2) with
    # its own centre; the stored u1,v1 are the COMMON (camera-2) frame coordinates, so that
    # du = u1 - u2 is the disparity this frame defines, as in the v1 dumps.
    keep = mask(u1, v1, c1, r_max) & mask(u2, v2, c2, r_max)
    u1_out, v1_out = uw[keep], vw[keep]
    return {"stamp": stamp,
            "u1": u1_out, "v1": v1_out, "u2": u2[keep], "v2": v2[keep],
            "du": (u1_out - u2[keep]), "dv": (v1_out - v2[keep]), "conf": conf[keep]}
