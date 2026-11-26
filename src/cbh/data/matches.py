# PURPOSE: Dump matches in the frame the dumps actually use: CAMERA 2's image frame — the frame
#          the calibration affine maps camera 1 into — in full-frame 1920 pixels.
#          The matcher needs aligned images and a square context, so camera 1 is warped into
#          camera 2's frame by the affine M (camera 1 -> camera 2, cbh.conventions) and BOTH
#          frames are cropped at ONE origin: the square taken around camera 2's principal point,
#          round(c2 - crop/2) = (694, 645) for the 2025-05-22 calibration record.
#          The origin is NOT recomputed here any more: prepare() builds the frame-transform record
#          (cbh.data.transform), which carries the two source frames, the direction of M, M itself,
#          the actual crop origin and size, and the mask version; the point lifting below reads the
#          origin from that record, and the record travels on with the matches.
#          Afterwards the crop coordinates are lifted by that same origin: camera 2's stored point
#          is (u2, v2) = b + origin, and camera 1's stored point is (u1, v1) = a + origin, i.e.
#          camera 1's point IN CAMERA 2'S FRAME. They are NOT camera-1-native coordinates:
#          q = M^-1 (u1, v1) is computed here only to apply the radial mask in each camera's own
#          frame, and is not stored.
#          du = u1 - u2 = uw - u2 is therefore this frame's own disparity in pixels, with the
#          sign of cbh.conventions (camera 1's point minus camera 2's point); a change of the
#          crop origin moves u1 and u2 together and cancels from du — which is why the archive's
#          640 crop (taken around camera 1's centre) differs from this origin by c2 - c1 without
#          showing up in du.
# INPUTS: a pair of frame paths; the calibration; a matcher from cbh.
# OUTPUTS: per-frame dict stamp, u1, v1, u2, v2, du, dv, conf — all pixels, camera 2's frame —
#          and transform, the frame-transform record that produced them.
# KEYWORDS: matches, full_frame, camera2_frame, radial_mask, affine_inverse, frame_transform
from __future__ import annotations

import numpy as np

from cbh.conventions import disparity, to_camera1
from cbh.data.transform import build as build_transform, lift

from .mask import CROP_PX, R_MASK_PX, camera_centres, mask


def prepare(path1, path2, calibration, crop=CROP_PX):
    """Warp camera 1 into camera 2's frame, crop both at ONE origin around camera 2's centre, and
    return the crop together with the record of what that crop was. The origin is computed once,
    by cbh.data.transform.build, and the warp uses the matrix the record carries."""
    import cv2
    record = build_transform(path1, path2, calibration, crop)
    x, y = record.crop_origin
    i1 = cv2.imread(str(path1), cv2.IMREAD_GRAYSCALE)
    i2 = cv2.imread(str(path2), cv2.IMREAD_GRAYSCALE)
    if i1 is None or i2 is None:
        return None, None, record
    w1 = cv2.warpAffine(i1, record.matrix_2x3(), dsize=(i1.shape[1], i1.shape[0]))
    p1 = w1[y:y + crop, x:x + crop]
    p2 = i2[y:y + crop, x:x + crop]
    if p1.shape != (crop, crop) or p2.shape != (crop, crop):
        return None, None, record
    return p1, p2, record


def preprocess(path1, path2, calibration, crop=CROP_PX):
    """The same preparation, returning the crop origin as a pair: the callers of step 2 and the
    fixed calculation in tools/ read that triple. The record is what travels on with the data."""
    p1, p2, record = prepare(path1, path2, calibration, crop)
    return p1, p2, record.crop_origin


def match_frame(matcher, path1, path2, calibration, r_max=R_MASK_PX, stamp=""):
    c1, c2 = camera_centres(calibration)
    p1, p2, record = prepare(path1, path2, calibration)
    if p1 is None:
        return {"error": "crop out of frame", "stamp": stamp, "transform": record}
    out = matcher(p1, p2, return_conf=True)
    a = np.asarray(out[0], float).reshape(-1, 2)
    b = np.asarray(out[1], float).reshape(-1, 2)
    conf = np.asarray(out[2], float).reshape(-1) if len(out) > 2 and out[2] is not None \
        else np.zeros(len(a))
    empty = {"stamp": stamp, "transform": record,
             "u1": np.zeros(0), "v1": np.zeros(0), "u2": np.zeros(0),
             "v2": np.zeros(0), "du": np.zeros(0), "dv": np.zeros(0), "conf": np.zeros(0)}
    if len(a) == 0 or len(a) != len(b):
        return empty
    # both points lifted to the SAME full frame by the record's own origin: camera 2's point and
    # camera 1's point, the latter stored in camera 2's frame (M^-1 is applied only for the mask)
    ab = lift(b, record)
    uwv = lift(a, record)
    u2, v2 = ab[:, 0], ab[:, 1]
    uw, vw = uwv[:, 0], uwv[:, 1]
    q = to_camera1(np.stack([uw, vw], axis=1), record.matrix_2x3())
    u1, v1 = q[:, 0], q[:, 1]
    # The mask is applied in each camera's OWN frame (camera 1 at q, camera 2 at u2,v2) with
    # its own centre; the stored u1,v1 are the COMMON (camera-2) frame coordinates, so that
    # du = u1 - u2 is the disparity this frame defines, as in the v1 dumps.
    keep = mask(u1, v1, c1, r_max) & mask(u2, v2, c2, r_max)
    u1_out, v1_out = uw[keep], vw[keep]
    return {"stamp": stamp, "transform": record,
            "u1": u1_out, "v1": v1_out, "u2": u2[keep], "v2": v2[keep],
            "du": disparity(u1_out, u2[keep]), "dv": disparity(v1_out, v2[keep]),
            "conf": conf[keep]}
