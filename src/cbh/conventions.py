# PURPOSE: One home for the four conventions the v2 pipeline shares, so that each has one owner
#          and a caller cannot silently invent a second one:
#
#          (1) CROP ORIGIN. A square crop is taken around a NAMED camera's principal point in
#              that camera's own frame: origin = round(centre - crop/2), in whole pixels.
#              The pipeline crops around CAMERA 2 (origin 694, 645 for the 2025-05-22 record,
#              because camera 2's centre is carried through the affine). The v1 archive cropped
#              around the sensor centre, i.e. camera 1 (origin 640, 640). Both are named here;
#              the difference is c2 - c1, and it is invisible to du because a shift of the origin
#              moves u1 and u2 together.
#          (2) MATRIX DIRECTION. The calibration's matrix_2x3 (and the homogeneous 3x3 form)
#              maps CAMERA-1 image coordinates into CAMERA-2 image coordinates — the frame the
#              dumps are stored in. affine() returns it in that direction; inverse_affine(),
#              to_camera1() and to_camera2() are the only places the direction is applied.
#          (3) UNITS AND DISPARITY SIGN. Pixels everywhere in the dump frame, carried by the
#              suffixes _px, _m, _s, _deg; the model's heights are metres and its angles degrees.
#              du = DU_SIGN * (u_camera2_frame - u_camera2_own): camera 1's point minus camera
#              2's point, both in camera 2's frame and pixels, positive when the far point lies
#              to the right of the near one. dv has the same sign convention on the v axis, and
#              Z_AXIS_SIGN carries the optical axis of the projection (z forward, +1).
#          (4) SELECTION RULE. A match is kept only if it lies within R_MASK_PX of ITS OWN
#              camera's principal point, measured in that camera's own frame (camera 1 at
#              M^-1 (u, v), camera 2 at (u, v)); R_CORE_PX narrows the same rule for reference
#              comparisons, and CROP_PX is the matcher's square context, not a model parameter.
# INPUTS: a Calibration record (cbh.config.calibration) and/or a principal point in pixels.
# OUTPUTS: the constants above, the affine in either direction, the crop origin and the
#          selection predicate.
# KEYWORDS: conventions, crop_origin, affine_direction, units, disparity_sign, selection
from __future__ import annotations

import numpy as np

SENSOR_PX = 1920            # the sensor's square size, px
CROP_PX = 640               # the matcher's square context; a detail, not the model's geometry
R_MASK_PX = 300.0           # the working radial mask, px
R_CORE_PX = 150.0           # the narrow core, for comparisons with the reference, px
DU_SIGN = 1.0               # du = camera-1 point minus camera-2 point, in camera 2's frame
Z_AXIS_SIGN = 1.0           # the projection's optical axis: z forward

MATRIX_FROM = "camera1"     # the calibration affine's source frame
MATRIX_TO = "camera2"       # ... and its destination frame (the dump frame)
MATRIX_DIRECTION = MATRIX_FROM + "->" + MATRIX_TO

UNITS = {"_px": "pixels", "_m": "metres", "_s": "seconds", "_deg": "degrees"}


def sensor_centre(size=SENSOR_PX):
    """Camera 1's principal point: the centre of the sensor, its own frame."""
    return np.array([size / 2.0, size / 2.0], float)


def camera_centres(calibration, original_size=(SENSOR_PX, SENSOR_PX)):
    """Each camera's own principal point. Camera 1's is the sensor centre; camera 2's is that
    point carried through the affine — so the two differ by the calibration, not by assumption."""
    c1 = np.array([original_size[0] / 2.0, original_size[1] / 2.0], float)
    c2 = _apply(affine(calibration), c1.reshape(1, 2))[0]
    return c1, c2


def affine(calibration):
    """The calibration's 2x3 affine, in its declared direction: camera 1 -> camera 2."""
    return affine_from_rows(calibration.matrix_2x3)


def affine_from_rows(rows):
    """The 2x3 affine from its rows, in its declared direction: camera 1 -> camera 2."""
    (a, b, tx), (c, d, ty) = rows
    return np.array([[a, b, tx], [c, d, ty]], float)


def inverse_affine(matrix):
    """The reverse map, camera 2 -> camera 1; the only place the inverse is formed."""
    import cv2
    return cv2.invertAffineTransform(np.asarray(matrix, float))


def _apply(matrix, points):
    points = np.asarray(points, float).reshape(-1, 2)
    return np.stack([matrix[0, 0] * points[:, 0] + matrix[0, 1] * points[:, 1] + matrix[0, 2],
                     matrix[1, 0] * points[:, 0] + matrix[1, 1] * points[:, 1] + matrix[1, 2]],
                    axis=1)


def to_camera2(points, matrix):
    """Camera-1 image coordinates -> camera-2 image coordinates (the dump frame)."""
    return _apply(np.asarray(matrix, float), points)


def to_camera1(points, matrix):
    """Camera-2 image coordinates -> camera-1 image coordinates; matrix is camera-1 -> camera-2."""
    return _apply(inverse_affine(matrix), points)


def crop_origin(centre, crop=CROP_PX):
    """Top-left corner of the square crop taken around that centre, in the same frame."""
    centre = np.asarray(centre, float)
    return np.round(centre - crop / 2.0).astype(int)


def disparity(u_camera2_frame, u_camera2_own):
    """du in pixels and in the declared sign: camera 1's point minus camera 2's point."""
    return DU_SIGN * (np.asarray(u_camera2_frame, float) - np.asarray(u_camera2_own, float))


def radius(u, v, centre):
    """Distance from a principal point, px, in that camera's own frame."""
    return np.hypot(np.asarray(u, float) - centre[0], np.asarray(v, float) - centre[1])


def keep(u, v, centre, r_max=R_MASK_PX):
    """The selection rule: keep a match only inside r_max of its own camera's centre."""
    return radius(u, v, centre) <= float(r_max)