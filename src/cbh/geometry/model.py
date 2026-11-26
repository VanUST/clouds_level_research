# PURPOSE: The forward model du(u, v; H) of one plane at height H, in the SAME frame the
#          dumps use: (u, v) are camera-2 frame coordinates (the frame the calibration affine
#          maps camera 1 into; the dump's u1 is centred near 1014, not 960). The projection
#          is cv2.fisheye with the equidistant model theta_d = theta (1 + k1 theta^2 + ...);
#          no hand-rolled projection is used.
#          The direction of the affine (camera 1 -> camera 2) and the sign of du are declared
#          once in cbh.conventions; this module only applies them: M^-1 when a dump coordinate
#          is taken back to camera 1 (warped_to_camera1), M when camera-1 coordinates are put
#          into the dump frame (camera1_to_warped), and M's own angle as the sensor rotation in
#          project_camera2.
# INPUTS: H (m), match coordinates from a dump, CameraParams.
# OUTPUTS: predicted du (px) at those coordinates, with cbh.conventions.DU_SIGN.
# KEYWORDS: geometry, forward_model, fisheye, plane, coordinate_frame
from __future__ import annotations

import math

import numpy as np
import cv2

from cbh.conventions import DU_SIGN, Z_AXIS_SIGN, disparity, inverse_affine  # noqa: F401,E402  (re-exported)
from cbh.data.transform import require  # noqa: E402


def _K(params):
    return np.array([[params.f_px, 0.0, params.c1[0]],
                     [0.0, params.f_px, params.c1[1]],
                     [0.0, 0.0, 1.0]], float)


def _K2(params):
    return np.array([[params.f_px, 0.0, params.c2[0]],
                     [0.0, params.f_px, params.c2[1]],
                     [0.0, 0.0, 1.0]], float)


def _D(params):
    return np.array(params.k, float).reshape(4, 1)


def warped_to_camera1(u, v, params, transform=None):
    """Dump coordinates -> camera-1 pixel coordinates (inverse affine). With a frame-transform
    record present the matrix comes from the record, after the record has been checked: a record of
    another version or direction is a refusal, not a reason to use the calibration's matrix."""
    if transform is not None:
        Minv = inverse_affine(require(transform).matrix_2x3())
    else:
        Minv = params.inverse_matrix()
    u = np.asarray(u, float); v = np.asarray(v, float)
    q = np.stack([Minv[0, 0] * u + Minv[0, 1] * v + Minv[0, 2],
                  Minv[1, 0] * u + Minv[1, 1] * v + Minv[1, 2]], axis=1)
    return q


def camera1_to_warped(q, params):
    M = params.matrix()
    q = np.asarray(q, float)
    return np.stack([M[0, 0] * q[:, 0] + M[0, 1] * q[:, 1] + M[0, 2],
                     M[1, 0] * q[:, 0] + M[1, 1] * q[:, 1] + M[1, 2]], axis=1)


def world_point(u, v, H, params, transform=None):
    """Camera-1 pixel -> world point on the plane at height H (camera 1 at the origin,
    looking up, so the plane is z = H). Rays are freed of distortion by cv2.fisheye.
    transform is the frame-transform record the coordinates came from (cbh.data.transform); when
    it is given, its own matrix is applied and a record this consumer cannot read raises
    TransformMismatch. None means the coordinates are declared to sit in the dump frame already —
    the npz dumps of the 23-day series, prepared before the record existed — and there is no crop
    origin to apply, so nothing is guessed."""
    q = warped_to_camera1(u, v, params, transform)
    pts = q.reshape(-1, 1, 2).astype(np.float64)
    norm = cv2.fisheye.undistortPoints(pts, _K(params), _D(params))  # tan(theta) * dir
    x, y = norm[:, 0, 0], norm[:, 0, 1]
    P = np.stack([H * x, H * y, np.full_like(x, float(H))], axis=1)
    return P


def project_camera2(P, params, origin=(0.0, None, 0.0)):
    """World points -> camera-2 pixels through cv2.fisheye, with camera 2's own centre and its
    sensor frame taken from the calibration affine: the affine maps camera 1's image (the world
    frame here) into camera 2's, so its rotation IS the sensor mount, measured at 89.919 deg and
    not rounded to 90. A nonzero roll_deg is the extra image roll applied when the dump was
    matched. The v1 config declares such a roll (1.5 deg) but the cached multiday dumps fit
    best at 0: their RMS grows from 1.4 to 4.3 px at +-1.5 deg (experiments/v2/roll_fix.json)."""
    oy = -params.b_m if origin[1] is None else origin[1]
    d = np.asarray(P, float) - np.array([origin[0], oy, origin[2]], float)
    M = params.matrix()
    ang = math.atan2(M[1, 0], M[0, 0]) + math.radians(params.roll_deg)
    c, s = math.cos(ang), math.sin(ang)          # world -> camera-2 sensor frame
    dx = c * d[:, 0] - s * d[:, 1]
    dy = s * d[:, 0] + c * d[:, 1]
    dz = d[:, 2]
    # cv2.fisheye.projectPoints expects z forward; our world points sit above the plane, so
    # the camera's optical axis is +z and the depth is dz.
    pts = np.stack([dx, dy, dz], axis=1).reshape(-1, 1, 3).astype(np.float64)
    proj, _ = cv2.fisheye.projectPoints(pts, np.zeros(3), np.zeros(3), _K2(params), _D(params))
    return proj.reshape(-1, 2)


def du_model(u, v, H, params, transform=None):
    """Predicted disparity in the dump frame: camera 1's warped coordinate minus camera 2's."""
    P = world_point(u, v, H, params, transform)
    p2 = project_camera2(P, params)
    return disparity(u, p2[:, 0])
