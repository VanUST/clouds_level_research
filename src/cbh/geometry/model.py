# PURPOSE: The forward model du(u, v; H) of one plane at height H, in the SAME frame the
#          dumps use: (u, v) are warped-frame coordinates (camera 2's image frame after the
#          calibration affine; the dump's u1 is centred near 1014, not 960). The projection
#          is cv2.fisheye with the equidistant model theta_d = theta (1 + k1 theta^2 + ...);
#          no hand-rolled projection is used.
# INPUTS: H (m), match coordinates from a dump, CameraParams.
# OUTPUTS: predicted du (px) at those coordinates.
# KEYWORDS: geometry, forward_model, fisheye, plane, coordinate_frame
from __future__ import annotations

import math

import numpy as np
import cv2

Z_AXIS_SIGN = 1.0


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


def warped_to_camera1(u, v, params):
    """Dump coordinates -> camera-1 pixel coordinates (inverse affine)."""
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


def world_point(u, v, H, params):
    """Camera-1 pixel -> world point on the plane at height H (camera 1 at the origin,
    looking up, so the plane is z = H). Rays are freed of distortion by cv2.fisheye."""
    q = warped_to_camera1(u, v, params)
    pts = q.reshape(-1, 1, 2).astype(np.float64)
    norm = cv2.fisheye.undistortPoints(pts, _K(params), _D(params))  # tan(theta) * dir
    x, y = norm[:, 0, 0], norm[:, 0, 1]
    P = np.stack([H * x, H * y, np.full_like(x, float(H))], axis=1)
    return P


def project_camera2(P, params, origin=(0.0, None, 0.0)):
    """World points -> camera-2 pixels through cv2.fisheye, with camera 2's own centre and
    its sensor rotated by pi/2 + roll relative to the world (the calibration affine's
    rotation is what encodes that)."""
    oy = -params.b_m if origin[1] is None else origin[1]
    d = np.asarray(P, float) - np.array([origin[0], oy, origin[2]], float)
    ang = math.pi / 2.0 + math.radians(params.roll_deg)
    c, s = math.cos(ang), math.sin(ang)          # world -> camera-2 sensor frame
    dx = c * d[:, 0] - s * d[:, 1]
    dy = s * d[:, 0] + c * d[:, 1]
    dz = d[:, 2]
    # cv2.fisheye.projectPoints expects z forward; our world points sit above the plane, so
    # the camera's optical axis is +z and the depth is dz.
    pts = np.stack([dx, dy, dz], axis=1).reshape(-1, 1, 3).astype(np.float64)
    proj, _ = cv2.fisheye.projectPoints(pts, np.zeros(3), np.zeros(3), _K2(params), _D(params))
    return proj.reshape(-1, 2)


def du_model(u, v, H, params):
    """Predicted disparity in the dump frame: du = u_warped - u_camera2."""
    P = world_point(u, v, H, params)
    p2 = project_camera2(P, params)
    u = np.asarray(u, float)
    return u - p2[:, 0]
