# PURPOSE: The camera parameters of the rig, read once from the calibration and held in
#          one object. Every geometry module takes its numbers from here, so the coordinate
#          systems cannot drift: camera 1 at the world origin looking up, camera 2 displaced
#          by -B along the world y axis and its sensor rotated by the calibration affine's own
#          angle (89.919 deg, not 90) plus any roll applied at match time. The direction of the
#          affine (camera 1 -> camera 2) and the derivation of both principal points are the
#          conventions of cbh.conventions; this object only carries them.
# INPUTS: archive/v1/configs/calib/<id>.json (the frozen affine and its principal points).
# OUTPUTS: CameraParams dataclass.
# KEYWORDS: geometry, params, calibration, fisheye
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

F_PX = 654.0          # measured focal constant, px/rad (calibration registry)
A_DIST = -0.30        # measured cubic distortion: theta_d = theta (1 + a theta^2)
B_M = 45.0            # baseline along world +Y
ORIG = 1920


@dataclass(frozen=True)
class CameraParams:
    f_px: float
    k: tuple            # fisheye coefficients (k1..k4); k1 = a, the rest zero
    c1: tuple           # camera 1 principal point, its own frame
    c2: tuple           # camera 2 principal point, its own frame
    b_m: float
    roll_deg: float
    affine: tuple       # 2x3, camera 1 -> camera 2 image frame (the dump's u1 frame)

    def matrix(self):
        """The 2x3 affine in its declared direction: camera 1 -> camera 2."""
        from cbh.conventions import affine_from_rows
        return affine_from_rows(self.affine)

    def inverse_matrix(self):
        """The reverse map, camera 2 -> camera 1."""
        from cbh.conventions import inverse_affine
        return inverse_affine(self.matrix())


def load(calib_dir, calib_id="2025-05-22_affine_old", f_px=F_PX, a=A_DIST, b_m=B_M,
         roll_deg=0.0):
    """Read the calibration record and derive each camera's own principal point."""
    from pathlib import Path
    from cbh.config.calibration import load_calibration
    from cbh.conventions import camera_centres
    calib = load_calibration(Path(calib_dir), calib_id)
    m = calib.matrix_2x3
    c1, c2 = camera_centres(calib, (ORIG, ORIG))
    return CameraParams(f_px=float(f_px), k=(float(a), 0.0, 0.0, 0.0),
                        c1=(float(c1[0]), float(c1[1])), c2=(float(c2[0]), float(c2[1])),
                        b_m=float(b_m), roll_deg=float(roll_deg),
                        affine=(tuple(m[0]), tuple(m[1])))
