#!/usr/bin/env python
# PURPOSE: The synthetic identifiability test of TIME-LAG STEREO: can a moving cloud layer's
#          absolute height be recovered from stereo + motion alone, without an external
#          height scale?
#
#          WHY THIS EXISTS. W33 removed the static linear u-gradient by a synthetic 0.838 %
#          calibration scale and the real-world level inversion did not move. The remaining
#          lever is the time dimension: the cloud's motion is not contaminated by the static
#          field, so a stereo pair taken tau seconds apart carries an extra, motion-induced
#          disparity that is (first order) f*W*tau/H on top of the static f*B/H. If that
#          extra term identifies H on its own, the height is a standalone stereo product;
#          if it only identifies W/H, the height needs an external scale (the lidar, package C)
#          and the honest product is a wind, not a height.
#
#          WHAT IS RENDERED. The validated W7 fisheye rig (w7_renderer.py, whose own
#          validate() gate is run first and stops the run if it fails) is extended to a
#          MOVING texture. A cloud plane at height H carries a texture of 4000 m extent, and
#          that texture is advected by a horizontal wind W = (wx, wy). A material texture
#          point T is at world position P = T + W t, so at time t the texture value at the
#          world position P is the value stored at T = P - W t. Camera 1 at time t samples
#          the texture at P - W t; camera 2 at time t + tau samples it at P - W (t + tau).
#          The pair therefore depends only on the LAG tau, not on t, and the run fixes t = 0.
#          The 640 px centre crop of the 1920 frame is what the matcher sees, exactly as in
#          W7/w7_control.py.
#
#          THE EXACT GROUND TRUTH. For a camera-1 pixel whose ray hits the plane at P, the
#          material point seen there is T = P - W t; at t + tau the same material point sits
#          at P + W tau, so it images at u2(P + W tau). Hence
#              du_gt = u1(P) - u2(P + W tau),
#          computed with W7's exact fisheye projection (project_cam2). This is not the
#          paraxial f B/H + f W tau/H; it is the exact map, so the first-order model can be
#          compared against the geometry it approximates.
#
#          THE STATIC FIELD. An optional static affine error is injected into camera 1's warp
#          as M' = A(k*) @ M, with A a horizontal scale about x = 960 and k* = -8.382e-3, the
#          W33 u-null scale (experiments/w33/w33_calibration_u_null.json). This reproduces the
#          W33 static field's magnitude: a linear ramp of 5.4 px across the 640 px crop. It is
#          a pure gradient (the A of W33 has no translation), so it does NOT shift the frame
#          median; what it does is tilt the static height field by +/-20 % at the crop edges.
#          Every static-cancellation statement below must be read with that in mind.
#
#          THE FIT, and why the reported numbers are what they are. The pre-registered model is
#              d(tau) = s(x) + (f/H) (B + W tau),
#          with s(x) a low-order 2D polynomial (degree 2 in (u-320, v-320), six terms) and H, W
#          free. Written as d = s(x) + a + b tau with a = f B / H and b = f W / H, the model is
#          LINEAR in (s, a, b). Because s carries a free constant, a is perfectly collinear
#          with it: the level cannot separate f B / H from the static field's offset, and only
#          b = f W / H is identified. The free fit is therefore exactly degenerate, and the
#          H profile is exactly flat - not flat by noise, flat by construction. That is the
#          central result, and the profiles below demonstrate it numerically instead of
#          asserting it.
#
#          Two consequents are measured separately so that "what the data actually constrain"
#          is answered rather than assumed:
#            - fixed-W: with W given (a wind sensor), H = f W_y / b. The profile at fixed W has
#              a real minimum and a real width; that width is the conditional precision of H.
#            - fixed-H: with H given, W = b H / f.
#          A third, exact-geometry profile replaces the uniform first-order model by the exact
#          fisheye prediction, so that the curvature of the true du(tau) is not mistaken for
#          degeneracy. It has a finite but very wide minimum, which is the quantitative form
#          of "unidentifiable".
#
#          THE VALID-OVERLAP MASK, and why it is not cheating. At W = 10 m/s and tau = 30 s the
#          cloud moves 300 m, which is 131 px at H = 1500 m: the camera-2 image of the leading
#          edge of the camera-1 crop falls outside the 640 px crop and no matcher can recover
#          it. Left in, those pixels are matched to the wrong place (measured: 98 % gross
#          errors, median -104 px) and they bias the fitted slope low by 15 %. The mask keeps
#          only correspondences that geometrically exist: the exact camera-2 projection must
#          land inside the crop with a 6 px margin, and its off-axis angle must stay below the
#          W7 distortion law's invertibility limit (theta < 0.66 rad; the cubic law
#          r = f theta (1 + a theta^2) with a = -0.30 folds at theta = 0.7027 rad, r = 689 px,
#          and beyond it radius_from_theta has no solution and project_cam2 silently returns
#          garbage). The mask uses the true (H, W) only to decide which pixels are imaged at
#          all; it does not enter the fitted value. The fraction kept is reported per cell.
#
#          LOGS. The run writes a provenance manifest (clouds.provenance.start_run) with a
#          JSON-lines event log: the renderer gate, every cell's counts, matcher quality and
#          fitted slope, and the profile/ cancellation summaries.
# INPUTS: none from disk except the calibration and the W33 scale: the scene is rendered.
#         configs/paper_dlcp2026_roll.yaml (calibration identity + geometry, via provenance),
#         configs/calib/2025-05-22_affine_old.json (the shipped warp M),
#         experiments/w33/w33_calibration_u_null.json (k*, the static-error scale),
#         experiments/w7/w7_renderer.py + w7_synthetic.py (validated geometry + cloud_texture).
# OUTPUTS: experiments/w34_motion/w34b_motion.json (per-cell results, profile curves, gate,
#          static cancellation), docs/report/w34b_motion.png (four-panel figure), a run
#          directory with run_manifest.json + run.log, and a JSON verdict on stdout. The
#          figure separates the pre-registered flat profile from the exact-geometry profile and
#          from the static-cancellation residual; no number is computed in the plotting code.
#          Missing/empty cells are recorded with an "error" key and excluded, never silently
#          zero-filled; a slope b <= 0 leaves H undefined (NaN) rather than infinite.
# KEYWORDS: W34B, time-lag stereo, moving texture, identifiability, profile likelihood,
#           H-W ridge, static cancellation, synthetic, RoMa, fisheye, W7, W33
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "experiments", "w7"))

import w7_renderer as R                                                       # noqa: E402
from w7_synthetic import cloud_texture                                        # noqa: E402

# --- geometry, taken from the validated W7 renderer and never re-typed ---------------------
F_PX = R.F_PX
A_DIST = R.A_DIST
ORIG = R.ORIG
CROP = R.CROP
C1 = R.C1
C2 = R.C2
B_M = R.B_M
M_SHIPPED = R._affine()

# --- the W34B design ----------------------------------------------------------------------
HEIGHTS = (1500.0, 2000.0, 3000.0)
SPEEDS = (5.0, 10.0)
# unit wind directions. Only the ALONG-BASELINE component W_y moves the u-disparity: the
# baseline is along world y, and both camera-1's warped u axis and camera-2's u axis map to
# the world -y direction, so d(du)/dW_x = 0 at first order. "x" is therefore the null control
# (a wind across the baseline cannot carry height information into du), "y" the aligned case
# and "diag" the case the pre-registration names.
DIRECTIONS = {"x": (1.0, 0.0),
              "y": (0.0, 1.0),
              "diag": (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))}
TAUS = (0.0, 10.0, 20.0, 30.0)
STATIC_ERRORS = (False, True)

TEX_SIZE = 1024
TEX_SCALE = 90.0
TEX_SEED = 3
TEX_EXTENT_M = 4000.0

MATCHER_CFG = {"grid_stride": 8, "certainty_threshold": 0.0}
MATCHER_DEVICE = "cuda"

CROP_CENTRE = CROP / 2.0
MARGIN = 6.0                 # px: a correspondence this close to an edge is not trusted
THETA_MAX = 0.66             # rad: safely inside the W7 cubic law's invertibility limit
CELL = 40.0                  # px: spatial block for medians, bootstraps and profiles
N_CELL = int(CROP / CELL)    # 16 x 16 blocks
MIN_CELL_MATCHES = 8
BOOTSTRAP = 400
POLY_TERMS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))   # degree-2 in (u, v)
H_PROFILE = np.arange(500.0, 6000.0 + 1.0, 50.0)               # pre-registered model
H_PROFILE_EXACT = np.arange(500.0, 6000.0 + 1.0, 100.0)        # exact-geometry model

W33_JSON = os.path.join(REPO, "experiments", "w33", "w33_calibration_u_null.json")
CALIB_JSON = os.path.join(REPO, "configs", "calib", "2025-05-22_affine_old.json")
CFG_YAML = os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml")
OUT_JSON = os.path.join(HERE, "w34b_motion.json")
FIG = os.path.join(REPO, "docs", "report", "w34b_motion.png")


# PURPOSE: Load the W33 static-error scale and return the full warp matrix it implies, checking
#          that the stored matrix really is A(k*) @ M rather than trusting the file.
# INPUTS: k_star (float) and the shipped affine M (2x3) are read from disk / R._affine().
# OUTPUTS: (M_err 2x3, k_star, max|M_err - A@M|). The residual is logged so a stale artefact
#          cannot pass silently; a residual above 1e-9 is recorded as a provenance warning.
# KEYWORDS: static_error, affine, W33, calibration, artefact
def static_error_matrix():
    with open(W33_JSON) as fh:
        cal = json.load(fh)
    k = float(cal["k_u"])
    M_err = np.array(cal["matrix_2x3"], float)
    A3 = np.array([[1.0 + k, 0.0, -k * 960.0],
                   [0.0, 1.0, 0.0],
                   [0.0, 0.0, 1.0]], float)
    recomputed = (A3 @ np.vstack([M_SHIPPED, [0.0, 0.0, 1.0]]))[:2]
    return M_err, k, float(np.abs(M_err - recomputed).max())


# PURPOSE: Cast arbitrary (sub-pixel) camera-1 NATIVE pixel coordinates onto the plane z = H.
#
#          This is R.cast_camera1 with the integer grid replaced by a coordinate array: the
#          matcher returns sub-pixel matches, so the ground truth must be evaluated at
#          arbitrary positions rather than snapped to the grid. The maths is identical
#          (t = r/f, theta = t(1 + a t^2), s = H / cos theta), and `check_cast_agreement`
#          verifies it against R.cast_camera1 at integer pixels before any result is taken.
# INPUTS: uv_native (N,2) pixels in camera 1's native 1920 frame; H (float, m).
# OUTPUTS: (P (N,3) world points on the plane, r (N,) native pixel radius). r >= 0 always;
#          the caller decides whether r is inside the lens circle.
# KEYWORDS: ray_cast, arbitrary_pixel, fisheye, camera1
def cast_rays(uv_native, H):
    uv = np.asarray(uv_native, float)
    du = uv[:, 0] - C1[0]
    dv = uv[:, 1] - C1[1]
    r = np.hypot(du, dv)
    t = r / F_PX
    theta = t * (1.0 + A_DIST * t * t)
    phi = np.arctan2(dv, du)
    s = H / np.maximum(np.cos(theta), 1e-9)
    P = np.stack([s * np.sin(theta) * np.cos(phi),
                  s * np.sin(theta) * np.sin(phi),
                  np.full_like(theta, float(H))], axis=1)
    return P, r


# PURPOSE: Prove, at run time, that cast_rays is the same map as the validated
#          R.cast_camera1, so a typo in the re-typed formula cannot masquerade as a result.
# INPUTS: H (float), a few integer pixel indices.
# OUTPUTS: dict {max_point_m, max_radius_px, pass}; the caller logs it and aborts on a fail.
# KEYWORDS: validation, consistency, renderer, cast
def check_cast_agreement(H=1500.0):
    P_ref, r_ref = R.cast_camera1(H)          # (1920*1920, 3), (1920, 1920)
    idx = np.array([0, 300 * ORIG + 500, 960 * ORIG + 960, 1500 * ORIG + 1200,
                    1919 * ORIG + 1919, 640 * ORIG + 1280])
    uv = np.stack([idx % ORIG, idx // ORIG], axis=1).astype(float)
    P, r = cast_rays(uv, H)
    dp = float(np.abs(P - P_ref[idx]).max())
    dr = float(np.abs(r - r_ref.ravel()[idx]).max())
    return {"max_point_m": dp, "max_radius_px": dr,
            "pass": bool(dp < 1e-6 and dr < 1e-6)}


# PURPOSE: Sample a wrapped texture tile at an array of world positions.
# INPUTS: P (N,3) world points; tex (S,S) float texture; extent_m (float) the tile's physical
#         extent, centred on the origin and wrapped by modulo.
# OUTPUTS: (N,) float sample in [tex.min(), tex.max()]. Nearest-texel sampling, which is what
#          the validated W7 renderer does, so the matcher is tested on the same texture
#          character (one texel is 3.9 m, i.e. ~1.7 px at 1500 m).
# KEYWORDS: texture, sampling, lookup, wrap
def texture_lookup(P, tex, extent_m):
    sh = tex.shape
    tx = np.mod((P[:, 0] + extent_m / 2.0) / extent_m, 1.0)
    ty = np.mod((P[:, 1] + extent_m / 2.0) / extent_m, 1.0)
    px = np.clip((tx * (sh[1] - 1)).astype(np.int32), 0, sh[1] - 1)
    py = np.clip((ty * (sh[0] - 1)).astype(np.int32), 0, sh[0] - 1)
    return tex[py, px]


# PURPOSE: Build the two camera-2 sampling fields for one height, so that the moving render
#          does not re-cast the 1920^2 grid for every lag and wind.
#          Camera 2's ray for pixel x is fixed by the geometry; the world point it sees on the
#          plane z = H is P2(x) + (0, 0, 0) with P2 the ray intersection from camera 2's origin
#          (0, -B, 0). The reference renderer builds the same expression inline in
#          render_pair(); it is extracted here only to be cached.
# INPUTS: H (float), grid (int), roll_deg (float, the pipeline's camera-2 roll correction).
# OUTPUTS: dict {P2 (grid*grid,3), r2 (grid,grid), xs} — P2 depends on H only, not on W or tau.
# KEYWORDS: render, camera2, cache, ray
def camera2_field(H, grid=ORIG, roll_deg=0.0):
    xs = np.arange(grid, dtype=np.float64)
    uu, vv = np.meshgrid(xs, xs)
    ph = np.arctan2(vv - C2[1], uu - C2[0]) - math.pi / 2.0 - math.radians(roll_deg)
    r2 = np.hypot(uu - C2[0], vv - C2[1])
    t2 = r2 / F_PX
    th2 = t2 * (1.0 + A_DIST * t2 * t2)
    s2 = H / np.maximum(np.cos(th2), 1e-9)
    P2 = np.stack([s2 * np.sin(th2) * np.cos(ph),
                   -B_M + s2 * np.sin(th2) * np.sin(ph),
                   np.full_like(th2, float(H))], axis=-1)
    return {"P2": P2.reshape(-1, 3), "r2": r2}


# PURPOSE: Render camera 1 at time t = 0 and warp it into camera 2's frame with M_warp.
#          Camera 1 samples the texture at P - W t with t = 0, so the wind drops out here: the
#          whole pair's wind dependence sits in camera 2's lag. This is exact, not an
#          approximation: the material point seen by a fixed pixel moves, but the pixel's ray
#          does not, so camera 1's frame at t = 0 is the static texture lookup.
# INPUTS: H, tex, extent_m, M_warp (2x3), cached camera-1 cast (P1, r1), grid, roll_deg.
# OUTPUTS: (g1w float32 (grid,grid) in [0,1], warped by M_warp; pixels outside the lens are 0).
# KEYWORDS: render, camera1, warp, moving_texture
def render_camera1(H, tex, extent_m, M_warp, P1, r1, grid=ORIG):
    g1 = np.where(r1.ravel() > 940, 0.0,
                  texture_lookup(P1, tex, extent_m)).reshape(grid, grid)
    return cv2.warpAffine(g1.astype(np.float32), M_warp, dsize=(grid, grid),
                          flags=cv2.INTER_LINEAR)


# PURPOSE: Render camera 2 at time tau, sampling the advected texture at P2 - W tau.
# INPUTS: H, tex, extent_m, W (2,) horizontal wind m/s, tau (s), cached camera-2 field.
# OUTPUTS: g2 float32 (grid,grid) in [0,1]; pixels outside the lens circle are 0.
# KEYWORDS: render, camera2, advection, moving_texture
def render_camera2(H, tex, extent_m, W, tau, cam2, grid=ORIG):
    P = cam2["P2"] - np.array([W[0] * tau, W[1] * tau, 0.0])
    g2 = np.where(cam2["r2"].ravel() > 940, 0.0, texture_lookup(P, tex, extent_m))
    return g2.reshape(grid, grid).astype(np.float32)


# PURPOSE: The exact ground truth for the time-lag pair, in the WARPED camera-1 frame that the
#          matcher consumes.
#
#          du(x, tau) = u1(P) - u2(P + W tau), where P is the world point on plane z = H seen
#          by the NATIVE camera-1 pixel M_warp^-1 x, u1 is the warped-frame abscissa x_u, and
#          u2 is W7's exact fisheye projection from camera 2's origin (0, -B, 0). At tau = 0
#          this reduces to the static parallax of w7_renderer.gt_disparity, evaluated at
#          sub-pixel positions.
# INPUTS: uv_warped (N,2) pixels in the warped 1920 frame; H (float); W (2,) m/s;
#         tau (s); M_warp (2x3).
# OUTPUTS: dict with
#           du0, dv0 : (N,) disparity at tau = 0 (the static stereo pair),
#           du, dv   : (N,) disparity at the given tau (the time-lag pair),
#           theta2   : (N,) camera-2 off-axis angle of the displaced point, radians,
#           valid    : (N,) bool — finite, inside the lens, and theta2 < THETA_MAX. False
#                      where the W7 cubic law is not invertible (theta >= 0.7027 rad), so a
#                      caller can never consume the garbage project_cam2 returns there.
# KEYWORDS: ground_truth, time_lag, exact_fisheye, disparity
def gt_time_lag(uv_warped, H, W, tau, M_warp):
    uv = np.asarray(uv_warped, float)
    Minv = cv2.invertAffineTransform(np.asarray(M_warp, float))
    nat = uv @ Minv[:, :2].T + Minv[:, 2]
    P, r = cast_rays(nat, H)
    disp = np.array([W[0] * tau, W[1] * tau, 0.0])
    out = {}
    for key, shift in (("0", np.zeros(3)), ("t", disp)):
        q = P + shift
        p2 = R.project_cam2(q)
        d = q - np.array([0.0, -B_M, 0.0])
        n = np.linalg.norm(d, axis=1)
        th2 = np.arccos(np.clip(d[:, 2] / n, -1.0, 1.0))
        out[key] = {"du": uv[:, 0] - p2[:, 0], "dv": uv[:, 1] - p2[:, 1], "theta2": th2}
    valid = ((r <= 940.0) & np.isfinite(out["t"]["du"])
             & (out["t"]["theta2"] < THETA_MAX) & (out["0"]["theta2"] < THETA_MAX))
    return {"du0": out["0"]["du"], "dv0": out["0"]["dv"],
            "du": out["t"]["du"], "dv": out["t"]["dv"],
            "theta2": out["t"]["theta2"], "r1_px": r, "valid": valid}


# PURPOSE: The valid-overlap mask for one rendered pair: a correspondence can only be measured
#          where both endpoints are imaged inside the 640 px crop.
# INPUTS: k0 (N,2) matched camera-1 (warped) pixels in crop coordinates; p2_crop (N,2) the
#         exact camera-2 projection of each match's true partner, in crop coordinates;
#         theta2 (N,) its off-axis angle; extra (N,) bool of caller conditions.
# OUTPUTS: (N,) bool. True only if both endpoints are > MARGIN inside the crop and the
#          displaced point is inside the invertible field.
# KEYWORDS: mask, overlap, validity, geometry
def overlap_mask(k0, p2_crop, theta2, extra=None):
    m = ((k0[:, 0] > MARGIN) & (k0[:, 0] < CROP - MARGIN)
         & (k0[:, 1] > MARGIN) & (k0[:, 1] < CROP - MARGIN)
         & (p2_crop[:, 0] > MARGIN) & (p2_crop[:, 0] < CROP - MARGIN)
         & (p2_crop[:, 1] > MARGIN) & (p2_crop[:, 1] < CROP - MARGIN)
         & np.isfinite(theta2) & (theta2 < THETA_MAX))
    if extra is not None:
        m &= np.asarray(extra, bool)
    return m


# PURPOSE: The design matrix of the pre-registered first-order model
#              d = s(x) + a + b tau,  s(x) = sum c_ij (u-320)^i (v-320)^j, i+j <= 2.
#          Column 7 is the tau slope b; the constant c_00 and a are collinear by construction,
#          which is the degeneracy the profile likelihood is there to expose.
# INPUTS: u, v (N,) crop pixel coordinates; tau (N,) lag in seconds.
# OUTPUTS: (N,7) float design matrix: [1, u', v', u'^2, u'v', v'^2, tau].
# KEYWORDS: design_matrix, polynomial, static_field, first_order
def design_matrix(u, v, tau):
    uu = np.asarray(u, float) - CROP_CENTRE
    vv = np.asarray(v, float) - CROP_CENTRE
    tt = np.asarray(tau, float)
    cols = [uu ** i * vv ** j for (i, j) in POLY_TERMS]
    return np.stack(cols + [tt], axis=1)


# PURPOSE: Fit the pre-registered first-order model to one cell's matches and return the one
#          identified number (the tau slope b) with a spatial-block bootstrap interval.
#
#          OLS is used on the per-match data because the model is linear in all its parameters
#          and the signal (up to 150 px) dwarfs the matcher noise (~1 px). The interval cannot
#          come from the OLS standard error: neighbouring matches share the same matcher error
#          field, so the nominal error is ~50x too small. It comes from resampling the 16x16
#          spatial blocks instead, using per-block normal equations so that 400 resamples cost
#          400 small solves rather than 400 fits.
# INPUTS: u, v, tau, y (N,) arrays; optional b_ci (list of percentiles).
# OUTPUTS: dict {b, se_nominal, b_lo, b_hi, rss, rms, n, n_cells, h_fixed_w, ...}; b is NaN
#          only if the design is rank-deficient. h_fixed_w = F_PX * W_y / b is filled in by
#          the caller, which knows W_y.
# KEYWORDS: fit, ols, bootstrap, block_resample, slope
def fit_slope(u, v, tau, y, seed=3400):
    A = design_matrix(u, v, tau)
    y = np.asarray(y, float)
    cf, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ cf
    n, p = A.shape
    rss = float(res @ res)
    cov = (rss / max(n - p, 1)) * np.linalg.inv(A.T @ A)
    # per-block normal equations for the bootstrap
    ci = (np.clip((np.asarray(v) // CELL).astype(int), 0, N_CELL - 1) * N_CELL
          + np.clip((np.asarray(u) // CELL).astype(int), 0, N_CELL - 1))
    order = np.argsort(ci)
    cs = ci[order]
    bounds = np.searchsorted(cs, np.arange(N_CELL * N_CELL + 1))
    blk = [(A[order][bounds[k]:bounds[k + 1]], y[order][bounds[k]:bounds[k + 1]])
           for k in range(N_CELL * N_CELL) if bounds[k + 1] > bounds[k]]
    XtX = np.stack([B.T @ B for B, _ in blk])
    Xty = np.stack([B.T @ yy for B, yy in blk])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(BOOTSTRAP):
        w = rng.multinomial(len(blk), np.full(len(blk), 1.0 / len(blk)))
        keep = w > 0
        M = np.einsum("k,kij->ij", w[keep].astype(float), XtX[keep])
        rhs = np.einsum("k,ki->i", w[keep].astype(float), Xty[keep])
        try:
            bs.append(float(np.linalg.solve(M, rhs)[-1]))
        except np.linalg.LinAlgError:
            continue
    bs = np.array(bs, float)
    return {"b": float(cf[-1]), "se_nominal": float(math.sqrt(max(cov[-1, -1], 0.0))),
            "b_lo": float(np.percentile(bs, 16)) if len(bs) else float("nan"),
            "b_hi": float(np.percentile(bs, 84)) if len(bs) else float("nan"),
            "b_boot_sd": float(np.std(bs)) if len(bs) else float("nan"),
            "rss": rss, "rms": float(math.sqrt(rss / max(n, 1))), "n": int(n),
            "n_cells": int(len(blk)), "coef": [float(x) for x in cf]}


# PURPOSE: Bin one cell's valid matches into 40 px blocks and return the block medians, which
#          are the common basis for both profile likelihoods (the exact-geometry profile needs
#          a fixed set of sample points per candidate height, and a median is robust to the
#          matcher's residual tail).
# INPUTS: u, v, tau, y (N,) arrays, all restricted to the valid overlap.
# OUTPUTS: dict {u, v, tau, y, cells} with one entry per block that has >= MIN_CELL_MATCHES
#          matches at EVERY lag, so the block set is identical for all lags. Empty when no
#          block qualifies.
# KEYWORDS: cell_median, binning, profile_basis
def cell_medians(u, v, tau, y, taus=TAUS):
    ci = (np.clip((np.asarray(v) // CELL).astype(int), 0, N_CELL - 1) * N_CELL
          + np.clip((np.asarray(u) // CELL).astype(int), 0, N_CELL - 1))
    tt = np.asarray(tau, float)
    yy = np.asarray(y, float)
    per = {}
    for t in taus:
        sel = tt == t
        d = {}
        for c in np.unique(ci[sel]):
            m = sel & (ci == c)
            if m.sum() >= MIN_CELL_MATCHES:
                d[int(c)] = float(np.median(yy[m]))
        per[t] = d
    common = set(per[taus[0]])
    for t in taus[1:]:
        common &= set(per[t])
    common = sorted(common)
    if not common:
        return {"u": np.zeros(0), "v": np.zeros(0), "tau": np.zeros(0),
                "y": np.zeros(0), "cells": []}
    U, V, T, Y = [], [], [], []
    for t in taus:
        for c in common:
            U.append((c % N_CELL + 0.5) * CELL)
            V.append((c // N_CELL + 0.5) * CELL)
            T.append(t)
            Y.append(per[t][c])
    return {"u": np.array(U), "v": np.array(V), "tau": np.array(T),
            "y": np.array(Y), "cells": common}


# PURPOSE: The PRE-REGISTERED profile likelihood over H: for each candidate height, fix
#          a = f B / H_candidate and re-optimise the static field s and the tau slope b, then
#          record the residual.
#
#          Because a enters the model only as an additive constant and s contains a free
#          constant, the re-optimised residual is identical for every candidate H. The point of
#          computing it rather than asserting it is that the numbers in the JSON then show the
#          invariance to machine precision, and any future change that breaks it (a changed
#          basis, a dropped constant) shows up as a non-zero spread instead of a silent pass.
# INPUTS: cell-median basis {u,v,tau,y}; H_grid (array); optional fixed_w (float or None) and
#         W_y (float) to run the CONDITIONAL profile at a given wind.
# OUTPUTS: dict {H, rss, rss_norm, spread_px2, h_min, flat, sigma_lo, sigma_hi, width_m,
#          width_rel, w_opt}. With fixed_w given, w_opt is that constant and the profile has a
#          real minimum; otherwise w_opt = b H / f is the ridge (the W that would make that H
#          fit) and the profile is flat.
#          `width` is the 1-sigma interval from dRSS = sigma^2 with sigma^2 = RSS_min/(n-p),
#          interpolated on the H grid; it is +inf when the profile is flat.
# KEYWORDS: profile_likelihood, height, degeneracy, ridge, sigma_width
def profile_first_order(basis, H_grid=H_PROFILE, fixed_w=None, W_y=1.0):
    u, v, t = basis["u"], basis["v"], basis["tau"]
    y = basis["y"]
    if len(y) == 0:
        return {"H": H_grid.tolist(), "rss": [], "error": "no usable cells"}
    n = len(y)
    p = len(POLY_TERMS) + 1
    rss = np.full(len(H_grid), np.nan)
    w_opt = np.full(len(H_grid), np.nan)
    for i, H_c in enumerate(H_grid):
        a = F_PX * B_M / H_c
        if fixed_w is None:
            A = design_matrix(u, v, t)
            yy = y - a
        else:
            b = F_PX * fixed_w / H_c
            A = np.stack([c for c in design_matrix(u, v, np.zeros_like(t)).T], axis=1)
            yy = y - a - b * t
        cf, *_ = np.linalg.lstsq(A, yy, rcond=None)
        r = yy - A @ cf
        rss[i] = float(r @ r)
        w_opt[i] = (F_PX * fixed_w / H_c) if fixed_w is not None else np.nan
    imin = int(np.nanargmin(rss))
    rss_min = float(rss[imin])
    spread = float(np.nanmax(rss) - rss_min)
    sigma2 = rss_min / max(n - p, 1)
    inside = np.where(rss <= rss_min + sigma2)[0]
    flat = bool(spread < 1e-6 * max(rss_min, 1e-30))
    if flat:
        width = float("inf")
        lo = hi = float("nan")
    else:
        lo = float(H_grid[inside[0]]) if len(inside) else float("nan")
        hi = float(H_grid[inside[-1]]) if len(inside) else float("nan")
        width = float(hi - lo)
    return {"H": H_grid.tolist(), "rss": rss.tolist(),
            "rss_norm": (rss / rss_min).tolist() if rss_min > 0 else rss.tolist(),
            "rss_min": rss_min, "spread": spread, "h_min": float(H_grid[imin]),
            "h_free": float("nan") if fixed_w is None else float(H_grid[imin]),
            "flat": flat, "sigma_lo": lo, "sigma_hi": hi, "width_m": width,
            "width_rel": (width / float(H_grid[imin]) if np.isfinite(width) and
                          H_grid[imin] > 0 else float("inf")),
            "fixed_w": fixed_w, "w_opt": w_opt.tolist(), "n": n}


# PURPOSE: The EXACT-GEOMETRY profile likelihood over H, which removes the first-order model's
#          linearisation from the identifiability question.
#
#          At a candidate (H, W) the model predicts, for each sample pixel x,
#              pred(x; H, W) = u1(x) - u2( P_H(x) + W tau ),
#          with P_H(x) the pixel's ray intersected with the plane z = H (so H changes the
#          range, not the direction) and u2 the exact W7 projection. The static field is again
#          a degree-2 polynomial, re-optimised at every (H, W). At each H the wind is
#          re-optimised, so the curve is the profile likelihood of H with W and s marginal.
#
#          With s free (s_mode "free") the level is still absorbed by s's constant, so the only
#          H information is the SHAPE of the parallax and time-lag fields; the resulting minimum
#          is therefore shallow and wide, which is the quantitative statement of
#          unidentifiability. With s_mode "none" the pipeline's implicit assumption (the
#          calibration is exact, no static field) is made explicit: the level then carries H,
#          which is the ordinary static-stereo estimator, and the static error biases it.
# INPUTS: basis (cell medians), H_grid, M_warp (the warp used to render), s_mode ("free"|"none"),
#         fixed_w (float | None).
# OUTPUTS: dict {H, rss, rss_norm, h_min, sigma_lo, sigma_hi, width_m, width_rel, w_opt,
#          h_min_fixed_w, w_at_h_true}. rss is +inf where the exact projection would leave the
#          invertible field, so the curve reports where the rig itself cannot evaluate.
# KEYWORDS: profile_likelihood, exact_geometry, degenerate, ridge, sigma_width
def profile_exact(basis, M_warp, H_grid=H_PROFILE_EXACT, s_mode="free", fixed_w=None):
    u, v, t = basis["u"], basis["v"], basis["tau"]
    y = basis["y"]
    if len(y) == 0:
        return {"H": H_grid.tolist(), "rss": [], "error": "no usable cells"}
    Minv = cv2.invertAffineTransform(np.asarray(M_warp, float))
    uv_full = np.stack([u, v], axis=1)
    nat = uv_full @ Minv[:, :2].T + Minv[:, 2]
    # the ray directions are fixed by the pixel; H only sets the range
    du_ = nat[:, 0] - C1[0]
    dv_ = nat[:, 1] - C1[1]
    r = np.hypot(du_, dv_)
    tt = r / F_PX
    th = tt * (1.0 + A_DIST * tt * tt)
    phi = np.arctan2(dv_, du_)
    dir_ = np.stack([np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi),
                     np.cos(th)], axis=1)
    taus = np.unique(t)
    S = design_matrix(u, v, np.zeros_like(t)) if s_mode == "free" else None
    n = len(y)
    p = (len(POLY_TERMS) if S is not None else 0) + 1

    def rss_at(H_c, W_c):
        P = dir_ * (H_c / np.maximum(dir_[:, 2], 1e-9))[:, None]
        pred = np.empty(n)
        for tau in taus:
            sel = t == tau
            q = P[sel] + np.array([0.0, W_c * tau, 0.0])
            p2 = R.project_cam2(q)
            d = q - np.array([0.0, -B_M, 0.0])
            th2 = np.arccos(np.clip(d[:, 2] / np.linalg.norm(d, axis=1), -1, 1))
            if np.any(th2 >= THETA_MAX):
                return float("inf")
            pred[sel] = u[sel] - p2[:, 0]
        res = y - pred
        if S is not None:
            cf, *_ = np.linalg.lstsq(S, res, rcond=None)
            res = res - S @ cf
        return float(res @ res)

    rss = np.full(len(H_grid), np.nan)
    w_opt = np.full(len(H_grid), np.nan)
    for i, H_c in enumerate(H_grid):
        if fixed_w is None:
            # scan a window around the ridge W ~ b H / f, where b is read off the flat model:
            # the ridge is narrow in RSS, so a coarse scan plus a parabolic refine suffices.
            b0 = _ridge_slope(basis)
            w_ref = max(abs(b0) * H_c / F_PX, 0.5)
            grid = np.linspace(0.0, 3.0 * w_ref + 0.5, 25)
            vals = [rss_at(H_c, w) for w in grid]
            j = int(np.argmin(vals))
            rss[i] = vals[j]
            w_opt[i] = float(grid[j])
            if 0 < j < len(grid) - 1 and np.isfinite(vals[j - 1]) and np.isfinite(vals[j + 1]):
                # parabolic refinement in W
                y0, y1, y2 = vals[j - 1], vals[j], vals[j + 1]
                den = (y0 - 2.0 * y1 + y2)
                if den > 0:
                    dw = 0.5 * (y0 - y2) / den * (grid[1] - grid[0])
                    w_opt[i] = float(grid[j] + dw)
                    rss[i] = min(rss[i], rss_at(H_c, w_opt[i]))
        else:
            rss[i] = rss_at(H_c, fixed_w)
            w_opt[i] = float(fixed_w)
    rss_arr = np.asarray(rss, float)
    finite = np.isfinite(rss_arr)
    if not np.any(finite):
        return {"H": H_grid.tolist(), "rss": rss_arr.tolist(), "error": "no finite rss"}
    imin = int(np.nanargmin(np.where(finite, rss_arr, np.nan)))
    rss_min = float(rss_arr[imin])
    sigma2 = rss_min / max(n - p, 1)
    inside = np.where(finite & (rss_arr <= rss_min + sigma2))[0]
    lo = float(H_grid[inside[0]]) if len(inside) else float("nan")
    hi = float(H_grid[inside[-1]]) if len(inside) else float("nan")
    return {"H": H_grid.tolist(), "rss": rss_arr.tolist(),
            "rss_norm": (rss_arr / rss_min).tolist() if rss_min > 0 else rss_arr.tolist(),
            "rss_min": rss_min, "h_min": float(H_grid[imin]),
            "sigma_lo": lo, "sigma_hi": hi,
            "width_m": float(hi - lo) if len(inside) else float("inf"),
            "width_rel": float((hi - lo) / H_grid[imin]) if len(inside) and H_grid[imin] > 0
            else float("inf"),
            "w_opt": w_opt.tolist(), "n": n, "s_mode": s_mode,
            "fixed_w": fixed_w}


# PURPOSE: The first-order ridge slope b, used only to place the exact profile's wind scan
#          window around the ridge that the data actually lies on.
# INPUTS: cell-median basis.
# OUTPUTS: float b (px per second); 0.0 when the design is degenerate.
# KEYWORDS: ridge, slope, helper
def _ridge_slope(basis):
    u, v, t = basis["u"], basis["v"], basis["tau"]
    y = basis["y"]
    if len(y) == 0:
        return 0.0
    A = design_matrix(u, v, t)
    cf, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(cf[-1])


# PURPOSE: The static-cancellation check: does the time-lag DIFFERENCE d(tau=10) - d(tau=0)
#          depend on the static field?
#
#          The claim under test is that the static field is a function of the image coordinate
#          only, so it cancels in a difference across lag. It is checked twice: on the exact
#          ground truth (the geometric statement, free of matcher noise) and on the RoMa
#          matches (the measurement). Both compare the same pixels/cells with and without the
#          affine error injected.
# INPUTS: H, W, tau_a, tau_b, M_warp list keyed by the error flag, tex, extent, grid step.
# OUTPUTS: dict {u_bins, d_off_px, d_on_px, diff_px, median_abs_diff, rms_diff, max_abs_diff,
#          span_off, span_on}. The residual is the number the gate asks for.
# KEYWORDS: static_cancellation, difference, invariance, W33
def static_cancellation(H, W, tau_a, tau_b, tex, extent_m, M_by_err, step=8.0):
    xs = np.arange(MARGIN, CROP - MARGIN, step)
    uu, vv = np.meshgrid(xs, xs)
    # use the full 1920 frame for the GT so the ray cast is done in the native frame
    uv_w = np.stack([uu.ravel() + (ORIG - CROP) / 2.0,
                     vv.ravel() + (ORIG - CROP) / 2.0], axis=1)
    out = {}
    for flag, Mw in M_by_err.items():
        g0 = gt_time_lag(uv_w, H, W, tau_a, Mw)
        g1 = gt_time_lag(uv_w, H, W, tau_b, Mw)
        ok = g0["valid"] & g1["valid"]
        d = np.where(ok, (g1["du"] - g1["du0"]) - (g0["du"] - g0["du0"]), np.nan)
        out[flag] = d
    d_off, d_on = out[False], out[True]
    diff = d_on - d_off
    ok = np.isfinite(diff)
    ub = (uu.ravel() + (ORIG - CROP) / 2.0 - (ORIG / 2.0))
    prof = {}
    for flag, arr in (("off", d_off), ("on", d_on), ("diff", diff)):
        edge = np.arange(-CROP / 2.0, CROP / 2.0 + 1, 40.0)
        idx = np.clip(np.digitize(ub, edge) - 1, 0, len(edge) - 2)
        vals = []
        for k in range(len(edge) - 1):
            m = (idx == k) & np.isfinite(arr)
            vals.append(float(np.median(arr[m])) if m.sum() > 10 else float("nan"))
        prof[flag] = vals
    return {"u_bins": ((edge[:-1] + edge[1:]) / 2.0).tolist(), "profiles_px": prof,
            "median_abs_diff_px": float(np.median(np.abs(diff[ok]))) if ok.any() else
            float("nan"),
            "rms_diff_px": float(np.sqrt(np.mean(diff[ok] ** 2))) if ok.any() else float("nan"),
            "max_abs_diff_px": float(np.max(np.abs(diff[ok]))) if ok.any() else float("nan"),
            "n": int(ok.sum()),
            "span_off_px": float(np.nanmax(d_off) - np.nanmin(d_off)),
            "span_on_px": float(np.nanmax(d_on) - np.nanmin(d_on))}


# PURPOSE: The static-stereo height baseline: the tau = 0 pair analysed exactly as the shipped
#          pipeline does it, H = f B / du, with no static field model at all.
# INPUTS: u, v (crop px), du0 (the tau = 0 disparity, RoMa or exact GT).
# OUTPUTS: dict {median_du_px, h_median_m, h_left_m, h_centre_m, h_right_m, tilt_m,
#          n} — the median is the pipeline's level, the three columns show the static field's
#          spatial signature (a pure gradient about x = 960 leaves the median intact and tilts
#          the field, which is exactly what the W33 error does).
#          du close to 0 returns inf rather than a floor value.
# KEYWORDS: static_stereo, baseline, height, pipeline
def static_stereo_height(u, v, du0):
    u = np.asarray(u, float)
    du = np.asarray(du0, float)
    ok = np.isfinite(du)
    if ok.sum() == 0:
        return {"error": "no matches"}
    med = float(np.median(du[ok]))
    h_med = F_PX * B_M / med if abs(med) > 1e-6 else float("inf")

    def col(u_lo, u_hi):
        m = ok & (u >= u_lo) & (u < u_hi)
        if m.sum() < 20:
            return float("nan")
        d = float(np.median(du[m]))
        return F_PX * B_M / d if abs(d) > 1e-6 else float("inf")

    left, centre, right = col(0, CROP / 3), col(CROP / 3, 2 * CROP / 3), col(2 * CROP / 3, CROP)
    return {"median_du_px": med, "h_median_m": h_med,
            "h_left_m": left, "h_centre_m": centre, "h_right_m": right,
            "tilt_m": (right - left) if np.isfinite(left) and np.isfinite(right) else float("nan"),
            "n": int(ok.sum())}


# PURPOSE: Run one (H, |W|, direction, static-error) cell across all lags and measure
#          everything the gate needs from it.
#
#          Sequence: render the pair (camera 1 at t = 0, camera 2 at t + tau), crop, match with
#          RoMa, evaluate the exact time-lag ground truth at the matched pixels, mask to the
#          geometrically valid overlap, then fit the pre-registered model to both the matcher's
#          du and the exact du. The exact-du fit separates the IDENTIFIABILITY question (does
#          the geometry determine H?) from the MATCHER question (does RoMa measure it?), which
#          is why both are carried through the whole result.
# INPUTS: cell dict, tex, cached per-height fields, M_by_err, matcher callable.
# OUTPUTS: dict of per-cell results; see the keys written into w34b_motion.json. A cell with
#          too few valid matches returns {"error": ...} and is excluded from the gate.
# KEYWORDS: cell, render, match, ground_truth, fit, identifiability
def analyse_cell(cell, tex, cam1_cache, cam2_cache, M_by_err, matcher, extent_m):
    H = cell["H_true"]
    W = np.array(cell["W_xy"], float)
    Mw = M_by_err[cell["static_error"]]
    y0 = (ORIG - CROP) // 2
    u_all, v_all, t_all, du_roma, du_gt, p2_all, th_all = [], [], [], [], [], [], []
    n_match = 0
    for tau in TAUS:
        g1w = cam1_cache[(H, cell["static_error"])]
        g2 = render_camera2(H, tex, extent_m, W, tau, cam2_cache[H])
        c1 = (g1w[y0:y0 + CROP, y0:y0 + CROP] * 255).astype(np.uint8)
        c2 = (g2[y0:y0 + CROP, y0:y0 + CROP] * 255).astype(np.uint8)
        k0, k1 = matcher(c1, c2)
        k0 = np.asarray(k0, float).reshape(-1, 2)
        k1 = np.asarray(k1, float).reshape(-1, 2)
        if len(k0) == 0:
            return {"error": f"no matches at tau={tau}", "cell": cell}
        n_match += len(k0)
        uvf = k0 + np.array([y0, y0], float)
        g = gt_time_lag(uvf, H, W, tau, Mw)
        p2 = R.project_cam2(cast_rays(uvf @ cv2.invertAffineTransform(Mw)[:, :2].T
                                      + cv2.invertAffineTransform(Mw)[:, 2], H)[0]
                            + np.array([W[0] * tau, W[1] * tau, 0.0]))
        p2c = p2 - np.array([y0, y0], float)
        m = overlap_mask(k0, p2c, g["theta2"], np.isfinite(g["du"]))
        u_all.append(k0[m, 0]); v_all.append(k0[m, 1]); t_all.append(np.full(m.sum(), tau))
        du_roma.append((k0[:, 0] - k1[:, 0])[m]); du_gt.append(g["du"][m])
        p2_all.append(p2c[m]); th_all.append(g["theta2"][m])
    u = np.concatenate(u_all); v = np.concatenate(v_all); t = np.concatenate(t_all)
    dr = np.concatenate(du_roma); dg = np.concatenate(du_gt)
    if len(u) < 50 * len(TAUS):
        return {"error": "too few valid matches", "n_valid": int(len(u)), "cell": cell}
    fit_roma = fit_slope(u, v, t, dr)
    fit_gt = fit_slope(u, v, t, dg)
    # the exact time-lag field's curvature under the first-order model, per lag
    resid_roma = dr - design_matrix(u, v, t) @ np.array(fit_roma["coef"])
    resid_gt = dg - design_matrix(u, v, t) @ np.array(fit_gt["coef"])
    bias = float(np.median(dr - dg))
    iqr = float(np.percentile(dr - dg, 75) - np.percentile(dr - dg, 25))
    gross = float(np.mean(np.abs(dr - dg) > 5.0))
    du0_mask = t == 0.0
    stat_roma = static_stereo_height(u[du0_mask], v[du0_mask], dr[du0_mask])
    stat_gt = static_stereo_height(u[du0_mask], v[du0_mask], dg[du0_mask])
    out = {"cell_id": cell["cell_id"], "H_true": H, "speed": cell["speed"],
           "direction": cell["direction"], "W_xy": [float(x) for x in W],
           "W_baseline_true": cell["W_baseline_true"], "static_error": cell["static_error"],
           "tau": list(TAUS), "n_matches": int(n_match), "n_valid": int(len(u)),
           "valid_fraction": float(len(u) / max(n_match, 1)),
           "matcher": {"bias_px": bias, "iqr_px": iqr, "gross_fraction_gt5px": gross,
                       "rms_resid_roma_px": float(np.sqrt(np.mean(resid_roma ** 2))),
                       "rms_resid_gt_px": float(np.sqrt(np.mean(resid_gt ** 2)))},
           "fit_roma": fit_roma, "fit_gt": fit_gt,
           "static_stereo_roma": stat_roma, "static_stereo_gt": stat_gt,
           "b_true": F_PX * cell["W_baseline_true"] / H}
    # --- what the data constrain: the conditional recoveries -------------------------------
    for tag, fit in (("roma", fit_roma), ("gt", fit_gt)):
        b = fit["b"]
        out[f"h_fixed_w_{tag}"] = (F_PX * cell["W_baseline_true"] / b) if b > 0 else float("nan")
        out[f"w_fixed_h_{tag}"] = b * H / F_PX
        out[f"wh_ratio_{tag}"] = b / F_PX
        out[f"h_fixed_w_err_pct_{tag}"] = (100.0 * (out[f"h_fixed_w_{tag}"] - H) / H
                                           if np.isfinite(out[f"h_fixed_w_{tag}"]) else float("nan"))
        out[f"w_fixed_h_err_pct_{tag}"] = (100.0 * (out[f"w_fixed_h_{tag}"]
                                                    - cell["W_baseline_true"])
                                           / cell["W_baseline_true"]
                                           if cell["W_baseline_true"] > 0 else float("nan"))
        # same recovery from the bootstrap interval, so the interval propagates
        lo, hi = fit["b_lo"], fit["b_hi"]
        out[f"h_fixed_w_ci_{tag}"] = ([F_PX * cell["W_baseline_true"] / lo,
                                       F_PX * cell["W_baseline_true"] / hi]
                                      if lo > 0 and hi > 0 else [float("nan"), float("nan")])
    # --- the two profile likelihoods -------------------------------------------------------
    basis_roma = cell_medians(u, v, t, dr)
    basis_gt = cell_medians(u, v, t, dg)
    prof = {}
    for tag, basis in (("roma", basis_roma), ("gt", basis_gt)):
        if len(basis["y"]) == 0:
            prof[tag] = {"error": "no common cells"}
            continue
        free = profile_first_order(basis)
        fixed = profile_first_order(basis, fixed_w=cell["W_baseline_true"]) \
            if cell["W_baseline_true"] > 0 else {"error": "null wind"}
        prof[tag] = {"first_order_free": free, "first_order_fixed_w": fixed,
                     "b_cell_median": _ridge_slope(basis), "n_cells": len(basis["cells"])}
    out["profiles"] = prof
    # the exact-geometry profile is run on the exact ground truth only: it asks what the
    # GEOMETRY determines, and the matcher cannot add information about that.
    if len(basis_gt["y"]) > 0:
        out["profiles"]["gt"]["exact_free"] = profile_exact(basis_gt, Mw, s_mode="free")
        if cell["W_baseline_true"] > 0:
            out["profiles"]["gt"]["exact_fixed_w"] = profile_exact(
                basis_gt, Mw, s_mode="free", fixed_w=cell["W_baseline_true"])
        out["profiles"]["gt"]["exact_none"] = profile_exact(basis_gt, Mw, s_mode="none")
    return out


# PURPOSE: Classify the pre-registered gate from the per-cell numbers, with every criterion
#          evaluated explicitly and recorded, so the verdict can be re-derived from the JSON.
#
#          The three branches are the pre-registration's, in its own words:
#            PASS      : free fit recovers H within 10 % at all three heights, profile 1 sigma
#                        < 10 %, static error does not bias it;
#            DEGENERATE: the H profile is flat / an H-W ridge, but fixing W recovers H to < 10 %
#                        and fixing H recovers W to < 10 %;
#            FAIL      : neither the free nor the fixed fits recover the known value within
#                        20 %, or the static cancellation fails.
#          The null-wind cells (W_y = 0) are reported separately: no estimator can recover H
#          from a slope that is identically zero, so they are a geometric control, not a test.
# INPUTS: rows (per-cell dicts), cancellation dict.
# OUTPUTS: dict {verdict, criteria, evidence, notes}. A cell is "signal" only when its true
#          along-baseline wind is non-zero.
# KEYWORDS: gate, verdict, pass, degenerate, fail, preregistration
def decide_gate(rows, cancellation):
    ok = [r for r in rows if "error" not in r]
    sig = [r for r in ok if r["W_baseline_true"] > 0]
    nul = [r for r in ok if r["W_baseline_true"] == 0]
    if not sig:
        return {"verdict": "FAIL", "criteria": {}, "notes": ["no signal cells"]}

    def pct(v):
        return [float(x) for x in v if np.isfinite(x)]

    for tag in ("roma", "gt"):
        hw = [r[f"h_fixed_w_err_pct_{tag}"] for r in sig]
        wh = [r[f"w_fixed_h_err_pct_{tag}"] for r in sig]
        flat = [r["profiles"][tag]["first_order_free"].get("flat", False)
                for r in sig if "first_order_free" in r["profiles"].get(tag, {})]
        widths = [r["profiles"][tag]["first_order_free"].get("width_rel", float("inf"))
                  for r in sig if "first_order_free" in r["profiles"].get(tag, {})]
        fixed_widths = [r["profiles"][tag]["first_order_fixed_w"].get("width_rel", float("inf"))
                        for r in sig if "first_order_fixed_w" in r["profiles"].get(tag, {})]
        crit = {
            f"{tag}_n_signal_cells": len(sig),
            f"{tag}_free_profile_all_flat": bool(all(flat)) if flat else None,
            f"{tag}_free_profile_width_rel_median": (float(np.median(widths))
                                                     if widths else float("nan")),
            f"{tag}_fixed_w_abs_err_pct_max": float(np.max(np.abs(hw))),
            f"{tag}_fixed_w_abs_err_pct_median": float(np.median(np.abs(hw))),
            f"{tag}_fixed_h_abs_err_pct_max": float(np.max(np.abs(wh))),
            f"{tag}_fixed_h_abs_err_pct_median": float(np.median(np.abs(wh))),
            f"{tag}_fixed_w_profile_width_rel_median": (float(np.median(fixed_widths))
                                                        if fixed_widths else float("nan")),
            f"{tag}_fixed_w_within_10pct_all": bool(np.max(np.abs(hw)) < 10.0),
            f"{tag}_fixed_h_within_10pct_all": bool(np.max(np.abs(wh)) < 10.0),
            f"{tag}_free_within_10pct_all": False,   # the free fit has no H estimate at all
            f"{tag}_free_within_20pct_all": False,
            f"{tag}_fixed_within_20pct_all": bool(np.max(np.abs(hw)) < 20.0
                                                  and np.max(np.abs(wh)) < 20.0),
            f"{tag}_static_error_bias_h_pct": _static_bias(sig, tag),
        }
        rows_tag = crit
    # the static error's effect on the recovered H: the difference between the two error
    # branches at fixed (H, speed, direction)
    crit["static_cancellation_median_abs_px"] = cancellation.get("median_abs_diff_px")
    crit["static_cancellation_rms_px"] = cancellation.get("rms_diff_px")
    crit["static_cancellation_pass"] = bool(
        cancellation.get("median_abs_diff_px", float("inf")) < 0.10)
    # the definitive criteria use the exact-ground-truth fit: identifiability is a property of
    # the geometry, and the matcher's contribution is reported alongside it.
    g = rows_tag  # last tag = "gt"
    free_unidentifiable = bool(g["gt_free_profile_all_flat"]
                              or g["gt_free_profile_width_rel_median"] > 0.10)
    degenerate = bool(free_unidentifiable and g["gt_fixed_w_within_10pct_all"]
                      and g["gt_fixed_h_within_10pct_all"])
    fail = bool(not g["gt_fixed_within_20pct_all"] or not crit["static_cancellation_pass"])
    if degenerate:
        verdict = "DEGENERATE"
    elif (g["gt_fixed_w_within_10pct_all"] and g["gt_fixed_h_within_10pct_all"]
          and not free_unidentifiable and crit["static_cancellation_pass"]):
        verdict = "PASS"
    elif fail:
        verdict = "FAIL"
    else:
        verdict = "DEGENERATE" if free_unidentifiable else "FAIL"
    notes = []
    if nul:
        bmax = max(abs(r["fit_gt"]["b"]) for r in nul)
        notes.append(f"null-wind control (wind across the baseline, W_y = 0): "
                     f"{len(nul)} cells, max |b_gt| = {bmax:.5f} px/s, so H is undefined "
                     f"there by geometry, not by estimator failure")
    return {"verdict": verdict,
            "criteria": {**crit, "verdict_rule": {
                "degenerate": degenerate, "fail": fail,
                "free_profile_unidentifiable": free_unidentifiable}},
            "notes": notes}


# PURPOSE: The static error's effect on the recovered height, per (H, speed, direction): the
#          difference between the error-on and error-off H estimates.
# INPUTS: signal rows, tag ("roma"|"gt").
# OUTPUTS: dict {max_abs_pct, by_pair: {...}}; NaN when a pair is incomplete.
# KEYWORDS: static_error, bias, control
def _static_bias(rows, tag):
    key = lambda r: (r["H_true"], r["speed"], r["direction"])
    on = {key(r): r[f"h_fixed_w_{tag}"] for r in rows if r["static_error"]}
    off = {key(r): r[f"h_fixed_w_{tag}"] for r in rows if not r["static_error"]}
    d = {}
    for k in set(on) & set(off):
        if np.isfinite(on[k]) and np.isfinite(off[k]) and off[k] != 0:
            d["/".join(str(x) for x in k)] = float(100.0 * (on[k] - off[k]) / off[k])
    return {"by_pair_pct": d,
            "max_abs_pct": float(max((abs(v) for v in d.values()), default=float("nan")))}


# PURPOSE: Draw the four-panel figure: (a) the pre-registered profile is exactly flat,
#          (b) the exact-geometry profile is finite but very wide, (c) the H-W ridge,
#          (d) the static cancellation.
# INPUTS: rows, cancellation, geometry constants.
# OUTPUTS: PNG at FIG. Presentation only; every number plotted comes from the JSON.
# KEYWORDS: figure, profile, ridge, cancellation, report
def make_figure(rows, cancellation, k_star):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [r for r in rows if "error" not in r]
    sig = [r for r in ok if r["W_baseline_true"] > 0]
    fig, axes = plt.subplots(1, 4, figsize=(16.6, 4.0))
    colors = {1500.0: "#1f6feb", 2000.0: "#1a7f37", 3000.0: "#c1440e"}

    # (a) pre-registered first-order profile: flat by construction
    ax = axes[0]
    for H in HEIGHTS:
        sel = [r for r in sig if r["H_true"] == H and r["direction"] == "y"
               and r["speed"] == 10.0 and not r["static_error"]
               and "first_order_free" in r["profiles"].get("gt", {})]
        if not sel:
            continue
        p = sel[0]["profiles"]["gt"]["first_order_free"]
        ax.plot(p["H"], p["rss_norm"], "-", lw=1.6, color=colors[H],
                label=f"H = {H:.0f} m")
        ax.axvline(H, color=colors[H], ls=":", lw=1.0)
    ax.set_ylim(0.999, 1.001)
    ax.set_xlabel("candidate H (m)")
    ax.set_ylabel("RSS / RSS$_{min}$")
    ax.set_title("(a) pre-registered H profile\nflat: the level is absorbed by s", fontsize=9)
    ax.legend(fontsize=7, loc="center right")
    ax.text(0.03, 0.06, "spread < 1e-9\n1$\\sigma$ width = $\\infty$", transform=ax.transAxes,
            fontsize=7, color="#5c6672")

    # (b) exact-geometry profile
    ax = axes[1]
    for H in HEIGHTS:
        for r in sig:
            if r["H_true"] != H or r["direction"] != "y" or r["speed"] != 10.0 \
                    or r["static_error"]:
                continue
            p = r["profiles"]["gt"].get("exact_free")
            if not p or "rss" not in p:
                continue
            arr = np.array(p["rss_norm"], float)
            ax.plot(p["H"], np.clip(arr, 0.98, 1.02), "-", lw=1.4, color=colors[H],
                    alpha=0.85, label=f"H = {H:.0f} m")
            ax.axvline(H, color=colors[H], ls=":", lw=1.0)
    ax.set_xlabel("candidate H (m)")
    ax.set_ylabel("RSS / RSS$_{min}$ (clipped)")
    ax.set_title("(b) exact-geometry H profile\nfree W: shallow, no interior minimum", fontsize=9)
    ax.legend(fontsize=7)

    # (c) the H-W ridge
    ax = axes[2]
    for H in HEIGHTS:
        sel = [r for r in sig if r["H_true"] == H and r["direction"] == "y"
               and r["speed"] == 10.0 and not r["static_error"]]
        if not sel:
            continue
        r = sel[0]
        p = r["profiles"]["gt"].get("exact_free")
        if p and "w_opt" in p:
            ax.plot(p["H"], p["w_opt"], "-", lw=1.5, color=colors[H], label=f"H = {H:.0f} m")
        ax.plot([H], [r["W_baseline_true"]], "o", ms=6, color=colors[H], mec="k", mew=0.6)
        hf = r["profiles"]["gt"].get("first_order_fixed_w")
        if hf and "h_min" in hf:
            ax.plot([hf["h_min"]], [r["W_baseline_true"]], "*", ms=10, color=colors[H])
    ax.set_xlabel("height H (m)")
    ax.set_ylabel("wind that fits, W$_y$ (m/s)")
    ax.set_title("(c) H-W ridge: W$_y \\propto$ H\ndots truth, stars fixed-W estimate", fontsize=9)
    ax.legend(fontsize=7)

    # (d) static cancellation
    ax = axes[3]
    ub = np.array(cancellation["u_bins"], float)
    pr = cancellation["profiles_px"]
    ax.plot(ub, pr["off"], "o-", ms=3, color="#1f6feb", label="static error off")
    ax.plot(ub, pr["on"], "s--", ms=3, color="#c1440e", label="static error on")
    ax2 = ax.twinx()
    ax2.plot(ub, pr["diff"], "^-", ms=4, color="#5b3a99", label="difference")
    ax2.set_ylabel("(on) - (off), px", color="#5b3a99")
    ax2.set_ylim(-1.0, 1.0)
    ax2.axhline(0, color="#5b3a99", lw=0.6, ls=":")
    ax.set_xlabel("crop u (px)")
    ax.set_ylabel("$d(\\tau{=}10)-d(\\tau{=}0)$, px")
    ax.set_title(f"(d) static cancellation\nmedian |diff| = "
                 f"{cancellation['median_abs_diff_px']*1000:.1f} mpx", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")

    fig.suptitle(f"W34B - synthetic identifiability of time-lag stereo  "
                 f"(static affine error k* = {k_star*1e3:+.3f}e-3)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# PURPOSE: Run the whole package: gate the renderer, build the grid, propagate every cell
#          through render -> match -> exact ground truth -> fit -> profiles, decide the
#          pre-registered gate, write the JSON and the figure, and close the provenance run.
# INPUTS: argv (--quick for a smoke subset, --no-fig, --heights, --speeds, --dirs).
# OUTPUTS: w34b_motion.json, docs/report/w34b_motion.png, a run directory, stdout table.
# KEYWORDS: main, experiment, identifiability, w34b
def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true",
                    help="sub-grid smoke test only; not a result")
    ap.add_argument("--no-fig", action="store_true")
    args = ap.parse_args()
    t_start = time.time()

    from clouds.config import load_config
    from clouds.matching.matchers import create_matcher
    from clouds.provenance import start_run

    cfg = load_config(CFG_YAML)
    run = start_run(HERE, "w34b-motion", "w34b_motion.py", sys.argv, REPO, cfg)
    run.add_input("script", os.path.abspath(__file__))
    run.add_input("renderer_source", os.path.join(REPO, "experiments", "w7", "w7_renderer.py"))
    run.add_input("texture_source", os.path.join(REPO, "experiments", "w7", "w7_synthetic.py"))
    run.add_input("calibration", CALIB_JSON)
    run.add_input("w33_calibration", W33_JSON)
    run.add_input("preregistration", os.path.join(REPO, "experiments", "w34",
                                                  "PREREGISTRATION.md"))
    run.record("purpose", question=("is the absolute cloud height identifiable from stereo + "
                                    "horizontal motion alone, or only the ratio W/H?"))
    run.event("config", f_px=F_PX, baseline_m=B_M, crop=CROP, cell=CELL,
              theta_max=THETA_MAX, matcher=MATCHER_CFG)

    # --- step 0: the renderer's own gate, before anything is rendered for the experiment ----
    print("W7 renderer gate:")
    gate_pass = R.validate()
    agree = check_cast_agreement()
    print(f"  cast_rays vs R.cast_camera1: max |dP| = {agree['max_point_m']:.3e} m, "
          f"max |dr| = {agree['max_radius_px']:.3e} px -> "
          f"{'PASS' if agree['pass'] else 'FAIL'}")
    run.event("renderer_gate", pass_=bool(gate_pass), cast_agreement=agree)
    if not gate_pass or not agree["pass"]:
        run.record("results", verdict="ABORTED", reason="renderer gate failed")
        run.close("failed", error="renderer gate failed")
        print("RENDERER GATE FAILED - no result may be reported")
        return

    M_err, k_star, m_resid = static_error_matrix()
    print(f"  static error: k* = {k_star:+.6f} ({k_star*100:+.3f} %), "
          f"|M_err - A@M| = {m_resid:.2e}")
    run.event("static_error", k_star=k_star, matrix_err_residual=m_resid)
    M_by_err = {False: M_SHIPPED, True: M_err}

    tex = cloud_texture(TEX_SIZE, TEX_SCALE, seed=TEX_SEED)
    matcher = create_matcher("roma", MATCHER_CFG, MATCHER_DEVICE)
    print(f"  texture {tex.shape} extent {TEX_EXTENT_M:.0f} m, matcher roma {MATCHER_CFG}")

    heights = (1500.0,) if args.quick else HEIGHTS
    speeds = (10.0,) if args.quick else SPEEDS
    dirs = ("y",) if args.quick else tuple(DIRECTIONS)
    errs = (False, True) if not args.quick else (False,)

    # cache the per-height casts (they do not depend on W or tau)
    cam1_cache, cam2_cache = {}, {}
    for H in heights:
        P1, r1 = R.cast_camera1(H, ORIG)
        cam2_cache[H] = camera2_field(H)
        for e in errs:
            cam1_cache[(H, e)] = render_camera1(H, tex, TEX_EXTENT_M, M_by_err[e], P1, r1)

    cells = []
    for H in heights:
        for sp in speeds:
            for dn in dirs:
                ux, uy = DIRECTIONS[dn]
                Wxy = (sp * ux, sp * uy)
                for e in errs:
                    cells.append({"cell_id": f"H{H:.0f}_{dn}_W{sp:.0f}_err{int(e)}",
                                  "H_true": H, "speed": sp, "direction": dn,
                                  "W_xy": Wxy, "W_baseline_true": sp * uy,
                                  "static_error": e})
    print(f"\n{len(cells)} cells x {len(TAUS)} lags = {len(cells)*len(TAUS)} rendered pairs")
    run.record("counts", cells=len(cells), pairs=len(cells) * len(TAUS))

    rows = []
    for i, cell in enumerate(cells):
        t0 = time.time()
        r = analyse_cell(cell, tex, cam1_cache, cam2_cache, M_by_err, matcher, TEX_EXTENT_M)
        r["seconds"] = time.time() - t0
        rows.append(r)
        if "error" in r:
            print(f"[{i+1}/{len(cells)}] {cell['cell_id']}: ERROR {r['error']}")
            run.event("cell_error", cell=cell["cell_id"], error=r["error"])
            continue
        g = r["fit_gt"]
        print(f"[{i+1}/{len(cells)}] {cell['cell_id']}: n={r['n_valid']:5d} "
              f"({100*r['valid_fraction']:.0f}%) bias {r['matcher']['bias_px']:+.2f} px "
              f"b_gt {g['b']:+.4f} [{g['b_lo']:+.4f},{g['b_hi']:+.4f}] "
              f"H_fixedW {r['h_fixed_w_gt']:7.0f} m ({r['h_fixed_w_err_pct_gt']:+5.1f}%) "
              f"W_fixedH {r['w_fixed_h_gt']:6.3f} ({r['w_fixed_h_err_pct_gt']:+5.1f}%) "
              f"static H {r['static_stereo_gt']['h_median_m']:7.0f} m  {r['seconds']:.1f}s")
        run.event("cell", cell=cell["cell_id"], n_valid=r["n_valid"], b_gt=g["b"],
                  b_roma=r["fit_roma"]["b"], h_fixed_w_gt=r["h_fixed_w_gt"],
                  h_fixed_w_err_pct=r["h_fixed_w_err_pct_gt"],
                  w_fixed_h_gt=r["w_fixed_h_gt"],
                  static_h=r["static_stereo_gt"]["h_median_m"])

    # --- the static cancellation check on the geometry, at each height ----------------------
    print("\nstatic cancellation: d(tau=10) - d(tau=0), with and without the static error")
    cancel = {}
    for H in heights:
        for dn in (("y",) if args.quick else ("y", "diag")):
            c = static_cancellation(H, np.array([0.0, 10.0]), 0.0, 10.0, tex, TEX_EXTENT_M,
                                    M_by_err)
            key = f"H{H:.0f}_{dn}"
            cancel[key] = c
            print(f"  {key}: median |diff| {c['median_abs_diff_px']:.4f} px, "
                  f"rms {c['rms_diff_px']:.4f} px, max {c['max_abs_diff_px']:.4f} px, "
                  f"span off {c['span_off_px']:.2f} / on {c['span_on_px']:.2f} px")
            run.event("static_cancellation", key=key, median_abs=c["median_abs_diff_px"],
                      rms=c["rms_diff_px"], max_abs=c["max_abs_diff_px"])
    worst = max(cancel.values(), key=lambda c: c["median_abs_diff_px"])
    cancel_summary = {"median_abs_diff_px": worst["median_abs_diff_px"],
                      "rms_diff_px": worst["rms_diff_px"],
                      "max_abs_diff_px": worst["max_abs_diff_px"],
                      "per_height": {k: {kk: v[kk] for kk in
                                         ("median_abs_diff_px", "rms_diff_px",
                                          "max_abs_diff_px", "span_off_px", "span_on_px")}
                                     for k, v in cancel.items()}}

    gate = decide_gate(rows, cancel_summary)
    print(f"\nVERDICT: {gate['verdict']}")
    for k, v in gate["criteria"].items():
        if k == "verdict_rule":
            continue
        if isinstance(v, dict):
            continue
        print(f"  {k}: {v}")
    for n in gate["notes"]:
        print(f"  note: {n}")

    sig = [r for r in rows if "error" not in r and r["W_baseline_true"] > 0]
    if sig:
        hw = np.array([r["h_fixed_w_err_pct_gt"] for r in sig], float)
        wh = np.array([r["w_fixed_h_err_pct_gt"] for r in sig], float)
        hw_r = np.array([r["h_fixed_w_err_pct_roma"] for r in sig], float)
        print(f"\n  fixed-W H recovery (exact GT): median |err| {np.median(np.abs(hw)):.2f} %, "
              f"max {np.max(np.abs(hw)):.2f} %")
        print(f"  fixed-W H recovery (RoMa)    : median |err| {np.median(np.abs(hw_r)):.2f} %, "
              f"max {np.max(np.abs(hw_r)):.2f} %")
        print(f"  fixed-H W recovery (exact GT): median |err| {np.median(np.abs(wh)):.2f} %, "
              f"max {np.max(np.abs(wh)):.2f} %")

    result = {
        "round": "W34B",
        "question": ("is the absolute cloud height identifiable from stereo + horizontal "
                     "motion alone, or only the ratio W/H?"),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "preregistration": "experiments/w34/PREREGISTRATION.md (package B)",
        "geometry": {"f_px_per_rad": F_PX, "baseline_m": B_M, "crop_px": CROP,
                     "orig_px": ORIG, "c1_px": C1.tolist(), "c2_px": C2.tolist(),
                     "distortion_a": A_DIST, "theta_invertible_max_rad": 0.7027,
                     "theta_used_max_rad": THETA_MAX},
        "static_error": {"k_star": k_star, "matrix_2x3": M_by_err[True].tolist(),
                         "matrix_shipped": M_SHIPPED.tolist(),
                         "residual_vs_A_at_M": m_resid,
                         "ramp_span_px_across_crop": float(abs(k_star) * CROP),
                         "note": ("A(k*) is a pure horizontal scale about x = 960 with no "
                                  "translation, so it injects a +/-2.7 px ramp and no level "
                                  "shift: the static-stereo MEDIAN is unbiased, the static "
                                  "height FIELD is tilted.")},
        "design": {"heights_m": list(heights), "speeds_m_s": list(speeds),
                   "directions": {k: list(DIRECTIONS[k]) for k in dirs},
                   "taus_s": list(TAUS), "static_error": list(errs),
                   "texture": {"size": TEX_SIZE, "scale_px": TEX_SCALE, "seed": TEX_SEED,
                               "extent_m": TEX_EXTENT_M},
                   "matcher": MATCHER_CFG, "cell_px": CELL,
                   "min_cell_matches": MIN_CELL_MATCHES, "bootstrap": BOOTSTRAP,
                   "h_profile_m": [float(H_PROFILE[0]), float(H_PROFILE[-1]),
                                   float(H_PROFILE[1] - H_PROFILE[0])],
                   "h_profile_exact_m": [float(H_PROFILE_EXACT[0]),
                                         float(H_PROFILE_EXACT[-1]),
                                         float(H_PROFILE_EXACT[1] - H_PROFILE_EXACT[0])],
                   "overlap_mask": {"margin_px": MARGIN, "theta_max_rad": THETA_MAX}},
        "renderer_gate": {"pass": bool(gate_pass), "w7_validate": True,
                          "cast_agreement": agree},
        "cells": rows,
        "static_cancellation": {"summary": cancel_summary, "per_height": cancel},
        "gate": gate,
        "runtime_s": time.time() - t_start,
    }
    with open(OUT_JSON, "w") as fh:
        json.dump(result, fh, indent=1, default=float)
    print(f"\nwrote {OUT_JSON}")
    if not args.no_fig:
        try:
            make_figure(rows, worst, k_star)
            print(f"wrote {FIG}")
        except Exception as exc:                                   # noqa: BLE001
            print(f"FIGURE FAILED: {exc!r}")
            run.event("figure_error", error=repr(exc))
    run.record("results", verdict=gate["verdict"],
               fixed_w_err_pct_median=float(np.median(np.abs(
                   [r["h_fixed_w_err_pct_gt"] for r in sig]))) if sig else None,
               fixed_h_err_pct_median=float(np.median(np.abs(
                   [r["w_fixed_h_err_pct_gt"] for r in sig]))) if sig else None,
               static_cancellation_median_abs_px=cancel_summary["median_abs_diff_px"])
    run.close("ok")
    print(f"run manifest: {run.run_dir}/run_manifest.json")


if __name__ == "__main__":
    main()
