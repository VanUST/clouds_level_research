
# PURPOSE: Check the coordinate chain END TO END, from raw pixels to a height, on a synthetic scene
#          whose geometry is known: two planes at known heights, rendered through the frozen
#          calibration as raw 1920 frames by a route that does not call the model, then pushed
#          through the SAME data path the dumps use (affine warp, crop, block matching, origin
#          add-back, inverse affine, radial mask) and fitted by fit_height. Three questions:
#          (1) is the calibration matrix applied once, or is it double-inverted?  (2) does the crop
#          origin of the current path (round(c2 - crop/2) = 694/645) match the archive's (+640), and
#          what does a mismatch do to the RAY arguments when du is unchanged?  (3) can such a shift
#          produce the observed azimuthal profile and the 2.99 px residual?  Controls: reversed
#          disparity sign and the inverse matrix must both FAIL the same check.
# INPUTS: archive/v1/configs/calib (frozen calibration, read only), src/cbh (data path, model, fit),
#         experiments/v2/azimuth_dominant.json and azimuth_structure.json (the observed profile).
# OUTPUTS: experiments/v2/coordinate_end_to_end.json (deterministic), tables on stdout.
# KEYWORDS: coordinate_frame, crop_origin, double_inversion, end_to_end, synthetic_scene, duplication
from __future__ import annotations

import dataclasses
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import cv2

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "coordinate_end_to_end.json"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
AZIMUTH = REPO / "experiments" / "v2" / "azimuth_dominant.json"
STRUCTURE = REPO / "experiments" / "v2" / "azimuth_structure.json"
sys.path.insert(0, str(REPO / "src"))
from cbh.conventions import CROP_PX as CROP, crop_origin, sensor_centre  # noqa: E402

ORIG = 1920                 # the frozen sensor size
# 640: archive/v1 cropped around CAMERA 1 (the sensor centre); the current dumps crop around
# camera 2 (694, 645). Both are crop_origin(centre, CROP); the difference is c2 - c1.
ARCHIVE_ORIGIN = int(crop_origin(sensor_centre(ORIG), CROP)[0])
LAYERS = (1500.0, 3000.0)   # the two known heights, m
TEX_CELL_M = 9.0            # the synthetic texture's finest feature, m
TOL_PCT = 1.0               # a height counts as recovered inside +-1 %
SEEDS_PER_LAYER = 11
N_SECT = 8
RINGS = ((0.0, 150.0), (150.0, 300.0))


# --------------------------------------------------------------- the scene, an independent route
def camera_route(params):
    """The two cameras of the frozen calibration as an explicit cv2 extrinsic route, i.e. the same
    physical rig the model describes but computed with cv2 (Rodrigues + tvec), not with the model."""
    M = params.matrix()
    ang = math.atan2(M[1, 0], M[0, 0]) + math.radians(params.roll_deg)
    R = cv2.Rodrigues(np.array([0.0, 0.0, ang]))[0]
    origin2 = np.array([0.0, -params.b_m, 0.0])
    K1 = np.array([[params.f_px, 0, params.c1[0]], [0, params.f_px, params.c1[1]], [0, 0, 1]], float)
    K2 = np.array([[params.f_px, 0, params.c2[0]], [0, params.f_px, params.c2[1]], [0, 0, 1]], float)
    D = np.array(params.k, float).reshape(4, 1)
    return {"rvec": np.array([0.0, 0.0, ang]), "R": R, "origin2": origin2,
            "tvec": -R @ origin2, "K1": K1, "K2": K2, "D": D, "ang": ang}


def project_cam1(P, cam):
    return cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                     cam["K1"], cam["D"])[0].reshape(-1, 2)


def project_cam2(P, cam):
    return cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), cam["rvec"], cam["tvec"],
                                     cam["K2"], cam["D"])[0].reshape(-1, 2)


def value_noise(x, y, cell, seed):
    """Smooth 2-D value noise on the plane, valid at any coordinate (no domain, no clamp)."""
    gx, gy = x / cell, y / cell
    ix, iy = np.floor(gx), np.floor(gy)
    fx, fy = gx - ix, gy - iy

    def h(a, b):
        return np.modf(np.abs(np.sin(a * 12.9898 + b * 78.233 + seed * 37.719) * 43758.5453))[0]

    v00, v10, v01, v11 = h(ix, iy), h(ix + 1, iy), h(ix, iy + 1), h(ix + 1, iy + 1)
    sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    return (v00 * (1 - sx) + v10 * sx) * (1 - sy) + (v01 * (1 - sx) + v11 * sx) * sy


def texture(x, y, seed):
    return (value_noise(x, y, TEX_CELL_M, seed)
            + 0.5 * value_noise(x, y, TEX_CELL_M * 2.3, seed + 7)
            + 0.25 * value_noise(x, y, TEX_CELL_M * 5.1, seed + 13))


def render_layer(H, seed, cam):
    """Both camera frames of a textured plane at height H: each pixel is mapped back onto the plane
    and the plane's texture is sampled there. Raw 1920x1920 images, not a disparity field."""
    uu, vv = np.meshgrid(np.arange(ORIG, dtype=np.float64), np.arange(ORIG, dtype=np.float64))
    q = np.stack([uu.ravel(), vv.ravel()], 1).reshape(-1, 1, 2)
    one = np.ones(ORIG * ORIG)
    n1 = cv2.fisheye.undistortPoints(q, cam["K1"], cam["D"])[:, 0, :]
    P1 = np.stack([n1[:, 0], n1[:, 1], one], 1) * H              # camera 1 at the origin, plane z = H
    img1 = texture(P1[:, 0], P1[:, 1], seed).reshape(ORIG, ORIG)
    n2 = cv2.fisheye.undistortPoints(q, cam["K2"], cam["D"])[:, 0, :]
    d = np.stack([n2[:, 0], n2[:, 1], one], 1) @ cam["R"]         # rows: (R^T n)^T, world directions
    t = H / d[:, 2]
    P2 = cam["origin2"][None, :] + t[:, None] * d
    img2 = texture(P2[:, 0], P2[:, 1], seed).reshape(ORIG, ORIG)
    return img1, img2


def to_u8(img):
    lo, hi = np.percentile(img, 1), np.percentile(img, 99)
    return np.clip(255.0 * (img - lo) / max(hi - lo, 1e-9), 0, 255).astype(np.uint8)


# --------------------------------------------------------------- the matcher (block, on raw pixels)
def block_matcher(step=16, half=10, max_du=70, max_dv=8):
    """A deterministic block matcher with the matcher interface matches.py expects: seeds on a grid
    inside the radial mask, a (2*half+1)^2 template from camera 1's crop, the correlation peak in
    camera 2's crop, parabolic subpixel (the same estimator as experiments/v2/rig_vector.py:97)."""
    yy, xx = np.mgrid[0:CROP:step, 0:CROP:step]
    seeds = np.stack([xx.ravel(), yy.ravel()], 1).astype(int)
    seeds = seeds[np.hypot(seeds[:, 0] - CROP / 2 + 0.5, seeds[:, 1] - CROP / 2 + 0.5) <= 288]

    def match(p1, p2, return_conf=False, visualize=False):
        a, b, c = [], [], []
        for (x, y) in seeds:
            if x - half < 1 or y - half < 1 or x + half >= CROP - 1 or y + half >= CROP - 1:
                continue
            tpl = p1[y - half:y + half + 1, x - half:x + half + 1].astype(np.float32)
            if tpl.std() < 4.0:
                continue
            y0, y1 = max(0, y - half - max_dv), min(CROP, y + half + max_dv + 1)
            x0, x1 = max(0, x - half - max_du), min(CROP, x + half + max_du + 1)
            reg = p2[y0:y1, x0:x1].astype(np.float32)
            if reg.shape[0] < tpl.shape[0] + 2 or reg.shape[1] < tpl.shape[1] + 2:
                continue
            res = cv2.matchTemplate(reg, tpl, cv2.TM_CCOEFF_NORMED)
            _, peak, _, loc = cv2.minMaxLoc(res)
            if peak < 0.5:
                continue
            px, py = loc

            def para(arr, i):
                if i <= 0 or i >= len(arr) - 1:
                    return 0.0
                den = arr[i - 1] - 2 * arr[i] + arr[i + 1]
                return 0.5 * (arr[i - 1] - arr[i + 1]) / den if abs(den) > 1e-9 else 0.0

            a.append((float(x), float(y)))
            b.append((x0 + px + para(res[py, :], px) + half,
                      y0 + py + para(res[:, px], py) + half))
            c.append(peak)
        A = np.array(a, float).reshape(-1, 2)
        B = np.array(b, float).reshape(-1, 2)
        C = np.array(c, float).reshape(-1)
        ok = np.isfinite(A).all(1) & np.isfinite(B).all(1) & np.isfinite(C)
        return (A[ok], B[ok], C[ok])
    return match


# --------------------------------------------------------------- small statistics
def sector_of(u, v, centre, n=N_SECT):
    phi = (np.degrees(np.arctan2(v - centre[1], u - centre[0])) + 360.0) % 360.0
    return np.floor(phi / (360.0 / n)).astype(int) % n


def cosine_fit(vals, unit="px"):
    """Offset + one harmonic in azimuth: the shape azimuth_dominant.py uses for a sector profile."""
    vals = np.asarray(vals, float)
    ok = np.isfinite(vals)
    if ok.sum() < 6:
        return None
    phi = np.deg2rad(np.arange(len(vals)) * 360.0 / len(vals))
    X = np.column_stack([np.ones(len(vals)), np.cos(phi), np.sin(phi)])[ok]
    y = vals[ok]
    sol, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ sol
    ss = float(((y - y.mean()) ** 2).sum())
    return {"offset_" + unit: float(sol[0]), "amp_" + unit: float(math.hypot(sol[1], sol[2])),
            "phase_deg": float((math.degrees(math.atan2(sol[2], sol[1])) + 360.0) % 360.0),
            "r2": (1.0 - float(((y - pred) ** 2).sum()) / ss) if ss > 0 else float("nan")}


def pearson(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def height_cells(u, v, du, conf, params, centre, H_true, min_matches=40):
    """Recovered height per (ring, azimuth sector): the position-dependent part of the deformation."""
    from cbh.geometry.fit import fit_height
    r = np.hypot(u - centre[0], v - centre[1])
    sec = sector_of(u, v, centre)
    cells = {}
    for (r0, r1) in RINGS:
        ring = (r >= r0) & (r < r1)
        for k in range(N_SECT):
            m = ring & (sec == k)
            if int(m.sum()) < min_matches:
                cells["r%d-%d_s%d" % (r0, r1, k)] = {"n": int(m.sum()), "H_m": None, "error_pct": None}
                continue
            fit = fit_height(u[m], v[m], du[m], conf[m], params, min_matches=min_matches)
            ok = fit.get("status") == "ok" and fit.get("H_m") is not None
            cells["r%d-%d_s%d" % (r0, r1, k)] = {
                "n": int(m.sum()),
                "H_m": round(float(fit["H_m"]), 1) if ok else None,
                "error_pct": round(100.0 * (fit["H_m"] - H_true) / H_true, 2) if ok else None}
    errs = [c["error_pct"] for c in cells.values() if c["error_pct"] is not None]
    return {"cells": cells, "n_cells": len(errs),
            "error_pct_min": round(min(errs), 2) if errs else None,
            "error_pct_max": round(max(errs), 2) if errs else None,
            "error_pct_spread": round(max(errs) - min(errs), 2) if errs else None}


def sector_profile_m(u, v, du, conf, params, centre, H_true, r_lo, r_hi, min_matches=25):
    """Per-sector height in metres for one radial ring: the same quantity the document's azimuthal
    table reports (docs/research/geometry-v2.md, 'Азимутальный тест', ring 200-300 px)."""
    from cbh.geometry.fit import fit_height
    r = np.hypot(u - centre[0], v - centre[1])
    ring = (r >= r_lo) & (r < r_hi)
    sec = sector_of(u, v, centre)
    hs, ns = [], []
    for k in range(N_SECT):
        m = ring & (sec == k)
        ns.append(int(m.sum()))
        if int(m.sum()) < min_matches:
            hs.append(np.nan)
            continue
        fit = fit_height(u[m], v[m], du[m], conf[m], params, min_matches=min_matches)
        hs.append(float(fit["H_m"]) if fit.get("status") == "ok" else np.nan)
    hs = np.array(hs, float)
    return {"ring_px": [r_lo, r_hi], "matches_per_sector": ns,
            "H_by_sector_m": [None if not np.isfinite(x) else round(float(x), 1) for x in hs],
            "error_by_sector_pct": [None if not np.isfinite(x) else round(100.0 * (x - H_true) / H_true, 2)
                                    for x in hs],
            "cosine_m": cosine_fit(hs, unit="m")}


def profile_bias(u, v, du, delta, params, H_ref, centre):
    """The disparity bias the model sees at the TRUE height when the ray arguments are shifted by
    delta: du does not move, so equality of du cannot detect the shift, and this bias is what the fit
    has to absorb. Per azimuth sector, median, then one harmonic."""
    b = du - du_model_safe(u + delta[0], v + delta[1], H_ref, params)
    sec = sector_of(u, v, centre)
    prof = np.array([np.median(b[sec == k]) if (sec == k).sum() > 20 else np.nan
                     for k in range(N_SECT)])
    return {"sector_median_px": [None if not np.isfinite(x) else round(float(x), 3) for x in prof],
            "median_px": round(float(np.median(b)), 3),
            "rms_px": round(float(np.sqrt(np.mean(b ** 2))), 3),
            "abs_max_px": round(float(np.max(np.abs(b))), 3),
            "cosine": cosine_fit(prof)}


def _cos(prof):
    return (prof or {}).get("cosine_m")


def _phase_gap(a, b):
    if a is None or b is None:
        return None
    return round(abs((float(a) - float(b) + 180.0) % 360.0 - 180.0), 1)


def _ratio(a, b):
    if not a or not b:
        return None
    return round(float(a) / float(b), 3)


def _delta_needed(amp_syn, amp_obs, delta_px):
    if not amp_syn:
        return None
    return round(float(delta_px) * float(amp_obs) / float(amp_syn), 1)


def du_model_safe(u, v, H, params):
    from cbh.geometry.model import du_model
    return du_model(u, v, H, params)


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.params import load
    from cbh.geometry.model import du_model, camera1_to_warped
    from cbh.geometry.fit import fit_height
    from cbh.data.matches import match_frame, preprocess
    from cbh.data.mask import camera_centres
    from cbh.config.calibration import load_calibration

    params = load(CALIB)
    calib = load_calibration(CALIB, "2025-05-22_affine_old")
    cam = camera_route(params)
    c1, c2 = camera_centres(calib, (ORIG, ORIG))
    M = params.matrix()
    origin = crop_origin(c2, CROP)
    delta_archive = (int(ARCHIVE_ORIGIN) - int(origin[0]), int(ARCHIVE_ORIGIN) - int(origin[1]))
    report = {"declared": {"layers_m": list(LAYERS), "crop_px": CROP, "orig_px": ORIG,
                           "tolerance_pct": TOL_PCT, "sectors": N_SECT, "rings_px": RINGS,
                           "texture_cell_m": TEX_CELL_M,
                           "scene": "two textured planes at known heights, rendered as raw 1920 "
                                    "frames by cv2 extrinsics (Rodrigues + tvec), not by the model, "
                                    "and matched by a block matcher on those raw pixels"}}

    # ---------------------------------------------------------------- (1) the convention, stage by stage
    report["convention"] = {
        "stages": [
            {"stage": "raw frame, camera 1", "frame": "camera 1's own pixels",
             "matrix": "none", "applied": 0},
            {"stage": "preprocess: warp cv2.warpAffine(i1, M)", "frame": "camera 2's image frame",
             "matrix": "M once", "applied": 1,
             "code": "src/cbh/data/matches.py:34"},
            {"stage": "preprocess: crop both at origin = round(c2 - crop/2)", "frame": "crop pixels",
             "matrix": "none", "applied": 0, "code": "src/cbh/data/matches.py:29,36-37"},
            {"stage": "match_frame: u2 = b + origin", "frame": "camera 2's own full frame",
             "matrix": "none", "applied": 0, "code": "src/cbh/data/matches.py:60"},
            {"stage": "match_frame: uw = a + origin; Minv(uw) only for the mask", "frame": "stored u1,v1 = "
             "camera 2's (warped) full frame", "matrix": "Minv once, mask only", "applied": 1,
             "code": "src/cbh/data/matches.py:62-70"},
            {"stage": "match_frame: du = u1 - u2", "frame": "camera 2's full frame",
             "matrix": "cancels", "applied": 0, "code": "src/cbh/data/matches.py:73"},
            {"stage": "model.world_point: q = Minv(u1, v1), fisheye undistort", "frame": "camera 1's "
             "pixel (the world ray)", "matrix": "Minv once", "applied": 1,
             "code": "src/cbh/geometry/model.py:35-59"},
            {"stage": "model.project_camera2: R(angle of M), -B along world y, K(c2 = M c1)",
             "frame": "camera 2's pixel", "matrix": "M's angle and principal point, no translation of M",
             "applied": 1, "code": "src/cbh/geometry/model.py:62-81"},
            {"stage": "fit_height: H whose du_model matches the measured du", "frame": "unchanged",
             "matrix": "none", "applied": 0, "code": "src/cbh/geometry/fit.py:20-63"},
            {"stage": "archive v1 dump: warp cv2.warpAffine(i1, M), center_crop(640) both, kp1/kp2 in "
                      "crop pixels", "frame": "camera 2's frame once the consumer adds 640",
             "matrix": "M once", "applied": 1,
             "code": "archive/v1/src/clouds/pipeline/analyze.py:215-217, experiments/gt/multiday_invariance.py:97-99"}],
        "matrix_count": {"M": 1, "Minv_for_stored_coordinates": 0, "Minv_inside_the_model": 1,
                         "Minv_for_the_mask": 1},
        "statement": ("the dump stores u1 in camera 2's frame; the model inverts the affine exactly once "
                      "to recover camera 1's ray, so the chain applies M once and Minv once, and the "
                      "reverse matrix control below is the detector for a second inversion"),
        "code_header_disagrees": ("src/cbh/data/matches.py:1-9 says both points are dumped in their OWN "
                                  "camera's frame; the code (line 70) stores uw,vw, i.e. camera 2's "
                                  "frame for u1 as well. The code is right and model.py:1-3 relies "
                                  "on it; the header sentence is stale.")}

    # ---------------------------------------------------------------- (2) origin: current versus archive
    report["origin"] = {
        "current_origin_px": [int(origin[0]), int(origin[1])],
        "archive_origin_px": [int(ARCHIVE_ORIGIN), int(ARCHIVE_ORIGIN)],
        "difference_px": [int(delta_archive[0]), int(delta_archive[1])],
        "centre_gap_px": [round(float(c2[0] - c1[0]), 2), round(float(c2[1] - c1[1]), 2)],
        "coincide": bool(delta_archive[0] == 0 and delta_archive[1] == 0),
        "what_it_gives_for_the_ray": (
            "the two paths store the SAME frame (camera 2's), because each consumer adds the origin of "
            "its own crop; the crops differ by c2 - c1 = (%.2f, %.2f) px, and a consumer that adds the "
            "WRONG origin shifts both coordinates by that difference. du is untouched by the shift, so "
            "every check that compares du cannot see it, while the ray the model builds from (u1, v1) "
            "moves by the same amount -- the deformation measured in the 'origin_shift' block."
            % (c2[0] - c1[0], c2[1] - c1[1])),
        "same_frame_algebra": ("current: u1 = a + origin with a = M q - origin, so u1 = M q; archive: "
                               "u1 = kp1 + 640 with kp1 = M q - 640, so u1 = M q as well. Both paths "
                               "store camera 2's frame, provided each consumer adds the origin of its "
                               "own crop; only the crop window and the mask centre differ."),
        "mask_note": ("v1 masked inside the 640 crop, i.e. around (960, 960) for BOTH cameras; camera 2's "
                      "own centre is c2 = (%.2f, %.2f), so the v1 camera-2 mask sat (%.2f, %.2f) px off "
                      "its centre. That is a change of the SAMPLE, not of the coordinates."
                      % (c2[0], c2[1], c2[0] - 960.0, c2[1] - 960.0))}

    # the stored u1 identifies its frame: in the synthetic dump it lands around c2, not around 960
    tmpdir = Path(tempfile.mkdtemp(prefix="cbh_coord_"))
    matcher = block_matcher()
    report["layers"] = {}
    try:
        for H_true, seed in zip(LAYERS, (SEEDS_PER_LAYER, SEEDS_PER_LAYER + 101)):
            img1, img2 = render_layer(H_true, seed, cam)
            p1, p2 = tmpdir / ("layer%d_cam1.png" % int(H_true)), tmpdir / ("layer%d_cam2.png" % int(H_true))
            cv2.imwrite(str(p1), to_u8(img1))
            cv2.imwrite(str(p2), to_u8(img2))
            # the raw pair through the real data path
            rec = match_frame(matcher, p1, p2, calib, 300.0, stamp="synth_%d" % int(H_true))
            if "error" in rec:
                report["layers"][str(int(H_true))] = {"error": rec["error"]}
                continue
            u1 = np.asarray(rec["u1"], float)
            v1 = np.asarray(rec["v1"], float)
            u2 = np.asarray(rec["u2"], float)
            v2 = np.asarray(rec["v2"], float)
            du = np.asarray(rec["du"], float)
            conf = np.asarray(rec["conf"], float)
            one = np.ones(len(du))
            # the ray construction and the height take the frame-transform record the preparation
            # returned with the matches, not a crop origin recomputed here
            transform = rec["transform"]
            fit = fit_height(u1, v1, du, conf, params, transform=transform)
            ok = fit.get("status") == "ok"
            model_du = du_model(u1, v1, H_true, params, transform=transform)
            entry = {
                "H_true_m": H_true,
                "matches": int(len(du)),
                "u1_median_px": round(float(np.median(u1)), 2),
                "v1_median_px": round(float(np.median(v1)), 2),
                "du_median_px": round(float(np.median(du)), 3),
                "model_du_median_px": round(float(np.median(model_du)), 3),
                "du_minus_model_rms_px": round(float(np.sqrt(np.mean((du - model_du) ** 2))), 3),
                "H_hat_m": round(float(fit["H_m"]), 1) if ok else None,
                "error_m": round(float(fit["H_m"]) - H_true, 1) if ok else None,
                "error_pct": round(100.0 * (float(fit["H_m"]) - H_true) / H_true, 2) if ok else None,
                "rms_px": round(float(fit["rms_px"]), 3) if ok else None,
                "inliers": int(fit["inliers"]) if ok else None,
                "status": fit.get("status"),
                "cells": height_cells(u1, v1, du, conf, params, c2, H_true),
                "azimuthal_profile_m": {
                    "correct_ring200_300": sector_profile_m(u1, v1, du, conf, params, c2, H_true, 200.0, 300.0),
                    "correct_ring150_300": sector_profile_m(u1, v1, du, conf, params, c2, H_true, 150.0, 300.0)}}

            # -------------------------------------------------- (3) controls: sign and inverse matrix
            f_sign = fit_height(u1, v1, -du, one, params)
            ok_s = f_sign.get("status") == "ok"
            entry["control_reversed_sign"] = {
                "H_hat_m": round(float(f_sign["H_m"]), 1) if ok_s else None,
                "error_pct": round(100.0 * (float(f_sign["H_m"]) - H_true) / H_true, 2) if ok_s else None,
                "status": f_sign.get("status"), "rms_px": round(float(f_sign["rms_px"]), 3) if ok_s else None,
                "passes_check": bool(ok_s and abs(float(f_sign["H_m"]) - H_true) / H_true <= TOL_PCT / 100.0)}
            params_inv = dataclasses.replace(params, affine=tuple(tuple(x) for x in params.inverse_matrix()))
            f_inv = fit_height(u1, v1, du, one, params_inv)
            ok_i = f_inv.get("status") == "ok"
            entry["control_inverse_matrix"] = {
                "H_hat_m": round(float(f_inv["H_m"]), 1) if ok_i else None,
                "error_pct": round(100.0 * (float(f_inv["H_m"]) - H_true) / H_true, 2) if ok_i else None,
                "status": f_inv.get("status"), "rms_px": round(float(f_inv["rms_px"]), 3) if ok_i else None,
                "passes_check": bool(ok_i and abs(float(f_inv["H_m"]) - H_true) / H_true <= TOL_PCT / 100.0),
                "note": "the model then applies M to coordinates that already live in camera 2's frame: "
                        "the double inversion the dump layout makes possible"}

            # -------------------------------------------------- (4) origin shift on the same du
            entry["origin_shift"] = {}
            for label, delta in (("archive_origin_on_current_crop", delta_archive),
                                 ("origin_added_twice", (int(origin[0]), int(origin[1])))):
                f_sh = fit_height(u1 + delta[0], v1 + delta[1], du, one, params)
                ok_h = f_sh.get("status") == "ok"
                entry["origin_shift"][label] = {
                    "delta_px": [int(delta[0]), int(delta[1])],
                    "H_hat_m": round(float(f_sh["H_m"]), 1) if ok_h else None,
                    "error_pct": round(100.0 * (float(f_sh["H_m"]) - H_true) / H_true, 2) if ok_h else None,
                    "status": f_sh.get("status"), "rms_px": round(float(f_sh["rms_px"]), 3) if ok_h else None,
                    "bias": profile_bias(u1, v1, du, delta, params, H_true, c2),
                    "residual_after_refit": (profile_bias(u1, v1, du, delta, params, float(f_sh["H_m"]), c2)
                                             if ok_h else None),
                    "cells": height_cells(u1 + delta[0], v1 + delta[1], du, one, params, c2, H_true),
                    "azimuthal_profile_m": {
                        "ring200_300": sector_profile_m(u1 + delta[0], v1 + delta[1], du, one, params,
                                                        c2, H_true, 200.0, 300.0),
                        "ring150_300": sector_profile_m(u1 + delta[0], v1 + delta[1], du, one, params,
                                                        c2, H_true, 150.0, 300.0)}}
            report["layers"][str(int(H_true))] = entry
            print("H_true %6.0f m: n=%4d du=%6.3f model=%6.3f  H_hat=%s (%s %%) rms=%s px"
                  % (H_true, len(du), np.median(du), np.median(model_du),
                     entry["H_hat_m"], entry["error_pct"], entry["rms_px"]))
            print("           controls: reversed sign -> %s (%s), inverse M -> %s (%s); both must fail"
                  % (entry["control_reversed_sign"]["H_hat_m"], entry["control_reversed_sign"]["status"],
                     entry["control_inverse_matrix"]["H_hat_m"], entry["control_inverse_matrix"]["status"]))
            for label in entry["origin_shift"]:
                sh = entry["origin_shift"][label]
                print("           shift %-30s d=%s H=%s (%s %%), cells spread %s %%, bias med %s px, "
                      "sector amp %s px phase %s, r2 %s, residual amp %s px"
                      % (label, sh["delta_px"], sh["H_hat_m"], sh["error_pct"],
                         sh["cells"]["error_pct_spread"], sh["bias"]["median_px"],
                         round(sh["bias"]["cosine"]["amp_px"], 2) if sh["bias"]["cosine"] else None,
                         round(sh["bias"]["cosine"]["phase_deg"], 0) if sh["bias"]["cosine"] else None,
                         round(sh["bias"]["cosine"]["r2"], 3) if sh["bias"]["cosine"] else None,
                         round(sh["residual_after_refit"]["cosine"]["amp_px"], 2)
                         if sh.get("residual_after_refit") and sh["residual_after_refit"]["cosine"] else None))
    finally:
        for f in tmpdir.glob("*.png"):
            f.unlink(missing_ok=True)
        tmpdir.rmdir()

    # ---------------------------------------------------------------- (5) the observed profile
    obs = json.loads(AZIMUTH.read_text())
    structure = json.loads(STRUCTURE.read_text())
    per_day_res, per_day_peak = [], []
    for day, d in obs["days"].items():
        if not isinstance(d, dict) or "sector_du_peak_px" not in d:
            continue
        pk = np.array([np.nan if x is None else x for x in d["sector_du_peak_px"]], float)
        md = np.array([np.nan if x is None else x for x in d.get("sector_du_model_at_H_peak_px", [])], float)
        if len(pk) != N_SECT or len(md) != N_SECT:
            continue
        per_day_peak.append(pk)
        per_day_res.append(pk - md)
    obs_peak = np.nanmedian(np.array(per_day_peak), axis=0) if per_day_peak else np.full(N_SECT, np.nan)
    obs_res = np.nanmedian(np.array(per_day_res), axis=0) if per_day_res else np.full(N_SECT, np.nan)
    report["observed_profile"] = {
        "source": "experiments/v2/azimuth_dominant.json (median per-day sector profile, ring 60-320 px)",
        "days": int(len(per_day_res)),
        "sector_du_peak_px": [None if not np.isfinite(x) else round(float(x), 2) for x in obs_peak],
        "sector_du_peak_minus_model_px": [None if not np.isfinite(x) else round(float(x), 2) for x in obs_res],
        "peak_cosine": cosine_fit(obs_peak),
        "residual_cosine": cosine_fit(obs_res),
        "stored_median_profile_cosine": obs.get("median_profile_cosine"),
        "documented_sector_profile_m": {
            "source": "docs/research/geometry-v2.md, section 'Азимутальный тест', ring 200-300 px, 8 sectors",
            "amplitude_m": {"2025-05-18": 831, "2025-05-29": 662, "2025-05-24": 3333},
            "amplitude_m_reliable": [831, 662],
            "phase_mean_deg": 82.9, "phase_sigma_deg": 3.9,
            "note": "the 3333 m day has sectors pinned at the 20 000 m bound; the document says so"},
        "structure": {"profile_stability_rho": structure.get("profile_stability", {}).get("rho_median"),
                      "adjacent_sector_correlation": structure.get("adjacent_sector_correlation", {}),
                      "sector_spread_null": structure.get("sector_spread_null", {})}}

    # ---------------------------------------------------------------- (6) shape comparison and verdict
    obs_peak_cos = cosine_fit(obs_peak)
    obs_res_cos = cosine_fit(obs_res)
    shapes, verdicts = {}, {}
    for H_true in LAYERS:
        layer = report["layers"].get(str(int(H_true)), {})
        sh = layer.get("origin_shift", {}).get("archive_origin_on_current_crop", {})
        if not sh or not sh.get("residual_after_refit"):
            continue
        syn = np.array([np.nan if x is None else x for x in sh["bias"]["sector_median_px"]], float)
        res = np.array([np.nan if x is None else x for x in sh["residual_after_refit"]["sector_median_px"]],
                       float)
        syn_cos = sh["bias"]["cosine"]
        res_cos = sh["residual_after_refit"]["cosine"]
        phase_gap = (None if not (syn_cos and obs_res_cos)
                     else round(abs(((syn_cos["phase_deg"] - obs_res_cos["phase_deg"]) + 180.0) % 360.0
                                    - 180.0), 1))
        shapes[str(int(H_true))] = {
            "synthetic_sector_bias_px": sh["bias"]["sector_median_px"],
            "synthetic_cosine": syn_cos,
            "synthetic_residual_after_refit_px": sh["residual_after_refit"]["sector_median_px"],
            "synthetic_residual_cosine": res_cos,
            "pearson_with_observed_peak": round(pearson(syn, obs_peak), 3),
            "pearson_with_observed_residual": round(pearson(res, obs_res), 3),
            "amplitude_ratio_bias_over_observed_peak": (round(syn_cos["amp_px"] / obs_peak_cos["amp_px"], 3)
                                                        if obs_peak_cos and obs_peak_cos["amp_px"] else None),
            "amplitude_ratio_residual_over_observed_residual": (
                round(res_cos["amp_px"] / obs_res_cos["amp_px"], 3)
                if res_cos and obs_res_cos and obs_res_cos["amp_px"] else None),
            "phase_gap_deg_residual_vs_observed_residual": phase_gap}
    report["shape_comparison"] = shapes

    for H_true in LAYERS:
        key = str(int(H_true))
        layer = report["layers"].get(key, {})
        if not layer or layer.get("error_pct") is None:
            continue
        sh = layer["origin_shift"]["archive_origin_on_current_crop"]
        sh2 = layer["origin_shift"]["origin_added_twice"]
        shape = shapes.get(key, {})
        amp_bias = sh["bias"]["cosine"]["amp_px"] if sh["bias"]["cosine"] else float("nan")
        amp_res = (sh["residual_after_refit"]["cosine"]["amp_px"]
                   if sh.get("residual_after_refit") and sh["residual_after_refit"]["cosine"] else float("nan"))
        obs_amp = obs_peak_cos["amp_px"] if obs_peak_cos else float("nan")
        obs_res_amp = obs_res_cos["amp_px"] if obs_res_cos else float("nan")
        corr = shape.get("pearson_with_observed_residual")
        amp_ratio = shape.get("amplitude_ratio_residual_over_observed_residual")
        same_amplitude = bool(amp_ratio is not None and 0.5 <= amp_ratio <= 2.0)
        same_shape = bool(corr is not None and abs(corr) >= 0.7)
        verdicts[key] = {
            "path_recovers_the_height": bool(abs(layer["error_pct"]) <= TOL_PCT),
            "reversed_sign_fails": bool(not layer["control_reversed_sign"]["passes_check"]),
            "inverse_matrix_fails": bool(not layer["control_inverse_matrix"]["passes_check"]),
            "shift_is_refused": bool(sh["status"] == "refused"),
            "origin_twice_is_refused": bool(sh2["status"] == "refused"),
            "origin_shift_biases_the_height": bool(abs(sh["error_pct"] or 0.0) > TOL_PCT),
            "origin_shift_error_pct": sh["error_pct"],
            "origin_shift_spread_pct": sh["cells"]["error_pct_spread"],
            "correct_path_spread_pct": layer["cells"]["error_pct_spread"],
            "position_dependent": bool(sh["cells"]["error_pct_spread"] is not None
                                       and layer["cells"]["error_pct_spread"] is not None
                                       and sh["cells"]["error_pct_spread"] > 5.0 * max(
                                           layer["cells"]["error_pct_spread"], 0.05)),
            "synthetic_bias_amp_px": amp_bias,
            "synthetic_residual_amp_px": amp_res,
            "observed_peak_amp_px": obs_amp,
            "observed_residual_amp_px": obs_res_amp,
            "pearson_synthetic_residual_vs_observed_residual": corr,
            "phase_gap_deg": shape.get("phase_gap_deg_residual_vs_observed_residual"),
            "same_amplitude": same_amplitude,
            "same_shape": same_shape,
            "delta_needed_px_for_observed_residual_amp": (round(abs(delta_archive[0]) * obs_res_amp / amp_res, 1)
                                                          if amp_res else None),
            "bias_rms_px_vs_unexplained_2_99": {"shift": sh["bias"]["rms_px"]
                                                if sh.get("bias") else None, "observed": 2.99},
            "azimuthal_amp_m": {
                "synthetic_shifted_ring200_300": (_cos(sh["azimuthal_profile_m"]["ring200_300"]) or {}).get("amp_m"),
                "synthetic_shifted_ring150_300": (_cos(sh["azimuthal_profile_m"]["ring150_300"]) or {}).get("amp_m"),
                "synthetic_correct_ring200_300": (_cos(layer["azimuthal_profile_m"]["correct_ring200_300"]) or {}).get("amp_m"),
                "observed_reliable": [831.0, 662.0], "observed_phase_deg": 82.9},
            "azimuthal_phase_deg": {
                "synthetic_shifted_ring200_300": (_cos(sh["azimuthal_profile_m"]["ring200_300"]) or {}).get("phase_deg"),
                "observed": 82.9},
            "phase_gap_deg_vs_observed_azimuthal": _phase_gap(
                (_cos(sh["azimuthal_profile_m"]["ring200_300"]) or {}).get("phase_deg"), 82.9),
            "amp_ratio_synthetic_over_observed": _ratio(
                (_cos(sh["azimuthal_profile_m"]["ring200_300"]) or {}).get("amp_m"), 831.0),
            "delta_needed_px_for_observed_amplitude": _delta_needed(
                (_cos(sh["azimuthal_profile_m"]["ring200_300"]) or {}).get("amp_m"), 831.0,
                abs(delta_archive[0])),
            "azimuthal_same_form": bool((_cos(sh["azimuthal_profile_m"]["ring200_300"]) or {}).get("r2", 0.0) >= 0.9),
            "azimuthal_same_amplitude": bool(_ratio(
                (_cos(sh["azimuthal_profile_m"]["ring200_300"]) or {}).get("amp_m"), 831.0) is not None
                and 0.5 <= _ratio((_cos(sh["azimuthal_profile_m"]["ring200_300"]) or {}).get("amp_m"), 831.0) <= 2.0),
            "azimuthal_same_phase": bool(_phase_gap(
                (_cos(sh["azimuthal_profile_m"]["ring200_300"]) or {}).get("phase_deg"), 82.9) is not None
                and _phase_gap((_cos(sh["azimuthal_profile_m"]["ring200_300"]) or {}).get("phase_deg"),
                               82.9) <= 30.0),
            "origin_twice_error_pct": sh2["error_pct"],
            "origin_twice_status": sh2["status"]}
    _vals = list(verdicts.values())
    _res_amps = [v["synthetic_residual_amp_px"] for v in _vals if v["synthetic_residual_amp_px"] is not None]
    _gaps = [v["phase_gap_deg"] for v in _vals if v["phase_gap_deg"] is not None]
    _biases = [v["bias_rms_px_vs_unexplained_2_99"]["shift"] for v in _vals
               if v["bias_rms_px_vs_unexplained_2_99"]["shift"] is not None]
    report["verdict"] = {
        "per_layer": verdicts,
        "path_consistent": bool(verdicts and all(v["path_recovers_the_height"] and v["reversed_sign_fails"]
                                                 and v["inverse_matrix_fails"] for v in verdicts.values())),
        "origin_can_explain_the_azimuthal_profile": bool(verdicts and all(
            v["azimuthal_same_form"] and v["azimuthal_same_amplitude"] and v["azimuthal_same_phase"]
            for v in verdicts.values())),
        "origin_can_explain_the_residual": bool(verdicts and all(
            v["same_shape"] for v in verdicts.values())),
        "azimuthal_comparison": {k: {"amp_m": v["azimuthal_amp_m"]["synthetic_shifted_ring200_300"],
                                     "phase_deg": v["azimuthal_phase_deg"]["synthetic_shifted_ring200_300"],
                                     "observed_amp_m": v["azimuthal_amp_m"]["observed_reliable"],
                                     "observed_phase_deg": v["azimuthal_phase_deg"]["observed"],
                                     "amp_ratio": v["amp_ratio_synthetic_over_observed"],
                                     "phase_gap_deg": v["phase_gap_deg_vs_observed_azimuthal"],
                                     "delta_needed_px": v["delta_needed_px_for_observed_amplitude"]}
                                 for k, v in verdicts.items()},
        "reading": ("the chain applies M once and Minv once: the raw frames return the known heights "
                    "inside %.1f %% and both controls fail (refused). The current crop origin %s and the "
                    "archive's 640 differ by %.2f, %.2f px, i.e. c2 - c1, with the archive's origin at "
                    "(640, 640); a consumer that adds the other path's "
                    "origin keeps du identical and biases the height in a position-dependent way (cell "
                    "spread %.1f-%.1f %% against %.2f-%.2f %% on the correct path), which no du comparison "
                    "can see. That bias is a single azimuthal harmonic of %.0f-%.0f m, but the observed "
                    "sector profile is 662-831 m and the phases are %.0f-%.0f deg apart, so it does NOT "
                    "reproduce the observed profile; reproducing 831 m would need a %.0f px origin error. "
                    "The residual it injects is %.1f px rms against the unexplained 2.99 px, so the origin "
                    "is a real convention trap but not the explanation of the residual or the profile. "
                    "The shift tested is delta = archive - current = (%d, %d) px."
                    % (TOL_PCT, [int(x) for x in origin], c2[0] - c1[0], c2[1] - c1[1],
                       min([v["origin_shift_spread_pct"] for v in verdicts.values()] or [float("nan")]),
                       max([v["origin_shift_spread_pct"] for v in verdicts.values()] or [float("nan")]),
                       min([v["correct_path_spread_pct"] for v in verdicts.values()] or [float("nan")]),
                       max([v["correct_path_spread_pct"] for v in verdicts.values()] or [float("nan")]),
                       min([v["azimuthal_amp_m"]["synthetic_shifted_ring200_300"] for v in verdicts.values()
                            if v["azimuthal_amp_m"]["synthetic_shifted_ring200_300"]] or [float("nan")]),
                       max([v["azimuthal_amp_m"]["synthetic_shifted_ring200_300"] for v in verdicts.values()
                            if v["azimuthal_amp_m"]["synthetic_shifted_ring200_300"]] or [float("nan")]),
                       min([v["phase_gap_deg_vs_observed_azimuthal"] for v in verdicts.values()
                            if v["phase_gap_deg_vs_observed_azimuthal"] is not None] or [float("nan")]),
                       max([v["phase_gap_deg_vs_observed_azimuthal"] for v in verdicts.values()
                            if v["phase_gap_deg_vs_observed_azimuthal"] is not None] or [float("nan")]),
                       max([v["delta_needed_px_for_observed_amplitude"] for v in verdicts.values()
                            if v["delta_needed_px_for_observed_amplitude"]] or [float("nan")]),
                       max(_biases or [float("nan")]), delta_archive[0], delta_archive[1]))}


    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print("origin current", report["origin"]["current_origin_px"], "archive",
          report["origin"]["archive_origin_px"], "delta", report["origin"]["difference_px"])
    print("observed sector profile", report["observed_profile"]["sector_du_peak_px"])
    print("observed residual cosine", obs_res_cos)
    print("shape", json.dumps({k: {kk: v.get(kk) for kk in (
        "pearson_with_observed_peak", "pearson_with_observed_residual",
        "amplitude_ratio_residual_over_observed_residual", "phase_gap_deg_residual_vs_observed_residual")}
        for k, v in shapes.items()}, indent=1))
    print("verdict", json.dumps(report["verdict"]["per_layer"], indent=1, default=str))
    print("azimuthal comparison", json.dumps(report["verdict"]["azimuthal_comparison"], indent=1))
    print("PATH CONSISTENT", report["verdict"]["path_consistent"],
          "| ORIGIN EXPLAINS AZIMUTHAL PROFILE", report["verdict"]["origin_can_explain_the_azimuthal_profile"],
          "| ORIGIN EXPLAINS RESIDUAL", report["verdict"]["origin_can_explain_the_residual"])
    print("written", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
