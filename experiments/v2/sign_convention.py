# PURPOSE: Settle the SIGN of the disparity independently of the reference. The pipeline measures
#          du = u1 - u2 (camera 1's view in camera 2's frame minus camera 2's own view) and fits a
#          plane height H on it; the frame series shows a strong ANTI-correlation with the
#          ceilometer. A sign-convention error (subtraction order, or the direction of the
#          calibration affine) would flip that relation while leaving |du| and the heights looking
#          plausible, so the sign has to be anchored by something other than the fit and the
#          reference. This script does three things and nothing else:
#          (1) names the acting convention from the code and the calibration (no measurement);
#          (2) measures du a SECOND time, without the matcher and without the height model:
#              camera 1 is warped into camera 2's frame with the declared affine (the same
#              operation matches.py performs) and the offset of the cloud pattern between the two
#              images is read by block matching; the cloud's own drift between frames 10 s apart is
#              measured in both frames, which is what tells whether the offset is a stationary
#              parallax or a motion artefact;
#          (3) recomputes the relation with the reference under the two REVERSED conventions --
#              R1 the subtraction is flipped but the rig is not (du -> -du), and R2 the whole rig is
#              mirrored (du -> -du AND the forward model -> -forward model) -- on the frame-median
#              series and on the LOWER mode.
# INPUTS: archive/v1/configs/calib (frozen affine), ~/.cache/cbh/v2/dumps (per-match u1,v1,u2,v2,du),
#         experiments/v2/series_23days.json (frame median du, fitted H_m, h_ref),
#         experiments/v2/disparity_modes.json (lower mode per frame),
#         ~/clouds_data/snapshots-*.7z (READ ONLY: the two cameras' frames at the same instants),
#         src/cbh/geometry/model.py, fit.py, params.py, experiments/v2/rig_vector.py (block matcher).
# OUTPUTS: experiments/v2/sign_convention.json, tables on stdout.
# KEYWORDS: disparity, sign, convention, epipole, block_matching, cloud_drift, lower_mode, reference
from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
MODES = REPO / "experiments" / "v2" / "disparity_modes.json"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
OUT = REPO / "experiments" / "v2" / "sign_convention.json"
ARCHIVES = Path.home() / "clouds_data"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "v2"))
import rig_vector as rv  # noqa: E402  bandpass, subpixel_peak: the block matcher, reused

# ------------------------------------------------------------------ declared before the measurement
# The image check: three days x three 1-minute blocks, the archive's own 10 s cadence. A patch grid
# of the same geometry the rig-vector work used (96 px template, 60 px search, 50 px step), inside a
# 260 px cap around camera 2's principal point -- inside the 300 px mask, and outside the folded part
# of the fisheye where a radius has two elevations.
IMAGE_DAYS = ("2025-05-24", "2025-05-30", "2025-06-03")
IMAGE_BLOCKS = ((11, 5), (12, 20), (13, 35))
PATCH, SEARCH, STEP, CAP_PX = 96, 60, 50.0, 260.0
SCORE_MIN = 0.5          # lower than rig_vector's 0.7: the sky is faint; the median over patches is the estimate
MIN_PATCHES = 20
# The dump sample for the per-match statistics: six days, all frames, read from the cached dumps.
DUMP_DAYS = ("2025-05-15", "2025-05-18", "2025-05-21", "2025-05-24", "2025-05-30", "2025-06-03")
# The fit under the reversed conventions: two days, every 15th frame -- the fit is the slow part.
FIT_DAYS = ("2025-05-18", "2025-05-24")
FIT_STRIDE = 15
R_INNER_PX = 260.0       # the radial band used for the per-match sign statistics
SERIES_F, SERIES_B = 654.0, 45.0   # cbh.geometry.params defaults, the values the series was built with


def r(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 5:
        return float("nan"), int(len(a))
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return (float((ra * rb).sum() / den) if den else float("nan")), int(len(a))

# --------------------------------------------------------------------------------- (1) the convention
def convention(params):
    from cbh.geometry.model import du_model
    M = params.matrix()
    ang = math.atan2(M[1, 0], M[0, 0])
    # camera 1's centre as seen from camera 2 is the vector +B along world y; its image is the epipole.
    c, s = math.cos(ang), math.sin(ang)
    d = np.array([[0.0, params.b_m, 0.0]])
    dx, dy, dz = c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1], d[:, 2]
    pts = np.stack([dx, dy, dz], 1).reshape(-1, 1, 3)
    K2 = np.array([[params.f_px, 0, params.c2[0]], [0, params.f_px, params.c2[1]], [0, 0, 1]], float)
    proj, _ = cv2.fisheye.projectPoints(pts, np.zeros(3), np.zeros(3), K2,
                                        np.array(params.k, float).reshape(4, 1))
    ep = proj.reshape(-1, 2)[0]
    field = {}
    for H in (1000.0, 2000.0, 4000.0):
        us = np.array([params.c2[0] - 250, params.c2[0], params.c2[0] + 250])
        vs = np.full_like(us, params.c2[1])
        du = du_model(us, vs, H, params)
        field[str(int(H))] = {"u_px": [r(u, 1) for u in us], "du_px": [r(x, 3) for x in du],
                              "du_centre_over_edge": r(du[1] / du[0], 3)}
    return {
        "statement": ("du = u1 - u2 in CAMERA 2's image frame: u1 is camera 1's own pixel mapped "
                      "through the calibration affine into camera 2's frame, u2 is camera 2's own "
                      "pixel. Positive du means camera 1's image of the point lies to the RIGHT of "
                      "camera 2's image of the same point."),
        "code": {
            "src/cbh/data/matches.py:59-73": ("u2 = b + origin (camera 2's own frame); u1 = Minv @ "
                                             "(a + origin); both stored in camera 2's frame; "
                                             "du = u1_out - u2"),
            "src/cbh/geometry/model.py:84-89": ("du_model = u - p2: the same warped u minus camera "
                                                "2's projection, both in camera 2's frame"),
            "src/cbh/geometry/model.py:51-59": ("world_point: camera 1 at the world origin looking up, "
                                                "the dump's (u,v) mapped back to camera 1 by Minv, the "
                                                "plane at z = H"),
            "src/cbh/geometry/model.py:69": "camera 2 displaced by -b_m along world y (oy = -params.b_m)",
            "src/cbh/geometry/model.py:72": "camera 2's sensor rotated by atan2(M[1,0], M[0,0]) + roll",
            "src/cbh/geometry/params.py:31": "affine declared camera 1 -> camera 2 image frame",
            "src/cbh/geometry/fit.py:35": "the height is the H whose du_model matches the observed du",
            "experiments/v2/disparity_modes.py:228": "paraxial closed form H = f*B/median(du)",
        },
        "numbers": {
            "f_px": params.f_px, "a_dist": params.k[0], "b_m": params.b_m,
            "c1": [r(params.c1[0], 2), r(params.c1[1], 2)],
            "c2": [r(params.c2[0], 2), r(params.c2[1], 2)],
            "affine": [[r(x, 6) for x in row] for row in M],
            "affine_angle_deg": r(math.degrees(ang), 4),
            "affine_det": r(float(np.linalg.det(M[:2, :2])), 6),
            "epipole_camera1_in_camera2_px": [r(ep[0], 2), r(ep[1], 2)],
            "epipole_radius_px": r(float(np.hypot(ep[0] - params.c2[0], ep[1] - params.c2[1])), 2),
            "epipole_side": "left of c2 (u < c2 u)" if ep[0] < params.c2[0] else "right of c2",
        },
        "du_model_at_fixed_height": field,
        "reading": ("camera 1's centre projects into camera 2's image at the epipole, 90 deg off the "
                    "optical axis; the parallax of any point above the rig points AWAY from it, so "
                    "du > 0 everywhere the line of sight is on camera 1's side of it -- i.e. over the "
                    "whole zenith cap the mask uses"),
    }


# ------------------------------------------------------------------- (2) the images: an independent du
def patches(centre, cap=CAP_PX, step=STEP):
    n = int(cap / step) + 1
    out = []
    for iy in range(-n, n + 1):
        for ix in range(-n, n + 1):
            cx, cy = centre[0] + ix * step, centre[1] + iy * step
            if math.hypot(cx - centre[0], cy - centre[1]) > cap:
                continue
            out.append((float(cx), float(cy)))
    return out


def displacements(base, target, centre):
    """Block-match base against target: the shift (dx,dy) of target's content relative to base."""
    b0 = rv.bandpass(base.astype(np.float32)); b1 = rv.bandpass(target.astype(np.float32))
    out = []
    for cx, cy in patches(centre):
        cxi, cyi = int(round(cx)), int(round(cy))
        h = PATCH // 2
        if (cxi - h - SEARCH < 0 or cyi - h - SEARCH < 0
                or cxi + h + SEARCH > base.shape[1] or cyi + h + SEARCH > base.shape[0]):
            continue
        tmpl = b0[cyi - h:cyi + h, cxi - h:cxi + h]
        x0, y0 = cxi - h - SEARCH, cyi - h - SEARCH
        search = b1[y0:y0 + PATCH + 2 * SEARCH, x0:x0 + PATCH + 2 * SEARCH]
        if search.shape != (PATCH + 2 * SEARCH, PATCH + 2 * SEARCH) or tmpl.shape != (PATCH, PATCH):
            continue
        res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, ml = cv2.minMaxLoc(res)
        if mx < SCORE_MIN:
            continue
        dx, dy = rv.subpixel_peak(res, ml)
        out.append((dx, dy, float(mx)))
    return np.array(out, float).reshape(-1, 3)


def extract(day, hour, minute, cam, work):
    hits = sorted(ARCHIVES.glob(f"snapshots-{day}-*.7z"))
    if not hits:
        return []
    pat = f"snapshots-{day}/img-{day}T{hour:02d}-{minute:02d}-*{cam}.jpg"
    out = work / f"{day}_{hour:02d}{minute:02d}_{cam}"
    out.mkdir(parents=True, exist_ok=True)
    if not any(out.glob("*.jpg")):
        subprocess.run(["7z", "e", "-y", str(hits[0]), pat, f"-o{out}"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return sorted(out.glob(f"img-*{cam}.jpg"))


def dump_du(day, stamp):
    path = V2 / f"{day}_kornia_loftr.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=True) as d:
        stamps = [str(s) for s in d["stamps"]]
        if stamp not in stamps:
            return None
        return float(np.median(np.asarray(d["du"][stamps.index(stamp)], float)))

def instrument_control(params, work):
    """A known shift must come back with its own sign: the block matcher's negative control."""
    f1 = extract(IMAGE_DAYS[0], IMAGE_BLOCKS[0][0], IMAGE_BLOCKS[0][1], "devID1", work)
    a = cv2.imread(str(f1[0]), cv2.IMREAD_GRAYSCALE)
    w = cv2.warpAffine(a, params.matrix(), dsize=(a.shape[1], a.shape[0]))
    known = (5.5, -3.25)
    shifted = cv2.warpAffine(w, np.array([[1.0, 0.0, known[0]], [0.0, 1.0, known[1]]], float),
                             dsize=(a.shape[1], a.shape[0]))
    d = displacements(w, shifted, (params.c2[0], params.c2[1]))
    return {"known_shift_px": list(known),
            "measured_shift_px": [r(np.median(d[:, 0])), r(np.median(d[:, 1]))] if len(d) else None,
            "n": int(len(d)), "du_of_the_control_px": r(-np.median(d[:, 0])) if len(d) else None,
            "reading": ("the instrument returns the known shift with its own sign, so a positive "
                        "du_img below means camera 1's warped content lies to the right of camera "
                        "2's content")}


def image_summary(rows):
    fr = [f for row in rows for f in row.get("frames", [])]
    du = [f["du_img_px"] for f in fr if f["du_img_px"] is not None]
    dif = [f["du_dump_px"] - f["du_img_px"] for f in fr
           if f["du_img_px"] is not None and f["du_dump_px"] is not None]
    dr = [p for row in rows for p in row.get("pairs", [])]
    return {"frames": len(fr), "frames_with_positive_du": int(sum(1 for x in du if x > 0)),
            "du_median_px": r(np.median(du)) if du else None,
            "du_range_px": [r(np.min(du)), r(np.max(du))] if du else None,
            "paired_frames_with_dump": len(dif),
            "paired_diff_vs_dump_median_px": r(np.median(dif)) if dif else None,
            "paired_diff_vs_dump_max_abs_px": r(np.max(np.abs(dif))) if dif else None,
            "drift_pairs": len(dr),
            "drift_median_px_per_10s": r(np.median([float(np.hypot(*p["drift_cam2_px"])) for p in dr]))
            if dr else None,
            "drift_warped_vs_cam2_median_diff_px": r(np.median([p["drift_diff_px"] for p in dr]))
            if dr else None}


def image_check(params, work):
    M = params.matrix()
    c2 = (float(params.c2[0]), float(params.c2[1]))
    rows = []
    for day in IMAGE_DAYS:
        for hour, minute in IMAGE_BLOCKS:
            f1 = extract(day, hour, minute, "devID1", work)
            f2 = extract(day, hour, minute, "devID2", work)
            if len(f1) < 2 or len(f2) != len(f1):
                rows.append({"day": day, "block": "%02d:%02d" % (hour, minute), "error": "archive"})
                continue
            frames, pairs = [], []
            warped_prev = cam2_prev = None
            for p1, p2 in zip(f1, f2):
                a = cv2.imread(str(p1), cv2.IMREAD_GRAYSCALE)
                b = cv2.imread(str(p2), cv2.IMREAD_GRAYSCALE)
                if a is None or b is None:
                    continue
                w = cv2.warpAffine(a, M, dsize=(a.shape[1], a.shape[0]))
                d = displacements(w, b, c2)
                # d[:, 0] is the shift of CAMERA 2's content relative to the warped camera-1
                # template, i.e. u2 - u1; the dump's du is u1 - u2, so the sign is taken here and
                # the instrument's own sign is proved by instrument_control() below.
                stamp = "img-" + p2.name.replace("img-", "")[: -len("devID2.jpg")]
                dump = dump_du(day, stamp)
                frames.append({"stamp": stamp, "n": int(len(d)),
                               "du_img_px": r(-np.median(d[:, 0])) if len(d) else None,
                               "du_iqr_px": r(np.percentile(d[:, 0], 75) - np.percentile(d[:, 0], 25))
                               if len(d) else None,
                               "dv_img_px": r(-np.median(d[:, 1])) if len(d) else None,
                               "du_dump_px": None if dump is None else r(dump)})
                if warped_prev is not None and len(d) >= MIN_PATCHES:
                    mw = displacements(warped_prev, w, c2)     # the cloud's drift, warped frame
                    m2 = displacements(cam2_prev, b, c2)       # the cloud's drift, camera 2's frame
                    if len(mw) >= MIN_PATCHES and len(m2) >= MIN_PATCHES:
                        dw, d2 = np.median(mw[:, 0]), np.median(m2[:, 0])
                        dwy, d2y = np.median(mw[:, 1]), np.median(m2[:, 1])
                        pairs.append({"dt_s": 10.0,
                                      "drift_warped_px": [r(dw), r(dwy)],
                                      "drift_cam2_px": [r(d2), r(d2y)],
                                      "drift_diff_px": r(float(np.hypot(dw - d2, dwy - d2y))),
                                      "n": int(min(len(mw), len(m2)))})
                warped_prev, cam2_prev = w, b
            rows.append({"day": day, "block": "%02d:%02d" % (hour, minute),
                         "frames": frames, "pairs": pairs})
    return rows


# ---------------------------------------------------------------------------- (3) the reverse conventions
def reversed_series():
    series = json.load(open(SERIES))
    du = np.array([np.nan if f.get("du_med_px") is None else f["du_med_px"]
                   for f in series["frames"]], float)
    href = np.array([np.nan if f.get("h_ref") is None else f["h_ref"] for f in series["frames"]], float)
    hm = np.array([np.nan if f.get("H_m") is None else f["H_m"] for f in series["frames"]], float)
    h_par = SERIES_F * SERIES_B / np.where(du > 0, du, np.nan)
    rho_du, n_du = spearman(du, href)
    rho_par, n_par = spearman(h_par, href)
    rho_fit, _ = spearman(hm, href)
    h_ok = np.isfinite(h_par)
    return {
        "estimator": "frame median du (f*B/du paraxially, H_m fitted)",
        "frames": int(len(du)), "frames_with_reference": int(n_du),
        "present": {"rho_du_vs_ref": r(rho_du, 3), "rho_H_par_vs_ref": r(rho_par, 3),
                    "rho_H_fit_vs_ref": r(rho_fit, 3),
                    "frames_with_positive_du": int(n_par),
                    "H_par_median_m": r(np.nanmedian(h_par), 1),
                    "H_fit_median_m": r(np.nanmedian(hm), 1),
                    "share_H_par_in_300_10000": r(float(np.nanmean((h_par > 300) & (h_par < 10000))), 4)},
        "R1_subtraction_flipped_only": {
            "H_par_median_m": r(np.nanmedian(-h_par), 1),
            "rho_H_par_vs_ref": r(-rho_par, 3),
            "share_H_par_in_300_10000": r(float(np.nanmean((-h_par > 300) & (-h_par < 10000))), 4),
            "note": ("du -> -du with the forward model unchanged: the height is -H, so the correlation "
                     "flips AND the heights are below the rig")},
        "R2_rig_mirrored": {
            "rho_H_par_vs_ref": r(rho_par, 3), "H_par_median_m": r(np.nanmedian(h_par), 1),
            "note": "du -> -du AND the forward model -> -forward model: the same problem, nothing moves"},
    }


def reversed_lower():
    modes = json.load(open(MODES))
    frames = [f for f in modes["frames"] if f.get("du_low_px") and f.get("h_ref") is not None]
    du = np.array([f["du_low_px"] for f in frames], float)
    href = np.array([f["h_ref"] for f in frames], float)
    h_par = SERIES_F * SERIES_B / du
    rho, _ = spearman(h_par, href)
    return {
        "estimator": "lower mode du_low, f*B/du_low (the disparity_modes.py estimator)",
        "frames": int(len(frames)),
        "present": {"rho_H_low_vs_ref": r(rho, 3), "H_low_median_m": r(np.median(h_par), 1),
                    "du_low_median_px": r(np.median(du), 3),
                    "share_H_low_in_300_10000": r(float(np.mean((h_par > 300) & (h_par < 10000))), 4)},
        "R1_subtraction_flipped_only": {
            "rho_H_low_vs_ref": r(-rho, 3), "H_low_median_m": r(np.median(-h_par), 1),
            "share_H_low_in_300_10000": r(float(np.mean((-h_par > 300) & (-h_par < 10000))), 4)},
        "R2_rig_mirrored": {"rho_H_low_vs_ref": r(rho, 3),
                            "H_low_median_m": r(np.median(h_par), 1)},
    }

def reversed_fit(params):
    """The fit itself under the three conventions, on a subsample of cached frames."""
    from cbh.geometry.fit import fit_height
    mirror = dataclasses.replace(params, b_m=-params.b_m)
    rows = []
    for day in FIT_DAYS:
        path = V2 / (day + "_kornia_loftr.npz")
        with np.load(path, allow_pickle=True) as d:
            stamps = [str(s) for s in d["stamps"]]
            for i in range(0, len(stamps), FIT_STRIDE):
                du = np.asarray(d["du"][i], float)
                if len(du) < 300:
                    continue
                u1 = np.asarray(d["u1"][i], float); v1 = np.asarray(d["v1"][i], float)
                conf = np.asarray(d["conf"][i], float)
                base = fit_height(u1, v1, du, conf, params)
                r1 = fit_height(u1, v1, -du, conf, params)
                r2 = fit_height(u1, v1, -du, conf, mirror)
                rows.append({"day": day, "stamp": stamps[i], "n": int(len(du)),
                             "present": {"H": r(base.get("H_m"), 1), "status": base["status"],
                                         "rms_px": r(base.get("rms_px"), 2)},
                             "R1": {"H": r(r1.get("H_m"), 1), "status": r1["status"],
                                    "rms_px": r(r1.get("rms_px"), 2)},
                             "R2": {"H": r(r2.get("H_m"), 1), "status": r2["status"],
                                    "rms_px": r(r2.get("rms_px"), 2)}})

    def summarise(key):
        H = np.array([x[key]["H"] for x in rows if x[key]["H"] is not None], float)
        ok = np.array([x[key]["status"] == "ok" for x in rows], bool)
        return {"frames": int(len(rows)), "ok": int(ok.sum()),
                "H_median_m": r(np.median(H), 1) if H.size else None,
                "H_min_m": r(np.min(H), 1) if H.size else None,
                "H_max_m": r(np.max(H), 1) if H.size else None,
                "share_at_upper_bound": r(float(np.mean(H >= 19999.0)), 3) if H.size else None}
    dh = np.array([abs(x["present"]["H"] - x["R2"]["H"]) / max(x["present"]["H"], 1.0)
                   for x in rows if x["present"]["H"] and x["R2"]["H"]])
    return {"sample": rows[:8],
            "summary": {"present": summarise("present"), "R1": summarise("R1"),
                        "R2": summarise("R2"),
                        "R2_rel_H_change_median": r(np.median(dh), 4) if dh.size else None,
                        "R2_rel_H_change_max": r(np.max(dh), 4) if dh.size else None}}


# ------------------------------------------------------------------- (4) the sign in the cached matches
def match_sign(params):
    from cbh.geometry.model import du_model
    neg = tot = neg_in = tot_in = 0
    ratios = []
    for day in DUMP_DAYS:
        path = V2 / (day + "_kornia_loftr.npz")
        with np.load(path, allow_pickle=True) as d:
            for i in range(len(d["stamps"])):
                du = np.asarray(d["du"][i], float)
                u2 = np.asarray(d["u2"][i], float); v2 = np.asarray(d["v2"][i], float)
                if len(du) < 100:
                    continue
                ring = np.hypot(u2 - params.c2[0], v2 - params.c2[1]) <= R_INNER_PX
                neg += int((du < 0).sum()); tot += int(len(du))
                if ring.any():
                    neg_in += int((du[ring] < 0).sum()); tot_in += int(ring.sum())
                    H = float(np.clip(SERIES_F * SERIES_B / max(float(np.median(du)), 1e-6), 300, 20000))
                    edge = float(du_model(np.array([params.c2[0] - 250.0]),
                                          np.array([params.c2[1]]), H, params)[0])
                    centre = float(du_model(np.array([params.c2[0]]),
                                            np.array([params.c2[1]]), H, params)[0])
                    if edge > 0:
                        ratios.append(centre / edge)
    return {"days": list(DUMP_DAYS),
            "matcher_level": {"matches": tot, "negative_share": r(neg / max(tot, 1), 4)},
            "inside_260px": {"matches": tot_in, "negative_share": r(neg_in / max(tot_in, 1), 4)},
            "model_centre_over_edge_median": r(np.median(ratios), 3) if ratios else None,
            "note": ("the model puts du(centre) above du(r=250 px); the data's own radial profile is "
                     "in docs/research/geometry-v2.md, the ratio here is the sign test's control")}


# ------------------------------------------------------------------ (5) the cloud's motion: the physics
def motion_physics(params, image_rows):
    from cbh.geometry.model import project_camera2, camera1_to_warped
    H = 2000.0
    out = []
    K = np.array([[params.f_px, 0, params.c1[0]], [0, params.f_px, params.c1[1]], [0, 0, 1]], float)
    D = np.array(params.k, float).reshape(4, 1)
    for Y in (-600.0, -300.0, 0.0, 300.0, 600.0):
        P = np.array([[0.0, Y, H]])
        proj, _ = cv2.fisheye.projectPoints((P / H).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
        q = proj.reshape(-1, 2)
        w = camera1_to_warped(q, params)
        p2 = project_camera2(P, params)
        out.append({"Y_m": Y, "u_warped_px": r(w[0, 0], 3), "u_cam2_px": r(p2[0, 0], 3),
                    "du_px": r(w[0, 0] - p2[0, 0], 4)})
    drifts = [p["drift_cam2_px"] for row in image_rows for p in row.get("pairs", []) if p]
    dmag = [float(np.hypot(d[0], d[1])) for d in drifts if d[0] is not None]
    return {"along_baseline_scan": {"H_m": H, "points": out,
                                    "du_change_px": r(out[-1]["du_px"] - out[0]["du_px"], 4)},
            "drift_measured_px_per_10s": {"median": r(np.median(dmag), 2) if dmag else None,
                                          "max": r(np.max(dmag), 2) if dmag else None,
                                          "pairs": len(dmag)},
            "prediction": ("a cloud drifting along the baseline changes du only through the even "
                           "curvature term, so the drift direction cannot say which camera is "
                           "subtracted; a cloud RISING lowers du (du ~ f*B/H), and that is the only "
                           "motion that signs the relation between du and height")}


def main() -> int:
    from cbh.geometry.params import load
    params = load(CALIB)
    report = {"declared": {"image_days": list(IMAGE_DAYS),
                           "image_blocks": [list(b) for b in IMAGE_BLOCKS],
                           "patch_px": PATCH, "search_px": SEARCH, "step_px": STEP, "cap_px": CAP_PX,
                           "score_min": SCORE_MIN, "dump_days": list(DUMP_DAYS),
                           "fit_days": list(FIT_DAYS), "fit_stride": FIT_STRIDE}}
    report["convention"] = convention(params)
    with tempfile.TemporaryDirectory(prefix="sign_convention_") as tmp:
        report["instrument_control"] = instrument_control(params, Path(tmp))
        report["image_check"] = image_check(params, Path(tmp))
    report["image_summary"] = image_summary(report["image_check"])
    report["match_sign"] = match_sign(params)
    report["series_reversed"] = reversed_series()
    report["lower_mode_reversed"] = reversed_lower()
    report["fit_reversed"] = reversed_fit(params)
    report["motion"] = motion_physics(params, report["image_check"])
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")

    c = report["convention"]["numbers"]
    print("CONVENTION  du = u1 - u2 (camera 2 frame); f=%.0f B=%.0f angle=%.4f deg det=%.3f"
          % (c["f_px"], c["b_m"], c["affine_angle_deg"], c["affine_det"]))
    print("  epipole: u=%.1f v=%.1f r=%.1f px %s"
          % (c["epipole_camera1_in_camera2_px"][0], c["epipole_camera1_in_camera2_px"][1],
             c["epipole_radius_px"], c["epipole_side"]))
    for H, v in report["convention"]["du_model_at_fixed_height"].items():
        print("  du_model H=%5s m: %s px centre/edge %.3f"
              % (H, v["du_px"], v["du_centre_over_edge"]))
    print("INSTRUMENT CONTROL", json.dumps(report["instrument_control"], ensure_ascii=False))
    print("IMAGE CHECK (block matching: no matcher, no height model)")
    for row in report["image_check"]:
        if "error" in row:
            print("  %s %s %s" % (row["day"], row["block"], row["error"])); continue
        d = [f["du_img_px"] for f in row["frames"] if f["du_img_px"] is not None]
        dd = [f["du_dump_px"] - f["du_img_px"] for f in row["frames"]
              if f["du_img_px"] is not None and f["du_dump_px"] is not None]
        dr = [p["drift_cam2_px"] for p in row["pairs"]]
        print("  %s %s du_img %.2f px (iqr %.2f, n=%d) dump %.2f diff %.2f drift %s"
              % (row["day"], row["block"], np.median(d) if d else float("nan"),
                 np.median([f["du_iqr_px"] for f in row["frames"] if f["du_iqr_px"] is not None]) if d else 0.0,
                 len(d), np.median([f["du_dump_px"] for f in row["frames"]
                                    if f["du_dump_px"] is not None]) if dd else float("nan"),
                 np.median(dd) if dd else float("nan"), dr[:2]))
    print("IMAGE SUMMARY", json.dumps(report["image_summary"], ensure_ascii=False))
    print("MATCH SIGN", report["match_sign"]["matcher_level"],
          "inside 260 px", report["match_sign"]["inside_260px"])
    print("SERIES frame median", json.dumps(report["series_reversed"], ensure_ascii=False))
    print("SERIES lower mode", json.dumps(report["lower_mode_reversed"], ensure_ascii=False))
    print("FIT", json.dumps(report["fit_reversed"]["summary"], ensure_ascii=False))
    print("MOTION", json.dumps(report["motion"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



