# PURPOSE: A BLIND two-layer episode and the run of the layer instrument (cbh.geometry.layers) on
#          it, with two mandatory controls. The instrument is checked before it is applied to real
#          data: two planes at known heights, drifting in DIFFERENT directions, with the share of
#          matches of each layer changing from frame to frame so that the dominant mode changes
#          between frames. The frames are synthesised as RAW 1920 images (each pixel is a ray
#          through the frozen calibration, hit against the two planes and textured), so the
#          pipeline sees only pixels: the truth is not passed to the run, only to the judge.
#          Controls: (1) a deliberately wrong sign or a wrong wrap of the affine must break the
#          geometric stage; (2) a layer that does not cross the ceilometer's beam, and a foreign
#          reference series, must produce a REFUSAL of the lag, not a lag.
# INPUTS: archive/v1/configs/calib (the frozen calibration, read only); nothing from the corpus.
# OUTPUTS: experiments/v2/layer_tracking_blind.json (deterministic), tables on stdout.
# KEYWORDS: layers, blind_episode, synthetic_scene, layer_number, lag, controls, thresholds
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import cv2

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "layer_tracking_blind.json"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
CALIB_ID = "2025-05-22_affine_old"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "v2"))

ORIG = 1920
DT_S = 60.0
# ---- the episode, declared before any run ------------------------------------------------
# A height series over 12 slots; the frames examine slots 2..9, the reference reports slot t-2.
SLOT0 = 2
N_FRAMES = 8
TRUTH_SLOTS = 12
# the near layer's height over the 12 slots, m: it VARIES, because a constant height cannot carry
# a lag and because the near layer must be separable from the far one by height alone
NEAR_H = (1180.0, 1310.0, 1150.0, 1380.0, 1550.0, 1300.0, 1050.0, 1250.0, 1450.0, 1200.0,
          1330.0, 1120.0)
FAR_H = 3000.0
# the share of the image each layer covers, per frame: the dominant mode changes between frames
NEAR_SHARE = (0.30, 0.55, 0.75, 0.55, 0.25, 0.40, 0.70, 0.35)
FAR_SHARE = 0.65
NEAR_DRIFT_M_S = (6.0, 1.0)      # the near layer's transfer, m/s on its own plane
FAR_DRIFT_M_S = (-4.0, 5.0)      # the far layer's transfer: a different direction
FAR_ANNULUS_PX = 200.0           # the far layer is visible only outside the beam's neighbourhood
COVER_CELL_M = 700.0             # the patchiness cell of each layer's coverage, m
REF_NOISE_M = 40.0               # the reference's own noise, m
TRUE_LAG_SLOTS = 2               # the reference reports the near layer 2 slots EARLIER
# ---- the acceptance thresholds, declared before the run and not fitted to it --------------
DECLARED = {
    "height_tolerance_pct": 3.0,        # a recovered layer height within 3 % of the truth
    "height_tolerance_m": 60.0,         # ... or within 60 m, whichever is larger
    "min_inlier_share": 0.50,           # the planes must explain at least half the matches
    "max_outlier_share": 0.50,          # the rest is the outlier class
    "max_layer_swaps": 0,               # the layer number must not change hands
    "lag_tolerance_slots": 1,           # the recovered lag within one slot of the truth
    "control_1_min_error_factor": 3.0,  # a wrong sign/wrap must miss by 3x the tolerance
    "rule": ("a control passes only when the geometric stage FAILS it: an error of at least "
             "3x the height tolerance; a refusal of the lag is the required outcome of control 2"),
}


def planes_of_frame(t):
    """The truth of one frame: the two planes' heights and the coverage share of each."""
    return [{"name": "near", "height_m": NEAR_H[t], "share": NEAR_SHARE[t - SLOT0],
             "drift_m_s": NEAR_DRIFT_M_S, "annulus_px": 0.0, "seed": 3},
            {"name": "far", "height_m": FAR_H, "share": FAR_SHARE,
             "drift_m_s": FAR_DRIFT_M_S, "annulus_px": FAR_ANNULUS_PX, "seed": 11}]


def camera_route(params):
    """The two cameras of the frozen calibration as an explicit cv2 extrinsic route (the same route
    experiments/v2/coordinate_end_to_end.py validates), not through the model under test."""
    M = params.matrix()
    ang = math.atan2(M[1, 0], M[0, 0]) + math.radians(params.roll_deg)
    R = cv2.Rodrigues(np.array([0.0, 0.0, ang]))[0]
    K1 = np.array([[params.f_px, 0, params.c1[0]], [0, params.f_px, params.c1[1]], [0, 0, 1]], float)
    K2 = np.array([[params.f_px, 0, params.c2[0]], [0, params.f_px, params.c2[1]], [0, 0, 1]], float)
    D = np.array(params.k, float).reshape(4, 1)
    return {"rvec": np.array([0.0, 0.0, ang]), "R": R,
            "origin2": np.array([0.0, -params.b_m, 0.0]),
            "tvec": -R @ np.array([0.0, -params.b_m, 0.0]), "K1": K1, "K2": K2, "D": D}


def crop_windows(params):
    """Only the pixels the pipeline reads are rendered: the crop window of camera 2 in the dump
    frame, and the region of camera 1's image that the affine warp brings into that window."""
    from cbh.conventions import CROP_PX, crop_origin
    origin = crop_origin(np.array(params.c2, float), CROP_PX)
    x, y, C = int(origin[0]), int(origin[1]), int(CROP_PX)
    Minv = cv2.invertAffineTransform(params.matrix())
    corners = np.array([[x, y, 1], [x + C, y, 1], [x, y + C, 1], [x + C, y + C, 1]], float)
    src = (Minv @ corners.T).T
    m = 8
    x0 = max(0, int(np.floor(src[:, 0].min())) - m); x1 = min(ORIG, int(np.ceil(src[:, 0].max())) + m)
    y0 = max(0, int(np.floor(src[:, 1].min())) - m); y1 = min(ORIG, int(np.ceil(src[:, 1].max())) + m)
    return (slice(y0, y1), slice(x0, x1)), (slice(y, y + C), slice(x, x + C))


def rays_of_camera(cam, window, which):
    """The world direction of the pixels of ONE camera inside its window, computed ONCE: nothing
    here depends on a plane's height or on the frame, so these rays are the episode's geometry."""
    rows, cols = window
    uu, vv = np.meshgrid(np.arange(cols.start, cols.stop, dtype=np.float64),
                         np.arange(rows.start, rows.stop, dtype=np.float64))   # u along columns, v along rows
    q = np.stack([uu.ravel(), vv.ravel()], 1).reshape(-1, 1, 2)
    if which == 1:
        n1 = cv2.fisheye.undistortPoints(q, cam["K1"], cam["D"])[:, 0, :]
        return {"n1": n1, "uu": uu.ravel(), "vv": vv.ravel(), "window": window}
    n2 = cv2.fisheye.undistortPoints(q, cam["K2"], cam["D"])[:, 0, :]
    d2 = np.stack([n2[:, 0], n2[:, 1], np.ones(len(n2))], 1) @ cam["R"]   # rows: (R^T n)^T
    return {"d2": d2, "origin2": cam["origin2"], "uu": uu.ravel(), "vv": vv.ravel(),
            "window": window}


def value_noise(x, y, cell, seed):
    """Smooth 2-D value noise on the plane (the same construction as coordinate_end_to_end)."""
    gx, gy = x / cell, y / cell
    ix, iy = np.floor(gx), np.floor(gy)
    fx, fy = gx - ix, gy - iy

    def h(a, b):
        return np.modf(np.abs(np.sin(a * 12.9898 + b * 78.233 + seed * 37.719) * 43758.5453))[0]

    v00, v10, v01, v11 = h(ix, iy), h(ix + 1, iy), h(ix, iy + 1), h(ix + 1, iy + 1)
    sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    return (v00 * (1 - sx) + v10 * sx) * (1 - sy) + (v01 * (1 - sx) + v11 * sx) * sy


def texture(x, y, seed):
    return (value_noise(x, y, 9.0, seed)
            + 0.5 * value_noise(x, y, 20.7, seed + 7)
            + 0.25 * value_noise(x, y, 45.9, seed + 13))


def plane_points(rays, cam, H, drift_m_s, t_s, which):
    """Each pixel's point on the plane at height H, moved with the layer's own drift."""
    if which == 1:
        xy = rays["n1"][:, :2] * H
    else:
        tt = H / rays["d2"][:, 2]
        xy = rays["origin2"][None, :] + tt[:, None] * rays["d2"]
    return xy[:, 0] - drift_m_s[0] * t_s, xy[:, 1] - drift_m_s[1] * t_s


def render_frame(t, rays1, rays2, cam):
    """The two cameras' RAW frames of the episode at slot t: each layer is a textured plane with a
    patchy coverage field, the near layer in front of the far one, sky where neither is. Only the
    windows the pipeline reads are textured; the rest of the raw frame is flat sky."""
    shape = (ORIG, ORIG)
    t_s = float(t) * DT_S
    images = [np.full(shape, 0.35), np.full(shape, 0.35)]
    radii = (np.hypot(rays1["uu"] - cam["K1"][0, 2], rays1["vv"] - cam["K1"][1, 2]),
             np.hypot(rays2["uu"] - cam["K2"][0, 2], rays2["vv"] - cam["K2"][1, 2]))
    for plane in sorted(planes_of_frame(t), key=lambda p: -p["height_m"]):   # far first
        for ci, rays in enumerate((rays1, rays2)):
            x, y = plane_points(rays, cam, plane["height_m"], plane["drift_m_s"], t_s, ci + 1)
            tex = texture(x, y, plane["seed"])
            field = value_noise(x, y, COVER_CELL_M, plane["seed"] + 101)
            th = float(np.quantile(field, 1.0 - plane["share"]))
            cover = field >= th
            if plane["annulus_px"] > 0:
                cover &= radii[ci] > plane["annulus_px"]
            win = rays["window"]
            img = images[ci]
            sub = img[win]
            img[win] = np.where(cover, tex, sub.ravel()).reshape(sub.shape)
    out = []
    for ci, rays in enumerate((rays1, rays2)):
        # the levels are taken from the window the pipeline reads, not from the flat sky around it:
        # a full-frame percentile would saturate the texture and leave the matcher nothing to lock on
        img = images[ci]
        win = rays["window"]
        lo, hi = np.percentile(img[win], 1), np.percentile(img[win], 99)
        out.append(np.clip(255.0 * (img - lo) / max(hi - lo, 1e-9), 0, 255).astype(np.uint8).reshape(shape))
    return out


def to_u8(img):
    lo, hi = np.percentile(img, 1), np.percentile(img, 99)
    return np.clip(255.0 * (img - lo) / max(hi - lo, 1e-9), 0, 255).astype(np.uint8)


def block_matcher(step=16, half=10, max_du=70, max_dv=8):
    """A deterministic block matcher with the interface cbh.data.matches expects (the same one
    coordinate_end_to_end uses: seeds on a grid inside the radial mask, parabolic subpixel)."""
    CROP = 640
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


# --------------------------------------------------------------------------- the blind run
def match_episode(frames, calib):
    """The pipeline's own data path on the raw frames: the real match_frame, which lifts the crop
    points with the frame-transform record. No truth enters here."""
    from cbh.data.matches import match_frame
    matcher = block_matcher()
    out = []
    for stamp, p1, p2 in frames:
        rec = match_frame(matcher, p1, p2, calib, 300.0, stamp=stamp)
        if "error" in rec:
            out.append({"stamp": stamp, "error": rec["error"]})
            continue
        out.append({"stamp": stamp,
                    "u1": np.asarray(rec["u1"], float), "v1": np.asarray(rec["v1"], float),
                    "du": np.asarray(rec["du"], float), "dv": np.asarray(rec["dv"], float),
                    "conf": np.asarray(rec["conf"], float), "transform": rec["transform"]})
    return out


def solve(matches, params, n_layers=2, flip_sign=False, wrong_wrap=False):
    """The instrument on those matches. flip_sign and wrong_wrap are the two wrong conventions of
    control 1; the run itself uses neither."""
    import dataclasses
    from cbh.geometry.layers import fit_frame
    if wrong_wrap:
        params = dataclasses.replace(params, affine=tuple(tuple(x) for x in params.inverse_matrix()))
    out = []
    for m in matches:
        if "error" in m:
            out.append({"status": "refused", "reason": m["error"], "layers": []})
            continue
        du = -m["du"] if flip_sign else m["du"]
        sol = fit_frame(m["u1"], m["v1"], du, m["dv"], m["conf"], params, n_layers=n_layers,
                        transform=None if wrong_wrap else m["transform"])
        out.append(sol)
    return out


def reference_and_foreign():
    """The reference's series (the near layer as it was TRUE_LAG_SLOTS slots earlier, with the
    reference's own noise) and a foreign series of the same length and range for control 2."""
    rng = np.random.default_rng(7)
    slots = [SLOT0 + k for k in range(N_FRAMES)]
    ref = [NEAR_H[t - TRUE_LAG_SLOTS] + float(rng.normal(0.0, REF_NOISE_M)) for t in slots]
    foreign = list(np.cumsum(rng.normal(0.0, 110.0, N_FRAMES)) + 1250.0)
    return slots, ref, [float(x) for x in foreign]


def tol_m(H):
    return max(DECLARED["height_tolerance_m"], DECLARED["height_tolerance_pct"] / 100.0 * float(H))


def judge(solutions, tracker_rows, declared):
    """The comparison with the truth, made AFTER the run and never passed into it."""
    truth_near = [NEAR_H[SLOT0 + k] for k in range(N_FRAMES)]
    truth_far = [FAR_H] * N_FRAMES
    # which track carries which plane: by the median recovered height over its own frames
    tracks = {}
    for k, rows in enumerate(tracker_rows):
        for r in rows:
            tracks.setdefault(r["layer"], []).append((SLOT0 + k, r["height_m"]))
    med = {num: float(np.median([h for _t, h in v])) for num, v in tracks.items()}
    near_num = min(med, key=lambda n: abs(med[n] - float(np.median(truth_near))))
    far_num = min((n for n in med if n != near_num),
                  key=lambda n: abs(med[n] - FAR_H)) if len(med) > 1 else None
    per_frame = []
    for k, rows in enumerate(tracker_rows):
        dom = max(rows, key=lambda r: r["matches"])["layer"] if rows else None
        near_row = next((r for r in rows if r["layer"] == near_num), None)
        per_frame.append({"slot": SLOT0 + k, "dominant_layer": dom,
                          "near_layer": near_num, "near_height_m": None if not near_row else near_row["height_m"],
                          "near_truth_m": truth_near[k],
                          "far_height_m": None if far_num is None else
                          next((r["height_m"] for r in rows if r["layer"] == far_num), None),
                          "far_truth_m": FAR_H})
    near_rec = [f["near_height_m"] for f in per_frame]
    far_rec = [f["far_height_m"] for f in per_frame]
    near_err = [abs(h - t) if h is not None else None for h, t in zip(near_rec, truth_near)]
    far_err = [abs(h - FAR_H) if h is not None else None for h, f in zip(far_rec, truth_far)]
    heights_ok = (all(e is not None and e <= tol_m(t) for e, t in zip(near_err, truth_near))
                  and all(e is not None and e <= tol_m(FAR_H) for e in far_err))
    swaps = 0
    for k in range(1, len(per_frame)):
        a, b = per_frame[k - 1], per_frame[k]
        if a["near_height_m"] is not None and b["near_height_m"] is not None:
            if a["near_height_m"] > 2000.0 or b["near_height_m"] > 2000.0:
                swaps += 1
    inlier_shares = [1.0 - s.get("outlier_share", 1.0) for s in solutions if s.get("status") == "ok"]
    outlier_shares = [s.get("outlier_share", 1.0) for s in solutions if s.get("status") == "ok"]
    judge_out = {
        "per_frame": per_frame,
        "near_layer_number": near_num, "far_layer_number": far_num,
        "near_recovered_median_m": med.get(near_num),
        "far_recovered_median_m": None if far_num is None else med.get(far_num),
        "near_error_m": {"median": None if not near_err or None in near_err else
                         round(float(np.median(near_err)), 1),
                         "max": None if None in near_err else round(float(np.max(near_err)), 1)},
        "far_error_m": {"median": None if not far_err or None in far_err else
                        round(float(np.median(far_err)), 1),
                        "max": None if None in far_err else round(float(np.max(far_err)), 1)},
        "heights_within_tolerance": bool(heights_ok),
        "layer_numbers": {"near_number_every_frame": near_num,
                          "dominant_by_frame": [f["dominant_layer"] for f in per_frame],
                          "near_band_height_by_frame": near_rec,
                          "swaps": int(swaps),
                          "stable": bool(swaps <= declared["max_layer_swaps"])},
        "inliers": {"min_share": None if not inlier_shares else round(min(inlier_shares), 4),
                    "median_share": None if not inlier_shares else round(float(np.median(inlier_shares)), 4)},
        "outliers": {"max_share": None if not outlier_shares else round(max(outlier_shares), 4)},
    }
    judge_out["inliers_ok"] = (judge_out["inliers"]["min_share"] is not None
                               and judge_out["inliers"]["min_share"] >= declared["min_inlier_share"])
    judge_out["outliers_ok"] = (judge_out["outliers"]["max_share"] is not None
                                and judge_out["outliers"]["max_share"] <= declared["max_outlier_share"])
    return judge_out


def control_wrong_convention(matches, params, truth_h, factor):
    """Control 1: the same matches through a wrong sign and through a wrong wrap. The control PASSES
    only when the geometric stage fails, i.e. the recovered near height misses by >= factor x tol."""
    out = {}
    for name, kw in (("reversed_sign", {"flip_sign": True}), ("inverse_matrix", {"wrong_wrap": True})):
        sols = solve(matches, params, **kw)
        hs, refused = [], 0
        for s in sols:
            if s.get("status") != "ok" or not s.get("layers"):
                refused += 1
                continue
            hs.append(min(L["height_m"] for L in s["layers"]))
        med = float(np.median(hs)) if hs else None
        err = None if med is None else abs(med - float(np.median(truth_h)))
        out[name] = {"recovered_median_m": None if med is None else round(med, 1),
                     "error_m": None if err is None else round(err, 1),
                     "refused_frames": int(refused), "frames": len(sols),
                     "misses_by": None if err is None else round(err / tol_m(float(np.median(truth_h))), 2),
                     "control_passes": bool(err is None or err >= factor * tol_m(float(np.median(truth_h))))}
    return out


def main() -> int:
    from cbh.config.calibration import load_calibration
    from cbh.geometry.layers import BEAM_MIN_FRACTION, GATE_PX, LayerTracker, layer_lag
    from cbh.geometry.params import load as load_params

    cv2.setNumThreads(1)
    params = load_params(CALIB, CALIB_ID)
    calib = load_calibration(CALIB, CALIB_ID)
    cam = camera_route(params)
    win1, win2 = crop_windows(params)
    rays1 = rays_of_camera(cam, win1, 1)
    rays2 = rays_of_camera(cam, win2, 2)

    report = {"declared": {**DECLARED, "gate_px": GATE_PX, "beam_min_fraction": BEAM_MIN_FRACTION,
                           "dt_s": DT_S, "n_frames": N_FRAMES, "slot0": SLOT0,
                           "near_heights_m": list(NEAR_H[SLOT0:SLOT0 + N_FRAMES]),
                           "far_height_m": FAR_H, "near_share": list(NEAR_SHARE),
                           "near_drift_m_s": list(NEAR_DRIFT_M_S),
                           "far_drift_m_s": list(FAR_DRIFT_M_S),
                           "far_annulus_px": FAR_ANNULUS_PX, "true_lag_slots": TRUE_LAG_SLOTS,
                           "reference_noise_m": REF_NOISE_M,
                           "scene": "two textured planes, patchy coverage, raw 1920 frames rendered "
                                    "through the frozen calibration; the near layer varies in height "
                                    "and drifts against the far one; the far layer is hidden inside "
                                    "the beam's neighbourhood"}}

    tmpdir = Path(tempfile.mkdtemp(prefix="layer_blind_"))
    frames = []
    try:
        for k in range(N_FRAMES):
            t = SLOT0 + k
            img1, img2 = render_frame(t, rays1, rays2, cam)
            p1, p2 = tmpdir / ("slot%02d_cam1.png" % t), tmpdir / ("slot%02d_cam2.png" % t)
            cv2.imwrite(str(p1), img1)
            cv2.imwrite(str(p2), img2)
            frames.append(("slot%02d" % t, p1, p2))
        # ------------------------------------------------ the blind run: frames in, nothing else
        matches = match_episode(frames, calib)
        solutions = solve(matches, params)
        tracker = LayerTracker(dt_s=DT_S)
        tracker_rows = [tracker.update(k * DT_S, s.get("layers", [])) for k, s in enumerate(solutions)]
        report["frames"] = [{"slot": SLOT0 + k, "matches": int(s.get("n_matches", 0)),
                             "status": s.get("status"), "gate_px": s.get("gate_px"),
                             "outlier_share": s.get("outlier_share"),
                             "layers": [{"height_m": round(L["height_m"], 1),
                                         "matches": L["matches"], "share": L.get("share"),
                                         "rms_px": L.get("rms_px"),
                                         "median_radius_px": L.get("median_radius_px"),
                                         "n_in_beam": L.get("n_in_beam")}
                                        for L in s.get("layers", [])]}
                            for k, s in enumerate(solutions)]
        # ------------------------------------------------ the lag, per tracked layer
        slots, ref, foreign = reference_and_foreign()
        series = {}
        radii = {}
        for k, rows in enumerate(tracker_rows):
            for r in rows:
                series.setdefault(r["layer"], {})[SLOT0 + k] = r["height_m"]
                radii.setdefault(r["layer"], {})[SLOT0 + k] = r.get("n_in_beam")
        lags = {}
        ref_t_sec = [t * DT_S for t in slots]
        for num, vals in series.items():
            ts = sorted(vals)
            arr = [vals[t] for t in ts]
            rad = [radii[num].get(t) for t in ts]
            ts_sec = [t * DT_S for t in ts]
            lags[str(num)] = {
                "own": layer_lag(arr, ref, ts_sec, ref_t_sec, rad),
                "foreign": layer_lag(arr, foreign, ts_sec, ref_t_sec, rad)}
        report["lag"] = lags
        truth = judge(solutions, tracker_rows, DECLARED)
        report["truth_comparison"] = truth
        # ------------------------------------------------ control 1
        near_num = truth["near_layer_number"]
        truth_near = [NEAR_H[SLOT0 + k] for k in range(N_FRAMES)]
        report["control_wrong_convention"] = control_wrong_convention(
            matches, params, truth_near, DECLARED["control_1_min_error_factor"])
        # ------------------------------------------------ control 2
        report["control_refusals"] = {
            "layer_without_beam": lags.get(str(truth["far_layer_number"]), {}).get("own"),
            "foreign_series": lags.get(str(near_num), {}).get("foreign")}
        # ------------------------------------------------ the verdict
        own_lag = lags.get(str(near_num), {}).get("own", {})
        lag_ok = (own_lag.get("status") == "ok"
                  and abs(int(own_lag.get("lag_slots", 99)) - TRUE_LAG_SLOTS)
                  <= DECLARED["lag_tolerance_slots"])
        checks = {
            "heights_within_tolerance": truth["heights_within_tolerance"],
            "inliers_ok": truth["inliers_ok"],
            "outliers_ok": truth["outliers_ok"],
            "layer_numbers_stable": truth["layer_numbers"]["stable"],
            "lag_recovered": bool(lag_ok),
            "control_1_broken": all(v["control_passes"] for v in
                                    report["control_wrong_convention"].values()),
            "control_2_refused": all(v.get("status") == "refused" for v in
                                     report["control_refusals"].values()),
        }
        report["checks"] = checks
        report["verdict"] = {
            "fit_for_purpose": bool(all(checks.values())),
            "what_it_will_show": ("on real frames the instrument names the planes a frame carries "
                                  "and the plane the reference follows; if the reference follows "
                                  "another layer than the one whose disparity enters the formula, "
                                  "that is visible as a mismatch between the reference's height and "
                                  "every tracked layer - the matcher is then not the suspect it is "
                                  "treated as")}
        OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + chr(10))

        print("declared before the run:", json.dumps({k: DECLARED[k] for k in
                                                      ("height_tolerance_pct", "height_tolerance_m",
                                                       "min_inlier_share", "max_outlier_share",
                                                       "max_layer_swaps", "lag_tolerance_slots")}))
        for f in report["frames"]:
            print("slot %2d  matches %3d  %-8s  %s  outliers %.2f"
                  % (f["slot"], f["matches"], f["status"],
                     " | ".join("L %6.0f m n=%3d (%.2f)" % (L["height_m"], L["matches"], L["share"] or 0)
                                for L in f["layers"]), f["outlier_share"] or 0.0))
        print("tracked layers:", json.dumps({k: [round(v, 1) for v in sorted(x.values(), reverse=True)]
                                             for k, x in series.items()}))
        print("dominant by frame:", truth["layer_numbers"]["dominant_by_frame"],
              "| near layer number:", near_num, "| swaps:", truth["layer_numbers"]["swaps"])
        print("near recovered %.1f m vs truth %s -> error max %s m"
              % (truth["near_recovered_median_m"] or float("nan"),
                 [round(x) for x in truth_near], truth["near_error_m"]["max"]))
        print("far  recovered %s m vs truth %.0f -> error max %s m"
              % (truth["far_recovered_median_m"], FAR_H, truth["far_error_m"]["max"]))
        for name, v in lags.items():
            print("lag layer %s: own %s  foreign %s" % (name, json.dumps(v["own"], ensure_ascii=False),
                                                        json.dumps({k: v["foreign"][k] for k in
                                                                    ("status", "reason") if k in v["foreign"]},
                                                                   ensure_ascii=False)))
        print("control 1 (wrong convention):", json.dumps(report["control_wrong_convention"],
                                                          ensure_ascii=False))
        print("control 2 (refusals):", json.dumps(
            {k: {"status": v.get("status"), "reason": v.get("reason")}
             for k, v in report["control_refusals"].items()}, ensure_ascii=False))
        print("checks:", json.dumps(checks))
        print("verdict: fit_for_purpose =", report["verdict"]["fit_for_purpose"])
        print("written", OUT)
        return 0 if report["verdict"]["fit_for_purpose"] else 3
    finally:
        for f in tmpdir.glob("*.png"):
            f.unlink(missing_ok=True)
        tmpdir.rmdir()


if __name__ == "__main__":
    raise SystemExit(main())
