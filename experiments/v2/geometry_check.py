# PURPOSE: Prove the v2 geometry layer: the forward model's coordinate system, its agreement
#          with an independent cv2.fisheye projection route, recovery of known synthetic
#          heights, the flatness of H across mask radii, and the refusal behaviour on clear
#          days. Every number here comes from the modules, not from a re-implementation.
# INPUTS: ~/.cache/cbh/v2/dumps (23 LoFTR days), the calibration registry.
# OUTPUTS: experiments/v2/geometry_check.json (deterministic), tables on stdout.
# KEYWORDS: geometry_check, forward_model, robust_fit, flatness, refusal
from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import cv2

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "geometry_check.json"
DUMPS = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"


def direct_projection(q, H, params):
    """The SAME (H, p) through cv2.fisheye with an explicit extrinsic rotation, i.e. a
    different route than the model's analytic R_z: Rodrigues(angle of the calibration affine +
    roll) and the camera-2 origin as tvec. Used as the independent implementation."""
    pts = q.reshape(-1, 1, 2).astype(np.float64)
    K1 = np.array([[params.f_px, 0, params.c1[0]], [0, params.f_px, params.c1[1]], [0, 0, 1]], float)
    D = np.array(params.k, float).reshape(4, 1)
    norm = cv2.fisheye.undistortPoints(pts, K1, D)[:, 0, :]
    P = np.stack([H * norm[:, 0], H * norm[:, 1], np.full(len(norm), H)], 1)
    M = params.matrix()
    ang = math.atan2(M[1, 0], M[0, 0]) + math.radians(params.roll_deg)
    rvec = np.array([0.0, 0.0, ang])
    R = cv2.Rodrigues(rvec)[0]
    # cv2 applies X_cam = R X_world + t; the model removes the camera-2 origin first, so the
    # equivalent extrinsic translation is -R * origin.
    tvec = -R @ np.array([0.0, -params.b_m, 0.0])
    K2 = np.array([[params.f_px, 0, params.c2[0]], [0, params.f_px, params.c2[1]], [0, 0, 1]], float)
    proj, _ = cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), rvec, tvec, K2, D)
    return proj.reshape(-1, 2)


def load_frames(matcher="kornia_loftr"):
    out = {}
    for path in sorted(DUMPS.glob(f"*_{matcher}.npz")):
        day = path.name.split("_")[0]
        with np.load(path, allow_pickle=True) as d:
            frames = []
            for stamp, u1, v1, u2, v2, du, conf in zip(d["stamps"], d["u1"], d["v1"],
                                                       d["u2"], d["v2"], d["du"], d["conf"]):
                frames.append({"stamp": str(stamp),
                               "u1": np.atleast_1d(np.asarray(u1, float)),
                               "v1": np.atleast_1d(np.asarray(v1, float)),
                               "du": np.atleast_1d(np.asarray(du, float)),
                               "conf": np.atleast_1d(np.asarray(conf, float))})
        out[day] = frames
    return out


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.params import load
    from cbh.geometry.model import du_model, camera1_to_warped, warped_to_camera1
    from cbh.geometry.fit import fit_height

    params = load(CALIB)
    report = {"params": {"f_px": params.f_px, "k": list(params.k), "c1": list(params.c1),
                         "c2": list(params.c2), "b_m": params.b_m, "roll_deg": params.roll_deg},
              "frame_convention": "dump u1,v1 live in camera 2's image frame (after the affine); "
                                  "the model takes and returns that frame"}
    frames_by_day = load_frames()

    # 1) coordinate system of the dumps
    all_u1 = np.concatenate([f["u1"] for fr in frames_by_day.values() for f in fr if len(f["u1"])])
    report["coordinate_check"] = {"u1_mean": float(all_u1.mean()), "u1_median": float(np.median(all_u1)),
                                  "fraction_beyond_640": float((all_u1 > 640).mean()),
                                  "c2_px": list(params.c2)}

    # 2) independent projection route
    rng = np.random.default_rng(7)
    q = np.stack([rng.uniform(760, 1160, 400), rng.uniform(760, 1160, 400)], 1)
    w = camera1_to_warped(q, params)
    diffs = {}
    for H in (1000.0, 2000.0, 4000.0):
        mine = du_model(w[:, 0], w[:, 1], H, params)
        theirs = w[:, 0] - direct_projection(q, H, params)[:, 0]
        diffs[str(int(H))] = float(np.max(np.abs(mine - theirs)))
    report["independent_projection"] = {"max_abs_diff_px": diffs,
                                        "note": "model's analytic R_z versus cv2 extrinsics"}

    # 3) synthetic heights: du generated through the independent route, fitted by the model
    synth = {}
    for H in (1000.0, 1500.0, 2500.0, 4000.0):
        du = w[:, 0] - direct_projection(q, H, params)[:, 0]
        fit = fit_height(w[:, 0], w[:, 1], du, np.ones(len(du)), params)
        synth[str(int(H))] = {"H_hat": fit.get("H_m"), "error_m": (fit.get("H_m") or 0) - H,
                              "error_pct": 100.0 * ((fit.get("H_m") or 0) - H) / H,
                              "status": fit.get("status"), "rms_px": fit.get("rms_px")}
    report["synthetic"] = synth

    # 4) real data: per-frame fit on a subset of days
    subset = [d for d in sorted(frames_by_day) if d in
              ("2025-05-15", "2025-05-18", "2025-05-21", "2025-05-23", "2025-06-03",
               "2025-05-22", "2025-05-28")]
    per_day = {}
    for day in subset:
        hs, sig, rms, refused = [], [], [], 0
        for f in frames_by_day[day]:
            fit = fit_height(f["u1"], f["v1"], f["du"], f["conf"], params)
            if fit.get("status") != "ok":
                refused += 1
                continue
            hs.append(fit["H_m"]); sig.append(fit["H_sigma_m"]); rms.append(fit["rms_px"])
        per_day[day] = {"frames": len(frames_by_day[day]), "fitted": len(hs), "refused": refused,
                        "H_median_m": float(np.median(hs)) if hs else None,
                        "H_iqr_m": float(np.percentile(hs, 75) - np.percentile(hs, 25)) if hs else None,
                        "sigma_median_m": float(np.median(sig)) if sig else None,
                        "rms_median_px": float(np.median(rms)) if rms else None}
    report["real"] = per_day

    # 5) flatness across mask radii on one day
    flat = {}
    day = "2025-05-23"
    for r in (150.0, 225.0, 300.0):
        hs = []
        for f in frames_by_day.get(day, [])[:60]:
            r1 = np.hypot(f["u1"] - params.c2[0], f["v1"] - params.c2[1])
            keep = r1 <= r
            if keep.sum() < 50:
                continue
            fit = fit_height(f["u1"][keep], f["v1"][keep], f["du"][keep], f["conf"][keep], params)
            if fit.get("status") == "ok":
                hs.append(fit["H_m"])
        flat[str(int(r))] = {"frames": len(hs), "H_median_m": float(np.median(hs)) if hs else None,
                             "H_iqr_m": float(np.percentile(hs, 75) - np.percentile(hs, 25)) if hs else None}
    report["flatness"] = {"day": day, "mask_radii": flat}

    # 6) clear days refuse
    clear = {}
    for day in ("2025-05-22", "2025-05-28"):
        counts = [len(f["u1"]) for f in frames_by_day.get(day, [])]
        fits = [fit_height(f["u1"], f["v1"], f["du"], f["conf"], params)
                for f in frames_by_day.get(day, [])]
        ok = [x for x in fits if x.get("status") == "ok"]
        clear[day] = {"frames": len(counts), "matches_median": float(np.median(counts)) if counts else None,
                      "fits_ok": len(ok), "refused": len(fits) - len(ok),
                      "H_median_m": float(np.median([x["H_m"] for x in ok])) if ok else None}
    report["clear_days"] = clear

    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print("coordinate:", report["coordinate_check"])
    print("independent max diff px:", diffs)
    print("synthetic:", {k: (round(v["H_hat"], 1), round(v["error_pct"], 3)) for k, v in synth.items()})
    for d, v in per_day.items():
        print(d, v)
    print("flatness:", flat)
    print("clear:", clear)
    return 0


if __name__ == "__main__":
    sys.exit(main())
