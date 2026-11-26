# PURPOSE: Separate the calibration parameters that are proven by data from those taken on trust, and test the
#          two that matter most: the focal constant and the cubic distortion (OpenCV fisheye model
#          theta_d = theta (1 + k1 theta^2 + ...), per calib3d.hpp). A joint (f, H) fit is run only on frames
#          classified as cloudy by an image rule declared in advance (>= 30 % of matches on locally
#          textured pixels, sigma >= 1.5), then the ring spread and the day-to-day stability are measured.
# INPUTS: RoMa dumps (cloudy days), the frame cache, the frozen calibration.
# OUTPUTS: experiments/v2/calibration_audit.json (deterministic), tables on stdout.
# KEYWORDS: calibration, focal_length, distortion, joint_fit, rings, stability
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
FRAMES = Path.home() / ".cache" / "cbh" / "multiday"
OUT = REPO / "experiments" / "v2" / "calibration_audit.json"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
DAYS = ("2025-05-15", "2025-05-24", "2025-05-31", "2025-05-21")
PATCH = 2
SIGMA_MIN = 1.5
TEXTURE_SHARE_MIN = 0.30
F_GRID = np.unique(np.concatenate([np.arange(600.0, 805.0, 10.0), [654.0]]))
MAX_FRAMES = 40
RINGS = ((0.0, 100.0), (100.0, 200.0), (200.0, 300.0))


def mode_of(du):
    edges = np.arange(-40.0, 160.0 + 1.0, 1.0)
    counts, _ = np.histogram(du, bins=edges)
    cents = 0.5 * (edges[:-1] + edges[1:])
    counts = counts.astype(float); counts[np.abs(cents) <= 3.0] = 0.0
    if counts.max() < 10:
        return None
    sm = np.convolve(counts, np.array([1.0, 2.0, 1.0]) / 4.0, mode="same")
    return float(cents[int(np.argmax(sm))])


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load
    from cbh.geometry.fit import fit_height

    params = load(CALIB)
    centre = params.c2
    report = {"declared": {"texture_share_min": TEXTURE_SHARE_MIN, "sigma_min": SIGMA_MIN,
                           "f_grid": [float(F_GRID[0]), float(F_GRID[-1]), float(F_GRID[1] - F_GRID[0])],
                           "rings_px": RINGS},
              "sources": {
                  "f_px": "src/cbh/geometry/params.py F_PX = 654.0, called 'measured focal constant'",
                  "k1": "src/cbh/geometry/params.py A_DIST = -0.30, called 'measured cubic distortion'",
                  "c1_c2": "archive/v1/configs/calib/2025-05-22_affine_old.json principal points + mask centres",
                  "affine": "archive/v1/configs/calib/2025-05-22_affine_old.json matrix_2x3",
                  "b_m": "src/cbh/geometry/params.py B_M = 45.0, physical baseline"},
              "days": {}}
    per_day_f, ring_before, ring_after = {}, {}, {}
    for day in DAYS:
        dump = V2 / f"{day}_roma.npz"
        fdir = FRAMES / day
        if not dump.is_file() or not fdir.is_dir():
            continue
        imgs = sorted(fdir.glob("*devID2.jpg"))
        if not imgs:
            continue
        d = np.load(dump, allow_pickle=True)
        frames = []
        for i in range(min(len(d["stamps"]), MAX_FRAMES)):
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            if len(du) < 100:
                continue
            u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
            v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
            u2 = np.atleast_1d(np.asarray(d["u2"][i], float))
            v2 = np.atleast_1d(np.asarray(d["v2"][i], float))
            img = cv2.imread(str(imgs[i % len(imgs)]), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            hh, ww = img.shape
            ui = np.clip(np.round(u2).astype(int), PATCH, ww - PATCH - 1)
            vi = np.clip(np.round(v2).astype(int), PATCH, hh - PATCH - 1)
            sig = np.array([img[y - PATCH:y + PATCH + 1, x - PATCH:x + PATCH + 1].std()
                            for y, x in zip(vi, ui)])
            if float((sig >= SIGMA_MIN).mean()) < TEXTURE_SHARE_MIN:
                continue
            mode = mode_of(du)
            if mode is None:
                continue
            sel = np.abs(du - mode) <= 2.0
            if sel.sum() < 100:
                continue
            frames.append((u1[sel], v1[sel], du[sel]))
        if not frames:
            report["days"][day] = {"cloudy_frames": 0}
            continue
        curve = []
        for f in F_GRID:
            p = replace(params, f_px=float(f))
            rms, hs = [], []
            for (u1, v1, du) in frames:
                fit = fit_height(u1, v1, du, np.ones(len(du)), p, min_matches=100)
                if fit.get("status") == "ok":
                    rms.append(fit["rms_px"]); hs.append(fit["H_m"])
            if len(rms) >= max(3, len(frames) // 2):
                curve.append({"f": float(f), "rms_median": float(np.median(rms)),
                              "H_median": float(np.median(hs))})
        if not curve:
            report["days"][day] = {"cloudy_frames": len(frames), "error": "no focal with enough fits"}
            continue
        best = min(curve, key=lambda c: c["rms_median"])
        i = curve.index(best)
        f_best = best["f"]
        if 0 < i < len(curve) - 1:
            y0, y1, y2 = curve[i - 1]["rms_median"], curve[i]["rms_median"], curve[i + 1]["rms_median"]
            den = (y0 - 2 * y1 + y2)
            if abs(den) > 1e-9:
                f_best = best["f"] + 0.5 * (y0 - y2) / den * (curve[1]["f"] - curve[0]["f"])
        per_day_f[day] = f_best
        before, after = {}, {}
        for (u1, v1, du) in frames[:12]:
            r = np.hypot(u1 - centre[0], v1 - centre[1])
            for k, (lo, hi) in enumerate(RINGS):
                m = (r >= lo) & (r < hi)
                if m.sum() < 100:
                    continue
                fb = fit_height(u1[m], v1[m], du[m], np.ones(int(m.sum())), params, min_matches=100)
                fa = fit_height(u1[m], v1[m], du[m], np.ones(int(m.sum())),
                                replace(params, f_px=float(f_best)), min_matches=100)
                if fb.get("status") == "ok":
                    before.setdefault(k, []).append(fb["H_m"])
                if fa.get("status") == "ok":
                    after.setdefault(k, []).append(fa["H_m"])
        ring_before[day] = {str(k): round(float(np.median(v)), 0) for k, v in before.items()}
        ring_after[day] = {str(k): round(float(np.median(v)), 0) for k, v in after.items()}
        alt = {}
        for label, a in (("k1_nominal", params.k[0]), ("k1_zero", 0.0), ("k1_doubled", 2 * params.k[0])):
            p = replace(params, f_px=float(f_best), k=(a, 0.0, 0.0, 0.0))
            hs = [fit_height(u1, v1, du, np.ones(len(du)), p, min_matches=100)["H_m"]
                  for (u1, v1, du) in frames]
            alt[label] = round(float(np.median(hs)), 0)
        report["days"][day] = {"cloudy_frames": len(frames), "f_best": round(f_best, 1),
                               "rms_at_best": round(best["rms_median"], 3),
                               "rms_at_654": next((c["rms_median"] for c in curve
                                                   if abs(c["f"] - 654.0) < 1e-6), None),
                               "H_at_best": round(best["H_median"], 0),
                               "rings_before": ring_before[day], "rings_after": ring_after[day],
                               "distortion": alt}
    if per_day_f:
        fs = np.array(list(per_day_f.values()), float)
        report["focal_stability"] = {"days": int(len(fs)), "median": round(float(np.median(fs)), 1),
                                     "spread": round(float(fs.max() - fs.min()), 1),
                                     "values": {d: round(v, 1) for d, v in per_day_f.items()}}
    def spread(rings):
        vals = [max(r.values()) - min(r.values()) for r in rings.values() if len(r) > 1]
        return round(float(np.median(vals)), 0) if vals else None
    report["radial_spread_before_m"] = spread(ring_before)
    report["radial_spread_after_m"] = spread(ring_after)
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    for day, v in report["days"].items():
        print(day, v)
    print("focal stability:", report.get("focal_stability"))
    print("radial spread before/after:", report["radial_spread_before_m"], report["radial_spread_after_m"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
