# PURPOSE: Introduce the differential focal as a free parameter and see whether it removes the radial spread.
#          The formalism (docs/research/model-formalism.md section 3) gives du^eps = eps * r * cos(phi') = eps *
#          (u - c2x) for a baseline along the x axis: linear in radius, odd in azimuth. The common focal and this
#          term are fitted jointly on cloudy frames; the radial spread, the sector spread, the jump share and
#          the sign against the reference are recomputed with the fitted pair.
# INPUTS: LoFTR dumps, the frame cache (for the cloud flag), the tracked reference (comparison only).
# OUTPUTS: experiments/v2/differential_focal.json (deterministic), tables on stdout.
# KEYWORDS: differential_focal, epsilon, joint_fit, radial_spread, rings
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
FRAMES = Path.home() / ".cache" / "cbh" / "multiday"
OUT = REPO / "experiments" / "v2" / "differential_focal.json"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
F_GRID = np.arange(620.0, 705.0, 5.0)
EPS_GRID = np.arange(-0.040, 0.0401, 0.005)
MAX_FRAMES = 20
RINGS = ((0.0, 100.0), (100.0, 200.0), (200.0, 300.0))
SECTORS = 8
JUMP_M = 186.0
PATCH = 2
SIGMA_MIN = 1.5


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 5:
        return None
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return round(float((ra * rb).sum() / den), 3) if den else None


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load
    from cbh.geometry.fit import fit_height

    params = load(CALIB)
    c2x = params.c2[0]
    report = {"declared": {"f_grid": [float(F_GRID[0]), float(F_GRID[-1]), float(F_GRID[1] - F_GRID[0])],
                           "eps_grid": [float(EPS_GRID[0]), float(EPS_GRID[-1]), float(EPS_GRID[1] - EPS_GRID[0])],
                           "model": "du_corrected = du - eps*(u - c2x), then the pipeline's own robust fit",
                           "cloud_flag": "at least 30 % of matches on locally textured pixels (sigma >= 1.5)"},
              "days": {}}
    # cloudy frames per day, by the image rule declared in the calibration audit
    frames_by_day = {}
    for day in sorted(p.name.split("_")[0] for p in V2.glob("*_kornia_loftr.npz")):
        fdir = FRAMES / day
        if not fdir.is_dir():
            continue
        imgs = sorted(fdir.glob("*devID2.jpg"))
        d = np.load(V2 / f"{day}_kornia_loftr.npz", allow_pickle=True)
        sel = []
        for i in range(min(len(d["stamps"]), MAX_FRAMES * 2)):
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            if len(du) < 200:
                continue
            u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
            v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
            img = cv2.imread(str(imgs[i % len(imgs)]), cv2.IMREAD_GRAYSCALE) if imgs else None
            if img is not None:
                u2 = np.atleast_1d(np.asarray(d["u2"][i], float)); v2 = np.atleast_1d(np.asarray(d["v2"][i], float))
                hh, ww = img.shape
                ui = np.clip(np.round(u2).astype(int), PATCH, ww - PATCH - 1)
                vi = np.clip(np.round(v2).astype(int), PATCH, hh - PATCH - 1)
                sig = np.array([img[y - PATCH:y + PATCH + 1, x - PATCH:x + PATCH + 1].std()
                                for y, x in zip(vi[:400], ui[:400])])
                if float((sig >= SIGMA_MIN).mean()) < 0.30:
                    continue
            sel.append((i, u1, v1, du))
            if len(sel) >= MAX_FRAMES:
                break
        if sel:
            frames_by_day[day] = sel

    # joint grid search over (f, eps)
    best = None
    curve = []
    for f in F_GRID:
        p = replace(params, f_px=float(f))
        for eps in EPS_GRID:
            rms = []
            for day, frames in frames_by_day.items():
                for (i, u1, v1, du) in frames:
                    corr = du - eps * (u1 - c2x)
                    fit = fit_height(u1, v1, corr, np.ones(len(du)), p, min_matches=50)
                    if fit.get("status") == "ok" and 300.0 <= fit["H_m"] <= 10000.0:
                        rms.append(fit["rms_px"])
            if len(rms) >= 20:
                entry = {"f": float(f), "eps": float(eps), "rms_median": float(np.median(rms)), "n": len(rms)}
                curve.append(entry)
                if best is None or entry["rms_median"] < best["rms_median"]:
                    best = entry
    report["grid"] = {"points": len(curve), "best": best}
    # the same metric with eps fixed at zero, for comparison
    zero = [c for c in curve if abs(c["eps"]) < 1e-9]
    report["eps_zero"] = min(zero, key=lambda c: c["rms_median"]) if zero else None
    if not best:
        OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
        print("no fit")
        return 1
    f_best, eps_best = best["f"], best["eps"]
    p_best = replace(params, f_px=float(f_best))

    # recompute the metrics with the fitted pair
    ref = {}
    for day in frames_by_day:
        try:
            from cbh.reference.layers import physical_gate, track_day
            from cbh.sources.ceilometer import parse_ceilometer_log
            samples = sorted(parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")),
                             key=lambda s: s.time)
            slots, _ = track_day(samples, physical_gate())
            ref[day] = np.array([np.nan if s["h1"] is None else s["h1"] for s in slots], float)
        except FileNotFoundError:
            pass
    ring_before, ring_after, sec_before, sec_after = [], [], [], []
    H_by_day, jumps = {}, []
    for day, frames in frames_by_day.items():
        hs, prev_t = [], None
        for (i, u1, v1, du) in frames:
            corr = du - eps_best * (u1 - c2x)
            fit = fit_height(u1, v1, corr, np.ones(len(du)), p_best, min_matches=50)
            if fit.get("status") != "ok" or not (300.0 <= fit["H_m"] <= 10000.0):
                continue
            hs.append(fit["H_m"])
            r = np.hypot(u1 - params.c2[0], v1 - params.c2[1])
            phi = (np.degrees(np.arctan2(v1 - params.c2[1], u1 - params.c2[0])) + 360.0) % 360.0
            rv, sv = [], []
            for lo, hi in RINGS:
                m = (r >= lo) & (r < hi)
                if m.sum() >= 50:
                    fb = fit_height(u1[m], v1[m], du[m], np.ones(int(m.sum())), params, min_matches=50)
                    fa = fit_height(u1[m], v1[m], du[m] - eps_best * (u1[m] - c2x), np.ones(int(m.sum())),
                                    p_best, min_matches=50)
                    if fb.get("status") == "ok":
                        rv.append(("b", fb["H_m"]))
                    if fa.get("status") == "ok":
                        rv.append(("a", fa["H_m"]))
            vb = [h for k, h in rv if k == "b"]; va = [h for k, h in rv if k == "a"]
            if len(vb) > 1:
                ring_before.append(max(vb) - min(vb))
            if len(va) > 1:
                ring_after.append(max(va) - min(va))
            sb, sa = [], []
            for k in range(SECTORS):
                lo, hi = k * 360.0 / SECTORS, (k + 1) * 360.0 / SECTORS
                m = (phi >= lo) & (phi < hi)
                if m.sum() >= 50:
                    fb = fit_height(u1[m], v1[m], du[m], np.ones(int(m.sum())), params, min_matches=50)
                    fa = fit_height(u1[m], v1[m], du[m] - eps_best * (u1[m] - c2x), np.ones(int(m.sum())),
                                    p_best, min_matches=50)
                    if fb.get("status") == "ok":
                        sb.append(fb["H_m"])
                    if fa.get("status") == "ok":
                        sa.append(fa["H_m"])
            if len(sb) > 1:
                sec_before.append(max(sb) - min(sb))
            if len(sa) > 1:
                sec_after.append(max(sa) - min(sa))
        if hs:
            H_by_day[day] = float(np.median(hs))
        for a, b in zip(hs, hs[1:]):
            jumps.append(abs(b - a))
    j = np.array(jumps, float)
    report["fit"] = {"f_px": round(f_best, 1), "eps": round(eps_best, 4),
                     "eps_percent": round(100 * eps_best, 2),
                     "rms_median_px": round(best["rms_median"], 3),
                     "rms_at_eps_zero": None if not zero else round(min(zero, key=lambda c: c["rms_median"])["rms_median"], 3)}
    report["radial_spread"] = {"before_m": round(float(np.median(ring_before)), 0) if ring_before else None,
                               "after_m": round(float(np.median(ring_after)), 0) if ring_after else None}
    report["sector_spread"] = {"before_m": round(float(np.median(sec_before)), 0) if sec_before else None,
                               "after_m": round(float(np.median(sec_after)), 0) if sec_after else None}
    report["jump_share_above"] = round(float((j > JUMP_M).mean()), 3) if len(j) else None
    if ref:
        report["sign"] = spearman([H_by_day[d] for d in H_by_day if d in ref],
                                  [float(np.nanmedian(ref[d])) for d in H_by_day if d in ref])
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print("best:", report["grid"]["best"], "eps_zero:", report["eps_zero"])
    print("fit:", report["fit"])
    print("radial:", report["radial_spread"], "sector:", report["sector_spread"],
          "jumps:", report["jump_share_above"], "sign:", report.get("sign"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
