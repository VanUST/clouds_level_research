# PURPOSE: What the circle calibration does to the measured heights. The circle gives a principal point per day and
#          a focal when the field of view is assumed (180 or 190 degrees). This script rebuilds the camera
#          parameters with those values and recomputes, on the same cloudy frames, the height, the ring and
#          sector spreads, the split-half scatter and the sign against the reference - so the effect is
#          measured rather than estimated from the 76 m/px rule of thumb.
# INPUTS: experiments/v2/circle_calibration.json, LoFTR dumps, the tracked reference.
# OUTPUTS: experiments/v2/circle_applied.json (deterministic), tables on stdout.
# KEYWORDS: circle_calibration, alternative_parameters, heights, rings, sectors, sign
from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
OUT = REPO / "experiments" / "v2" / "circle_applied.json"
CIRCLE = REPO / "experiments" / "v2" / "circle_calibration.json"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
JUMP_M = 186.0
RINGS = ((0.0, 100.0), (100.0, 200.0), (200.0, 300.0))
SECTORS = 8
MAX_FRAMES = 40
SPLIT_SEED = 20261124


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
    from cbh.geometry.params import load
    from cbh.geometry.fit import fit_height
    from cbh.reference.layers import physical_gate, track_day
    from cbh.sources.ceilometer import parse_ceilometer_log

    params = load(CALIB)
    circle = json.loads(CIRCLE.read_text())
    c1c = circle["summary"]["devID1"]
    c2c = circle["summary"]["devID2"]
    # the affine was fitted together with the principal points, so a fair variant moves camera 1's centre to
    # the circle and DERIVES camera 2's centre through the same affine, keeping the model self-consistent.
    Mc = params.matrix()
    c1_circ = (c1c["cx_median"], c1c["cy_median"])
    c2_derived = (Mc[0, 0] * c1_circ[0] + Mc[0, 1] * c1_circ[1] + Mc[0, 2],
                  Mc[1, 0] * c1_circ[0] + Mc[1, 1] * c1_circ[1] + Mc[1, 2])
    variants = {
        "pipeline": params,
        "circle_180": replace(params, f_px=c1c["f_at_180deg"],
                              c1=(c1c["cx_median"], c1c["cy_median"]),
                              c2=(c2c["cx_median"], c2c["cy_median"])),
        "circle_190": replace(params, f_px=c1c["f_at_190deg"],
                              c1=(c1c["cx_median"], c1c["cy_median"]),
                              c2=(c2c["cx_median"], c2c["cy_median"])),
        "circle_180_consistent": replace(params, f_px=c1c["f_at_180deg"], c1=c1_circ, c2=c2_derived),
    }
    report = {"variants": {k: {"f_px": v.f_px, "c1": list(v.c1), "c2": list(v.c2)}
                           for k, v in variants.items()},
              "declared": {"jump_m": JUMP_M, "rings_px": RINGS, "sectors": SECTORS, "frames_per_day": MAX_FRAMES},
              "results": {}}
    days = sorted(p.name.split("_")[0] for p in V2.glob("*_kornia_loftr.npz"))
    ref = {}
    for day in days:
        try:
            samples = sorted(parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")),
                             key=lambda s: s.time)
            slots, _ = track_day(samples, physical_gate())
            ref[day] = (np.array([s["t"] for s in slots], float),
                        np.array([np.nan if s["h1"] is None else s["h1"] for s in slots], float))
        except FileNotFoundError:
            continue
    for name, p in variants.items():
        rng = np.random.default_rng(SPLIT_SEED)
        H_by_day, ring_sp, sec_sp, split, jumps = {}, [], [], [], []
        for day in days:
            if day not in ref:
                continue
            times, href = ref[day]
            d = np.load(V2 / f"{day}_kornia_loftr.npz", allow_pickle=True)
            hs, prev_t = [], None
            for i in range(min(len(d["stamps"]), MAX_FRAMES)):
                du = np.atleast_1d(np.asarray(d["du"][i], float))
                if len(du) < 200:
                    continue
                u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
                v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
                fit = fit_height(u1, v1, du, np.ones(len(du)), p, min_matches=50)
                if fit.get("status") != "ok" or not (300.0 <= fit["H_m"] <= 10000.0):
                    continue
                import datetime as dt
                raw = str(d["stamps"][i]).replace("img-", "")
                t = dt.datetime.strptime(raw, "%Y-%m-%dT%H-%M-%S").timestamp() + 3 * 3600.0
                if prev_t is not None and t - prev_t <= 120:
                    jumps.append(abs(fit["H_m"] - hs[-1]))
                prev_t = t
                hs.append(fit["H_m"])
                idx = rng.permutation(len(du)); half = len(idx) // 2
                f1 = fit_height(u1[idx[:half]], v1[idx[:half]], du[idx[:half]], np.ones(half), p, min_matches=50)
                f2 = fit_height(u1[idx[half:]], v1[idx[half:]], du[idx[half:]], np.ones(len(idx) - half), p, min_matches=50)
                if f1.get("status") == "ok" and f2.get("status") == "ok":
                    split.append(abs(f1["H_m"] - f2["H_m"]))
                r = np.hypot(u1 - p.c2[0], v1 - p.c2[1])
                phi = (np.degrees(np.arctan2(v1 - p.c2[1], u1 - p.c2[0])) + 360.0) % 360.0
                rv, sv = [], []
                for lo, hi in RINGS:
                    m = (r >= lo) & (r < hi)
                    if m.sum() >= 50:
                        f = fit_height(u1[m], v1[m], du[m], np.ones(int(m.sum())), p, min_matches=50)
                        if f.get("status") == "ok":
                            rv.append(f["H_m"])
                for k in range(SECTORS):
                    lo, hi = k * 360.0 / SECTORS, (k + 1) * 360.0 / SECTORS
                    m = (phi >= lo) & (phi < hi)
                    if m.sum() >= 50:
                        f = fit_height(u1[m], v1[m], du[m], np.ones(int(m.sum())), p, min_matches=50)
                        if f.get("status") == "ok":
                            sv.append(f["H_m"])
                if len(rv) > 1:
                    ring_sp.append(max(rv) - min(rv))
                if len(sv) > 1:
                    sec_sp.append(max(sv) - min(sv))
            if hs:
                H_by_day[day] = float(np.median(hs))
        j = np.array(jumps, float)
        report["results"][name] = {
            "days": len(H_by_day),
            "H_median_m": round(float(np.median(list(H_by_day.values()))), 0) if H_by_day else None,
            "split_half_median_m": round(float(np.median(split)), 0) if split else None,
            "ring_spread_median_m": round(float(np.median(ring_sp)), 0) if ring_sp else None,
            "sector_spread_median_m": round(float(np.median(sec_sp)), 0) if sec_sp else None,
            "jump_share_above": round(float((j > JUMP_M).mean()), 3) if len(j) else None,
            "rho_day_medians_vs_ref": spearman(
                [H_by_day[d] for d in H_by_day if d in ref],
                [float(np.nanmedian(ref[d][1])) for d in H_by_day if d in ref])}
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    for name, v in report["results"].items():
        print(name, v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
