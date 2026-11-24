# PURPOSE: What does the dominant match structure measure - a real layer at a finite height, or a
#          constant calibration shift? A layer's disparity MUST vary with azimuth like a cosine
#          (maximum along the baseline, zero perpendicular); a calibration offset does not vary
#          across the field. This script takes the dominant peak (~7.5 px) and the background
#          (~0 px) groups, bins them by azimuth sector and radius, and compares the observed
#          sector profile with the model's profile for the fitted height.
# INPUTS: ~/.cache/cbh/v2/dumps (23 days), the frozen calibration.
# OUTPUTS: experiments/v2/azimuth_dominant.json (deterministic), tables on stdout.
# KEYWORDS: azimuth, cosine, calibration_shift, dominant_peak, layer
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "azimuth_dominant.json"
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
N_SECT = 8
R_LO, R_HI = 60.0, 320.0
PEAK_HALF_PX = 2.0
BG_PX = 2.0


def sector_of(u, v, centre, n=N_SECT):
    phi = (np.degrees(np.arctan2(v - centre[1], u - centre[0])) + 360.0) % 360.0
    return np.floor(phi / (360.0 / n)).astype(int) % n


def cosine_fit(vals):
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
    r2 = 1.0 - float(((y - pred) ** 2).sum()) / ss if ss > 0 else float("nan")
    return {"offset_px": float(sol[0]), "amp_px": float(math.hypot(sol[1], sol[2])),
            "phase_deg": float((math.degrees(math.atan2(sol[2], sol[1])) + 360.0) % 360.0),
            "r2": r2, "spread_px": float(np.nanmax(vals) - np.nanmin(vals))}


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.params import load
    from cbh.geometry.model import du_model

    params = load(CALIB)
    centre = params.c2
    days = sorted(p.name.split("_")[0] for p in V2.glob("*_kornia_loftr.npz"))
    report = {"sectors": N_SECT, "ring_px": [R_LO, R_HI], "days": {}}
    peak_pos, peak_amp, peak_r2 = [], [], []

    for day in days:
        d = np.load(V2 / f"{day}_kornia_loftr.npz", allow_pickle=True)
        du_l, u_l, v_l = [], [], []
        for i in range(len(d["stamps"])):
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            if len(du) < 10:
                continue
            du_l.append(du)
            u_l.append(np.atleast_1d(np.asarray(d["u1"][i], float)))
            v_l.append(np.atleast_1d(np.asarray(d["v1"][i], float)))
        if not du_l:
            report["days"][day] = {"error": "no matches"}
            continue
        du = np.concatenate(du_l); u = np.concatenate(u_l); v = np.concatenate(v_l)
        r = np.hypot(u - centre[0], v - centre[1])
        ring = (r >= R_LO) & (r <= R_HI)
        # dominant peak of the day, from the same declared rule as before: histogram outside background
        edges = np.arange(-40.0, 160.0 + 1.0, 1.0)
        counts, _ = np.histogram(du[ring], bins=edges)
        centres = 0.5 * (edges[:-1] + edges[1:])
        counts[np.abs(centres) <= 3.0] = 0.0
        smooth = np.convolve(counts.astype(float), np.array([1.0, 2.0, 1.0]) / 4.0, mode="same")
        peak_du = float(centres[int(np.argmax(smooth))])
        peak = ring & (np.abs(du - peak_du) <= PEAK_HALF_PX)
        bg = ring & (np.abs(du) <= BG_PX)
        sec = sector_of(u, v, centre)
        obs_peak = [float(np.median(du[peak & (sec == k)])) if (peak & (sec == k)).sum() > 20 else np.nan
                    for k in range(N_SECT)]
        obs_bg = [float(np.median(du[bg & (sec == k)])) if (bg & (sec == k)).sum() > 20 else np.nan
                  for k in range(N_SECT)]
        # the model's own azimuth profile for a layer at the peak's height (median over the ring)
        H_peak = None
        try:
            from cbh.geometry.fit import fit_height
            fit = fit_height(u[peak], v[peak], du[peak], np.ones(int(peak.sum())), params, min_matches=100)
            H_peak = fit.get("H_m") if fit.get("status") == "ok" else None
        except Exception:
            pass
        model_peak = [float(np.median(du_model(u[ring & (sec == k)], v[ring & (sec == k)], H_peak, params)))
                      if H_peak and (ring & (sec == k)).sum() > 20 else np.nan for k in range(N_SECT)]
        fitp = cosine_fit(obs_peak)
        fitb = cosine_fit(obs_bg)
        fitm = cosine_fit(model_peak)
        report["days"][day] = {
            "peak_du_px": round(peak_du, 2), "H_peak_m": None if H_peak is None else round(H_peak, 0),
            "peak_matches": int(peak.sum()), "background_matches": int(bg.sum()),
            "sector_du_peak_px": [None if not np.isfinite(x) else round(x, 2) for x in obs_peak],
            "sector_du_background_px": [None if not np.isfinite(x) else round(x, 2) for x in obs_bg],
            "sector_du_model_at_H_peak_px": [None if not np.isfinite(x) else round(x, 2) for x in model_peak],
            "cosine_peak": None if fitp is None else {k: round(v2, 2) if isinstance(v2, float) else v2 for k, v2 in fitp.items()},
            "cosine_background": None if fitb is None else {k: round(v2, 2) if isinstance(v2, float) else v2 for k, v2 in fitb.items()},
            "cosine_model": None if fitm is None else {k: round(v2, 2) if isinstance(v2, float) else v2 for k, v2 in fitm.items()},
        }
        peak_pos.append(peak_du)
        if fitp:
            peak_amp.append(fitp["amp_px"]); peak_r2.append(fitp["r2"])

    pp = np.array(peak_pos, float)
    report["peak_position_across_days"] = {
        "days": len(pp), "median_px": round(float(np.median(pp)), 2),
        "p10_px": round(float(np.percentile(pp, 10)), 2), "p90_px": round(float(np.percentile(pp, 90)), 2),
        "std_px": round(float(np.std(pp)), 2)}
    report["cosine_summary"] = {"median_amp_px": round(float(np.median(peak_amp)), 2) if peak_amp else None,
                                "median_r2": round(float(np.median(peak_r2)), 2) if peak_r2 else None}
    med_peak = np.array([np.median([d2["sector_du_peak_px"][k] for d2 in report["days"].values()
                                    if isinstance(d2, dict) and d2.get("sector_du_peak_px")
                                    and d2["sector_du_peak_px"][k] is not None]) for k in range(N_SECT)], float)
    report["median_sector_profile_peak_px"] = [round(x, 2) for x in med_peak]
    cf = cosine_fit(med_peak)
    report["median_profile_cosine"] = None if cf is None else {k: round(v2, 2) for k, v2 in cf.items()}
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print("peak position across days:", report["peak_position_across_days"])
    print("median sector profile (peak):", report["median_sector_profile_peak_px"])
    print("median profile cosine:", report["median_profile_cosine"])
    print("cosine summary:", report["cosine_summary"])
    for day, v3 in list(report["days"].items())[:4]:
        if isinstance(v3, dict) and v3.get("sector_du_peak_px"):
            print(day, "peak", v3["peak_du_px"], "H", v3["H_peak_m"],
                  "sectors", v3["sector_du_peak_px"], "cos", v3["cosine_peak"],
                  "model sectors", v3["sector_du_model_at_H_peak_px"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
