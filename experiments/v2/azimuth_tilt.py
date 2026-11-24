# PURPOSE: Decide whether the radius dependence is a tilted base or a model defect. A tilted
#          plane gives an azimuthal H(phi) with ONE period over 360 deg and a phase that is
#          stable across days; an instrumental defect (the affine warp's axis) gives a
#          dependence locked to the sensor axis and no day-to-day transfer. The test is on
#          the 200-300 px ring, eight sectors, five days; the second half is the full
#          nuisance run (five days, twelve frames) to see whether the 14x spread survives.
# INPUTS: ~/.cache/cbh/v2/dumps (LoFTR, v2 frame), the frozen calibration.
# OUTPUTS: experiments/v2/azimuth_tilt.json (deterministic), tables on stdout.
# KEYWORDS: azimuth, tilt, instrument, model_defect, nuisance, layer_2
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "azimuth_tilt.json"
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
sys.path.insert(0, str(REPO / "experiments" / "v2"))
DAYS = ("2025-05-16", "2025-05-18", "2025-05-19", "2025-05-20", "2025-05-21",
        "2025-05-23", "2025-05-24", "2025-05-29", "2025-05-31")
R_IN, R_OUT = 200.0, 300.0
SECTORS = 8


def sectors_of(u, v, centre, r_in=R_IN, r_out=R_OUT, n=SECTORS):
    r = np.hypot(u - centre[0], v - centre[1])
    phi = (np.degrees(np.arctan2(v - centre[1], u - centre[0])) + 360.0) % 360.0
    ring = (r >= r_in) & (r < r_out)
    out = []
    for k in range(n):
        lo, hi = k * 360.0 / n, (k + 1) * 360.0 / n
        out.append(ring & (phi >= lo) & (phi < hi))
    return out


def fit_sinusoid(values):
    """Least-squares one-harmonic fit H(phi) = H0 + c cos(phi) + s sin(phi) over n sectors."""
    vals = np.array(values, float)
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
    amp = float(math.hypot(sol[1], sol[2]))
    phase = float((math.degrees(math.atan2(sol[2], sol[1])) + 360.0) % 360.0)
    return {"H0_m": float(sol[0]), "amp_m": amp, "phase_deg": phase, "r2": r2,
            "residual_rms_m": float(np.sqrt(np.mean((y - pred) ** 2)))}


def fit_H_grid(u, v, du, params, min_matches=10):
    """Robust 1-D fit of H by a Huber-cost grid search (no linearisation, no inlier gate),
    so a sector with a few dozen matches still yields a value."""
    from cbh.geometry.model import du_model
    u = np.asarray(u, float); v = np.asarray(v, float); du = np.asarray(du, float)
    if len(du) < min_matches:
        return None
    grid = np.geomspace(300.0, 20000.0, 70)
    best = (None, float("inf"))
    for H in grid:
        r = du - du_model(u, v, H, params)
        scale = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-6
        a = np.abs(r) / scale
        cost = float(np.sum(np.where(a <= 1.345, 0.5 * r * r, 1.345 * scale * (a - 0.5 * 1.345))))
        if cost < best[1]:
            best = (float(H), cost)
    return best[0]


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.params import load
    from radial_profile import load_frames, fit_ring, rad2
    params = load(CALIB)
    centre = params.c2
    report = {"ring_px": [R_IN, R_OUT], "sectors": SECTORS, "days": {}, "nuisance": {}}

    for day in DAYS:
        path = V2 / f"{day}_kornia_loftr.npz"
        if not path.is_file():
            continue
        frames = load_frames(path, max_frames=20)
        per_frame = []
        for f in frames:
            vals = []
            for m in sectors_of(f["u1"], f["v1"], centre):
                if m.sum() < 10:
                    vals.append(np.nan)
                    continue
                vals.append(fit_H_grid(f["u1"][m], f["v1"][m], f["du"][m], params))
            if np.isfinite(np.asarray(vals, float)).sum() >= 6:
                per_frame.append(vals)
        if len(per_frame) < 5:
            report["days"][day] = {"frames": len(per_frame), "error": "too few frames"}
            continue
        P = np.array(per_frame, float)
        med = np.nanmedian(P, axis=0)
        sin = fit_sinusoid(med)
        report["days"][day] = {"frames": len(per_frame),
                               "sector_H_m": [None if not np.isfinite(x) else round(x, 0) for x in med],
                               "sector_spread_m": round(float(np.nanmax(med) - np.nanmin(med)), 0),
                               "sinusoid": sin,
                               "per_frame_phase_deg": [fit_sinusoid(row)["phase_deg"]
                                                       for row in per_frame
                                                       if fit_sinusoid(row) is not None]}
    # phase stability across days (circular)
    phases = [d["sinusoid"]["phase_deg"] for d in report["days"].values()
              if isinstance(d, dict) and isinstance(d.get("sinusoid"), dict)]
    amps = [d["sinusoid"]["amp_m"] for d in report["days"].values()
            if isinstance(d, dict) and isinstance(d.get("sinusoid"), dict)]
    if len(phases) >= 3:
        z = np.exp(1j * np.deg2rad(phases))
        mean_phase = float((np.degrees(np.angle(z.mean())) + 360.0) % 360.0)
        Rbar = float(np.abs(z.mean()))
        circ_std = float(np.degrees(math.sqrt(max(-2.0 * math.log(max(Rbar, 1e-12)), 0.0))))
    else:
        mean_phase = Rbar = circ_std = None
    report["phase_stability"] = {"phases_deg": phases, "amplitudes_m": amps,
                                 "mean_phase_deg": mean_phase, "resultant_R": Rbar,
                                 "circular_std_deg": circ_std,
                                 "axis_deg_warped_frame": 0.0,
                                 "axis_deg_camera1_frame": 89.919}
    # full nuisance run: five days, twelve frames
    for day in DAYS:
        path = V2 / f"{day}_kornia_loftr.npz"
        if not path.is_file():
            continue
        frames = load_frames(path, max_frames=12)
        fits = []
        for f in frames:
            r = np.hypot(f["u1"] - centre[0], f["v1"] - centre[1])
            keep = r <= 300.0
            if keep.sum() < 50:
                continue
            fit = fit_ring(f["u1"][keep], f["v1"][keep], f["du"][keep], params, a_nuisance=1.0)
            if fit and fit.get("status") == "ok":
                fits.append(fit)
        if fits:
            report["nuisance"][day] = {
                "frames": len(fits),
                "H_median_m": round(float(np.median([x["H_m"] for x in fits])), 0),
                "a_median_px_at_edge": round(float(np.median([x["a_px"] for x in fits])), 3),
                "a_sigma_median_px": round(float(np.median([x["a_sigma_px"] for x in fits])), 3),
                "a_min_px": round(float(np.min([x["a_px"] for x in fits])), 3),
                "a_max_px": round(float(np.max([x["a_px"] for x in fits])), 3),
                "rms_median_px": round(float(np.median([x["rms_px"] for x in fits])), 3)}
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    for day, d in report["days"].items():
        if "sinusoid" in d and d["sinusoid"]:
            s = d["sinusoid"]
            print(f"{day} frames={d['frames']} sectors={d['sector_H_m']} amp={s['amp_m']:.0f} m "
                  f"phase={s['phase_deg']:.0f} deg r2={s['r2']:.3f}")
        else:
            print(day, d)
    print("phase stability:", {k: (round(v, 1) if isinstance(v, float) else v)
                               for k, v in report["phase_stability"].items() if k != "phases_deg"})
    for day, v in report["nuisance"].items():
        print(f"nuisance {day} frames={v['frames']} a={v['a_median_px_at_edge']:+.2f} +- "
              f"{v['a_sigma_median_px']:.2f} px  [{v['a_min_px']:+.2f},{v['a_max_px']:+.2f}]  "
              f"rms={v['rms_median_px']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
