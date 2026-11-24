# PURPOSE: Test spatial selection where the azimuthal test has power. On the low-layer days the
#          model's azimuthal amplitude is several pixels, so the profile can actually distinguish a
#          layer from a constant offset. Then a vertical band, declared from the earlier measurement
#          (cloud median v 797 px against background 1053 px), is applied and the same histogram, peak
#          search and fit are repeated on the identical frames.
# INPUTS: ~/.cache/cbh/v2/dumps, the low runs from the tracker.
# OUTPUTS: experiments/v2/low_layer_band.json (deterministic), tables on stdout.
# KEYWORDS: low_layer, azimuth_model, vertical_band, cloud_mode, selection
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "low_layer_band.json"
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
DAYS = ("2025-05-19", "2025-06-06")
HOLD_S = 4 * 3600.0
LOW_MIN, LOW_MAX = 400.0, 2000.0
# declared from parallax_points.json: cloud median v 797 px, background median v 1053 px.
# The band keeps everything above the background but leaves a 100 px margin to it.
BAND_V = (450.0, 950.0)
N_SECT = 8
EXPECTED = {"2025-05-19": 24.5, "2025-06-06": 28.1}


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
    return {"amp_px": float(math.hypot(sol[1], sol[2])),
            "phase_deg": float((math.degrees(math.atan2(sol[2], sol[1])) + 360.0) % 360.0),
            "r2": 1.0 - float(((y - pred) ** 2).sum()) / ss if ss > 0 else float("nan"),
            "spread_px": float(np.nanmax(vals) - np.nanmin(vals))}


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.params import load
    from cbh.geometry.model import du_model
    from cbh.geometry.fit import fit_height
    from cbh.reference.layers import physical_gate, track_day
    from cbh.sources.ceilometer import parse_ceilometer_log

    params = load(CALIB)
    centre = params.c2
    report = {"declared": {"band_v_px": BAND_V, "source": "parallax_points.json: cloud median v 797, background 1053",
                           "sectors": N_SECT}, "days": {}}

    for day in DAYS:
        samples = sorted(parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")),
                         key=lambda s: s.time)
        slots, _ = track_day(samples, physical_gate())
        times = np.array([s["t"] for s in slots], float)
        h = np.array([np.nan if s["h1"] is None else s["h1"] for s in slots], float)
        low = np.isfinite(h) & (h >= LOW_MIN) & (h <= LOW_MAX)
        runs, start = [], None
        for t, m in zip(times, low):
            if m and start is None:
                start = t
            elif not m and start is not None:
                runs.append((start, t)); start = None
        if start is not None:
            runs.append((start, times[-1]))
        runs = [(a, b) for a, b in runs if b - a >= HOLD_S]
        href = float(np.nanmedian(h[(times >= runs[0][0]) & (times <= runs[0][1])])) if runs else None
        d = np.load(V2 / f"{day}_kornia_loftr.npz", allow_pickle=True)
        du_l, u_l, v_l = [], [], []
        for i, stamp in enumerate(d["stamps"]):
            t = dt.datetime.strptime(str(stamp), "img-%Y-%m-%dT%H-%M-%S").timestamp() + 3 * 3600.0
            if not any(a <= t <= b for a, b in runs):
                continue
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            if len(du) < 10:
                continue
            du_l.append(du)
            u_l.append(np.atleast_1d(np.asarray(d["u1"][i], float)))
            v_l.append(np.atleast_1d(np.asarray(d["v1"][i], float)))
        du = np.concatenate(du_l); u = np.concatenate(u_l); v = np.concatenate(v_l)
        exp_du = float(du_model(np.array([centre[0]]), np.array([centre[1]]), href, params)[0])
        band = (v >= BAND_V[0]) & (v <= BAND_V[1])
        # azimuth profile on the same frames, before and after the band
        phi = (np.degrees(np.arctan2(v - centre[1], u - centre[0])) + 360.0) % 360.0
        sec = np.floor(phi / (360.0 / N_SECT)).astype(int) % N_SECT
        prof_all = [float(np.median(du[sec == k])) if (sec == k).sum() > 50 else np.nan for k in range(N_SECT)]
        prof_band = [float(np.median(du[band & (sec == k)])) if (band & (sec == k)).sum() > 50 else np.nan
                     for k in range(N_SECT)]
        model_prof = [float(np.median(du_model(u[band & (sec == k)], v[band & (sec == k)], href, params)))
                      if (band & (sec == k)).sum() > 50 else np.nan for k in range(N_SECT)]
        def share(sub, target, half=2.0):
            return float(np.mean(np.abs(sub - target) <= half)) if len(sub) else None
        def peak(sub):
            if len(sub) < 100:
                return None
            edges = np.arange(-40.0, 160.0 + 1.0, 1.0)
            counts, _ = np.histogram(sub, bins=edges)
            centres = 0.5 * (edges[:-1] + edges[1:])
            counts = counts.astype(float); counts[np.abs(centres) <= 3.0] = 0.0
            smooth = np.convolve(counts, np.array([1.0, 2.0, 1.0]) / 4.0, mode="same")
            return float(centres[int(np.argmax(smooth))])
        fit_band = None
        sel = band & (np.abs(du - peak(du[band])) <= 2.0) if peak(du[band]) is not None else None
        if sel is not None and sel.sum() >= 100:
            fit_band = fit_height(u[sel], v[sel], du[sel], np.ones(int(sel.sum())), params, min_matches=100)
        report["days"][day] = {
            "h_ref_m": round(href, 0) if href else None, "expected_du_px": round(exp_du, 2),
            "frames_matches": int(len(du)),
            "share_near_expected_all": round(share(du, exp_du), 4),
            "share_near_expected_band": round(share(du[band], exp_du), 4),
            "peak_all_px": peak(du), "peak_band_px": peak(du[band]),
            "azimuth_profile_all": [None if not np.isfinite(x) else round(x, 2) for x in prof_all],
            "azimuth_profile_band": [None if not np.isfinite(x) else round(x, 2) for x in prof_band],
            "azimuth_profile_model": [None if not np.isfinite(x) else round(x, 2) for x in model_prof],
            "cosine_all": cosine_fit(prof_all), "cosine_band": cosine_fit(prof_band),
            "cosine_model": cosine_fit(model_prof),
            "fit_on_band_peak": None if not fit_band or fit_band.get("status") != "ok" else
                {"H_m": round(fit_band["H_m"], 0), "H_sigma_m": round(fit_band["H_sigma_m"], 1),
                 "n": fit_band["n"], "rms_px": round(fit_band["rms_px"], 2)}}
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    for day, v2 in report["days"].items():
        print(day, "href", v2["h_ref_m"], "exp_du", v2["expected_du_px"])
        print("   share near expected: all", v2["share_near_expected_all"], "band", v2["share_near_expected_band"])
        print("   peak: all", v2["peak_all_px"], "band", v2["peak_band_px"])
        print("   azimuth all", v2["azimuth_profile_all"], "band", v2["azimuth_profile_band"],
              "model", v2["azimuth_profile_model"])
        print("   cosine all", v2["cosine_all"], "band", v2["cosine_band"], "model", v2["cosine_model"])
        print("   fit on band", v2["fit_on_band_peak"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
