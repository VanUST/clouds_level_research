# PURPOSE: Blind mode search. The earlier peak at 24.5 px was found inside a window centred on
#          the model value for the REFERENCE height, so the agreement meant nothing. Here the
#          mode is found from the shape of the per-frame du distribution alone: histogram over
#          individual matches, peaks by prominence and width, the near-zero window discarded by
#          VALUE (it is background), and only afterwards is the reference consulted. Thresholds
#          are fixed before the comparison and are not tuned to it.
# INPUTS: ~/.cache/cbh/v2/dumps (23 days), the tracked reference for the final comparison only.
# OUTPUTS: experiments/v2/blind_modes.json (deterministic), tables on stdout.
# KEYWORDS: blind_mode, prominence, layer_2_statistic, inversion
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "blind_modes.json"
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
MSK_S = 3 * 3600.0

# declared before any comparison with the reference
BIN_PX = 1.0
DU_LO, DU_HI = -40.0, 160.0
BG_PX = 3.0            # |du| below this is background (no parallax), discarded by value
MIN_MATCHES = 30       # a mode must carry at least this many matches
MIN_PROMINENCE = 0.10  # fraction of the histogram maximum
MIN_WIDTH_PX = 1.5


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 5:
        return float("nan"), int(len(a))
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return (float((ra * rb).sum() / den) if den else float("nan")), int(len(a))


def find_mode(du):
    """The strongest peak outside the background window, or None."""
    edges = np.arange(DU_LO, DU_HI + BIN_PX, BIN_PX)
    counts, _ = np.histogram(du, bins=edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    keep = np.abs(centres) > BG_PX
    counts = counts.astype(float)
    counts[~keep] = 0.0
    if counts.max() < MIN_MATCHES:
        return None
    # smooth with a 3-bin kernel so a single-bin spike does not become a mode
    kernel = np.array([1.0, 2.0, 1.0]) / 4.0
    smooth = np.convolve(counts, kernel, mode="same")
    peak = int(np.argmax(smooth))
    if smooth[peak] < MIN_PROMINENCE * smooth.max() or smooth[peak] < MIN_MATCHES * 0.5:
        return None
    # width: half-maximum extent of the smoothed peak
    half = smooth[peak] / 2.0
    lo = peak
    while lo > 0 and smooth[lo - 1] > half:
        lo -= 1
    hi = peak
    while hi < len(smooth) - 1 and smooth[hi + 1] > half:
        hi += 1
    width_px = (hi - lo + 1) * BIN_PX
    if width_px < MIN_WIDTH_PX:
        return None
    mode_du = float(centres[peak])
    sel = np.abs(du - mode_du) <= max(2.0, 0.5 * width_px)
    return {"mode_du_px": mode_du, "width_px": width_px, "share": float(sel.mean()),
            "count": int(sel.sum()), "select": sel}


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.params import load
    from cbh.geometry.fit import fit_height
    from cbh.reference.layers import physical_gate, track_day
    from cbh.sources.ceilometer import parse_ceilometer_log

    params = load(CALIB)
    days = sorted(p.name.split("_")[0] for p in V2.glob("*_kornia_loftr.npz"))
    report = {"declared": {"bin_px": BIN_PX, "background_px": BG_PX,
                           "min_matches": MIN_MATCHES, "min_prominence": MIN_PROMINENCE,
                           "min_width_px": MIN_WIDTH_PX},
              "days": {}, "frames_with_mode": 0, "frames_without_mode": 0}
    ref = {}
    for day in days:
        try:
            samples = sorted(parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")),
                             key=lambda s: s.time)
        except FileNotFoundError:
            continue
        slots, _ = track_day(samples, physical_gate())
        times = np.array([s["t"] for s in slots], float)
        h = np.array([np.nan if s["h1"] is None else s["h1"] for s in slots], float)
        ref[day] = (times, h)

    rows = []
    for day in days:
        if day not in ref:
            report["days"][day] = {"error": "no reference file"}
            continue
        times, h = ref[day]
        d = np.load(V2 / f"{day}_kornia_loftr.npz", allow_pickle=True)
        day_rows, n_modes, n_none = [], 0, 0
        for i, stamp in enumerate(d["stamps"]):
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
            v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
            if len(du) < MIN_MATCHES:
                n_none += 1
                continue
            mode = find_mode(du)
            if mode is None:
                n_none += 1
                continue
            sel = mode["select"]
            fit = fit_height(u1[sel], v1[sel], du[sel], np.ones(int(sel.sum())), params,
                             min_matches=MIN_MATCHES)
            if fit.get("status") != "ok":
                n_none += 1
                continue
            n_modes += 1
            t = dt.datetime.strptime(str(stamp), "img-%Y-%m-%dT%H-%M-%S").timestamp() + MSK_S
            href = float(np.interp(t, times, h)) if times[0] <= t <= times[-1] else None
            row = {"day": day, "stamp": str(stamp), "t": t,
                   "mode_du_px": round(mode["mode_du_px"], 2),
                   "mode_share": round(mode["share"], 4),
                   "mode_width_px": mode["width_px"],
                   "H_mode_m": round(fit["H_m"], 1),
                   "H_sigma_m": round(fit["H_sigma_m"], 1),
                   "rms_px": round(fit["rms_px"], 3),
                   "h_ref": None if href is None or not np.isfinite(href) else round(href, 1)}
            day_rows.append(row)
            rows.append(row)
        report["days"][day] = {"frames": int(len(d["stamps"])), "with_mode": n_modes,
                               "without_mode": n_none,
                               "H_mode_median_m": round(float(np.median([r["H_mode_m"] for r in day_rows])), 0) if day_rows else None,
                               "mode_du_median_px": round(float(np.median([r["mode_du_px"] for r in day_rows])), 2) if day_rows else None}
        report["frames_with_mode"] += n_modes
        report["frames_without_mode"] += n_none
    pairs = [r for r in rows if r.get("h_ref") is not None]
    if pairs:
        H = np.array([r["H_mode_m"] for r in pairs], float)
        R = np.array([r["h_ref"] for r in pairs], float)
        rho, n = spearman(H, R)
        report["comparison"] = {"frames": len(pairs), "rho_H_mode_vs_ref": round(rho, 3),
                                "bias_median_m": round(float(np.median(H - R)), 1),
                                "bias_iqr_m": round(float(np.percentile(H - R, 75) - np.percentile(H - R, 25)), 1),
                                "fraction_within_25pct": round(float(np.mean(np.abs(H - R) <= 0.25 * R)), 3),
                                "median_H_mode_m": round(float(np.median(H)), 0),
                                "median_h_ref_m": round(float(np.median(R)), 0)}
        # day-level, the level that carried the +0.932 inversion
        day_pairs = {}
        for r in pairs:
            day_pairs.setdefault(r["day"], []).append(r)
        dh = np.array([np.median([x["H_mode_m"] for x in v]) for v in day_pairs.values()], float)
        dr = np.array([np.median([x["h_ref"] for x in v]) for v in day_pairs.values()], float)
        rho_d, n_d = spearman(dh, dr)
        report["comparison"]["rho_day_medians"] = round(rho_d, 3)
        report["comparison"]["days"] = n_d
    report["verdict"] = ("blind mode selection removes the inversion" if report.get("comparison")
                         and report["comparison"]["rho_H_mode_vs_ref"] > 0
                         and report["comparison"]["rho_day_medians"] > 0
                         else "blind mode selection does not remove the inversion")
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print("declared:", report["declared"])
    print("frames with mode", report["frames_with_mode"], "without", report["frames_without_mode"])
    for day, v in report["days"].items():
        print(day, v.get("with_mode"), "modes of", v.get("frames"), "H_mode", v.get("H_mode_median_m"),
              "mode_du", v.get("mode_du_median_px"))
    print("comparison:", report.get("comparison"))
    print("verdict:", report["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
