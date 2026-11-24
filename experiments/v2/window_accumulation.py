# PURPOSE: Test whether ACCUMULATION fixes the selection. Per-frame mode search failed because the
#          cloud mode holds ~7.7 matches per frame against a threshold of 30; over 256 frames the
#          same day's peak at 24.5 px is four times its neighbours. So: group frames into windows of
#          30 (about 30 minutes), histogram du over individual matches of the window, discard the
#          background by VALUE, find peaks by prominence and width, fit H on the peak, and only then
#          compare with the reference. Thresholds are declared in the JSON before the comparison.
# INPUTS: ~/.cache/cbh/v2/dumps (23 days), the tracked reference for the comparison only.
# OUTPUTS: experiments/v2/window_accumulation.json (deterministic), tables on stdout.
# KEYWORDS: accumulation, window, blind_peak, layer_2_selection, inversion
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "window_accumulation.json"
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
MSK_S = 3 * 3600.0

DECLARED = {"window_frames": 30, "bin_px": 1.0, "du_range_px": [-40.0, 160.0],
            "background_px": 3.0, "min_matches_in_peak": 100,
            "min_prominence_frac": 0.10, "min_width_px": 1.5}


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


def find_peak(du):
    edges = np.arange(DECLARED["du_range_px"][0], DECLARED["du_range_px"][1] + DECLARED["bin_px"],
                     DECLARED["bin_px"])
    counts, _ = np.histogram(du, bins=edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    counts = counts.astype(float)
    counts[np.abs(centres) <= DECLARED["background_px"]] = 0.0
    smooth = np.convolve(counts, np.array([1.0, 2.0, 1.0]) / 4.0, mode="same")
    if smooth.max() < DECLARED["min_matches_in_peak"] * 0.5:
        return None
    peak = int(np.argmax(smooth))
    left = smooth[max(0, peak - 6):peak + 7]
    prominence = float(smooth[peak] - np.median(left))
    if prominence < DECLARED["min_prominence_frac"] * smooth[peak]:
        return None
    half = smooth[peak] / 2.0
    lo = peak
    while lo > 0 and smooth[lo - 1] > half:
        lo -= 1
    hi = peak
    while hi < len(smooth) - 1 and smooth[hi + 1] > half:
        hi += 1
    if (hi - lo + 1) * DECLARED["bin_px"] < DECLARED["min_width_px"]:
        return None
    mode_du = float(centres[peak])
    sel = np.abs(du - mode_du) <= max(2.0, 0.5 * (hi - lo + 1) * DECLARED["bin_px"])
    neighbours = np.r_[smooth[max(0, peak - 5):peak - 1], smooth[peak + 2:peak + 6]]
    ratio = float(smooth[peak] / max(np.median(neighbours), 1e-9)) if len(neighbours) else float("nan")
    return {"mode_du_px": mode_du, "count": int(sel.sum()), "select": sel,
            "prominence": prominence, "width_px": (hi - lo + 1) * DECLARED["bin_px"],
            "peak_over_neighbours": ratio}


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.params import load
    from cbh.geometry.fit import fit_height
    from cbh.reference.layers import physical_gate, track_day
    from cbh.sources.ceilometer import parse_ceilometer_log

    params = load(CALIB)
    days = sorted(p.name.split("_")[0] for p in V2.glob("*_kornia_loftr.npz"))
    report = {"declared": DECLARED, "days": {}, "windows": []}

    for day in days:
        try:
            samples = sorted(parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")),
                             key=lambda s: s.time)
        except FileNotFoundError:
            continue
        slots, _ = track_day(samples, physical_gate())
        times = np.array([s["t"] for s in slots], float)
        h = np.array([np.nan if s["h1"] is None else s["h1"] for s in slots], float)

        d = np.load(V2 / f"{day}_kornia_loftr.npz", allow_pickle=True)
        frames = []
        for i, stamp in enumerate(d["stamps"]):
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            if len(du) < 10:
                continue
            frames.append({"stamp": str(stamp), "du": du,
                           "u1": np.atleast_1d(np.asarray(d["u1"][i], float)),
                           "v1": np.atleast_1d(np.asarray(d["v1"][i], float)),
                           "t": dt.datetime.strptime(str(stamp), "img-%Y-%m-%dT%H-%M-%S").timestamp() + MSK_S})
        n_with, n_without = 0, 0
        for w0 in range(0, len(frames) - DECLARED["window_frames"] + 1, DECLARED["window_frames"]):
            win = frames[w0:w0 + DECLARED["window_frames"]]
            du = np.concatenate([f["du"] for f in win])
            u1 = np.concatenate([f["u1"] for f in win])
            v1 = np.concatenate([f["v1"] for f in win])
            t_mid = 0.5 * (win[0]["t"] + win[-1]["t"])
            href = float(np.median(h[(times >= win[0]["t"]) & (times <= win[-1]["t"])])) \
                if ((times >= win[0]["t"]) & (times <= win[-1]["t"])).any() else None
            peak = find_peak(du)
            row = {"day": day, "t": t_mid, "frames": len(win), "matches": int(len(du)),
                   "h_ref_window": None if href is None or not np.isfinite(href) else round(href, 1)}
            if peak is None:
                n_without += 1
                row["status"] = "no_peak"
            else:
                fit = fit_height(u1[peak["select"]], v1[peak["select"]], du[peak["select"]],
                                 np.ones(int(peak["select"].sum())), params,
                                 min_matches=DECLARED["min_matches_in_peak"])
                if fit.get("status") != "ok":
                    n_without += 1
                    row.update({"status": "fit_refused", "mode_du_px": round(peak["mode_du_px"], 2)})
                else:
                    n_with += 1
                    row.update({"status": "peak", "mode_du_px": round(peak["mode_du_px"], 2),
                                "peak_matches": peak["count"],
                                "peak_over_neighbours": round(peak["peak_over_neighbours"], 2),
                                "prominence": round(peak["prominence"], 1),
                                "width_px": round(peak["width_px"], 1),
                                "H_m": round(fit["H_m"], 1), "H_sigma_m": round(fit["H_sigma_m"], 1),
                                "rms_px": round(fit["rms_px"], 3)})
            report["windows"].append(row)
        report["days"][day] = {"windows_with_peak": n_with, "windows_without_peak": n_without,
                               "frames": len(frames)}

    rows = [w for w in report["windows"] if w["status"] == "peak"]
    pairs = [w for w in rows if w.get("h_ref_window") is not None]
    if pairs:
        H = np.array([w["H_m"] for w in pairs], float)
        R = np.array([w["h_ref_window"] for w in pairs], float)
        rho, n = spearman(H, R)
        report["comparison"] = {"windows": len(pairs), "rho_window_medians": round(rho, 3),
                                "bias_median_m": round(float(np.median(H - R)), 1),
                                "bias_iqr_m": round(float(np.percentile(H - R, 75) - np.percentile(H - R, 25)), 1),
                                "fraction_within_25pct": round(float(np.mean(np.abs(H - R) <= 0.25 * R)), 3),
                                "median_H_m": round(float(np.median(H)), 0),
                                "median_h_ref_m": round(float(np.median(R)), 0)}
        day_pairs = {}
        for w in pairs:
            day_pairs.setdefault(w["day"], []).append(w)
        rho_d, n_d = spearman([np.median([x["H_m"] for x in v]) for v in day_pairs.values()],
                              [np.median([x["h_ref_window"] for x in v]) for v in day_pairs.values()])
        report["comparison"]["rho_day_medians"] = round(rho_d, 3)
        report["comparison"]["days"] = n_d
    diag = [w for w in rows if w["day"] == "2025-05-19"]
    report["diagnostic_2025_05_19"] = {
        "windows_with_peak": len(diag),
        "mode_du_values_px": [w["mode_du_px"] for w in diag],
        "within_2px_of_24_5": sum(1 for w in diag if abs(w["mode_du_px"] - 24.5) <= 2.0)}
    report["peaks_per_window"] = {
        "windows": len(report["windows"]), "with_peak": len(rows),
        "median_peak_matches": round(float(np.median([w["peak_matches"] for w in rows])), 0) if rows else None,
        "median_peak_over_neighbours": round(float(np.median([w["peak_over_neighbours"] for w in rows])), 2) if rows else None}
    report["verdict"] = ("accumulation removes the inversion" if report.get("comparison")
                         and report["comparison"]["rho_window_medians"] > 0
                         and report["comparison"]["rho_day_medians"] > 0
                         else "accumulation does not remove the inversion")
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print("declared:", DECLARED)
    print("days:", {k: (v["windows_with_peak"], v["windows_without_peak"]) for k, v in report["days"].items()})
    print("peaks_per_window:", report["peaks_per_window"])
    print("comparison:", report.get("comparison"))
    print("diagnostic 05-19:", report["diagnostic_2025_05_19"])
    print("verdict:", report["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
