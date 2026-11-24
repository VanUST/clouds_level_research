# PURPOSE: Test the pipeline where the reference is unambiguous: days whose first-layer track
#          stays in 400-2000 m for at least four hours with at most two layer switches. If the
#          stereo agrees there, the pipeline is right and the inversion is a comparison-protocol
#          artefact on mixed days; if not, the disagreement is real and is measured. A control
#          group (reference above 4 km, or no layer at all) is reported with the same numbers.
# INPUTS: experiments/v2/series_23days.json, the daily DOL-2 files through cbh.
# OUTPUTS: experiments/v2/unambiguous_days.json (deterministic), tables on stdout.
# KEYWORDS: unambiguous_days, single_layer, control_group, du_modes, protocol
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "unambiguous_days.json"
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
LOW_MIN, LOW_MAX = 400.0, 2000.0
HOLD_S = 4 * 3600.0
MAX_SWITCHES = 2
CONTROL_HIGH_M = 4000.0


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


def longest_run(times, mask):
    """Longest contiguous stretch (seconds) where mask is true."""
    best = 0.0
    start = None
    prev = None
    for t, m in zip(times, mask):
        if m:
            if start is None:
                start = t
            prev = t
        else:
            if start is not None and prev is not None:
                best = max(best, prev - start)
            start = None
    if start is not None and prev is not None:
        best = max(best, prev - start)
    return best


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.reference.layers import physical_gate, track_day
    from cbh.sources.ceilometer import parse_ceilometer_log

    series = json.loads(SERIES.read_text())
    report = {"selection": {"low_m": [LOW_MIN, LOW_MAX], "hold_s": HOLD_S,
                            "max_switches": MAX_SWITCHES}, "days": {}, "control": {}}
    frames_by_day = {}
    for f in series["frames"]:
        if isinstance(f.get("du_med_px"), (int, float)) and isinstance(f.get("H_m"), (int, float)):
            frames_by_day.setdefault(f["day"], []).append(f)

    unamb, control = [], []
    for day in sorted({f["day"] for f in series["frames"]}):
        try:
            samples = sorted(parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")),
                             key=lambda s: s.time)
        except FileNotFoundError:
            continue
        slots, events = track_day(samples, physical_gate())
        times = np.array([s["t"] for s in slots], float)
        h = np.array([np.nan if s["h1"] is None else s["h1"] for s in slots], float)
        low = np.isfinite(h) & (h >= LOW_MIN) & (h <= LOW_MAX)
        run_s = longest_run(times, low)
        high = np.isfinite(h) & (h > CONTROL_HIGH_M)
        hold_ok = run_s >= HOLD_S and len(events) <= MAX_SWITCHES
        entry = {"switches": len(events), "longest_low_run_s": round(run_s, 0),
                 "median_H_ref": round(float(np.nanmedian(h)), 0) if np.isfinite(h).any() else None,
                 "valid_fraction": round(float(np.isfinite(h).mean()), 3),
                 "high_fraction": round(float(high.mean()), 3),
                 "frames": len(frames_by_day.get(day, []))}
        # Selection B: the day may switch layers elsewhere, but the frames compared must lie
        # inside one contiguous low run of at least HOLD_S. This is a named relaxation of the
        # strict rule (<= MAX_SWITCHES), because the tracker's events fire 34-414 times a day.
        runs = []
        start = None
        for t, m in zip(times, low):
            if m and start is None:
                start = t
            elif not m and start is not None:
                runs.append((start, t)); start = None
        if start is not None:
            runs.append((start, times[-1]))
        runs = [(a, b) for a, b in runs if b - a >= HOLD_S]
        entry["low_runs_ge_hold"] = [[round(a), round(b)] for a, b in runs]
        run_frames = [f for f in frames_by_day.get(day, [])
                      if any(a <= f["t"] <= b for a, b in runs)]
        entry["frames_in_low_runs"] = len(run_frames)
        if hold_ok and entry["frames"] >= 5:
            unamb.append(day)
        elif (np.nanmedian(h) > CONTROL_HIGH_M if np.isfinite(h).any() else False) \
                or not np.isfinite(h).any():
            control.append(day)
        report["days"][day] = entry

    def stats(days, name):
        rows = [f for d in days for f in frames_by_day.get(d, []) if f.get("h_ref") is not None]
        if not rows:
            return {"days": days, "frames": 0}
        H = np.array([f["H_m"] for f in rows], float)
        R = np.array([f["h_ref"] for f in rows], float)
        du = np.array([f["du_med_px"] for f in rows], float)
        bias = float(np.median(H - R))
        within = float(np.mean(np.abs(H - R) <= 0.25 * R))
        rho, _ = spearman(H, R)
        rho_du, _ = spearman(du, R)
        # expected disparity for the reference height, at the mask centre
        exp_du = 654.0 * 45.0 / np.maximum(R, 1.0)
        hist, edges = np.histogram(du, bins=[-20, -5, 0, 5, 10, 15, 20, 30, 50, 100])
        return {"days": days, "frames": len(rows),
                "H_median_m": round(float(np.median(H)), 0),
                "H_ref_median_m": round(float(np.median(R)), 0),
                "bias_median_m": round(bias, 1),
                "bias_iqr_m": round(float(np.percentile(H - R, 75) - np.percentile(H - R, 25)), 1),
                "fraction_within_25pct": round(within, 3),
                "rho_H_ref": round(rho, 3),
                "rho_du_ref": round(rho_du, 3),
                "du_median_px": round(float(np.median(du)), 2),
                "du_expected_at_ref_px": round(float(np.median(exp_du)), 2),
                "du_histogram": {"bins": edges.tolist(), "counts": hist.tolist()}}
    # frames inside a long low run, whatever the day's switch count
    run_days, run_frame_list = [], []
    for day, e in report["days"].items():
        if e.get("frames_in_low_runs"):
            run_days.append(day)
            runs = [(a, b) for a, b in e.get("low_runs_ge_hold", [])]
            run_frame_list += [f for f in frames_by_day.get(day, [])
                               if any(a <= f["t"] <= b for a, b in runs)]
    # stats over an explicit frame list (selection B)
    def stats_frames(frames, name):
        rows = [f for f in frames if f.get("h_ref") is not None]
        if not rows:
            return {"days": name, "frames": 0}
        H = np.array([f["H_m"] for f in rows], float)
        R = np.array([f["h_ref"] for f in rows], float)
        du = np.array([f["du_med_px"] for f in rows], float)
        exp_du = 654.0 * 45.0 / np.maximum(R, 1.0)
        hist, edges = np.histogram(du, bins=[-20, -5, 0, 5, 10, 15, 20, 30, 50, 100])
        rho, _ = spearman(H, R)
        return {"frames": len(rows),
                "H_median_m": round(float(np.median(H)), 0),
                "H_ref_median_m": round(float(np.median(R)), 0),
                "bias_median_m": round(float(np.median(H - R)), 1),
                "bias_iqr_m": round(float(np.percentile(H - R, 75) - np.percentile(H - R, 25)), 1),
                "fraction_within_25pct": round(float(np.mean(np.abs(H - R) <= 0.25 * R)), 3),
                "rho_H_ref": round(rho, 3),
                "du_median_px": round(float(np.median(du)), 2),
                "du_expected_at_ref_px": round(float(np.median(exp_du)), 2),
                "du_histogram": {"bins": edges.tolist(), "counts": hist.tolist()}}
    report["unambiguous"] = stats(unamb, "unambiguous")
    report["low_runs_frames"] = {"days": run_days, **stats_frames(run_frame_list, run_days)}
    report["control"] = stats(control, "control")
    report["selection_summary"] = {"unambiguous_days": unamb, "control_days": control}
    report["verdict"] = ("stereo agrees where the reference is unambiguous; the inversion is a "
                         "comparison-protocol artefact" if report["unambiguous"].get("frames")
                         and abs(report["unambiguous"]["bias_median_m"]) < 500
                         and report["unambiguous"]["fraction_within_25pct"] >= 0.5
                         else "the disagreement is real and its size is the bias above")
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print("unambiguous days:", unamb)
    print("control days:", control)
    for key in ("unambiguous", "low_runs_frames", "control"):
        v = report[key]
        print(key, {k: v.get(k) for k in ("frames", "H_median_m", "H_ref_median_m", "bias_median_m",
                                          "bias_iqr_m", "fraction_within_25pct", "rho_H_ref",
                                          "rho_du_ref", "du_median_px", "du_expected_at_ref_px")})
        print("   du hist", v.get("du_histogram"))
    print("verdict:", report["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
