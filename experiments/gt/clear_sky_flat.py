
# PURPOSE: Test whether the field the matcher invents on a clear sky is a measurable,
#          stable prior that can be subtracted, or a per-day artefact. On 2025-05-28
#          (the clear day of the eight-day set) RoMa returns 11,650 matches per frame
#          with a u-ramp of 0.0550 — 5.6x the largest cloudy-day value — while LoFTR
#          returns 12.3 matches per frame and no field. Two clear days have RoMa dumps
#          (2025-05-22 and 2025-05-28), so the flat can be tested for spatial stability;
#          if stable, it is subtracted at unit and at fitted scale from every cloudy day
#          and the residual u-ramp and regime effect are compared with the raw ones.
#          Nothing is adopted: this measures whether a prior exists and what it does.
# INPUTS: /tmp/multiday/dumps/*_roma.npz (eight days, 180 s cadence),
#         experiments/w4/matches_roma_20250522.npz (the other clear day), and the
#         per-day regime labels from experiments/gt/multiday_invariance.json.
# OUTPUTS: experiments/gt/clear_sky_flat.json and a summary on stdout.
# KEYWORDS: clear_sky, flat_field, matcher_prior, RoMa, R-16, subtraction, regime
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(os.path.dirname(HERE)), "archive", "v1")
OUT_JSON = os.path.join(HERE, "clear_sky_flat.json")
MULTIDAY = "/tmp/multiday/dumps"
W4_0522 = os.path.join(REPO, "experiments", "w4", "matches_roma_20250522.npz")
MULTIDAY_JSON = os.path.join(HERE, "multiday_invariance.json")
CLEAR_DAYS = ("2025-05-22", "2025-05-28")
CLOUDY_DAYS = ("2025-05-15", "2025-05-18", "2025-05-21", "2025-05-24",
               "2025-05-31", "2025-06-03", "2025-06-06")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
from matcher_invariance import fit_field, static_map, MIN_CELL, GRID  # noqa: E402
from multiday_invariance import (  # noqa: E402
    fit_day_matcher, hysteresis_series, load_dump, regime_labels, static_map as md_static_map,
)


# PURPOSE: Load a RoMa dump into (map, counts, frames) using the R-16 cell method.
# INPUTS: path; key holding the devID1 points ("kp1" for the multiday dumps, "uv" for w4).
# OUTPUTS: (map, counts, n_frames, n_matches).
# KEYWORDS: load, dump, static_field
def load_map(path, key):
    with np.load(path, allow_pickle=True) as data:
        stamps = [str(s) for s in data["stamps"]]
        first, second = list(data[key]), list(data["kp2"])
    u, v, du = [], [], []
    for a, b in zip(first, second):
        a = np.asarray(a, float).reshape(-1, 2)
        b = np.asarray(b, float).reshape(-1, 2)
        if len(a) == 0 or len(a) != len(b):
            continue
        u.append(a[:, 0]); v.append(a[:, 1]); du.append(a[:, 0] - b[:, 0])
    u, v, du = np.concatenate(u), np.concatenate(v), np.concatenate(du)
    stat, counts = static_map(u, v, du)
    return stat, counts, len(stamps), int(len(du))


# PURPOSE: Subtract a flat field from a day's field at unit or fitted scale.
# INPUTS: day map; flat map; scale (None = unit, "fit" = least squares).
# OUTPUTS: (residual map, scale used, cells used).
# KEYWORDS: subtraction, flat_field, scale
def subtract(day_map, flat_map, scale=None):
    ok = np.isfinite(day_map) & np.isfinite(flat_map)
    if ok.sum() < 12:
        return None, None, int(ok.sum())
    used = 1.0 if scale is None else float(
        (day_map[ok] * flat_map[ok]).sum() / (flat_map[ok] ** 2).sum())
    residual = day_map - used * flat_map
    return residual, used, int(ok.sum())


# PURPOSE: Fit the R-16 model to a map restricted to a boolean mask.
# INPUTS: map; mask (or None).
# OUTPUTS: fit dict.
# KEYWORDS: fit, residual
def fit_on(map_, mask=None):
    return fit_field(map_, mask)


# PURPOSE: Regime fits (low/high) for a map, using the labels already established per
#          day in the multiday JSON and the same frame sets.
# INPUTS: date; map; the multiday per-day record for labels and frame counts.
# OUTPUTS: dict regime -> fit (or None).
# KEYWORDS: regime, hysteresis, subtraction
def regime_fits_map(date, dump_path, mode, flat_map=None, scale=None):
    u, v, du, fr = load_dump(dump_path)
    times, base = hysteresis_series(date)
    with np.load(dump_path, allow_pickle=True) as data:
        stamps = [str(s) for s in data["stamps"]]
    labels, _heights = regime_labels(stamps, times, base)
    label_of_frame = labels[:len(stamps)]
    out = {}
    for regime in ("low", "high"):
        frames = {i for i, lab in enumerate(label_of_frame) if lab == regime}
        sel = np.isin(fr, list(frames))
        if sel.sum() == 0:
            out[regime] = {"frames": 0, "fit": None}
            continue
        stat, _counts = md_static_map(u[sel], v[sel], du[sel])
        if flat_map is not None:
            stat, used, _cells = subtract(stat, flat_map, scale)
            if stat is None:
                out[regime] = {"frames": len(frames), "fit": None, "scale": used}
                continue
        out[regime] = {"frames": len(frames), "fit": fit_on(stat), "scale": scale}
    return out



# PURPOSE: Describe the match population of a dump: the disparity tail and certainty,
#          which distinguish a coherent field from a mismatch population.
# INPUTS: dump path; devID1 key.
# OUTPUTS: dict with percentiles, sd and mean certainty.
# KEYWORDS: diagnostics, mismatch, certainty
def population_stats(path, key):
    with np.load(path, allow_pickle=True) as data:
        first, second = list(data[key]), list(data["kp2"])
        conf = list(data["conf"]) if "conf" in data else [None] * len(first)
    u1, u2, cv = [], [], []
    for a, b, c in zip(first, second, conf):
        a = np.asarray(a, float).reshape(-1, 2)
        b = np.asarray(b, float).reshape(-1, 2)
        if len(a) == 0 or len(a) != len(b):
            continue
        u1.append(a[:, 0]); u2.append(b[:, 0])
        if c is not None:
            cv.append(np.asarray(c, float).reshape(-1))
    du = np.concatenate(u1) - np.concatenate(u2)
    out = {"matches": int(len(du)),
           "du_p1": round(float(np.percentile(du, 1)), 2),
           "du_p50": round(float(np.percentile(du, 50)), 2),
           "du_p99": round(float(np.percentile(du, 99)), 2),
           "du_sd_px": round(float(du.std()), 2)}
    if cv:
        c = np.concatenate(cv)
        out["certainty_mean"] = round(float(c.mean()), 4)
        out["certainty_median"] = round(float(np.median(c)), 4)
    return out

# PURPOSE: Entry point.
# INPUTS: none.
# OUTPUTS: JSON written; a summary on stdout.
# KEYWORDS: main, clear_sky, verdict
def main():
    report = {"clear_days": list(CLEAR_DAYS), "cloudy_days": list(CLOUDY_DAYS),
              "criterion": {
                  "stable_prior": "clear-day maps correlate across the two clear days "
                                  "(r >= 0.5) and the u-ramp ratio is within a factor 2",
                  "same_object": "clear-day map correlates with each cloudy-day map "
                                 "(r >= 0.5) with a comparable u-ramp",
                  "removable": "after subtraction the residual u-ramp is consistent with "
                               "zero for every cloudy day AND the regime effect shrinks "
                               "to within its uncertainty",
                  "fixed_before_fit": True},
              "note": ("The clear-day field is defined from the image dumps only. The "
                       "reference is used solely as the label that a day is clear (219 "
                       "valid H1 slots on 2025-05-28; 2025-05-22 was established as "
                       "cloud-free in docs/data/dataset-2025-05.md) and for the regime "
                       "labels, never to build the field.")}

    report["match_population"] = {
        "clear_2025-05-22": population_stats(W4_0522, "uv"),
        "clear_2025-05-28": population_stats(os.path.join(MULTIDAY, "2025-05-28_roma.npz"), "kp1"),
        "cloudy_2025-05-15": population_stats(os.path.join(MULTIDAY, "2025-05-15_roma.npz"), "kp1"),
    }
    clear = {}
    for date, path, key in ((CLEAR_DAYS[0], W4_0522, "uv"),
                            (CLEAR_DAYS[1], os.path.join(MULTIDAY, "2025-05-28_roma.npz"), "kp1")):
        stat, counts, frames, matches = load_map(path, key)
        clear[date] = {"map": stat, "counts": counts, "frames": frames, "matches": matches,
                       "fit": fit_on(stat), "cells_over_min": int((counts >= MIN_CELL).sum())}
    report["clear"] = {d: {k: v for k, v in clear[d].items() if k not in ("map", "counts")}
                       for d in clear}

    # Stability across the two clear days.
    a, b = clear[CLEAR_DAYS[0]]["map"], clear[CLEAR_DAYS[1]]["map"]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 12:
        report["blocker"] = f"only {int(ok.sum())} common cells between the clear-day maps"
        with open(OUT_JSON, "w") as handle:
            json.dump(report, handle, indent=1, sort_keys=True, default=str)
            handle.write("\n")
        print(f"BLOCKED: {report['blocker']}")
        return 1
    r = float(np.corrcoef(a[ok], b[ok])[0, 1])
    flat = np.full_like(a, np.nan)
    flat[ok] = 0.5 * (a[ok] + b[ok])
    report["stability"] = {
        "common_cells": int(ok.sum()),
        "pearson_r": round(r, 4), "r2": round(r * r, 4),
        "u_ramp_0522": clear[CLEAR_DAYS[0]]["fit"]["coefficients"]["u_ramp"],
        "u_ramp_0528": clear[CLEAR_DAYS[1]]["fit"]["coefficients"]["u_ramp"],
        "u_ramp_ratio_0528_over_0522": round(
            clear[CLEAR_DAYS[1]]["fit"]["coefficients"]["u_ramp"]
            / clear[CLEAR_DAYS[0]]["fit"]["coefficients"]["u_ramp"], 3),
        "rms_difference_px": round(float(np.sqrt(((b[ok] - a[ok]) ** 2).mean())), 4),
        "static_sd_0522_px": clear[CLEAR_DAYS[0]]["fit"]["static_sd_px"],
        "static_sd_0528_px": clear[CLEAR_DAYS[1]]["fit"]["static_sd_px"],
        "flat_map_u_ramp": fit_on(flat)["coefficients"]["u_ramp"],
        "flat_map_cells": int(ok.sum()),
    }

    with open(MULTIDAY_JSON) as handle:
        multiday = json.load(handle)

    per_day = {}
    for date in CLOUDY_DAYS:
        path = os.path.join(MULTIDAY, f"{date}_roma.npz")
        day_map, day_counts, day_frames, day_matches = load_map(path, "kp1")
        day_fit = fit_on(day_map)
        ok_day = np.isfinite(day_map) & np.isfinite(flat)
        entry = {"frames": day_frames, "matches": day_matches,
                 "cells_over_min": int((day_counts >= MIN_CELL).sum()),
                 "u_ramp_raw": day_fit["coefficients"]["u_ramp"],
                 "u_ramp_raw_se": day_fit["standard_errors"]["u_ramp"],
                 "static_sd_px": day_fit["static_sd_px"]}
        if ok_day.sum() >= 12:
            entry["corr_with_flat"] = round(float(np.corrcoef(day_map[ok_day], flat[ok_day])[0, 1]), 4)
            entry["u_ramp_ratio_day_over_flat"] = round(
                day_fit["coefficients"]["u_ramp"] / report["stability"]["flat_map_u_ramp"], 3)
        for mode, scale in (("unit", None), ("fitted", "fit")):
            residual, used, cells = subtract(day_map, flat, scale)
            if residual is None:
                entry[mode] = {"cells": cells, "error": "too few common cells"}
                continue
            fit = fit_on(residual)
            entry[mode] = {"scale": round(used, 4), "cells": cells,
                           "residual_u_ramp": fit["coefficients"]["u_ramp"],
                           "residual_u_ramp_se": fit["standard_errors"]["u_ramp"],
                           "residual_rms_px": fit["rms_px"],
                           "residual_static_sd_px": fit["static_sd_px"],
                           "delta_u_ramp": round(fit["coefficients"]["u_ramp"]
                                                 - day_fit["coefficients"]["u_ramp"], 5)}
        # Regime effect: raw and after unit-scale subtraction.
        raw_reg = regime_fits_map(date, path, "raw")
        sub_reg = regime_fits_map(date, path, "unit", flat, None)
        def regime_diff(reg):
            low = (reg.get("low") or {}).get("fit") or {}
            high = (reg.get("high") or {}).get("fit") or {}
            if "coefficients" not in low or "coefficients" not in high:
                frames = ((reg.get("low") or {}).get("frames"),
                          (reg.get("high") or {}).get("frames"))
                return None, None, frames
            lo = low["coefficients"]["u_ramp"]; hi = high["coefficients"]["u_ramp"]
            se = float(np.hypot(low["standard_errors"]["u_ramp"], high["standard_errors"]["u_ramp"]))
            return round(hi - lo, 5), round(se, 5), (reg["low"]["frames"], reg["high"]["frames"])
        d_raw, se_raw, frames_raw = regime_diff(raw_reg)
        d_sub, se_sub, frames_sub = regime_diff(sub_reg)
        entry["regime"] = {"raw_diff": d_raw, "raw_diff_se": se_raw, "raw_frames": frames_raw,
                           "sub_diff": d_sub, "sub_diff_se": se_sub, "sub_frames": frames_sub,
                           "delta": (round(d_sub - d_raw, 6)
                                     if (d_raw is not None and d_sub is not None) else None),
                           "same_support": (frames_raw == frames_sub)}
        per_day[date] = entry
    report["cloudy"] = per_day

    def agg(key):
        vals = [per_day[d][key] for d in CLOUDY_DAYS if per_day[d].get(key) is not None]
        return {"n": len(vals), "mean": round(float(np.mean(vals)), 5) if vals else None,
                "sd": round(float(np.std(vals, ddof=1)), 5) if len(vals) > 1 else None}

    report["summary"] = {
        "u_ramp_raw_mean": agg("u_ramp_raw"),
        "residual_u_ramp_unit_mean": {"n": sum(1 for d in CLOUDY_DAYS if per_day[d]["unit"].get("residual_u_ramp") is not None),
                                      "mean": round(float(np.mean([per_day[d]["unit"]["residual_u_ramp"]
                                                                   for d in CLOUDY_DAYS
                                                                   if per_day[d]["unit"].get("residual_u_ramp") is not None])), 5)},
        "residual_u_ramp_fitted_mean": {"n": sum(1 for d in CLOUDY_DAYS if per_day[d]["fitted"].get("residual_u_ramp") is not None),
                                        "mean": round(float(np.mean([per_day[d]["fitted"]["residual_u_ramp"]
                                                                     for d in CLOUDY_DAYS
                                                                     if per_day[d]["fitted"].get("residual_u_ramp") is not None])), 5)},
        "corr_with_flat_mean": agg("corr_with_flat"),
        "regime_raw_diff_mean": {"n": sum(1 for d in CLOUDY_DAYS if per_day[d]["regime"]["raw_diff"] is not None),
                                 "mean": round(float(np.mean([per_day[d]["regime"]["raw_diff"] for d in CLOUDY_DAYS
                                                              if per_day[d]["regime"]["raw_diff"] is not None])), 5)},
        "regime_sub_diff_mean": {"n": sum(1 for d in CLOUDY_DAYS if per_day[d]["regime"]["sub_diff"] is not None),
                                 "mean": round(float(np.mean([per_day[d]["regime"]["sub_diff"] for d in CLOUDY_DAYS
                                                              if per_day[d]["regime"]["sub_diff"] is not None])), 5)},
    }
    # Verdict per question.
    stable = bool(r >= 0.5 and 1.0 / 2 <= report["stability"]["u_ramp_ratio_0528_over_0522"] <= 2.0)
    same = bool(report["summary"]["corr_with_flat_mean"]["mean"] is not None
                and report["summary"]["corr_with_flat_mean"]["mean"] >= 0.5)
    residual_zero = all(abs(per_day[d]["unit"]["residual_u_ramp"]) <= 2 * per_day[d]["unit"]["residual_u_ramp_se"]
                        for d in CLOUDY_DAYS if per_day[d]["unit"].get("residual_u_ramp") is not None)
    regime_zero = all(per_day[d]["regime"]["sub_diff"] is not None
                      and abs(per_day[d]["regime"]["sub_diff"]) <= 2 * per_day[d]["regime"]["sub_diff_se"]
                      for d in CLOUDY_DAYS)
    # A common flat map cancels in high-minus-low: the same field is subtracted from
    # both regime maps fitted on the same cells, so the regime difference cannot change.
    equal_support = [d for d in CLOUDY_DAYS
                     if per_day[d]["regime"]["same_support"]
                     and per_day[d]["regime"]["delta"] is not None]
    regime_invariant = bool(equal_support) and all(
        abs(per_day[d]["regime"]["delta"]) < 1e-9 for d in equal_support)
    report["verdict"] = {
        "stable_across_clear_days": stable,
        "same_spatial_object_as_cloudy": same,
        "subtraction_removes_u_ramp": bool(residual_zero),
        "subtraction_removes_regime_effect": bool(regime_zero),
        "regime_effect_unchanged_by_subtraction": bool(regime_invariant),
        "regime_invariance_note": "subtracting a flat removes the same field from both regime "
                                  "maps; where the two regimes keep the same cell set the "
                                  "high-minus-low difference is unchanged by algebra (4 of 6 "
                                  "days), and where the cell sets differ the flat perturbs it "
                                  "(2025-05-21). Subtraction therefore cannot be credited with "
                                  "removing a regime effect it does not touch",
        "classification": ("removable matcher flat-field"
                           if (stable and same and residual_zero and regime_zero)
                           else "clear-day ramp is not a removable flat-field"),
    }
    with open(OUT_JSON, "w") as handle:
        json.dump(report, handle, indent=1, sort_keys=True, default=str)
        handle.write("\n")

    s = report["stability"]
    print(f"clear maps: 05-22 {clear[CLEAR_DAYS[0]]['cells_over_min']} cells / "
          f"{clear[CLEAR_DAYS[0]]['frames']} frames / {clear[CLEAR_DAYS[0]]['matches']} matches; "
          f"05-28 {clear[CLEAR_DAYS[1]]['cells_over_min']} cells / "
          f"{clear[CLEAR_DAYS[1]]['frames']} frames / {clear[CLEAR_DAYS[1]]['matches']} matches")
    print(f"stability: r={s['pearson_r']} r2={s['r2']} u_ramp 0522={s['u_ramp_0522']} "
          f"0528={s['u_ramp_0528']} ratio={s['u_ramp_ratio_0528_over_0522']} "
          f"rms_diff={s['rms_difference_px']} px; flat u_ramp={s['flat_map_u_ramp']}")
    print(f"\n{'day':10} {'u_raw':>8} {'r_flat':>7} {'u_res_unit':>10} {'+-':>7} {'u_res_fit':>9} "
          f"{'scale':>6} {'reg_raw':>8} {'reg_sub':>8}")
    for date in CLOUDY_DAYS:
        e = per_day[date]
        print(f"{date:10} {e['u_ramp_raw']:8.5f} {e.get('corr_with_flat', float('nan')):7.2f} "
              f"{e['unit'].get('residual_u_ramp', float('nan')):10.5f} "
              f"{e['unit'].get('residual_u_ramp_se', float('nan')):7.5f} "
              f"{e['fitted'].get('residual_u_ramp', float('nan')):9.5f} "
              f"{e['fitted'].get('scale', float('nan')):6.2f} "
              f"{(e['regime']['raw_diff'] if e['regime']['raw_diff'] is not None else float('nan')):8.4f} "
              f"{(e['regime']['sub_diff'] if e['regime']['sub_diff'] is not None else float('nan')):8.4f}")
    print(f"\nsummary: {json.dumps(report['summary'], sort_keys=True)}")
    print(f"verdict: {report['verdict']['classification']} "
          f"(stable={stable}, same_object={same}, residual_zero={residual_zero}, "
          f"regime_zero={regime_zero})")
    print(f"json: {os.path.relpath(OUT_JSON, REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
