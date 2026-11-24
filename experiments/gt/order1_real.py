# PURPOSE: Carry the synthetic identifiability result to real data. The cross-talk sweep
#          showed the R-16 linear-u coefficient recovers the relative focal mismatch eps with
#          slope 0.98 (RoMa) / 0.88 (LoFTR), cross-talk <= 0.024, while height and the
#          principal point are inseparable. On the eight real days that coefficient ranges
#          over a factor of thirty; this script fits it per day and matcher, describes the
#          FOOTPRINT from the matches alone, regresses the coefficient on the footprint,
#          decomposes its variance, and asks whether a stable eps survives the control.
# INPUTS: /tmp/multiday/dumps/*.npz; experiments/gt/cross_talk_sweep.json (slopes and
#         zero-injection offsets); experiments/gt/multiday_invariance.json (raw and
#         population-matched coefficients).
# OUTPUTS: experiments/gt/order1_real.json; tables on stdout.
# KEYWORDS: order_1, focal_ratio, footprint, variance_decomposition, real_data, bound
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(os.path.dirname(HERE)), "archive", "v1")
OUT_JSON = os.path.join(HERE, "order1_real.json")
DUMP_DIR = "/tmp/multiday/dumps"
SYNTH = os.path.join(HERE, "cross_talk_sweep.json")
MULTIDAY = os.path.join(HERE, "multiday_invariance.json")
DAYS = ("2025-05-15", "2025-05-18", "2025-05-21", "2025-05-24",
        "2025-05-28", "2025-05-31", "2025-06-03", "2025-06-06")
CLEAR_DAY = "2025-05-28"
MATCHERS = ("roma", "kornia_loftr")
CELL, CROP, GRID, MIN_CELL = 20.0, 640.0, 32, 50
F_PX, B_M, ZENITH_OFFSET_PX = 654.0, 45.0, 1.36
DIRECT_FOCAL, DIRECT_ERR, NOMINAL_FOCAL = 654.0, 11.0, 611.15
HYPOTHESIS_EPS = 0.0084


def load_dump(path):
    with np.load(path, allow_pickle=True) as data:
        kp1, kp2 = list(data["kp1"]), list(data["kp2"])
    u, v, du, fr = [], [], [], []
    for i, (a, b) in enumerate(zip(kp1, kp2)):
        a = np.asarray(a, float).reshape(-1, 2)
        b = np.asarray(b, float).reshape(-1, 2)
        if len(a) == 0 or len(a) != len(b):
            continue
        u.append(a[:, 0]); v.append(a[:, 1]); du.append(a[:, 0] - b[:, 0])
        fr.append(np.full(len(a), i))
    return (np.concatenate(u), np.concatenate(v), np.concatenate(du),
            np.concatenate(fr))


def cell_field(u, v, du, min_cell=MIN_CELL):
    ci = np.clip((u / CELL).astype(int), 0, GRID - 1)
    cj = np.clip((v / CELL).astype(int), 0, GRID - 1)
    flat = cj * GRID + ci
    order = np.argsort(flat, kind="stable")
    grouped = du[order]; cells = flat[order]
    bounds = np.searchsorted(cells, np.arange(GRID * GRID + 1))
    stat = np.full(GRID * GRID, np.nan)
    in_crop = np.zeros(GRID * GRID, dtype=bool)
    for c in range(GRID * GRID):
        lo, hi = bounds[c], bounds[c + 1]
        in_crop[c] = hi > 0
        if hi - lo >= min_cell:
            stat[c] = float(np.median(grouped[lo:hi]))
    stat = stat.reshape(GRID, GRID)
    uu, vv = np.meshgrid((np.arange(GRID) + 0.5) * CELL, (np.arange(GRID) + 0.5) * CELL)
    ok = np.isfinite(stat)
    return uu[ok], vv[ok], stat[ok], int(in_crop.sum()), int(ok.sum())


def fit_field(u_c, v_c, du_c):
    centre = CROP / 2.0
    r = np.hypot(u_c - centre, v_c - centre)
    A = np.vstack([np.ones_like(u_c), u_c - centre, v_c - centre, r,
                   r ** 2 / centre, r ** 3 / centre ** 2]).T
    sol, *_ = np.linalg.lstsq(A, du_c, rcond=None)
    resid = du_c - A @ sol
    dof = max(1, len(du_c) - A.shape[1])
    cov = float(resid @ resid / dof) * np.linalg.pinv(A.T @ A)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    names = ["constant", "u_ramp", "v_ramp", "radial_r", "radial_r2", "radial_r3"]
    return {"coefficients": {n: float(x) for n, x in zip(names, sol)},
            "standard_errors": {n: float(x) for n, x in zip(names, se)},
            "rms_px": float(np.sqrt((resid ** 2).mean())), "cells": int(len(du_c))}


def footprint(cell_u, cell_v, cell_du, n_cells_in_crop, matches, frames):
    centre = CROP / 2.0
    n = len(cell_du)
    if n == 0:
        return {"frames": int(frames), "matches": int(matches), "cells_fitted": 0,
                "cells_in_crop": int(n_cells_in_crop), "filled_fraction": 0.0,
                "matches_per_cell": 0.0, "centroid_u_px": None, "centroid_v_px": None,
                "centroid_radius_px": None, "sd_u_px": None, "sd_v_px": None,
                "uv_corr": None, "du_median_px": None, "du_iqr_px": None,
                "height_median_m": None, "height_iqr_m": None}
    su, sv = float(cell_u.std()), float(cell_v.std())
    corr = float(np.cov(cell_u, cell_v, bias=True)[0, 1]) / (su * sv) if su > 0 and sv > 0 else 0.0
    heights = B_M / np.tan(np.clip((np.abs(cell_du) - ZENITH_OFFSET_PX) / F_PX,
                                   1e-6, math.pi / 2 - 1e-6))
    return {"frames": int(frames), "matches": int(matches),
            "cells_fitted": int(n), "cells_in_crop": int(n_cells_in_crop),
            "filled_fraction": round(n / (GRID * GRID), 4),
            "matches_per_cell": round(matches / max(n, 1), 1),
            "centroid_u_px": round(float(cell_u.mean()), 1),
            "centroid_v_px": round(float(cell_v.mean()), 1),
            "centroid_radius_px": round(float(np.hypot(cell_u.mean() - centre,
                                                       cell_v.mean() - centre)), 1),
            "sd_u_px": round(su, 1), "sd_v_px": round(sv, 1), "uv_corr": round(corr, 3),
            "du_median_px": round(float(np.median(cell_du)), 2),
            "du_iqr_px": round(float(np.percentile(cell_du, 75) - np.percentile(cell_du, 25)), 2),
            "height_median_m": round(float(np.median(heights)), 0),
            "height_iqr_m": round(float(np.percentile(heights, 75) - np.percentile(heights, 25)), 0)}


def analyse_day(path, day, matcher):
    u, v, du, fr = load_dump(path)
    cu, cv, cd, in_crop, filled = cell_field(u, v, du)
    fit = fit_field(cu, cv, cd)
    return {"day": day, "matcher": matcher, "frames": int(fr.max() + 1),
            "u_ramp": fit["coefficients"]["u_ramp"],
            "u_ramp_se": fit["standard_errors"]["u_ramp"],
            "constant_px": fit["coefficients"]["constant"],
            "r2": round(1.0 - fit["rms_px"] ** 2 * len(cd) / max(float(((cd - cd.mean()) ** 2).sum()), 1e-12), 4),
            "field_rms_px": round(fit["rms_px"], 3), "cells": fit["cells"],
            "footprint": footprint(cu, cv, cd, in_crop, len(u), int(fr.max() + 1))}


def regress(rows, descs):
    X = np.array([[1.0, 1.0 if r["matcher"] == "kornia_loftr" else 0.0]
                  + [float(r["footprint"][d]) for d in descs] for r in rows])
    y = np.array([r["u_ramp"] for r in rows])
    sol, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ sol
    dof = max(1, len(y) - X.shape[1])
    cov = float(resid @ resid / dof) * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    ss = float(((y - y.mean()) ** 2).sum())
    names = ["intercept", "matcher_loftr"] + list(descs)
    return {"names": names,
            "coefficients": {n: float(x) for n, x in zip(names, sol)},
            "standard_errors": {n: float(x) for n, x in zip(names, se)},
            "r2": 1.0 - float((resid ** 2).sum()) / ss if ss > 0 else float("nan"),
            "residual_sd": float(resid.std(ddof=1)) if len(y) > 1 else None,
            "n": int(len(y)), "resid": resid}


def main():
    synth = json.load(open(SYNTH))
    slopes = synth["verdict"]["slopes_d_eps_hat_d_eps"]
    offsets = {m: next(r[m]["eps_hat"] for r in synth["runs"] if r["label"] == "nominal")
               for m in MATCHERS}
    multiday = json.load(open(MULTIDAY))
    report = {"slopes": slopes, "zero_injection_offsets": offsets,
              "comparison_targets": {
                  "direct_focal_px_per_rad": [DIRECT_FOCAL, DIRECT_ERR],
                  "nominal_focal_px_per_rad": NOMINAL_FOCAL,
                  "direct_vs_nominal_relative": round((DIRECT_FOCAL - NOMINAL_FOCAL) / NOMINAL_FOCAL, 4),
                  "hypothesis_eps_relative": HYPOTHESIS_EPS,
                  "hypothesis_px_at_corner": round(HYPOTHESIS_EPS * math.hypot(320, 320), 2)},
              "rows": []}
    for day in DAYS:
        for matcher in MATCHERS:
            path = os.path.join(DUMP_DIR, f"{day}_{matcher}.npz")
            if os.path.isfile(path):
                report["rows"].append(analyse_day(path, day, matcher))
    rows = [r for r in report["rows"] if r["cells"] > 0]
    report["unusable"] = [{"day": r["day"], "matcher": r["matcher"], "matches": r["footprint"]["matches"]}
                          for r in report["rows"] if r["cells"] == 0]
    report["rows"] = rows
    print(f"{'day':10} {'matcher':12} {'u_ramp':>9} {'+-':>7} {'cells':>5} {'fill':>5} "
          f"{'sd_u':>6} {'sd_v':>6} {'du_med':>6} {'h_med':>6} {'h_iqr':>6}")
    for r in rows:
        fp = r["footprint"]
        print(f"{r['day']:10} {r['matcher']:12} {r['u_ramp']:9.5f} {r['u_ramp_se']:7.5f} "
              f"{fp['cells_fitted']:5d} {fp['filled_fraction']:5.2f} {fp['sd_u_px']:6.1f} "
              f"{fp['sd_v_px']:6.1f} {fp['du_median_px']:6.2f} {fp['height_median_m']:6.0f} "
              f"{fp['height_iqr_m']:6.0f}")
    implausible = [r["day"] + "/" + r["matcher"] for r in rows
                   if (r["footprint"]["du_median_px"] or 0.0) < 3.0]
    report["quality_rule"] = {"rule": "du_median >= 3 px (implied height <= 10 km)",
                              "excluded": implausible}
    fit_rows = [r for r in rows if r["day"] != CLEAR_DAY
                and (r["footprint"]["du_median_px"] or 0.0) >= 3.0]
    # Footprint descriptors that vary WITHIN a matcher: the geometric sd is constant for RoMa
    # (it fills the crop) and the height conversion is only meaningful for plausible
    # disparities, so the regression uses disparity-level descriptors and the occupied
    # region's shape. A day whose median disparity implies a height above 10 km (du < 3 px)
    # is not a cloud-base population and is excluded by a rule fixed before the fit.
    descs = ["du_median_px", "du_iqr_px", "matches_per_cell", "uv_corr", "centroid_radius_px"]
    reg = regress(fit_rows, descs)
    report["regression"] = {k: reg[k] for k in ("names", "coefficients", "standard_errors",
                                                "r2", "residual_sd", "n")}
    y = np.array([r["u_ramp"] for r in fit_rows])
    total_var = float(y.var(ddof=1))
    matcher_means = {m: float(np.mean([r["u_ramp"] for r in fit_rows if r["matcher"] == m]))
                     for m in MATCHERS}
    day_means = {d: float(np.mean([r["u_ramp"] for r in fit_rows if r["day"] == d]))
                 for d in sorted({r["day"] for r in fit_rows})}
    within = {m: [r["u_ramp"] for r in fit_rows if r["matcher"] == m] for m in MATCHERS}
    matcher_var = float(np.var(list(matcher_means.values()), ddof=1))
    day_var = float(np.var([day_means[d] - (matcher_means["roma"] + matcher_means["kornia_loftr"]) / 2
                            for d in day_means], ddof=1))
    footprint_var = float(reg["r2"] * total_var)
    interaction = total_var - matcher_var - day_var
    report["variance"] = {"total_var": total_var, "matcher_component_var": matcher_var,
                          "day_component_var": day_var, "day_matcher_interaction_var": interaction,
                          "footprint_component_var": footprint_var,
                          "residual_var_after_footprint": total_var - footprint_var,
                          "shares": {"matcher": matcher_var / total_var,
                                     "day_stable": day_var / total_var,
                                     "day_matcher_interaction": interaction / total_var,
                                     "footprint_r2_of_total": footprint_var / total_var},
                          "matcher_means": matcher_means, "day_means": day_means}
    eps = {}
    for m in MATCHERS:
        vals = np.array(list(day_means.values()))
        mean = float(vals.mean()); sem = float(vals.std(ddof=1) / math.sqrt(len(vals)))
        eps_m = (mean - offsets[m]) / slopes[m]
        resid_by_day = {d: float(np.mean([reg["resid"][i] for i, r in enumerate(fit_rows)
                                          if r["day"] == d])) for d in day_means}
        rv = np.array(list(resid_by_day.values()))
        eps[m] = {"u_ramp_day_mean": mean, "u_ramp_sem": sem,
                  "eps_implied": eps_m, "eps_implied_sem": sem / slopes[m],
                  "eps_after_footprint_control": (float(rv.mean()) - offsets[m]) / slopes[m],
                  "eps_after_footprint_sem": float(rv.std(ddof=1) / math.sqrt(len(rv))) / slopes[m],
                  "day_mean_spread": float(vals.max() - vals.min()),
                  "residual_day_spread": float(rv.max() - rv.min()),
                  "per_day_eps": {d: (v - offsets[m]) / slopes[m]
                                  for d, v in ((d, float(np.mean([r["u_ramp"] for r in fit_rows
                                                                 if r["day"] == d and r["matcher"] == m])))
                                               for d in day_means)}}
    report["eps"] = eps
    # sensitivity: include the clear day and use the population-matched coefficients
    alt = {}
    all_rows = rows
    reg_all = regress(all_rows, descs)
    for m in MATCHERS:
        dm = {d: float(np.mean([r["u_ramp"] for r in all_rows if r["day"] == d and r["matcher"] == m]))
              for d in DAYS}
        alt[m] = {"with_clear_day_u_ramp_mean": float(np.mean(list(dm.values()))),
                  "with_clear_day_eps": (float(np.mean(list(dm.values()))) - offsets[m]) / slopes[m]}
    matched = {}
    for g in multiday["cross_day"]["gaps"]:
        matched[g["date"]] = {"roma": g.get("uramp_matched_roma"), "kornia_loftr": g.get("uramp_matched_loftr")}
    for m in MATCHERS:
        vals = np.array([matched[d][m] for d in DAYS if d != CLEAR_DAY and matched[d][m] is not None])
        if len(vals):
            alt[m]["matched_eps"] = (float(vals.mean()) - offsets[m]) / slopes[m]
            alt[m]["matched_mean"] = float(vals.mean())
    report["sensitivity"] = alt
    direct_rel = (DIRECT_FOCAL - NOMINAL_FOCAL) / NOMINAL_FOCAL
    verdict = {}
    for m, e in eps.items():
        v, se_ = e["eps_implied"], e["eps_implied_sem"]
        verdict[m] = {"eps_implied": v, "eps_implied_sem": se_,
                      "eps_after_footprint_control": e["eps_after_footprint_control"],
                      "two_sigma": [v - 2 * se_, v + 2 * se_],
                      "agrees_with_hypothesis_0.84pct": bool(abs(v - HYPOTHESIS_EPS) <= 2 * se_),
                      "agrees_with_direct_focal_7.0pct": bool(abs(v - direct_rel) <= 2 * se_),
                      "day_to_day_spread": e["day_mean_spread"]}
    report["verdict"] = {"per_matcher": verdict, "clear_day_excluded": CLEAR_DAY,
                         "clear_day_reason": "mismatch-dominated population; RoMa ramp 0.055, "
                                             "6x the largest cloudy day, and LoFTR has no usable "
                                             "field on that day",
                         "clear_day_exception": next(({"u_ramp": r["u_ramp"], "cells": r["cells"],
                                                       "matches": r["footprint"]["matches"]}
                                                      for r in rows
                                                      if r["day"] == CLEAR_DAY), None)}
    json.dump(report, open(OUT_JSON, "w"), indent=1, default=str)
    print(f"\nregression R2={reg['r2']:.3f} n={reg['n']} residual_sd={reg['residual_sd']:.5f}")
    for n_ in reg["names"]:
        print(f"  {n_:>22} {reg['coefficients'][n_]:+.6f} +- {reg['standard_errors'][n_]:.6f}")
    print("variance shares:", json.dumps(report["variance"]["shares"]))
    for m, e in eps.items():
        print(f"eps[{m}]: day mean u_ramp {e['u_ramp_day_mean']:.5f} +- {e['u_ramp_sem']:.5f} "
              f"-> eps {e['eps_implied']:+.4f} +- {e['eps_implied_sem']:.4f}; "
              f"after footprint {e['eps_after_footprint_control']:+.4f} "
              f"+- {e['eps_after_footprint_sem']:.4f}; day spread {e['day_mean_spread']:.4f}")
    print(f"targets: direct focal {DIRECT_FOCAL}+-{DIRECT_ERR} vs nominal {NOMINAL_FOCAL} = "
          f"{direct_rel:+.4f}; hypothesis {HYPOTHESIS_EPS} "
          f"({report['comparison_targets']['hypothesis_px_at_corner']} px corner)")
    print("sensitivity:", json.dumps(alt, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
