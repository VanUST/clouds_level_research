
# PURPOSE: Decide whether the static disparity field of R-16 is an instrument field
#          or an occupancy/matcher-prior field, with the cheapest discriminator the
#          calibration research identified: change the matcher and see whether the
#          field moves. Two correspondence dumps cover the same 2025-05-23 morning
#          (RoMa and kornia LoFTR). The R-16 extraction (20 px cells, per-cell median
#          disparity, linear-u + radial model) is applied to each on the SAME frames,
#          raw and with the matched population equalised, and separately in the low
#          and high reference regimes. Criterion, fixed before the fit: an instrument
#          field is invariant to both the matcher and the regime (u-ramp coefficient
#          agrees within twice its uncertainty); an occupancy/prior field moves.
# INPUTS: experiments/w4/matches_roma_20250523.npz, experiments/w4/loftr_matches.npz,
#         the DOL-2 log for 2025-05-23 (regime labels only), and every *.npz under
#         experiments/ for the dump census.
# OUTPUTS: experiments/gt/matcher_invariance.json; a summary on stdout.
# KEYWORDS: static_field, matcher_invariance, RoMa, LoFTR, R-16, occupancy, regime
from __future__ import annotations

import glob
import json
import os
import sys
from datetime import datetime, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(os.path.dirname(HERE)), "archive", "v1")
OUT = os.path.join(HERE, "matcher_invariance.json")
ROMA = os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz")
LOFTR = os.path.join(REPO, "experiments", "w4", "loftr_matches.npz")
CEILO = "/home/iustimov/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt"
DATE = "2025-05-23"

# R-16 geometry (experiments/layers/r8_static_field.py)
CROP, CELL = 640, 20
CENTRE = CROP / 2.0
GRID = CROP // CELL
MIN_CELL = 50
# Regime thresholds already used by the project (experiments/w29/w29_corridor_envelope.py)
REGIME_HIGH_M, REGIME_LOW_M = 3500.0, 2750.0
RNG_SEED = 0


# PURPOSE: List every .npz under experiments/ with keys, frame count and stamp range.
# INPUTS: none.
# OUTPUTS: list of census dicts; the matcher is inferred from the file name and the
#          date from the stamps where they exist.
# KEYWORDS: census, dumps, npz, provenance
def census():
    rows = []
    for path in sorted(glob.glob(os.path.join(REPO, "experiments", "*", "*.npz"))):
        row = {"path": os.path.relpath(path, REPO), "matcher": "unknown", "date": None,
               "frames": None, "first": None, "last": None, "keys": None, "error": None}
        name = os.path.basename(path).lower()
        if "roma" in name:
            row["matcher"] = "RoMa"
        elif "loftr" in name:
            row["matcher"] = "kornia LoFTR"
        try:
            with np.load(path, allow_pickle=True) as data:
                row["keys"] = sorted(data.keys())
                if "stamps" in data:
                    stamps = [str(s) for s in data["stamps"]]
                    row["frames"] = len(stamps)
                    row["first"], row["last"] = stamps[0], stamps[-1]
                    dates = {s[4:14] if s.startswith("img-") else s[:10] for s in stamps}
                    row["date"] = dates.pop() if len(dates) == 1 else sorted(dates)
                else:
                    for key in ("uv", "kp2", "du"):
                        if key in data:
                            row["frames"] = len(data[key])
                            break
        except Exception as exc:                                  # noqa: BLE001 - report, never hide
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


# PURPOSE: Load one matcher dump into flat correspondence arrays.
# INPUTS: path; key holding the devID1 image points ("uv" for RoMa, kp1/kp2 otherwise).
# OUTPUTS: (stamps, u, v, du, frame_id) where du = u1 - u2 along the baseline direction.
# KEYWORDS: load, correspondences, disparity
def load_dump(path):
    with np.load(path, allow_pickle=True) as data:
        stamps = [str(s) for s in data["stamps"]]
        first = data["uv"] if "uv" in data else data["kp1"]
        kp1, kp2 = list(first), list(data["kp2"])
    u_all, v_all, du_all, fr_all = [], [], [], []
    kept_stamps = []
    for index, (a, b) in enumerate(zip(kp1, kp2)):
        a = np.asarray(a, dtype=float).reshape(-1, 2)
        b = np.asarray(b, dtype=float).reshape(-1, 2)
        if len(a) == 0 or len(a) != len(b):
            continue
        u_all.append(a[:, 0]); v_all.append(a[:, 1]); du_all.append(a[:, 0] - b[:, 0])
        fr_all.append(np.full(len(a), len(kept_stamps)))
        kept_stamps.append(stamps[index])
    return (kept_stamps, np.concatenate(u_all), np.concatenate(v_all),
            np.concatenate(du_all), np.concatenate(fr_all))


# PURPOSE: Per-cell median disparity map, the R-16 static field.
# INPUTS: u, v, du arrays and a cell-size in pixels.
# OUTPUTS: (map with NaN for cells under MIN_CELL matches, per-cell counts).
# KEYWORDS: static_field, cells, median
def static_map(u, v, du, min_cell=MIN_CELL):
    ci = np.clip((u / CELL).astype(int), 0, GRID - 1)
    cj = np.clip((v / CELL).astype(int), 0, GRID - 1)
    flat = cj * GRID + ci
    order = np.argsort(flat, kind="stable")
    grouped = du[order]
    cells = flat[order]
    bounds = np.searchsorted(cells, np.arange(GRID * GRID + 1))
    stat = np.full(GRID * GRID, np.nan)
    counts = np.zeros(GRID * GRID, dtype=int)
    for cell in range(GRID * GRID):
        lo, hi = bounds[cell], bounds[cell + 1]
        counts[cell] = hi - lo
        if hi - lo >= min_cell:
            stat[cell] = float(np.median(grouped[lo:hi]))
    return stat.reshape(GRID, GRID), counts.reshape(GRID, GRID)


# PURPOSE: Fit the R-16 geometric model to a static map and report the u-ramp
#          coefficient with its uncertainty and the explained variance.
# INPUTS: static map (NaN outside), optional boolean mask.
# OUTPUTS: dict with coefficients, OLS standard errors, R^2, rms and cell count.
# KEYWORDS: fit, linear_u, radial, uncertainty, R2
def fit_field(stat, mask=None):
    ok = np.isfinite(stat) if mask is None else (np.isfinite(stat) & mask)
    if ok.sum() < 12:
        return {"cells": int(ok.sum()), "error": "too few cells for a 6-term fit"}
    uu, vv = np.meshgrid((np.arange(GRID) + 0.5) * CELL, (np.arange(GRID) + 0.5) * CELL)
    uc, vc = uu - CENTRE, vv - CENTRE
    r = np.hypot(uc, vc)
    cols = [np.ones_like(uc), uc, vc, r, r ** 2 / CENTRE, r ** 3 / CENTRE ** 2]
    A = np.vstack([c[ok] for c in cols]).T
    y = stat[ok]
    sol, _res, _rank, _sv = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ sol
    dof = max(1, len(y) - A.shape[1])
    sigma2 = float(resid @ resid / dof)
    cov = sigma2 * np.linalg.pinv(A.T @ A)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((resid ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan")
    names = ["constant", "u_ramp", "v_ramp", "radial_r", "radial_r2", "radial_r3"]
    return {"cells": int(ok.sum()),
            "coefficients": {n: round(float(c), 6) for n, c in zip(names, sol)},
            "standard_errors": {n: round(float(s), 6) for n, s in zip(names, se)},
            "r2": round(r2, 4),
            "rms_px": round(float(np.sqrt((resid ** 2).mean())), 4),
            "static_sd_px": round(float(y.std(ddof=1)), 4)}


# PURPOSE: Split fit frames into four contiguous quarters and refit, to show whether
#          a coefficient is stable within a matcher as well as between matchers.
# INPUTS: per-frame arrays (u, v, du, frame), number of frames, quarters.
# OUTPUTS: list of {quarter, frames, fit}.
# KEYWORDS: stability, quarters, jackknife
def quarter_fits(u, v, du, fr, n_frames, quarters=4):
    out = []
    for q in range(quarters):
        lo, hi = q * n_frames // quarters, (q + 1) * n_frames // quarters
        sel = (fr >= lo) & (fr < hi)
        if sel.sum() == 0:
            continue
        stat, _counts = static_map(u[sel], v[sel], du[sel])
        out.append({"quarter": q + 1, "frames": int(hi - lo), "fit": fit_field(stat)})
    return out


# PURPOSE: Load the DOL-2 series and label frames low/high by the reference, only to
#          stratify an already-defined field (guardrail G1).
# INPUTS: stamps (filename clock, UTC), ceilometer path.
# OUTPUTS: {stamp: regime} with "low"/"high"/None; nearest sample within 60 s.
# KEYWORDS: regime, ceilometer, G1, stratification
def regime_labels(stamps):
    sys.path.insert(0, os.path.join(REPO, "src"))
    from clouds.sources.ceilometer import parse_ceilometer_log
    samples = parse_ceilometer_log(CEILO)
    times = [s.time for s in samples]
    labels, used = {}, {}
    for stamp in stamps:
        raw = stamp[len("img-"):] if stamp.startswith("img-") else stamp
        try:
            utc = datetime.strptime(raw, "%Y-%m-%dT%H-%M-%S")
        except ValueError:
            labels[stamp] = None
            continue
        msk = utc + timedelta(hours=3)
        position = int(np.searchsorted(times, msk))
        best, best_dt = None, None
        for cand in (position - 1, position):
            if 0 <= cand < len(times):
                delta = abs((times[cand] - msk).total_seconds())
                if best_dt is None or delta < best_dt:
                    best, best_dt = samples[cand], delta
        if best is None or best_dt is None or best_dt > 60:
            labels[stamp] = None
            continue
        labels[stamp] = "high" if best.lowest >= REGIME_HIGH_M else (
            "low" if best.lowest <= REGIME_LOW_M else None)
        used[stamp] = best.lowest
    return labels, used


# PURPOSE: Subsample every cell to the same number of matches, so a map difference
#          cannot be a population difference.
# INPUTS: u, v, du, fr arrays of one matcher, target count per cell.
# OUTPUTS: selected boolean mask.
# KEYWORDS: population, subsample, cells
def equalise_population(u, v, target):
    ci = np.clip((u / CELL).astype(int), 0, GRID - 1)
    cj = np.clip((v / CELL).astype(int), 0, GRID - 1)
    flat = cj * GRID + ci
    rng = np.random.default_rng(RNG_SEED)
    keep = np.zeros(len(u), dtype=bool)
    order = np.argsort(flat, kind="stable")
    cells = flat[order]
    bounds = np.searchsorted(cells, np.arange(GRID * GRID + 1))
    for cell in range(GRID * GRID):
        lo, hi = bounds[cell], bounds[cell + 1]
        n = hi - lo
        if n == 0:
            continue
        pick = min(n, target)
        chosen = rng.choice(np.arange(lo, hi), size=pick, replace=False)
        keep[order[chosen]] = True
    return keep


# PURPOSE: Pearson correlation between two maps on their common valid cells, and the
#          fraction of variance of one that the other explains.
# INPUTS: two static maps.
# OUTPUTS: dict with common cells, r, r^2, variance ratio and the rms difference.
# KEYWORDS: map_correlation, variance, invariance
def map_agreement(map_a, map_b):
    ok = np.isfinite(map_a) & np.isfinite(map_b)
    if ok.sum() < 3:
        return {"common_cells": int(ok.sum()), "error": "too few common cells"}
    a, b = map_a[ok], map_b[ok]
    r = float(np.corrcoef(a, b)[0, 1])
    slope = float(np.polyfit(a, b, 1)[0])
    return {"common_cells": int(ok.sum()),
            "pearson_r": round(r, 4), "r2": round(r * r, 4),
            "slope_b_on_a": round(slope, 4),
            "var_ratio_b_over_a": round(float(b.var(ddof=1) / a.var(ddof=1)), 4),
            "rms_difference_px": round(float(np.sqrt(((b - a) ** 2).mean())), 4)}


# PURPOSE: Entry point.
# INPUTS: none.
# OUTPUTS: JSON written and a summary printed.
# KEYWORDS: main, invariance, verdict
def main():
    report = {"date": DATE, "criterion": {
        "instrument_field": "|u_ramp(RoMa) - u_ramp(LoFTR)| <= 2*sqrt(se_roma^2+se_loftr^2) "
                            "AND |u_ramp(low) - u_ramp(high)| <= 2*se within each matcher",
        "occupancy_field": "the same difference exceeds that bound",
        "fixed_before_fit": True},
        "census": census()}

    roma_stamps, ru, rv, rdu, rfr = load_dump(ROMA)
    loftr_stamps, lu, lv, ldu, lfr = load_dump(LOFTR)
    report["dumps"] = {
        "roma": {"file": os.path.relpath(ROMA, REPO), "frames": len(roma_stamps),
                 "matches": int(len(rdu)), "first": roma_stamps[0], "last": roma_stamps[-1],
                 "u_range": [round(float(ru.min()), 2), round(float(ru.max()), 2)]},
        "loftr": {"file": os.path.relpath(LOFTR, REPO), "frames": len(loftr_stamps),
                  "matches": int(len(ldu)), "first": loftr_stamps[0], "last": loftr_stamps[-1],
                  "u_range": [round(float(lu.min()), 2), round(float(lu.max()), 2)]},
    }
    common = sorted(set(roma_stamps) & set(loftr_stamps))
    report["frame_intersection"] = {"common_frames": len(common),
                                    "first": common[0] if common else None,
                                    "last": common[-1] if common else None}
    if len(common) < 10:
        report["blocker"] = "fewer than 10 common frames between the RoMa and LoFTR dumps"
        with open(OUT, "w") as handle:
            json.dump(report, handle, indent=1, sort_keys=True)
            handle.write("\n")
        print(f"BLOCKED: only {len(common)} common frames")
        return 1

    stamp_index = {stamp: i for i, stamp in enumerate(common)}
    n_common = len(common)
    r_frame_map = np.array([stamp_index.get(s, -1) for s in roma_stamps])
    l_frame_map = np.array([stamp_index.get(s, -1) for s in loftr_stamps])
    r_new = r_frame_map[rfr]
    l_new = l_frame_map[lfr]
    rmask, lmask = r_new >= 0, l_new >= 0
    ru, rv, rdu = ru[rmask], rv[rmask], rdu[rmask]
    rfr_new = r_new[rmask]
    lu, lv, ldu = lu[lmask], lv[lmask], ldu[lmask]
    lfr_new = l_new[lmask]

    roma_map, roma_counts = static_map(ru, rv, rdu)
    loftr_map, loftr_counts = static_map(lu, lv, ldu)
    report["raw"] = {
        "frames": n_common,
        "roma": {"matches": int(len(rdu)), "fit": fit_field(roma_map),
                 "cells_over_min": int((roma_counts >= MIN_CELL).sum())},
        "loftr": {"matches": int(len(ldu)), "fit": fit_field(loftr_map),
                  "cells_over_min": int((loftr_counts >= MIN_CELL).sum())},
        "map_agreement": map_agreement(roma_map, loftr_map),
        "quarter_fits": {"roma": quarter_fits(ru, rv, rdu, rfr_new, n_common),
                         "loftr": quarter_fits(lu, lv, ldu, lfr_new, n_common)},
    }

    common_cells = (roma_counts >= MIN_CELL) & (loftr_counts >= MIN_CELL)
    target = int(min(np.median(roma_counts[common_cells]), np.median(loftr_counts[common_cells])))
    rkeep = equalise_population(ru, rv, target)
    lkeep = equalise_population(lu, lv, target)
    roma_matched, _ = static_map(ru[rkeep], rv[rkeep], rdu[rkeep])
    loftr_matched, _ = static_map(lu[lkeep], lv[lkeep], ldu[lkeep])
    report["population_matched"] = {
        "target_matches_per_cell": target,
        "common_cells": int(common_cells.sum()),
        "roma": {"kept": int(rkeep.sum()), "fit": fit_field(roma_matched, common_cells)},
        "loftr": {"kept": int(lkeep.sum()), "fit": fit_field(loftr_matched, common_cells)},
        "map_agreement": map_agreement(roma_matched, loftr_matched),
    }

    labels, ref_heights = regime_labels(common)
    low = np.array([labels.get(s) == "low" for s in common])
    high = np.array([labels.get(s) == "high" for s in common])
    report["regimes"] = {"low_frames": int(low.sum()), "high_frames": int(high.sum()),
                         "unlabelled_frames": int(n_common - low.sum() - high.sum()),
                         "low_m": REGIME_LOW_M, "high_m": REGIME_HIGH_M}
    for name, mask_low, mask_high in (("roma", low, high), ("loftr", low, high)):
        entry = {}
        for regime, mask in (("low", mask_low), ("high", mask_high)):
            if name == "roma":
                sel = mask[np.clip(rfr_new, 0, n_common - 1)]
                entry[regime] = {"frames": int(mask.sum()),
                                 "fit": fit_field(static_map(ru[sel], rv[sel], rdu[sel])[0])}
            else:
                sel = mask[np.clip(lfr_new, 0, n_common - 1)]
                entry[regime] = {"frames": int(mask.sum()),
                                 "fit": fit_field(static_map(lu[sel], lv[sel], ldu[sel])[0])}
        report["regimes"][name] = entry

    def ramp(entry):
        return entry["coefficients"]["u_ramp"], entry["standard_errors"]["u_ramp"]

    r_raw, r_se = ramp(report["raw"]["roma"]["fit"])
    l_raw, l_se = ramp(report["raw"]["loftr"]["fit"])
    r_m, r_mse = ramp(report["population_matched"]["roma"]["fit"])
    l_m, l_mse = ramp(report["population_matched"]["loftr"]["fit"])
    r_lo, r_lo_se = ramp(report["regimes"]["roma"]["low"]["fit"])
    r_hi, r_hi_se = ramp(report["regimes"]["roma"]["high"]["fit"])
    l_lo, l_lo_se = ramp(report["regimes"]["loftr"]["low"]["fit"])
    l_hi, l_hi_se = ramp(report["regimes"]["loftr"]["high"]["fit"])
    bound_raw = 2 * float(np.hypot(r_se, l_se))
    bound_matched = 2 * float(np.hypot(r_mse, l_mse))
    roma_regime_moves = abs(r_lo - r_hi) > 2 * float(np.hypot(r_lo_se, r_hi_se))
    loftr_regime_moves = abs(l_lo - l_hi) > 2 * float(np.hypot(l_lo_se, l_hi_se))
    matcher_moves_raw = abs(r_raw - l_raw) > bound_raw
    matcher_moves_matched = abs(r_m - l_m) > bound_matched
    instrument = (not matcher_moves_raw) and (not matcher_moves_matched) \
                 and not roma_regime_moves and not loftr_regime_moves
    report["verdict"] = {
        "u_ramp_raw": {"roma": [r_raw, r_se], "loftr": [l_raw, l_se], "bound": bound_raw,
                       "difference": abs(r_raw - l_raw), "moves": bool(matcher_moves_raw)},
        "u_ramp_population_matched": {"roma": [r_m, r_mse], "loftr": [l_m, l_mse],
                                      "bound": bound_matched, "difference": abs(r_m - l_m),
                                      "moves": bool(matcher_moves_matched)},
        "u_ramp_regimes": {"roma": {"low": [r_lo, r_lo_se], "high": [r_hi, r_hi_se],
                                    "moves": bool(roma_regime_moves)},
                           "loftr": {"low": [l_lo, l_lo_se], "high": [l_hi, l_hi_se],
                                     "moves": bool(loftr_regime_moves)}},
        "classification": "instrument field" if instrument else "occupancy / matcher-prior field",
        "invariant_to_matcher": not (matcher_moves_raw or matcher_moves_matched),
        "invariant_to_regime": not (roma_regime_moves or loftr_regime_moves),
    }
    with open(OUT, "w") as handle:
        json.dump(report, handle, indent=1, sort_keys=True, default=str)
        handle.write("\n")

    print(f"census: {len(report['census'])} dumps")
    print(f"frames: roma={len(roma_stamps)} loftr={len(loftr_stamps)} common={n_common} "
          f"({common[0]} .. {common[-1]})")
    print(f"raw matches: roma={len(rdu)} loftr={len(ldu)} | cells>=50: "
          f"{report['raw']['roma']['cells_over_min']}/{report['raw']['loftr']['cells_over_min']}")
    for tag, r_entry, l_entry in (("raw", report["raw"]["roma"]["fit"], report["raw"]["loftr"]["fit"]),
                                  ("matched", report["population_matched"]["roma"]["fit"],
                                   report["population_matched"]["loftr"]["fit"])):
        print(f"{tag:>7}: u_ramp roma={r_entry['coefficients']['u_ramp']:.4f}"
              f"+-{r_entry['standard_errors']['u_ramp']:.4f} (R2={r_entry['r2']})"
              f" loftr={l_entry['coefficients']['u_ramp']:.4f}"
              f"+-{l_entry['standard_errors']['u_ramp']:.4f} (R2={l_entry['r2']})")
    print(f"map agreement raw: r={report['raw']['map_agreement']['pearson_r']} "
          f"r2={report['raw']['map_agreement']['r2']} common="
          f"{report['raw']['map_agreement']['common_cells']}")
    print(f"regimes: low={int(low.sum())} high={int(high.sum())} unlabelled="
          f"{report['regimes']['unlabelled_frames']}")
    print(f"verdict: {report['verdict']['classification']} "
          f"(matcher invariant={report['verdict']['invariant_to_matcher']}, "
          f"regime invariant={report['verdict']['invariant_to_regime']})")
    print(f"json: {os.path.relpath(OUT, REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
