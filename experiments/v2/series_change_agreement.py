# PURPOSE: Ask whether the two per-frame rows agree on the FACT of change rather than on the
#          magnitude: a declared change rule for each row, the changed/unchanged 2x2 table, Cohen's
#          kappa with the chance correction, the direction agreement on the steps where both rows
#          changed, a check that the agreement is not made by the discreteness of a row, and a
#          day-pair null that repeats the same statistic on mixed days.
#          The published within-day relation is Pearson on levels and is negative; agreement on
#          whether something moved at all is a different statistic and was never measured.
# INPUTS: experiments/v2/series_23days.json (per-frame H_m, sigma_m, t, n), the DOL-2 logs through
#         cbh.sources.ceilometer (the same reader and the same selection as
#         experiments/v2/series_correlation.py: cloudy flag n >= 300 and 300-10000 m, reference
#         10-3000 m, nearest slot within +-7.5 s), the DOL-2 manual accuracy quoted in
#         docs/data/ceilometer-gt-audit.md.
# OUTPUTS: experiments/v2/series_change_agreement.json (deterministic), tables on stdout.
# KEYWORDS: change_agreement, cohens_kappa, chance_correction, direction_agreement, discreteness,
#           day_pair_null
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "src"))

import series_correlation as sc  # noqa: E402  the same loader, grid, tolerance and day filter

SERIES = REPO / "experiments" / "v2" / "series_23days.json"
OUT = REPO / "experiments" / "v2" / "series_change_agreement.json"
SCILO = sc.SCILO

# Declared before looking at the result.
STEP_S = 60                     # the primary step: one frame cadence
STEP_TOL_FRAC = 0.2             # a partner inside +-20 % of the step; at 60 s that is +-12 s, the
                                # window already declared for the change feature of observability_cells.json
STEP_SCAN_S = (60, 300, 900)    # the horizon scan: does agreement appear at a longer step?
FIXED_M = 186.0                 # the physical 60 s limit already declared for M4 in this document:
                                # v_vert 1 m/s + wind 10 m/s * tan(beta) 0.21 -> 3.1 m/s -> 186 m in 60 s
SIGMA_MULT = 2.0                # |delta| > 2 * sqrt(s1^2 + s2^2): two independent readings
REF_LEVEL_M = 7.5               # DOL-2 manual: "Разрешающая способность 7.5 м"
STEREO_MULT = (1.0, 2.0, 3.0)   # sensitivity grid for the stereo band
REF_MULT = (0.5, 1.0, 2.0)      # sensitivity grid for the reference band (x the sum of tolerances)
DIRECTION_CI_Z = 1.96           # normal approximation for the direction share only
MIN_STEPS = sc.MIN_PAIRS        # a day needs 30 steps to enter the observed table
NULL_MIN_STEPS = 8              # a mixed day pair needs 8 steps: a kappa is defined from 8 labels and
                                # a short null pair widens the null rather than narrowing it


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def r1(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


def ref_sigma(h):
    """The DOL-2 manual's stated absolute error of one VNGO reading, metres.

    docs/data/ceilometer-gt-audit.md, section 1, verbatim: +-10 m for 10-100 m,
    +-(5.0 + 0.05 H) for 100-3000 m.
    """
    h = np.asarray(h, float)
    return np.where(h < 100.0, 10.0, 5.0 + 0.05 * h)


def kappa(changed_a, changed_b):
    """Cohen's kappa of two boolean change labels, with the chance agreement spelled out."""
    a = np.asarray(changed_a, bool)
    b = np.asarray(changed_b, bool)
    n = int(len(a))
    if n == 0:
        return {"n": 0, "cells": {}, "share": {}, "a_changed_share": None, "b_changed_share": None,
                "observed_agreement": None, "chance_agreement": None, "kappa": None}
    cells = {"both_changed": int((a & b).sum()), "only_a": int((a & ~b).sum()),
             "only_b": int((~a & b).sum()), "neither": int((~a & ~b).sum())}
    po = (cells["both_changed"] + cells["neither"]) / n
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1.0 - pa) * (1.0 - pb)
    k = None if pe >= 1.0 else (po - pe) / (1.0 - pe)
    return {"n": n, "cells": cells, "share": {key: r4(v / n) for key, v in cells.items()},
            "a_changed_share": r4(pa), "b_changed_share": r4(pb),
            "observed_agreement": r4(po), "chance_agreement": r4(pe), "kappa": r4(k)}


def spearman(a, b):
    """Rank correlation, no scipy: average ranks for ties."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return None
    ra, rb = rankdata(a), rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return r4(float((ra * rb).sum() / den)) if den > 0 else None


def rankdata(x):
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    ranks[order] = np.arange(1, len(x) + 1, dtype=float)
    for value in np.unique(x):
        m = x == value
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return ranks


def paired_frames(data, per_day):
    total = 0
    for day in per_day:
        j, _ = sc.nearest(data[day].ts, data[day].midnight + data[day].tod)
        total += int((j >= 0).sum())
    return total


def wilson(k, n, z=DIRECTION_CI_Z):
    if n == 0:
        return None, None
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return r1(c - half), r1(c + half)


def load_days():
    """The selection of series_correlation.py: same cloud flag, same reference gate, same grid."""
    from cbh.sources.ceilometer import parse_ceilometer_log

    frames = json.loads(SERIES.read_text())["frames"]
    days = sorted({f["day"] for f in frames})
    data, keep = {}, {}
    for day in days:
        rows = [f for f in frames if f["day"] == day]
        with_h = [f for f in rows if f.get("t") is not None and f.get("H_m") is not None]
        cloud = [f for f in with_h if f["n"] >= sc.MIN_MATCHES and sc.H_MIN <= f["H_m"] <= sc.H_MAX]
        ref = parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt"))
        ref_ts = np.array([s.time.timestamp() for s in ref], float)
        ref_h = np.array([s.lowest for s in ref], float)
        good = (ref_h >= sc.REF_MIN) & (ref_h <= sc.REF_MAX)
        data[day] = sc.Day(day, cloud, ref_ts[good], ref_h[good])
        keep[day] = cloud
    return data, keep


def steps(di, dj, sig, mult_st, mult_ref, step=STEP_S, fixed_m=None):
    """The steps of length `step` of day i's stereo against day j's reference, on the day i grid.

    The reference value of a frame is the nearest slot inside +-7.5 s, exactly as pair(di, dj, 0);
    a frame with no such slot is dropped, so the step list is the paired list.
    """
    if len(di.tod) == 0 or len(dj.ts) == 0 or len(sig) != len(di.tod):
        return None
    j, _ = sc.nearest(dj.ts, dj.midnight + di.tod)
    ok = j >= 0
    if ok.sum() < 2:
        return None
    t, h, s, r = di.t[ok], di.h[ok], sig[ok], dj.rh[j[ok]]
    dt = np.diff(t)
    tol = STEP_TOL_FRAC * step
    m = (dt >= step - tol) & (dt <= step + tol)
    if not m.any():
        return None
    i0 = np.nonzero(m)[0]
    s1, s2 = s[i0], s[i0 + 1]
    r_1, r_2 = r[i0], r[i0 + 1]
    dh = h[i0 + 1] - h[i0]
    dr = r_2 - r_1
    band = ref_sigma(r_1) + ref_sigma(r_2)
    band_st = mult_st * np.sqrt(s1 ** 2 + s2 ** 2)
    if fixed_m is not None:
        band = band_st = np.full(len(dh), float(fixed_m))
    st = np.abs(dh) > band_st
    rf = np.abs(dr) > (fixed_m if fixed_m is not None else mult_ref * band)
    return {"t": t[i0], "dt": dt[i0], "h": h[i0], "dh": dh, "sigma": s1, "sigma2": s2,
            "r": r_1, "dr": dr, "band": band, "band_st": band_st, "st": st, "rf": rf,
            "n": int(m.sum()), "i0": i0, "ok_index": np.nonzero(ok)[0]}


def sigmas(cloud):
    return np.array([f.get("sigma_m") if f.get("sigma_m") is not None else np.nan
                     for f in cloud], float)


def direction(dh, dr, st, rf):
    """Share of the steps where both rows changed and the two changes point the same way."""
    both = st & rf
    n = int(both.sum())
    if n == 0:
        return {"n": 0}
    same = int((np.sign(dh[both]) == np.sign(dr[both])).sum())
    up_up = int(((dh[both] > 0) & (dr[both] > 0)).sum())
    down_down = int(((dh[both] < 0) & (dr[both] < 0)).sum())
    lo, hi = wilson(same, n)
    return {"n": n, "same_share": r4(same / n), "same_share_ci95": [lo, hi],
            "same_share_chance": 0.5, "both_up": r4(up_up / n), "both_down": r4(down_down / n),
            "up_up": up_up, "down_down": down_down, "same": same}


def main() -> int:
    series = json.loads(SERIES.read_text())
    data, keep = load_days()
    days = [d for d in data if len(data[d].tod)]

    # ---- the step list per day, with the declared primary rule ---------------------
    per_day, missing_sigma = {}, 0
    for day in days:
        sig = sigmas(keep[day])
        ok = np.isfinite(sig)
        if not ok.all():
            missing_sigma += int((~ok).sum())
            keep[day] = [f for f, k in zip(keep[day], ok) if k]
            data[day] = sc.Day(day, keep[day], data[day].ts, data[day].rh)
            sig = sig[ok]
        s = steps(data[day], data[day], sig, SIGMA_MULT, 1.0)
        if s is not None and s["n"] >= MIN_STEPS:
            per_day[day] = s

    def pool(source=None):
        src = per_day if source is None else source
        out = {}
        for k in ("dh", "dr", "st", "rf", "sigma", "h", "r", "dt", "t", "band", "band_st"):
            parts = [v[k] for v in src.values()]
            out[k] = np.concatenate(parts) if parts else np.zeros(0)
        out["n"] = int(len(out["dh"]))
        return out

    rows = pool()
    table = kappa(rows["st"], rows["rf"])

    report = {"declared": {
        "question": "do the stereo height row and the DOL-2 reference row agree on WHETHER a change "
                    "happened over a 60 s step, beyond the agreement expected by chance?",
        "unit": f"a step: two consecutive cloudy frames of the same day {STEP_S} +- "
                f"{STEP_TOL_FRAC:.0%} apart ({STEP_S} +- {STEP_TOL_FRAC * STEP_S:.0f} s, the partner "
                "window already declared for the change feature of observability_cells.json); the "
                "steps of one day overlap, so neighbouring steps share a frame",
        "step_scan": {"steps_s": list(STEP_SCAN_S),
                      "why": "the eye reads the daily plot at tens of minutes; if the change fact "
                             "agrees there and not at one cadence, the horizon is part of the answer. "
                             "All horizons are reported, the primary one is the declared 60 s"},
        "stereo_change": {
            "rule": "|dH| > 2 * sqrt(s1^2 + s2^2)",
            "s": "sigma_m, the fit's own 1-sigma of that frame, reported with every fitted height",
            "why": "two independent fits differ with the sum of their variances; 2 sigma of the "
                   "difference is the band beyond which a move is not the fit's own scatter. The band "
                   "is per step, so a badly determined fit cannot be called a change by the rule "
                   "itself"},
        "reference_change": {
            "rule": "|dh_ref| > d1 + d2",
            "d": "the DOL-2 manual's stated absolute error of one reading: +-10 m for 10-100 m, "
                 "+-(5.0 + 0.05 H) for 100-3000 m (docs/data/ceilometer-gt-audit.md, section 1)",
            "why": "the two readings can each be off by up to their stated limit, so their difference "
                   "can be off by the sum: a change is called only when it exceeds the worst case the "
                   "instrument can produce. It is the same intent as the stereo band (beyond the "
                   "reading's own error) with the error the manual states: a tolerance there, a "
                   "1-sigma here. Neither band is shared between the rows and neither was chosen from "
                   "the grid below"},
        "kappa": "Cohen's kappa of the two change labels: (observed - chance) / (1 - chance), chance = "
                 "p_a*p_b + (1-p_a)*(1-p_b) on the 2x2 table",
        "direction": "sign(dH) == sign(dh_ref) on the steps where BOTH rows changed; 0.5 is chance",
        "discreteness": "a row can manufacture agreement only if its 'unchanged' label comes from "
                        "sitting on a discrete level; the level width of the stereo row is declared as "
                        "one sigma of its own fit, the finest width at which two readings are still the "
                        "same level",
        "null": "ordered day pairs i != j: stereo of day i against the reference of day j at the same "
                "clock time, same +-7.5 s slot rule, same 60 s step rule, same kappa",
        "null_min_steps": MIN_STEPS,
        "sensitivity": {"stereo_mult": list(STEREO_MULT), "ref_mult": list(REF_MULT),
                        "ref_note": "multiplies the sum d1 + d2",
                        "why": "the primary band is 2 sigma and 1 x the sum; the grid shows whether "
                               "the verdict is a property of the data or of the threshold"},
        "selection": "identical to series_correlation.py: n >= 300 matches and 300-10000 m for stereo, "
                     "the ceilometer reader with the 9999/Q sentinel and 10-3000 m for the reference, "
                     "nearest slot within +-7.5 s, day with >= 30 pairs",
    }, "counts": {"days": len(days), "days_in_steps": len(per_day), "steps": rows["n"],
                  "fitted_frames_without_sigma": missing_sigma,
                  "frames_total": len(series["frames"]),
                  "cloudy_frames_in_days": int(sum(len(data[d].tod) for d in per_day)),
                  "paired_frames": paired_frames(data, per_day)}, "per_day": {}}

    for day in per_day:
        v = per_day[day]
        t = kappa(v["st"], v["rf"])
        report["per_day"][day] = {
            "steps": v["n"], "filtered_pairs": int(len(data[day].tod)),
            "stereo_changed_share": t["a_changed_share"], "ref_changed_share": t["b_changed_share"],
            "observed_agreement": t["observed_agreement"], "chance_agreement": t["chance_agreement"],
            "kappa": t["kappa"], "direction": direction(v["dh"], v["dr"], v["st"], v["rf"])}
    table["conditional"] = {
        "ref_changed_when_stereo_changed": r4(rows["rf"][rows["st"]].mean()) if rows["st"].any() else None,
        "ref_changed_when_stereo_still": r4(rows["rf"][~rows["st"]].mean()) if (~rows["st"]).any() else None,
        "stereo_changed_when_ref_changed": r4(rows["st"][rows["rf"]].mean()) if rows["rf"].any() else None,
        "stereo_changed_when_ref_still": r4(rows["st"][~rows["rf"]].mean()) if (~rows["rf"]).any() else None,
        "ref_band_median_m": r4(np.median(rows["band"])),
        "stereo_band_median_m": r4(np.median(rows["band_st"])),
    }
    table["magnitude_correlation"] = {
        "spearman_abs_steps": spearman(np.abs(rows["dh"]), np.abs(rows["dr"])),
        "note": "threshold-free: do the two rows move by comparable amounts on the same step? ranks only"}
    report["crosstab"] = table
    report["direction"] = direction(rows["dh"], rows["dr"], rows["st"], rows["rf"])

    # ---- is the agreement made by a discrete row? ---------------------------------
    sigma_med = float(np.median(rows["sigma"]))
    level = np.floor(rows["h"] / sigma_med).astype(int)
    same_level = level == np.floor((rows["h"] + rows["dh"]) / sigma_med).astype(int)
    ref_below_res = np.abs(rows["dr"]) < REF_LEVEL_M
    jump_sel = ~same_level
    disc = {
        "stereo_row": {
            "sigma_median_m": r4(sigma_med), "level_width_m": r4(sigma_med),
            "distinct_heights": int(len(np.unique(rows["h"]))), "steps": rows["n"],
            "exact_repeats": int((rows["dh"] == 0).sum()),
            "share_exact_repeats": r4((rows["dh"] == 0).mean()),
            "fitted_frames": int(len([f for f in series["frames"] if f.get("H_m") is not None])),
            "distinct_heights_all_fitted":
                int(len(np.unique([f["H_m"] for f in series["frames"] if f.get("H_m") is not None]))),
            "median_abs_step_m": r4(np.median(np.abs(rows["dh"]))),
        },
        "same_level_steps": {
            "rule": "floor(H/level_width) equal at both ends of the step",
            "n": int(same_level.sum()), "share": r4(same_level.mean()),
            "stereo_changed": int(rows["st"][same_level].sum()),
            "stereo_changed_share": r4(rows["st"][same_level].mean()) if same_level.any() else None,
            "ref_changed": int(rows["rf"][same_level].sum()),
            "ref_changed_share": r4(rows["rf"][same_level].mean()) if same_level.any() else None,
            "crosstab": kappa(rows["st"][same_level], rows["rf"][same_level]),
            "not_informative_because": "the subset is nearly single-category: one median level "
                                       "(66.9 m) is narrower than the step's own 2-sigma band on "
                                       "almost every step, so the stereo label rests on a handful of "
                                       "changes and chance agreement swallows the rest"},
        "level_jump_steps": {
            "n": int(jump_sel.sum()), "share": r4(jump_sel.mean()),
            "stereo_changed_share": r4(rows["st"][jump_sel].mean()) if jump_sel.any() else None,
            "ref_changed_share": r4(rows["rf"][jump_sel].mean()) if jump_sel.any() else None,
            "crosstab": kappa(rows["st"][jump_sel], rows["rf"][jump_sel]),
            "direction": direction(rows["dh"][jump_sel], rows["dr"][jump_sel],
                                   rows["st"][jump_sel], rows["rf"][jump_sel])},
        "reference_row": {
            "resolution_m": REF_LEVEL_M,
            "source": "DOL-2 manual: Разрешающая способность 7.5 м",
            "below_resolution_steps": int(ref_below_res.sum()),
            "share_below_resolution": r4(ref_below_res.mean()),
            "stereo_changed_share_there":
                r4(rows["st"][ref_below_res].mean()) if ref_below_res.any() else None,
            "stereo_changed_share_overall": r4(rows["st"].mean()),
            "kappa": None,
            "kappa_undefined_because": "the reference label has a single category on this subset by "
                                       "construction"},
    }
    report["discreteness"] = disc

    # ---- the estimator itself: a control that must reproduce a known kappa --------
    rng = np.random.default_rng(20261126)
    a = rows["st"]
    flip = rng.random(len(a)) < 0.10
    shuffled = rng.permutation(a)
    report["control"] = {
        "seed": 20261126,
        "kappa_same_row": kappa(a, a)["kappa"],
        "kappa_10pct_flipped": kappa(a, a ^ flip)["kappa"],
        "kappa_shuffled_same_marginals": kappa(a, shuffled)["kappa"],
        "observed_same_row": kappa(a, a)["observed_agreement"],
        "observed_10pct_flipped": kappa(a, a ^ flip)["observed_agreement"],
        "observed_shuffled": kappa(a, shuffled)["observed_agreement"],
        "why": "the estimator returns 1 for the same labels, about 0.8 with one label in ten broken "
               "and about 0 for the same labels shuffled; observed 0.015 therefore means what it says",
    }

    # ---- the horizon scan: does the change fact agree at a longer step? ------------
    scan = {}
    for step in STEP_SCAN_S:
        sel = {}
        for day in per_day:
            s = steps(data[day], data[day], sigmas(keep[day]), SIGMA_MULT, 1.0, step)
            if s is not None and s["n"] >= 1:
                sel[day] = s
        if not sel:
            continue
        r = pool(sel)
        t = kappa(r["st"], r["rf"])
        scan[str(step)] = {"steps": t["n"], "cells": t["cells"], "share": t["share"],
                           "stereo_changed_share": t["a_changed_share"],
                           "ref_changed_share": t["b_changed_share"],
                           "observed_agreement": t["observed_agreement"],
                           "chance_agreement": t["chance_agreement"], "kappa": t["kappa"],
                           "direction": direction(r["dh"], r["dr"], r["st"], r["rf"])}
    report["step_scan"] = scan

    # ---- the day-pair null, repeated at every horizon ------------------------------
    def null_summary(step, pooled_kappa):
        null_rows, mixed = [], []
        for di_day in per_day:
            sig = sigmas(keep[di_day])
            for dj_day in days:
                if dj_day == di_day:
                    continue
                s = steps(data[di_day], data[dj_day], sig, SIGMA_MULT, 1.0, step)
                if s is None or s["n"] < NULL_MIN_STEPS:
                    continue
                mixed.append(s)
                t = kappa(s["st"], s["rf"])
                null_rows.append({"stereo": di_day, "reference": dj_day, "steps": s["n"],
                                  "kappa": t["kappa"], "observed_agreement": t["observed_agreement"],
                                  "chance_agreement": t["chance_agreement"],
                                  "stereo_changed_share": t["a_changed_share"],
                                  "ref_changed_share": t["b_changed_share"]})
        null_k = np.array([x["kappa"] for x in null_rows if x["kappa"] is not None], float)
        if not len(null_k):
            return {"step_s": step, "pairs": len(null_rows), "pairs_with_kappa": 0}
        obs = []
        for day in per_day:
            s = steps(data[day], data[day], sigmas(keep[day]), SIGMA_MULT, 1.0, step)
            if s is not None and s["n"] >= MIN_STEPS:
                obs.append(kappa(s["st"], s["rf"])["kappa"])
        obs = np.array([k for k in obs if k is not None], float)
        q = {f"q{int(p):02d}": r4(np.percentile(null_k, p)) for p in (5, 25, 50, 75, 95)}
        null_p95 = float(np.percentile(null_k, 95))
        pooled_null = kappa(np.concatenate([s["st"] for s in mixed]),
                            np.concatenate([s["rf"] for s in mixed])) if mixed else None
        return {"step_s": step, "pairs": len(null_rows), "pairs_with_kappa": int(len(null_k)),
                "pooled_null_kappa": pooled_null["kappa"] if pooled_null else None,
                "pooled_null_steps": pooled_null["n"] if pooled_null else 0,
                "pooled_null_observed_agreement": pooled_null["observed_agreement"]
                if pooled_null else None,
                "kappa_quantiles": q, "null_p95": r4(null_p95),
                "kappa_min": r4(null_k.min()), "kappa_max": r4(null_k.max()),
                "observed_pooled_kappa": pooled_kappa,
                "observed_pooled_percentile_in_null":
                    r4(float((null_k < pooled_kappa).mean())) if pooled_kappa is not None else None,
                "above_null_p95_pooled": bool(pooled_kappa is not None and pooled_kappa > null_p95),
                "per_day_kappa_median": r4(np.median(obs)) if len(obs) else None,
                "per_day_above_null_p95": int((obs > null_p95).sum()),
                "per_day_n": int(len(obs))}

    def null_with_observed(step):
        pooled_kappa = scan[str(step)]["kappa"] if str(step) in scan else table["kappa"]
        return null_summary(step, pooled_kappa)

    report["day_null"] = null_with_observed(STEP_S)
    report["day_null"]["min_steps"] = NULL_MIN_STEPS
    report["day_null"]["note"] = (
        "a null kappa mixes the stereo of one day with the reference of another, so it keeps the "
        "day's own autocorrelation and both rows' own change shares; the pairs are not independent "
        "(they share days), so this is a count of days, not a p-value")
    report["day_null_by_step"] = {str(step): null_with_observed(step) for step in STEP_SCAN_S}

    # ---- threshold sensitivity -----------------------------------------------------
    sens = {}
    for ms in STEREO_MULT:
        for mr in REF_MULT:
            st_list, rf_list = [], []
            for day in per_day:
                s = steps(data[day], data[day], sigmas(keep[day]), ms, mr)
                st_list.append(s["st"])
                rf_list.append(s["rf"])
            t = kappa(np.concatenate(st_list), np.concatenate(rf_list))
            sens[f"stereo_{ms:g}sigma_ref_{mr:g}x"] = {
                "kappa": t["kappa"], "observed_agreement": t["observed_agreement"],
                "chance_agreement": t["chance_agreement"],
                "stereo_changed_share": t["a_changed_share"],
                "ref_changed_share": t["b_changed_share"], "n": t["n"]}
    report["sensitivity"] = sens

    # ---- the same table under the physical 186 m limit already declared for M4 ------
    fixed = {}
    for step in STEP_SCAN_S:
        sel = {}
        for day in per_day:
            s = steps(data[day], data[day], sigmas(keep[day]), SIGMA_MULT, 1.0, step, fixed_m=FIXED_M)
            if s is not None and s["n"] >= 1:
                sel[day] = s
        if not sel:
            continue
        r = pool(sel)
        t = kappa(r["st"], r["rf"])
        fixed[str(step)] = {"rule": f"|delta| > {FIXED_M:g} m on both rows", "steps": t["n"],
                            "cells": t["cells"], "share": t["share"],
                            "stereo_changed_share": t["a_changed_share"],
                            "ref_changed_share": t["b_changed_share"],
                            "observed_agreement": t["observed_agreement"],
                            "chance_agreement": t["chance_agreement"], "kappa": t["kappa"],
                            "direction": direction(r["dh"], r["dr"], r["st"], r["rf"]),
                            "magnitude_correlation":
                                {"spearman_abs_steps": spearman(np.abs(r["dh"]), np.abs(r["dr"]))}}
    report["fixed_limit_rule"] = {
        "threshold_m": FIXED_M,
        "why": "the 60 s limit derived for M4 in this document from vertical velocity and wind "
               "advection over the measured base slope (docs/research/eval-23days.md, M4): a cloud "
               "base cannot move further than that in one step. It was published before this "
               "analysis, applies to both rows unchanged and is not fitted to any table here",
        "by_step": fixed,
    }

    # ---- verdict -------------------------------------------------------------------
    d = report["direction"]
    ks = [v["kappa"] for v in sens.values() if v["kappa"] is not None]
    null_p95 = report["day_null"].get("null_p95")
    report["verdict"] = {
        "agreement_beyond_chance": bool(table["kappa"] is not None and table["kappa"] > 0
                                       and null_p95 is not None and table["kappa"] > null_p95),
        "kappa": table["kappa"], "observed_agreement": table["observed_agreement"],
        "chance_agreement": table["chance_agreement"],
        "cells": table["cells"], "shares": table["share"],
        "stereo_changed_share": table["a_changed_share"],
        "ref_changed_share": table["b_changed_share"],
        "direction_same_share": d.get("same_share"), "direction_n": d.get("n"),
        "days_above_null_p95": report["day_null"]["per_day_above_null_p95"],
        "days": report["day_null"]["per_day_n"], "null_p95": r4(null_p95),
        "pooled_percentile": report["day_null"]["observed_pooled_percentile_in_null"],
        "discreteness_kappa_level_jump": disc["level_jump_steps"]["crosstab"]["kappa"],
        "sensitivity_kappa_range": [r4(min(ks)), r4(max(ks))] if ks else None,
        "by_step": {step: {"steps": scan[step]["steps"], "kappa": scan[step]["kappa"],
                           "null_p95": report["day_null_by_step"][step].get("null_p95"),
                           "percentile": report["day_null_by_step"][step]
                           .get("observed_pooled_percentile_in_null"),
                           "direction_same_share": scan[step]["direction"].get("same_share"),
                           "direction_n": scan[step]["direction"].get("n")}
                    for step in scan},
        "reading": "kappa above the chance agreement, and above the cross-day null spread, means the two "
                   "rows agree on WHEN something changed, whatever they do with the magnitude; the sign "
                   "of the level relation (Pearson, negative) is a separate question",
    }

    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")

    # ---- stdout --------------------------------------------------------------------
    print("counts:", json.dumps(report["counts"]))
    print("crosstab:", json.dumps(table))
    print("direction:", json.dumps(d))
    print("control:", json.dumps(report["control"]))
    print("discreteness: stereo", json.dumps(disc["stereo_row"]))
    print("  same level:", json.dumps({k: disc["same_level_steps"][k] for k in
                                       ("n", "share", "stereo_changed", "ref_changed",
                                        "stereo_changed_share", "ref_changed_share")}),
          "kappa", disc["same_level_steps"]["crosstab"]["kappa"])
    print("  level jump:", json.dumps({"n": disc["level_jump_steps"]["n"],
                                       "stereo_changed_share":
                                           disc["level_jump_steps"]["stereo_changed_share"],
                                       "kappa": disc["level_jump_steps"]["crosstab"]["kappa"],
                                       "observed": disc["level_jump_steps"]["crosstab"]["observed_agreement"],
                                       "chance": disc["level_jump_steps"]["crosstab"]["chance_agreement"]}))
    print("  reference below 7.5 m:", json.dumps({k: disc["reference_row"][k] for k in
                                                  ("below_resolution_steps", "share_below_resolution",
                                                   "stereo_changed_share_there",
                                                   "stereo_changed_share_overall")}))
    print("day_null 60 s:", json.dumps(report["day_null"]))
    for step in STEP_SCAN_S:
        print("day_null", step, "s:", json.dumps(report["day_null_by_step"][str(step)]))
    print("conditional:", json.dumps(table["conditional"]))
    print("magnitude:", json.dumps(table["magnitude_correlation"]))
    for step, v in fixed.items():
        print("fixed186", step, "s", json.dumps({k: v[k] for k in
                                                  ("steps", "stereo_changed_share",
                                                   "ref_changed_share", "observed_agreement",
                                                   "chance_agreement", "kappa")}),
              "dir", json.dumps(v["direction"]))
    for step, v in scan.items():
        print("scan", step, "s", json.dumps({k: v[k] for k in
                                             ("steps", "stereo_changed_share", "ref_changed_share",
                                              "observed_agreement", "chance_agreement", "kappa")}),
              "dir", json.dumps(v["direction"]))
    for key, v in sens.items():
        print("sens", key, json.dumps(v))
    for day, v in report["per_day"].items():
        print(f"DAY {day} steps={v['steps']:3d} st={v['stereo_changed_share']:+.3f} "
              f"ref={v['ref_changed_share']:+.3f} po={v['observed_agreement']:+.3f} "
              f"pe={v['chance_agreement']:+.3f} k={v['kappa']} "
              f"dir={v['direction'].get('same_share')} (n={v['direction'].get('n')})")
    print("verdict:", json.dumps(report["verdict"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
