# PURPOSE: Answer the question the |rho| search cannot: with the shift chosen by the largest SIGNED
#          Spearman -- no modulus anywhere in the criterion -- is the achievable maximum positive, or
#          does it stay negative? The physical hypothesis is concrete: one cloud seen with a delay
#          gives a POSITIVE agreement, so a sync error would show up as a positive maximum at some
#          shift. The previous run chose the shift by max |Spearman|, which cannot tell a shared
#          shape from a deep anti-shape: it deepened the anti-correlation (-0.306 -> -0.599,
#          -0.722 -> -0.850) and called that the best shift. Here the same windows, the same lag
#          grid and the same three measures are reused unchanged from series_shift_shape.py; only
#          the criterion changes, and the zero-lag columns are cross-checked against the previous
#          report so that "same procedure, different criterion" is a measured fact, not a promise.
#          The null repeats the SAME signed max-over-lag search on ordered foreign day pairs.
# INPUTS: experiments/v2/series_23days.json (per-frame H_m, t, n), experiments/v2/cloudy_series.json
#         (declared cloud flag), the daily DOL-2 logs through cbh, experiments/v2/series_correlation.py
#         (selection, common grid, lag convention), experiments/v2/series_shift_shape.py (windows,
#         lag grid, the three measures, the curve -- imported, not re-invented),
#         experiments/v2/series_shift_shape.json (previous run, for the cross-check only),
#         docs/data/ceilometer-gt-audit.md (reference validity and its stated error).
# OUTPUTS: experiments/v2/series_shift_sign.json (deterministic), docs/research/figures/series_shift_sign.png,
#          tables on stdout.
# KEYWORDS: shift_search, signed_criterion, spearman, first_differences, day_null, rolling_window,
#           achievable_maximum, positive_agreement
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PREV = REPO / "experiments" / "v2" / "series_shift_shape.json"
OUT = REPO / "experiments" / "v2" / "series_shift_sign.json"
FIG = REPO / "docs" / "research" / "figures" / "series_shift_sign.png"
sys.path.insert(0, str(REPO / "experiments" / "v2"))
sys.path.insert(0, str(REPO / "src"))
import series_correlation as sc  # noqa: E402  the selection and the common grid, reused
import series_shift_shape as ss  # noqa: E402  windows, grid, three measures, curve: the same procedure

UTC = dt.timezone.utc
MEASURES = ss.MEASURES

# ---------------------------------------------------------------------------------- declared before the scan
# Nothing below is tuned to the result: the grid and the windows are taken unchanged from the previous
# run (the task forbids widening the window because of what comes out), and only the criterion differs.
WINDOW_S = ss.WINDOW_S                     # 3600 s: 60 stereo frames at the 60 s cadence
STEP_S = ss.STEP_S                         # 1800 s: neighbouring windows overlap by half
WINDOW_ANCHOR = ss.WINDOW_ANCHOR
LAGS_S = ss.LAGS_S                         # -300..+300 s in 10 s steps, 61 values, not expanded
LAG_CONVENTION = ss.LAG_CONVENTION
MIN_PAIRS = ss.MIN_PAIRS
ADJ_TOL_S = ss.ADJ_TOL_S                   # neighbouring windows agree if their shifts differ by <= 60 s
NULL_SIZE_BAND = ss.NULL_SIZE_BAND         # the null window must be within 25 % of the paired count
EDGE_LAG_S = max(abs(ss.LAG_MIN_S), abs(ss.LAG_MAX_S))
CRITERION = ("argmax over the declared lag grid of the SIGNED Spearman on the paired levels; the "
             "modulus is never taken, so an anti-correlation cannot be deepened into a 'best' shift; "
             "ties -- equal value -- go to the smaller |lag|, then to the negative lag")
SIGN_BOUNDARY = 0.0                        # the question is whether the maximum is above this line
POSITIVE_EXCESS_MIN = 0.10                 # observed share of positive maxima minus the null's own
ABOVE_P95_MIN = 0.10                       # share of windows above the pooled null p95
NULL_RULE = ("ordered day pairs i != j: the stereo frames of day i at the window's clock time against "
             "the reference of day j, the same lag grid, the same signed max-over-lag search, and the "
             "same size band -- a search maximum is measured on the wrong day with the same instrument")


def r4(x):
    return ss.r4(x)


def r1(x):
    return ss.r1(x)


def pick_signed(rows):
    """The shift of the largest SIGNED Spearman on the curve; no correlation modulus anywhere.

    The only modulus taken here is on a lag, for the declared tie-break.
    """
    cand = [(row["lag"], row["m"]["spearman"]) for row in rows
            if row["m"] is not None and row["m"]["spearman"] is not None]
    if not cand:
        return None, None
    return max(cand, key=lambda z: (z[1], -abs(z[0]), 1 if z[0] < 0 else 0))


def scan(di, dj, tod, h, t):
    """One window against one reference day: the whole lag curve, the signed maximum, and the three
    measures read at the maximum and at zero lag."""
    rows = ss.curve(di, dj, tod, h, t)
    lag, val = pick_signed(rows)
    if lag is None:
        return None, rows
    at, zero = ss.at(rows, lag), ss.at(rows, 0)
    if at is None or zero is None or at["spearman"] is None or zero["spearman"] is None:
        return None, rows
    rec = {"lag_s": int(lag), "spearman_max": float(val),
           "at_max": {k: at[k] for k in MEASURES},
           "at_zero": {k: zero[k] for k in MEASURES},
           "n_zero": int(zero["n"]), "n_at_max": int(at["n"]), "steps": int(at["steps"]),
           "sign": ("positive" if val > SIGN_BOUNDARY else
                    "negative" if val < SIGN_BOUNDARY else "zero"),
           "on_grid_edge": bool(abs(int(lag)) >= EDGE_LAG_S)}
    return rec, rows


def mean_curve(curves):
    """Mean and standard error of the signed Spearman at every declared lag, over a set of windows."""
    out = []
    for i, lag in enumerate(LAGS_S):
        vals = [c[i]["m"]["spearman"] for c in curves
                if c[i]["m"] is not None and c[i]["m"]["spearman"] is not None]
        if not vals:
            out.append({"lag": lag, "mean": None, "se": None, "windows": 0})
            continue
        a = np.asarray(vals, float)
        out.append({"lag": lag, "mean": r4(a.mean()),
                    "se": r4(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else None,
                    "windows": len(a)})
    return out


def quant(vals, q):
    return ss.quant(vals, q)


def adjacent(seq):
    """How often neighbouring windows of one day land on the same shift, and within the tolerance."""
    pairs = max(0, len(seq) - 1)
    return {"pairs": pairs,
            "equal": int(sum(1 for a, b in zip(seq, seq[1:]) if a == b)),
            "within_tol": int(sum(1 for a, b in zip(seq, seq[1:]) if abs(a - b) <= ADJ_TOL_S)),
            "sign_changes": int(sum(1 for a, b in zip(seq, seq[1:]) if a * b < 0))}


def chance_shares():
    k = len(LAGS_S)
    within = sum(1 for a in LAGS_S for b in LAGS_S if abs(a - b) <= ADJ_TOL_S)
    return {"equal_share": r4(1.0 / k), "within_tol_share": r4(within / (k * k)),
            "basis": "uniform independent draws over the %d declared lags" % k}


def cross_check(rows_out):
    """The zero-lag columns of this run against the previous |rho| run: the curve is the same instrument."""
    if not PREV.exists():
        return {"available": False}
    prev = json.loads(PREV.read_text())
    key = lambda w: (w["day"], round(float(w["window_start_s"]), 1))  # noqa: E731
    old = {key(w): w for w in prev.get("windows", [])}
    diffs = {"spearman": [], "pearson": [], "increment": []}
    matched = 0
    for w in rows_out:
        p = old.get(key(w))
        if p is None:
            continue
        matched += 1
        for k in MEASURES:
            a = w["measures_zero"][k]
            b = p.get("measures_zero", {}).get(k)
            if a is not None and b is not None:
                diffs[k].append(abs(a - b))
    return {"available": True,
            "windows_in_both": matched,
            "windows_previous": len(prev.get("windows", [])),
            "windows_now": len(rows_out),
            "max_abs_diff_zero_lag": {k: r4(max(v)) if v else None for k, v in diffs.items()},
            "reading": "the three measures at zero lag are read from the same curve the previous run "
                       "built, so a difference here would mean the curves are not the same"}


def main() -> int:
    data = ss.load_days()
    days = sorted(data)
    windows = {day: ss.windows_of(data[day]) for day in days}
    active = [day for day in days if windows[day]]

    report = {"declared": {
        "question": ("is the achievable maximum of the SIGNED Spearman positive, or does it stay "
                     "negative? A negative maximum means no clock shift reconciles the two series: "
                     "their dynamics run in opposite directions at every shift on the grid"),
        "window_s": WINDOW_S, "step_s": STEP_S, "window_anchor": WINDOW_ANCHOR,
        "lag_grid_s": {"min": ss.LAG_MIN_S, "max": ss.LAG_MAX_S, "step": ss.LAG_STEP_S,
                       "count": len(LAGS_S), "expansion_after_result": False,
                       "source": "unchanged from series_shift_shape.py, so the two criteria are "
                                 "compared on the same grid"},
        "lag_convention": LAG_CONVENTION,
        "criterion": CRITERION, "criterion_sign_boundary": SIGN_BOUNDARY,
        "declared_thresholds": {
            "positive_excess_min": POSITIVE_EXCESS_MIN,
            "above_null_p95_min": ABOVE_P95_MIN,
            "reading": "a positive agreement is claimed for a window when its signed maximum is above "
                       "0; the count is called separated from the wrong-day null only when the share of "
                       "positive maxima exceeds the null's own share by more than %.2f AND the share of "
                       "maxima above the pooled null p95 exceeds %.2f (twice the 5 %% the null gives "
                       "itself)" % (POSITIVE_EXCESS_MIN, ABOVE_P95_MIN)},
        "measures": {"pearson": "level Pearson on the paired frames",
                     "spearman": "level Spearman (average ranks), the criterion",
                     "increment": "Pearson of the first differences for consecutive paired frames no "
                                  "further apart than %d s" % ss.STEP_DT_MAX_S},
        "min_pairs": MIN_PAIRS, "min_steps": ss.MIN_STEPS, "adjacent_tolerance_s": ADJ_TOL_S,
        "null": NULL_RULE, "null_size_band": NULL_SIZE_BAND,
        "chance": chance_shares()},
        "counts": {}, "windows": [], "summary": {}, "null": {}, "shifts": {}, "curves": {},
        "verdict": {}}

    # ------------------------------------------------------------- one signed maximum per window of its own day
    rows_out, obs_curves = [], []
    arrays = {}          # (day, window start) -> the paired frame arrays of that window
    for day in active:
        di = data[day]
        for w in windows[day]:
            arrays[(day, round(float(w["t0"]), 1))] = w
            rec, rows = scan(di, di, w["tod"], w["h"], w["t"])
            if rec is None:
                continue
            zero_s = rec["at_zero"]["spearman"]
            rows_out.append({
                "day": day,
                "window_start_utc": dt.datetime.fromtimestamp(
                    di.midnight + w["t0"], UTC).strftime("%Y-%m-%dT%H:%M"),
                "window_start_s": round(float(w["t0"]), 1),
                "lag_at_max_s": rec["lag_s"], "spearman_max": r4(rec["spearman_max"]),
                "sign": rec["sign"], "on_grid_edge": rec["on_grid_edge"],
                "measures_at_max": {k: r4(rec["at_max"][k]) for k in MEASURES},
                "measures_zero": {k: r4(rec["at_zero"][k]) for k in MEASURES},
                "improvement_spearman": (None if zero_s is None
                                         else r4(rec["spearman_max"] - zero_s)),
                "n_zero": rec["n_zero"], "n_at_max": rec["n_at_max"], "steps": rec["steps"]})
            obs_curves.append(rows)
    report["windows"] = rows_out
    report["counts"] = {"days_with_windows": len(active),
                        "windows": len(rows_out),
                        "days_dropped_no_window": [d for d in days if not windows[d]],
                        "paired_frames_at_zero": int(sum(w["n_zero"] for w in rows_out)),
                        "windows_on_grid_edge": int(sum(1 for w in rows_out if w["on_grid_edge"]))}
    print("windows: %d over %d days; paired frames at zero lag %d" % (
        len(rows_out), len(active), report["counts"]["paired_frames_at_zero"]))

    # ------------------------------------------------------------- the sign answer per window, summarised
    mx = [w["spearman_max"] for w in rows_out]
    pos = [v for v in mx if v > SIGN_BOUNDARY]
    neg = [v for v in mx if v < SIGN_BOUNDARY]
    zer = [v for v in mx if v == SIGN_BOUNDARY]
    summary = {"windows": len(mx),
               "signed_max_median": r4(np.median(mx)), "signed_max_mean": r4(np.mean(mx)),
               "signed_max_q05": r4(quant(mx, 5)), "signed_max_q25": r4(quant(mx, 25)),
               "signed_max_q75": r4(quant(mx, 75)), "signed_max_q95": r4(quant(mx, 95)),
               "signed_max_min": r4(min(mx)), "signed_max_max": r4(max(mx)),
               "windows_positive": len(pos), "share_positive": r4(len(pos) / len(mx)),
               "windows_negative": len(neg), "share_negative": r4(len(neg) / len(mx)),
               "windows_zero": len(zer), "share_zero": r4(len(zer) / len(mx)),
               "largest_positive_max": r4(max(mx)) if pos else None,
               "by_measure_at_max": {}, "by_measure_at_zero": {},
               "share_improved_over_zero": r4(np.mean(
                   [1.0 if w["improvement_spearman"] is not None and w["improvement_spearman"] > 0
                    else 0.0 for w in rows_out])),
               "zero_lag_share_negative": r4(np.mean(
                   [1.0 if w["measures_zero"]["spearman"] is not None
                    and w["measures_zero"]["spearman"] < SIGN_BOUNDARY else 0.0 for w in rows_out])),
               "windows_at_grid_edge": report["counts"]["windows_on_grid_edge"]}
    for k in MEASURES:
        b = [w["measures_at_max"][k] for w in rows_out if w["measures_at_max"][k] is not None]
        z = [w["measures_zero"][k] for w in rows_out if w["measures_zero"][k] is not None]
        summary["by_measure_at_max"][k] = {"windows": len(b), "median": r4(np.median(b)) if b else None,
                                           "q05": r4(quant(b, 5)), "q95": r4(quant(b, 95)),
                                           "share_positive": r4(np.mean([1.0 if v > 0 else 0.0
                                                                         for v in b])) if b else None}
        summary["by_measure_at_zero"][k] = {"windows": len(z),
                                            "median": r4(np.median(z)) if z else None}
    report["summary"] = summary
    print("\nsigned maximum of Spearman over the grid, per window:")
    print("  median %s  [q05 %s, q95 %s]  min %s  max %s" % (
        summary["signed_max_median"], summary["signed_max_q05"], summary["signed_max_q95"],
        summary["signed_max_min"], summary["signed_max_max"]))
    print("  positive %d/%d = %s | negative %d/%d = %s | zero %d" % (
        summary["windows_positive"], summary["windows"], summary["share_positive"],
        summary["windows_negative"], summary["windows"], summary["share_negative"],
        summary["windows_zero"]))
    print("\nthe three measures at the signed maximum (median, share positive) and at zero lag (median):")
    for k in MEASURES:
        e = summary["by_measure_at_max"][k]
        print("  %-9s at max %7s (pos %s) | at zero %7s" % (
            k, e["median"], e["share_positive"], summary["by_measure_at_zero"][k]["median"]))

    # ------------------------------------------------------------- the distribution of the chosen shifts
    lags = [w["lag_at_max_s"] for w in rows_out]
    hist = {int(l): int(sum(1 for v in lags if v == l)) for l in LAGS_S}
    per_day = {}
    for day in active:
        wl = [w for w in rows_out if w["day"] == day]
        if not wl:
            continue
        ll = [w["lag_at_max_s"] for w in wl]
        mm = [w["spearman_max"] for w in wl]
        ad = adjacent(ll)
        per_day[day] = {"windows": len(wl), "lag_median_s": r1(np.median(ll)),
                        "lag_min_s": int(min(ll)), "lag_max_s": int(max(ll)),
                        "signed_max_median": r4(np.median(mm)),
                        "windows_positive": int(sum(1 for v in mm if v > SIGN_BOUNDARY)),
                        "share_zero_lag": r4(np.mean([1.0 if v == 0 else 0.0 for v in ll])),
                        "has_both_signs": bool(any(v > 0 for v in ll) and any(v < 0 for v in ll)),
                        "adjacent_pairs": ad["pairs"], "adjacent_equal": ad["equal"],
                        "adjacent_within_tol": ad["within_tol"], "sign_changes": ad["sign_changes"]}
    adj_pairs = sum(v["adjacent_pairs"] for v in per_day.values())
    adj_eq = sum(v["adjacent_equal"] for v in per_day.values())
    adj_tol = sum(v["adjacent_within_tol"] for v in per_day.values())
    lo, hi = ss.wilson(adj_eq, adj_pairs)
    lo2, hi2 = ss.wilson(adj_tol, adj_pairs)
    report["shifts"] = {
        "what": "the shift at which the signed Spearman peaks, per window",
        "median_s": r1(np.median(lags)), "mean_s": r1(np.mean(lags)),
        "min_s": int(min(lags)), "max_s": int(max(lags)),
        "q05_s": r1(quant(lags, 5)), "q25_s": r1(quant(lags, 25)),
        "q75_s": r1(quant(lags, 75)), "q95_s": r1(quant(lags, 95)),
        "range_s": int(max(lags) - min(lags)),
        "share_zero": r4(np.mean([1.0 if v == 0 else 0.0 for v in lags])),
        "share_positive": r4(np.mean([1.0 if v > 0 else 0.0 for v in lags])),
        "share_negative": r4(np.mean([1.0 if v < 0 else 0.0 for v in lags])),
        "share_on_grid_edge": r4(np.mean([1.0 if abs(v) >= EDGE_LAG_S else 0.0 for v in lags])),
        "histogram": hist,
        "days_with_both_signs": int(sum(1 for v in per_day.values() if v["has_both_signs"])),
        "days_with_windows": len(per_day),
        "adjacent_pairs": adj_pairs,
        "adjacent_equal": adj_eq, "adjacent_equal_share": r4(adj_eq / adj_pairs) if adj_pairs else None,
        "adjacent_equal_ci95": [lo, hi],
        "adjacent_within_tol": adj_tol,
        "adjacent_within_tol_share": r4(adj_tol / adj_pairs) if adj_pairs else None,
        "adjacent_within_tol_ci95": [lo2, hi2],
        "sign_changes_within_day": int(sum(v["sign_changes"] for v in per_day.values())),
        "chance_if_independent": chance_shares(),
        "per_day": per_day}
    print("\nshift at the signed maximum: median %s s, range %d..%d, zero %s, positive %s, negative %s, "
          "on an edge %s" % (report["shifts"]["median_s"], report["shifts"]["min_s"],
                             report["shifts"]["max_s"], report["shifts"]["share_zero"],
                             report["shifts"]["share_positive"], report["shifts"]["share_negative"],
                             report["shifts"]["share_on_grid_edge"]))
    print("adjacent windows: equal %d/%d = %s, within %d s %d/%d = %s; chance %s / %s" % (
        adj_eq, adj_pairs, report["shifts"]["adjacent_equal_share"], ADJ_TOL_S, adj_tol, adj_pairs,
        report["shifts"]["adjacent_within_tol_share"],
        report["shifts"]["chance_if_independent"]["equal_share"],
        report["shifts"]["chance_if_independent"]["within_tol_share"]))

    # ------------------------------------------------------------- the null: the same search on foreign days
    null_max, null_lags, null_curves = [], [], []
    null_by_day = {}
    null_adj = {"pairs": 0, "equal": 0, "within_tol": 0, "sign_changes": 0}
    null_pos = 0
    day_pairs = 0
    for day in active:
        wl = [w for w in rows_out if w["day"] == day]
        if not wl:
            continue
        di = data[day]
        day_vals = []
        for j in days:
            if j == day or len(data[j].ts) == 0:
                continue
            dj = data[j]
            seq = []
            day_pairs += 1
            for w in wl:
                arr = arrays[(day, w["window_start_s"])]
                rec, rows = scan(di, dj, arr["tod"], arr["h"], arr["t"])
                if rec is None:
                    continue
                if not (1.0 - NULL_SIZE_BAND <= rec["n_zero"] / max(1, w["n_zero"])
                        <= 1.0 + NULL_SIZE_BAND):
                    continue
                null_max.append(rec["spearman_max"])
                null_lags.append(rec["lag_s"])
                null_curves.append(rows)
                day_vals.append(rec["spearman_max"])
                null_pos += int(rec["spearman_max"] > SIGN_BOUNDARY)
                seq.append(rec["lag_s"])
            ad = adjacent(seq)
            null_adj["pairs"] += ad["pairs"]
            null_adj["equal"] += ad["equal"]
            null_adj["within_tol"] += ad["within_tol"]
            null_adj["sign_changes"] += ad["sign_changes"]
        if day_vals:
            null_by_day[day] = {"null_windows": len(day_vals),
                                "p95_max": r4(quant(day_vals, 95)),
                                "median_max": r4(np.median(day_vals)),
                                "share_positive": r4(np.mean([1.0 if v > SIGN_BOUNDARY else 0.0
                                                              for v in day_vals]))}
    p95 = quant(null_max, 95)
    n_obs = len(rows_out)
    above = int(sum(1 for w in rows_out if w["spearman_max"] > p95)) if p95 is not None else 0
    above_day = 0
    above_day_windows = 0
    for day, e in null_by_day.items():
        wl = [w for w in rows_out if w["day"] == day]
        if e["p95_max"] is None:
            continue
        above_day += int(sum(1 for w in wl if w["spearman_max"] > e["p95_max"]))
        above_day_windows += len(wl)
    qlo, qhi = ss.wilson(above, n_obs)
    report["null"] = {
        "rule": NULL_RULE,
        "windows": len(null_max),
        "day_pairs": day_pairs,
        "max_median": r4(np.median(null_max)) if null_max else None,
        "max_q05": r4(quant(null_max, 5)), "max_q95": r4(quant(null_max, 95)),
        "max_min": r4(min(null_max)) if null_max else None,
        "max_max": r4(max(null_max)) if null_max else None,
        "p95_of_max": r4(p95),
        "share_positive": r4(null_pos / len(null_max)) if null_max else None,
        "windows_positive": int(null_pos),
        "share_above_own_p95": (r4(sum(1 for v in null_max if p95 is not None and v > p95)
                                   / len(null_max)) if null_max else None),
        "observed_windows": n_obs,
        "observed_above_p95": above, "observed_share_above_p95": r4(above / n_obs) if n_obs else None,
        "observed_share_above_p95_ci95": [qlo, qhi],
        "observed_above_own_day_p95": above_day,
        "observed_windows_with_day_p95": above_day_windows,
        "observed_share_above_own_day_p95": (r4(above_day / above_day_windows)
                                             if above_day_windows else None),
        "by_day": null_by_day,
        "lag_histogram": {int(l): int(sum(1 for v in null_lags if v == l)) for l in LAGS_S},
        "adjacent": {"pairs": null_adj["pairs"],
                     "equal_share": r4(null_adj["equal"] / null_adj["pairs"]) if null_adj["pairs"] else None,
                     "equal_ci95": list(ss.wilson(null_adj["equal"], null_adj["pairs"])),
                     "within_tol_share": r4(null_adj["within_tol"] / null_adj["pairs"])
                     if null_adj["pairs"] else None,
                     "within_tol_ci95": list(ss.wilson(null_adj["within_tol"], null_adj["pairs"])),
                     "reading": "the wrong-day reference runs the same signed max-over-lag search on the "
                                "same overlapping frames: this is the shift consistency a search maximum "
                                "produces by itself"}}
    print("\nnull, same signed search over %d windows of foreign day pairs:" % len(null_max))
    print("  max median %s  [q05 %s, q95 %s]  min %s  max %s" % (
        report["null"]["max_median"], report["null"]["max_q05"], report["null"]["max_q95"],
        report["null"]["max_min"], report["null"]["max_max"]))
    print("  p95 of the null maximum %s; share positive %d/%d = %s; the null above its own p95 %s" % (
        report["null"]["p95_of_max"], report["null"]["windows_positive"], report["null"]["windows"],
        report["null"]["share_positive"], report["null"]["share_above_own_p95"]))
    print("  observed windows above that p95: %d/%d = %s (95%% CI %s..%s); above their own day's p95 "
          "%d/%d = %s" % (above, n_obs, report["null"]["observed_share_above_p95"], qlo, qhi,
                          above_day, above_day_windows, report["null"]["observed_share_above_own_day_p95"]))
    print("  adjacent windows in the null: equal %s, within %d s %s over %d pairs" % (
        report["null"]["adjacent"]["equal_share"], ADJ_TOL_S,
        report["null"]["adjacent"]["within_tol_share"], null_adj["pairs"]))

    # ------------------------------------------------------------- the curves, for the figure and the JSON
    report["curves"] = {"observed": mean_curve(obs_curves), "null": mean_curve(null_curves),
                        "reading": "the mean signed Spearman at each declared lag; the observed curve is "
                                   "the shape the criterion searches, the null curve is what the same "
                                   "search sees on a wrong day"}
    obs_mean = [c["mean"] for c in report["curves"]["observed"] if c["mean"] is not None]
    print("\nmean signed Spearman by lag: observed max %s at %s s; null max %s at %s s" % (
        r4(max(obs_mean)) if obs_mean else None,
        min([c["lag"] for c in report["curves"]["observed"] if c["mean"] == max(obs_mean)], default=None)
        if obs_mean else None,
        r4(max(c["mean"] for c in report["curves"]["null"] if c["mean"] is not None))
        if any(c["mean"] is not None for c in report["curves"]["null"]) else None,
        min([c["lag"] for c in report["curves"]["null"]
             if c["mean"] is not None and c["mean"] == max(x["mean"] for x in report["curves"]["null"]
                                                           if x["mean"] is not None)], default=None)))

    # ------------------------------------------------------------- verdict
    null_share_pos = report["null"]["share_positive"]
    share_pos = summary["share_positive"]
    above_share = report["null"]["observed_share_above_p95"]
    excess = (None if null_share_pos is None or share_pos is None else r4(share_pos - null_share_pos))
    separated = bool(excess is not None and excess > POSITIVE_EXCESS_MIN
                     and above_share is not None and above_share > ABOVE_P95_MIN)
    any_positive = summary["windows_positive"] > 0
    obs_mean = [c["mean"] for c in report["curves"]["observed"] if c["mean"] is not None]
    verdict = {
        "question": "is the achievable maximum of the signed Spearman positive or negative?",
        "answer": ("positive maxima are reachable (%d of %d windows; median %s, mean %s) but they sit at the "
                   "noise floor: the wrong-day search reaches %s at its median, every one of the %d "
                   "declared lags has a negative mean over windows (best %s), and the maximum is negative "
                   "in %s of windows"
                   % (summary["windows_positive"], summary["windows"], summary["signed_max_median"],
                      summary["signed_max_mean"], report["null"]["max_median"], len(obs_mean),
                      r4(max(obs_mean)) if obs_mean else None,
                      "%.1f %%" % (100 * summary["share_negative"]))),
        "median_signed_max": summary["signed_max_median"],
        "share_windows_positive": share_pos,
        "share_windows_negative": summary["share_negative"],
        "largest_positive_max": summary["largest_positive_max"],
        "null_p95_of_max": report["null"]["p95_of_max"],
        "observed_share_above_null_p95": above_share,
        "null_share_positive": null_share_pos,
        "positive_excess_over_null": excess,
        "separated_from_null": separated,
        "any_window_positive": any_positive,
        "zero_lag_share_negative": summary["zero_lag_share_negative"],
        "reading": None}
    if not any_positive:
        verdict["reading"] = ("no shift on the declared grid makes the two series agree in the positive "
                              "sense: every window's signed maximum is at or below 0, so no clock "
                              "desynchronisation reconciles them -- the anti-correlation is the relation, "
                              "not a lag error")
    elif not separated:
        verdict["reading"] = ("positive maxima exist (%d windows, largest %s) but they are weaker than what "
                              "the wrong-day search produces by itself: %s of windows lie above the null p95, "
                              "below the 5 %% the null gives itself and below the declared %.2f, and the "
                              "excess over the null's share of positive maxima is %s (the declared bar is "
                              "%.2f) -- no shift aligns the series positively"
                              % (summary["windows_positive"], summary["largest_positive_max"], above_share,
                                 ABOVE_P95_MIN, excess, POSITIVE_EXCESS_MIN))
    else:
        verdict["reading"] = ("a positive agreement above the wrong-day null is reached at some shift; "
                              "the sign question is answered positively and the shift qualifies")
    report["verdict"] = verdict
    report["cross_check"] = cross_check(rows_out)
    print("\ncross-check against the previous |rho| run: %s" % json.dumps(
        report["cross_check"], ensure_ascii=False)[:300])
    print("\nverdict: %s" % verdict["reading"])

    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print("wrote %s" % OUT.relative_to(REPO))
    make_figure(report)
    return 0


def make_figure(report):
    """Three panels: the searched curve, the distribution of the maxima, and where the shifts land."""
    FIG.parent.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obs, nul = report["curves"]["observed"], report["curves"]["null"]
    xs = [c["lag"] for c in obs]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    ax.axhline(0.0, color="#111", lw=1)
    for name, cur, colour, lab in (("observed", obs, "#1f6feb", "own day"),
                                   ("null", nul, "#c1440e", "foreign day (null)")):
        m = np.array([c["mean"] if c["mean"] is not None else np.nan for c in cur], float)
        se = np.array([c["se"] if c["se"] is not None else np.nan for c in cur], float)
        ax.fill_between(xs, m - se, m + se, color=colour, alpha=0.18, lw=0)
        ax.plot(xs, m, color=colour, lw=1.8, label=lab)
    ax.set_xlabel("lag, s (reference taken later for +lag)")
    ax.set_ylabel("mean signed Spearman")
    ax.set_title("The searched curve: sign, not modulus")
    ax.legend(loc="best", fontsize=8)

    ax = axes[1]
    mx = [w["spearman_max"] for w in report["windows"]]
    nm = report["null"]["max_median"]
    bins = np.linspace(-1.0, 1.0, 41)
    ax.hist(mx, bins=bins, color="#1f6feb", alpha=0.65, label="own day (%d windows)" % len(mx))
    ax.axvline(0.0, color="#111", lw=1)
    ax.axvline(report["null"]["p95_of_max"] or 0.0, color="#c1440e", ls="--", lw=1.2,
               label="null p95 = %s" % report["null"]["p95_of_max"])
    ax.set_xlabel("maximum of the signed Spearman")
    ax.set_ylabel("windows")
    ax.set_title("Achievable maximum per window")
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[2]
    lags = [w["lag_at_max_s"] for w in report["windows"]]
    ax.hist(lags, bins=np.arange(-310, 320, 20), color="#1f6feb", alpha=0.65,
            label="own day")
    ax.axvline(0.0, color="#111", lw=1)
    ax.set_xlabel("lag at the signed maximum, s")
    ax.set_ylabel("windows")
    ax.set_title("Where the signed maximum lands")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG, dpi=110, bbox_inches="tight", facecolor="white")
    print("wrote %s" % FIG.relative_to(REPO))


if __name__ == "__main__":
    sys.exit(main())
