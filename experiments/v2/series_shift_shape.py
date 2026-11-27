# PURPOSE: Ask whether the stereo height series and the DOL-2 reference share their DYNAMICS once the
#          time shift is chosen by SHAPE, not by the smallest difference in metres. The instruments sit
#          500-900 m apart, so at zero lag the two rows describe different clouds; a systematic level
#          error adds a constant offset and the level itself need not agree. The agreement measures are
#          Pearson, Spearman and the correlation of first differences -- all three blind to a constant
#          shift, the last two also to a positive scale. The shift is chosen on the declared +-300 s /
#          10 s grid by the largest |Spearman|; the improvement over zero lag is then compared with a
#          day-pair null that repeats the SAME max-over-lag statistic on a reference of another day.
#          The median difference in metres is reported separately as a LEVEL diagnostic and is allowed
#          to be large: it is not a test of agreement. The whole analysis is repeated on the subset of
#          windows whose stereo series does not jump between discrete levels of the camera-1 8-px lattice.
# INPUTS: experiments/v2/series_23days.json (per-frame H_m, t, n), experiments/v2/cloudy_series.json
#         (declared cloud flag), the daily DOL-2 logs through cbh, experiments/v2/series_correlation.py
#         (the selection, the common grid and the lag convention, reused not re-invented),
#         experiments/v2/disparity_comb.json (f = 654 px, B = 45 m, the 8-px camera-1 lattice),
#         docs/data/ceilometer-gt-audit.md (reference validity and its stated error).
# OUTPUTS: experiments/v2/series_shift_shape.json (deterministic), tables on stdout.
# KEYWORDS: shift_search, shape_agreement, spearman, first_differences, day_null, rolling_window,
#           level_diagnostic, discrete_levels, spatial_offset
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
OUT = REPO / "experiments" / "v2" / "series_shift_shape.json"
sys.path.insert(0, str(REPO / "experiments" / "v2"))
sys.path.insert(0, str(REPO / "src"))
import series_correlation as sc  # noqa: E402  the selection of the within-day relation, reused

SCILO = sc.SCILO
UTC = dt.timezone.utc

# ---------------------------------------------------------------------------- declared before the scan
WINDOW_S = 3600            # one window = 60 stereo frames at the 60 s cadence
STEP_S = 1800              # half a window; the windows overlap by half
WINDOW_ANCHOR = "the day's first cloudy frame; windows start every 1800 s while they fit inside the day"
LAG_MIN_S, LAG_MAX_S, LAG_STEP_S = -300, 300, 10
LAGS_S = list(range(LAG_MIN_S, LAG_MAX_S + 1, LAG_STEP_S))
LAG_CONVENTION = "+lag evaluates the reference at the frame's clock time plus lag (as series_correlation.pair)"
MIN_PAIRS = 20             # paired frames a window must have at zero lag, and at a lag that is scored
MIN_STEPS = 19             # first differences a window must have (a correlation of 19 points)
STEP_DT_MAX_S = 120        # a first difference joins two consecutive paired frames no further apart
BEST_RULE = "argmax over the lag grid of |Spearman|; ties: smaller |lag|, then the negative lag"
MEASURES = ("pearson", "spearman", "increment")
ADJ_TOL_S = 60             # two neighbouring windows are consistent if their best lags differ by <= 60 s
NULL_SIZE_BAND = 0.25      # the null pair must be within 25 % of the window's paired count
LAT_PX = 8.0               # camera-1 lattice step, disparity_comb.json
F_PX = 654.0               # focal length in pixels, disparity_comb.json
B_M = 45.0                 # base in metres, disparity_comb.json
HOP_TOL = 0.25             # one-sided: a step of at least 0.75 of one lattice cell is a possible hop
QUIET_RULE = ("a first difference is a possible lattice hop when |dH| >= (1 - 0.25) of one camera-1 cell "
              "at its own height; a larger step is a hop too, so the rule is conservative; a window is "
              "free of discrete levels when NO first difference is a hop")
SHAPE_MIN_SHARE = 0.20     # a shape separated from the wrong-day null: 4x the 5 % the null gives itself
GAIN_MAX_SHARE = 0.10      # an improvement beyond the null: above 2x the 5 % the null gives itself
CI_Z = 1.96


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def r1(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 1)


def rankdata(x):
    """Average ranks, vectorised: ties get the mean rank."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), float)
    r[order] = np.arange(1, len(x) + 1, dtype=float)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return (sums / cnt)[inv]


def corr(a, b):
    if len(a) < 8 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def measures(h, r, t):
    """Pearson and Spearman on the levels, Pearson on the first differences, at one shift."""
    n = int(len(h))
    if n < MIN_PAIRS:
        return None
    p = corr(h, r)
    s = corr(rankdata(h), rankdata(r))
    dtv = np.diff(t)
    m = dtv <= STEP_DT_MAX_S
    inc = None
    n_steps = int(m.sum())
    if n_steps >= MIN_STEPS:
        dh, dr = np.diff(h)[m], np.diff(r)[m]
        inc = corr(dh, dr)
    return {"pearson": p, "spearman": s, "increment": inc, "n": n, "steps": n_steps}


def curve(di, dj, tod, h, t):
    """The three measures on the declared lag grid for one window of day i against reference day j."""
    rows = []
    for lag in LAGS_S:
        jx, _ = sc.nearest(dj.ts, dj.midnight + tod + lag)
        ok = jx >= 0
        mv = measures(h[ok], dj.rh[jx[ok]], t[ok])
        rows.append({"lag": lag, "m": mv})
    return rows


def pick(rows, key):
    """Best lag for one measure: max |value|, ties by smaller |lag| then negative (BEST_RULE)."""
    cand = [(row["lag"], row["m"][key]) for row in rows if row["m"] is not None and row["m"][key] is not None]
    if not cand:
        return None, None
    lag, val = max(cand, key=lambda z: (abs(z[1]), -abs(z[0]), -z[0] if z[0] < 0 else 1))
    return lag, val


def at(rows, lag):
    for row in rows:
        if row["lag"] == lag:
            return row["m"]
    return None


def quant(vals, q):
    a = np.asarray([v for v in vals if v is not None], float)
    return None if len(a) == 0 else float(np.percentile(a, q))


def windows_of(d, min_pairs=MIN_PAIRS):
    """The declared rolling windows of one day, kept only if they hold MIN_PAIRS paired frames at lag 0."""
    out = []
    if len(d.tod) == 0:
        return out
    t0 = float(d.tod[0])
    while t0 + WINDOW_S <= float(d.tod[-1]) + 1e-9:
        m = (d.tod >= t0) & (d.tod < t0 + WINDOW_S)
        if int(m.sum()) >= min_pairs:
            jx, _ = sc.nearest(d.ts, d.midnight + d.tod[m])
            ok = jx >= 0
            if int(ok.sum()) >= min_pairs:
                out.append({"t0": t0, "tod": d.tod[m][ok], "h": d.h[m][ok], "t": d.t[m][ok]})
        t0 += STEP_S
    return out


def pairing_diagnostics(dj, tod):
    """How many distinct pairings the declared 10 s grid actually produces against a 15 s slot grid."""
    seen = []
    idx = []
    for lag in LAGS_S:
        jx, _ = sc.nearest(dj.ts, dj.midnight + tod + lag)
        key = jx.tobytes()
        idx.append(())if False else None
        seen.append(key)
    distinct = len(set(seen))
    changes = sum(1 for a, b in zip(seen, seen[1:]) if a != b)
    return {"distinct_pairings": distinct, "lags": len(LAGS_S), "steps_changing_pairing": changes}


def lattice_hops(h, t):
    """Share of first differences that are within HOP_TOL of one camera-1 lattice cell at their own height."""
    dtv = np.diff(t)
    m = dtv <= STEP_DT_MAX_S
    if int(m.sum()) == 0:
        return None
    dh = np.abs(np.diff(h)[m])
    h0 = h[:-1][m]
    cell = LAT_PX * h0 ** 2 / (F_PX * B_M)
    return float(np.mean(dh >= (1.0 - HOP_TOL) * cell))


def level_difference(h, r):
    """Median signed difference stereo minus reference, metres: the level diagnostic, not a test."""
    d = np.asarray(h, float) - np.asarray(r, float)
    if len(d) == 0:
        return None
    return {"median_m": r1(np.median(d)), "q25_m": r1(np.percentile(d, 25)),
            "q75_m": r1(np.percentile(d, 75)), "median_abs_m": r1(np.median(np.abs(d)))}


def wilson(k, n, z=CI_Z):
    if n == 0:
        return None, None
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return r4(c - half), r4(c + half)


def load_days():
    """The selection of series_correlation.py: same cloud flag, same reference gate, same grid."""
    from cbh.sources.ceilometer import parse_ceilometer_log

    frames = json.loads(SERIES.read_text())["frames"]
    days = sorted({f["day"] for f in frames})
    data = {}
    for day in days:
        rows = [f for f in frames if f["day"] == day]
        with_h = [f for f in rows if f.get("t") is not None and f.get("H_m") is not None]
        cloud = [f for f in with_h if f["n"] >= sc.MIN_MATCHES and sc.H_MIN <= f["H_m"] <= sc.H_MAX]
        ref = parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt"))
        ref_ts = np.array([s.time.timestamp() for s in ref], float)
        ref_h = np.array([s.lowest for s in ref], float)
        good = (ref_h >= sc.REF_MIN) & (ref_h <= sc.REF_MAX)
        data[day] = sc.Day(day, cloud, ref_ts[good], ref_h[good])
    return data


def main() -> int:
    data = load_days()
    days = sorted(data)
    windows = {day: windows_of(data[day]) for day in days}
    active = [day for day in days if windows[day]]

    report = {"declared": {
        "window_s": WINDOW_S, "step_s": STEP_S, "window_anchor": WINDOW_ANCHOR,
        "lag_grid_s": {"min": LAG_MIN_S, "max": LAG_MAX_S, "step": LAG_STEP_S, "count": len(LAGS_S)},
        "lag_convention": LAG_CONVENTION,
        "measures": {"pearson": "level Pearson on the paired frames",
                     "spearman": "level Spearman (average ranks)",
                     "increment": "Pearson of the first differences for consecutive paired frames "
                                  "no further apart than %d s" % STEP_DT_MAX_S},
        "insensitivity": "all three ignore a constant offset; Spearman and the increment correlation "
                         "also ignore a positive scale, so a systematic level error cannot by itself "
                         "produce or destroy the agreement",
        "best_shift_rule": BEST_RULE,
        "level_diagnostic": "median (stereo - reference) in metres at the chosen shift; reported "
                            "separately and allowed to be large -- it is not a criterion of agreement",
        "min_pairs": MIN_PAIRS, "min_steps": MIN_STEPS, "adjacent_tolerance_s": ADJ_TOL_S,
        "null": "ordered day pairs i != j: stereo of day i at the window's clock time against the "
                "reference of day j, same lag grid, same max-over-lag statistic, same improvement",
        "null_size_band": NULL_SIZE_BAND,
        "quiet_subset": {"rule": QUIET_RULE, "lattice_px": LAT_PX, "f_px": F_PX, "b_m": B_M,
                                         "hop_tolerance": HOP_TOL,
                         "hop_test": "|dH| >= (1 - 0.25) * cell, one-sided",
                         "cell": "one camera-1 lattice cell at the frame's own height: 8*H^2/(f*B), metres",
                         "source": "experiments/v2/disparity_comb.json"}},
        "counts": {}, "windows": [], "per_day": {}, "summary": {}, "shifts": {}, "null": {},
        "level": {}, "quiet": {}, "verdict": {}}

    # ---------------------------------------------------------------- one curve per window of its own day
    rows_out = []
    arrays = {}          # (day, window start) -> the paired frame arrays of that window
    for day in active:
        di = data[day]
        for w in windows[day]:
            arrays[(day, w["t0"])] = w
            cur = curve(di, di, w["tod"], w["h"], w["t"])
            zero = at(cur, 0)
            lag_b, s_b = pick(cur, "spearman")
            if lag_b is None or zero is None or zero["spearman"] is None:
                continue
            at_b = at(cur, lag_b)
            record = {"day": day, "window_start_utc": dt.datetime.fromtimestamp(
                          di.midnight + w["t0"], UTC).strftime("%Y-%m-%dT%H:%M"),
                      "window_start_s": round(float(w["t0"]), 1), "lag_best_s": int(lag_b),
                      "n_zero": zero["n"], "n_best": at_b["n"], "steps_zero": zero["steps"],
                      "measures_zero": {k: r4(zero[k]) for k in MEASURES},
                      "measures_best": {k: r4(at_b[k]) for k in MEASURES}}
            record["improvement"] = {k: (None if record["measures_best"][k] is None
                                         or record["measures_zero"][k] is None else
                                         r4(abs(record["measures_best"][k]) - abs(record["measures_zero"][k])))
                                     for k in MEASURES}
            record["own_best_lag_s"] = {k: pick(cur, k)[0] for k in MEASURES}
            record["own_best_gain"] = {}
            for k in MEASURES:
                lb, vb = pick(cur, k)
                v0 = zero[k]
                record["own_best_gain"][k] = (None if vb is None or v0 is None
                                              else r4(abs(vb) - abs(v0)))
            jx, _ = sc.nearest(di.ts, di.midnight + w["tod"] + lag_b)
            ok = jx >= 0
            record["level_at_best"] = level_difference(w["h"][ok], di.rh[jx[ok]])
            jz, _ = sc.nearest(di.ts, di.midnight + w["tod"])
            okz = jz >= 0
            record["level_at_zero"] = level_difference(w["h"][okz], di.rh[jz[okz]])
            pd = pairing_diagnostics(di, w["tod"])
            record["distinct_pairings"] = pd["distinct_pairings"]
            record["steps_changing_pairing"] = pd["steps_changing_pairing"]
            record["lattice_hop_share"] = r4(lattice_hops(w["h"], w["t"]))
            record["quiet"] = bool(record["lattice_hop_share"] is not None
                                   and record["lattice_hop_share"] == 0.0)
            rows_out.append(record)
    report["windows"] = rows_out
    pairings = [w["distinct_pairings"] for w in rows_out]
    report["declared"]["lag_grid_s"]["distinct_pairings_median"] = (
        r1(np.median(pairings)) if pairings else None)
    report["declared"]["lag_grid_s"]["reading"] = (
        "the reference has 15 s slots, so the declared 10 s grid often returns the same pairing: "
        "the distinct pairings per window are reported with each window and are fewer than 61")
    report["counts"] = {"days_with_windows": len(active), "windows": len(rows_out),
                        "distinct_pairings_median": r1(np.median(pairings)) if pairings else None,
                        "distinct_pairings_min": int(min(pairings)) if pairings else None,
                        "distinct_pairings_max": int(max(pairings)) if pairings else None,
                        "paired_frames_at_zero": int(sum(w["n_zero"] for w in rows_out)),
                        "paired_frames_at_best": int(sum(w["n_best"] for w in rows_out)),
                        "days_dropped_no_window": [d for d in days if not windows[d]]}

    # ---------------------------------------------------------------- summary of zero vs best, the three measures
    summary = {"windows": len(rows_out), "by_measure": {}}
    for k in MEASURES:
        z = [w["measures_zero"][k] for w in rows_out if w["measures_zero"][k] is not None]
        b = [w["measures_best"][k] for w in rows_out if w["measures_best"][k] is not None]
        imp = [w["improvement"][k] for w in rows_out if w["improvement"][k] is not None]
        own = [w["own_best_gain"][k] for w in rows_out
               if w["improvement"][k] is not None and w["own_best_gain"][k] is not None]
        summary["by_measure"][k] = {
            "windows": len(imp),
            "abs_zero_median": r4(np.median(np.abs(z))) if z else None,
            "abs_best_median": r4(np.median(np.abs(b))) if b else None,
            "gain_median": r4(np.median(imp)) if imp else None,
            "gain_q25": r4(quant(imp, 25)), "gain_q75": r4(quant(imp, 75)),
            "gain_min": r4(min(imp)) if imp else None, "gain_max": r4(max(imp)) if imp else None,
            "windows_improved": int(sum(1 for v in imp if v > 0)),
            "share_improved": r4(sum(1 for v in imp if v > 0) / len(imp)) if imp else None,
            "own_rule_gain_median": r4(np.median(own)) if own else None,
            "own_rule_windows_improved": int(sum(1 for v in own if v > 0)),
            "share_zero_lag_best": r4(np.mean([1.0 if w["lag_best_s"] == 0 else 0.0
                                               for w in rows_out]))}
    report["summary"] = summary

    # ---------------------------------------------------------------- the distribution of the best shifts
    lags = [w["lag_best_s"] for w in rows_out]
    per_day = {}
    for day in active:
        wl = [w for w in rows_out if w["day"] == day]
        if not wl:
            continue
        ll = [w["lag_best_s"] for w in wl]
        pz = [w["measures_zero"]["spearman"] for w in wl]
        pb = [w["measures_best"]["spearman"] for w in wl]
        per_day[day] = {
            "windows": len(wl), "lag_median_s": r1(np.median(ll)), "lag_min_s": int(min(ll)),
            "lag_max_s": int(max(ll)),
            "spearman_zero_median": r4(np.median([v for v in pz if v is not None])),
            "spearman_best_median": r4(np.median([v for v in pb if v is not None])),
            "share_zero_lag": r4(np.mean([1.0 if v == 0 else 0.0 for v in ll])),
            "sign_changes": int(sum(1 for a, b in zip(ll, ll[1:]) if a * b < 0)),
            "has_both_signs": bool(any(v > 0 for v in ll) and any(v < 0 for v in ll)),
            "adjacent_pairs": max(0, len(ll) - 1),
            "adjacent_equal": int(sum(1 for a, b in zip(ll, ll[1:]) if a == b)),
            "adjacent_within_tol": int(sum(1 for a, b in zip(ll, ll[1:]) if abs(a - b) <= ADJ_TOL_S)),
            "level_median_m": r1(np.median([w["level_at_best"]["median_m"] for w in wl
                                            if w["level_at_best"]])) if wl else None}
    adj_pairs = sum(v["adjacent_pairs"] for v in per_day.values())
    adj_eq = sum(v["adjacent_equal"] for v in per_day.values())
    adj_tol = sum(v["adjacent_within_tol"] for v in per_day.values())
    k_grid = len(LAGS_S)
    chance_eq = 1.0 / k_grid
    chance_tol = (sum(1 for a in LAGS_S for b in LAGS_S if abs(a - b) <= ADJ_TOL_S)
                  / (k_grid * k_grid))
    lo, hi = wilson(adj_eq, adj_pairs)
    lo2, hi2 = wilson(adj_tol, adj_pairs)
    report["shifts"] = {
        "windows": len(lags), "median_s": r1(np.median(lags)), "mean_s": r1(np.mean(lags)),
        "min_s": int(min(lags)), "max_s": int(max(lags)),
        "q05_s": r1(quant(lags, 5)), "q25_s": r1(quant(lags, 25)),
        "q75_s": r1(quant(lags, 75)), "q95_s": r1(quant(lags, 95)),
        "range_s": int(max(lags) - min(lags)),
        "share_zero": r4(np.mean([1.0 if v == 0 else 0.0 for v in lags])),
        "share_positive": r4(np.mean([1.0 if v > 0 else 0.0 for v in lags])),
        "share_negative": r4(np.mean([1.0 if v < 0 else 0.0 for v in lags])),
        "days_with_both_signs": int(sum(1 for v in per_day.values() if v["has_both_signs"])),
        "days_with_windows": len(per_day),
        "sign_changes_within_day": int(sum(v["sign_changes"] for v in per_day.values())),
        "sign_change_share_of_adjacent": r4(sum(v["sign_changes"] for v in per_day.values())
                                            / adj_pairs) if adj_pairs else None,
        "adjacent_pairs": adj_pairs,
        "adjacent_equal": adj_eq, "adjacent_equal_share": r4(adj_eq / adj_pairs) if adj_pairs else None,
        "adjacent_equal_ci95": [lo, hi],
        "adjacent_within_tol": adj_tol,
        "adjacent_within_tol_share": r4(adj_tol / adj_pairs) if adj_pairs else None,
        "adjacent_within_tol_ci95": [lo2, hi2],
        "chance_if_independent": {"equal_share": r4(chance_eq), "within_tol_share": r4(chance_tol),
                                  "basis": "uniform independent draws over the %d declared lags" % k_grid},
        "per_day": per_day}
    print("windows: %d over %d days; paired frames at zero %d" % (
        len(rows_out), len(active), report["counts"]["paired_frames_at_zero"]))
    print("\nmeasure        |m| at 0  |m| at best  gain med  [q25, q75]  improved")
    for k in MEASURES:
        e = summary["by_measure"][k]
        print("%-13s %8s %10s %9s  [%s, %s]  %d/%d" % (
            k, e["abs_zero_median"], e["abs_best_median"], e["gain_median"], e["gain_q25"],
            e["gain_q75"], e["windows_improved"], e["windows"]))
    print("\nbest shift: median %s s, range %d..%d, share zero %s, positive %s, negative %s" % (
        report["shifts"]["median_s"], report["shifts"]["min_s"], report["shifts"]["max_s"],
        report["shifts"]["share_zero"], report["shifts"]["share_positive"],
        report["shifts"]["share_negative"]))
    print("sign changes inside a day: %d of %d adjacent pairs (%s); days with both signs %d/%d" % (
        report["shifts"]["sign_changes_within_day"], adj_pairs,
        report["shifts"]["sign_change_share_of_adjacent"],
        report["shifts"]["days_with_both_signs"], report["shifts"]["days_with_windows"]))
    print("adjacent windows: equal %d/%d %s, within %d s %d/%d %s; chance %s / %s" % (
        adj_eq, adj_pairs, report["shifts"]["adjacent_equal_share"], ADJ_TOL_S, adj_tol, adj_pairs,
        report["shifts"]["adjacent_within_tol_share"], r4(chance_eq), r4(chance_tol)))

    # ---------------------------------------------------------------- day-pair null: same grid, same statistic
    null_by_day = {}
    null_adj = {"pairs": 0, "equal": 0, "within_tol": 0}
    for day in active:
        wl = [w for w in rows_out if w["day"] == day]
        if not wl:
            continue
        di = data[day]
        vals = {k: {"zero": [], "best": [], "gain": []} for k in MEASURES}
        sizes = []
        for j in days:
            if j == day or len(data[j].ts) == 0:
                continue
            dj = data[j]
            lag_seq = []
            for w in wl:
                arr = arrays[(day, w["window_start_s"])]
                cur = curve(di, dj, arr["tod"], arr["h"], arr["t"])
                zero = at(cur, 0)
                lb, vb = pick(cur, "spearman")
                if zero is None or lb is None:
                    continue
                ab = at(cur, lb)
                if zero["spearman"] is None or ab["spearman"] is None:
                    continue
                if not (1.0 - NULL_SIZE_BAND <= zero["n"] / max(1, w["n_zero"]) <= 1.0 + NULL_SIZE_BAND):
                    continue
                sizes.append(zero["n"])
                lag_seq.append(int(lb))
                for k in MEASURES:
                    if zero[k] is not None and ab[k] is not None:
                        vals[k]["zero"].append(abs(zero[k]))
                        vals[k]["best"].append(abs(ab[k]))
                        vals[k]["gain"].append(abs(ab[k]) - abs(zero[k]))
            # the null's own consistency between neighbouring windows, same frames, same wrong day
            for x, y in zip(lag_seq, lag_seq[1:]):
                null_adj["pairs"] += 1
                null_adj["equal"] += int(x == y)
                null_adj["within_tol"] += int(abs(x - y) <= ADJ_TOL_S)
        if not vals["spearman"]["gain"]:
            continue
        null_by_day[day] = {"pairs": len(vals["spearman"]["gain"]),
                            "median_paired_n": r1(np.median(sizes)) if sizes else None,
                            "by_measure": {}}
        for k in MEASURES:
            e = vals[k]
            null_by_day[day]["by_measure"][k] = {
                "p95_gain": r4(quant(e["gain"], 95)), "p50_gain": r4(np.median(e["gain"])) if e["gain"] else None,
                "p99_gain": r4(quant(e["gain"], 99)), "max_gain": r4(max(e["gain"])) if e["gain"] else None,
                "p50_abs_zero": r4(np.median(e["zero"])) if e["zero"] else None,
                "p95_abs_zero": r4(quant(e["zero"], 95)),
                "p50_abs_best": r4(np.median(e["best"])) if e["best"] else None,
                "p95_abs_best": r4(quant(e["best"], 95)),
                "n": len(e["gain"])}
    overall_null = {}
    for k in MEASURES:
        pool_g = [null_by_day[d]["by_measure"][k]["p95_gain"] for d in null_by_day
                  if null_by_day[d]["by_measure"][k]["p95_gain"] is not None]
        pool_b = [null_by_day[d]["by_measure"][k]["p95_abs_best"] for d in null_by_day
                  if null_by_day[d]["by_measure"][k]["p95_abs_best"] is not None]
        pool_z = [null_by_day[d]["by_measure"][k]["p95_abs_zero"] for d in null_by_day
                  if null_by_day[d]["by_measure"][k]["p95_abs_zero"] is not None]
        all_best = []
        for d in null_by_day:
            all_best.append(null_by_day[d]["by_measure"][k]["p50_abs_best"])
        overall_null[k] = {"days": len(pool_g),
                           "median_day_p95_gain": r4(np.median(pool_g)) if pool_g else None,
                           "min_day_p95_gain": r4(min(pool_g)) if pool_g else None,
                           "max_day_p95_gain": r4(max(pool_g)) if pool_g else None,
                           "median_day_p50_abs_best": r4(np.median([v for v in all_best if v is not None]))
                           if all_best else None,
                           "median_day_p95_abs_best": r4(np.median(pool_b)) if pool_b else None,
                           "median_day_p95_abs_zero": r4(np.median(pool_z)) if pool_z else None}
    # observed windows above their own day's null p95, for the gain AND for |m| at best and at zero
    above = {k: {"gain": {"windows": 0, "above": 0}, "best": {"windows": 0, "above": 0},
                 "zero": {"windows": 0, "above": 0}, "per_day": {}} for k in MEASURES}
    for day in null_by_day:
        wl = [w for w in rows_out if w["day"] == day]
        for k in MEASURES:
            e = null_by_day[day]["by_measure"][k]
            if e["p95_gain"] is None:
                continue
            pairs = [("gain", "improvement", e["p95_gain"]),
                     ("best", "measures_best", e["p95_abs_best"]),
                     ("zero", "measures_zero", e["p95_abs_zero"])]
            day_counts = {"windows": len(wl), "p95_gain": e["p95_gain"],
                          "p95_abs_best": e["p95_abs_best"]}
            for tag, field, p95 in pairs:
                if p95 is None:
                    continue
                vv = [abs(w[field][k]) for w in wl if w[field][k] is not None]
                ab = int(sum(1 for v in vv if v > p95))
                above[k][tag]["windows"] += len(vv)
                above[k][tag]["above"] += ab
                day_counts["above_" + tag] = ab
                day_counts["windows_" + tag] = len(vv)
            above[k]["per_day"][day] = day_counts
    for k in MEASURES:
        for tag in ("gain", "best", "zero"):
            a_ = above[k][tag]
            a_["share"] = r4(a_["above"] / a_["windows"]) if a_["windows"] else None
            a_["share_ci95"] = list(wilson(a_["above"], a_["windows"]))
        overall_null[k].update({"observed_gain_above": above[k]["gain"]["above"],
                                "observed_windows": above[k]["gain"]["windows"],
                                "observed_share_above": above[k]["gain"]["share"],
                                "observed_share_ci95": above[k]["gain"]["share_ci95"],
                                "observed_best_above": above[k]["best"]["above"],
                                "observed_best_share": above[k]["best"]["share"],
                                "observed_best_share_ci95": above[k]["best"]["share_ci95"],
                                "observed_zero_above": above[k]["zero"]["above"],
                                "observed_zero_share": above[k]["zero"]["share"],
                                "per_day": above[k]["per_day"]})
    # how many windows move from below the null at zero lag to above it at the best shift
    trans = {}
    for k in MEASURES:
        flags = []
        for day in null_by_day:
            e = null_by_day[day]["by_measure"][k]
            for w in [x for x in rows_out if x["day"] == day]:
                if w["measures_zero"][k] is None or w["measures_best"][k] is None:
                    continue
                z = abs(w["measures_zero"][k]) > (e["p95_abs_zero"] or 9e9)
                b = abs(w["measures_best"][k]) > (e["p95_abs_best"] or 9e9)
                flags.append((z, b))
        trans[k] = {"n": len(flags), "both_above": sum(1 for z, b in flags if z and b),
                    "zero_only": sum(1 for z, b in flags if z and not b),
                    "best_only": sum(1 for z, b in flags if b and not z),
                    "neither": sum(1 for z, b in flags if not z and not b)}
        overall_null[k]["transition"] = trans[k]
    print("\ntransition across the null p95 (zero lag -> best shift):")
    for k in MEASURES:
        t = trans[k]
        print("  %-13s both %d, zero only %d, best only %d, neither %d of %d" % (
            k, t["both_above"], t["zero_only"], t["best_only"], t["neither"], t["n"]))

    lo_n, hi_n = wilson(null_adj["equal"], null_adj["pairs"])
    lo_n2, hi_n2 = wilson(null_adj["within_tol"], null_adj["pairs"])
    report["null"] = {"by_day": null_by_day, "overall": overall_null,
                      "adjacent": {"pairs": null_adj["pairs"],
                                   "equal_share": r4(null_adj["equal"] / null_adj["pairs"])
                                   if null_adj["pairs"] else None,
                                   "equal_ci95": [lo_n, hi_n],
                                   "within_tol_share": r4(null_adj["within_tol"] / null_adj["pairs"])
                                   if null_adj["pairs"] else None,
                                   "within_tol_ci95": [lo_n2, hi_n2],
                                   "reading": "the wrong-day reference passes the same max-over-lag search "
                                              "on the same overlapping frames, so this is the shift "
                                              "consistency a search maximum produces by itself"}}
    print("\nnull (ordered day pairs), per measure:")
    for k in MEASURES:
        e = overall_null[k]
        print("%-13s |m| best null p50 %s  gain p95 %s  | above gain p95 %d/%d = %s "
              "| above |m|(best) p95 %d/%d = %s | above |m|(0) p95 %d/%d" % (
                  k, e["median_day_p50_abs_best"], e["median_day_p95_gain"],
                  e["observed_gain_above"], e["observed_windows"], e["observed_share_above"],
                  e["observed_best_above"], e["observed_windows"], e["observed_best_share"],
                  e["observed_zero_above"], e["observed_windows"]))
    print("null adjacent windows: equal %s, within %d s %s over %d pairs" % (
        report["null"]["adjacent"]["equal_share"], ADJ_TOL_S,
        report["null"]["adjacent"]["within_tol_share"], null_adj["pairs"]))

    # per-day table for the document
    print("\nday        win  lag med  |rho(0)| |rho(*)| null p95(*)| above  level m")
    for day in sorted(per_day):
        e = per_day[day]
        nd = null_by_day.get(day, {}).get("by_measure", {}).get("spearman", {})
        ab = above["spearman"]["per_day"].get(day, {})
        print("%-10s %3d  %+6s   %6s   %6s      %6s     %3d   %s" % (
            day, e["windows"], e["lag_median_s"], e["spearman_zero_median"],
            e["spearman_best_median"], nd.get("p95_abs_best"), ab.get("above_best", 0),
            e["level_median_m"]))

    # ---------------------------------------------------------------- the level diagnostic, separately
    lv = [w["level_at_best"]["median_m"] for w in rows_out if w["level_at_best"]]
    lv0 = [w["level_at_zero"]["median_m"] for w in rows_out if w["level_at_zero"]]
    a = np.asarray(lv, float)
    report["level"] = {
        "what": "median (stereo - reference) over the paired frames of a window, at the chosen shift",
        "caveat": "the instruments are 500-900 m apart, so this is the difference of two different "
                  "cloud columns plus any systematic error of either instrument; it is reported as a "
                  "level diagnostic and is NOT a criterion of agreement -- a large value is expected",
        "windows": len(lv),
        "median_m": r1(np.median(a)) if len(a) else None,
        "q05_m": r1(np.percentile(a, 5)) if len(a) else None,
        "q25_m": r1(np.percentile(a, 25)) if len(a) else None,
        "q75_m": r1(np.percentile(a, 75)) if len(a) else None,
        "q95_m": r1(np.percentile(a, 95)) if len(a) else None,
        "median_at_zero_m": r1(np.median(np.asarray(lv0, float))) if lv0 else None,
        "share_abs_over_500m": r4(np.mean(np.abs(a) > 500.0)) if len(a) else None,
        "per_day": {d: per_day[d]["level_median_m"] for d in per_day}}
    print("\nlevel diagnostic at best shift: median %s m, q05 %s, q95 %s (at zero %s)" % (
        report["level"]["median_m"], report["level"]["q05_m"], report["level"]["q95_m"],
        report["level"]["median_at_zero_m"]))

    # ---------------------------------------------------------------- subset without discrete-level jumps
    quiet = [w for w in rows_out if w["quiet"]]
    noisy = [w for w in rows_out if not w["quiet"]]
    qsum = {"rule": QUIET_RULE, "windows": len(quiet), "excluded_windows": len(noisy),
            "share_of_sample": r4(len(quiet) / len(rows_out)) if rows_out else None,
            "hop_share_median_all": r4(np.median([w["lattice_hop_share"] for w in rows_out
                                                  if w["lattice_hop_share"] is not None])),
            "by_measure": {}}
    for k in MEASURES:
        z = [w["measures_zero"][k] for w in quiet if w["measures_zero"][k] is not None]
        b = [w["measures_best"][k] for w in quiet if w["measures_best"][k] is not None]
        imp = [w["improvement"][k] for w in quiet if w["improvement"][k] is not None]
        qsum["by_measure"][k] = {
            "windows": len(imp),
            "abs_zero_median": r4(np.median(np.abs(z))) if z else None,
            "abs_best_median": r4(np.median(np.abs(b))) if b else None,
            "gain_median": r4(np.median(imp)) if imp else None,
            "gain_q25": r4(quant(imp, 25)), "gain_q75": r4(quant(imp, 75)),
            "windows_improved": int(sum(1 for v in imp if v > 0)),
            "share_improved": r4(sum(1 for v in imp if v > 0) / len(imp)) if imp else None}
    qlags = [w["lag_best_s"] for w in quiet]
    qsum["shifts"] = {"median_s": r1(np.median(qlags)) if qlags else None,
                      "range_s": [int(min(qlags)), int(max(qlags))] if qlags else None,
                      "share_zero": r4(np.mean([1.0 if v == 0 else 0.0 for v in qlags])) if qlags else None}
    qabove = {k: {"gain": {"windows": 0, "above": 0}, "best": {"windows": 0, "above": 0}}
              for k in MEASURES}
    for day in null_by_day:
        wl = [w for w in quiet if w["day"] == day]
        for k in MEASURES:
            e = null_by_day[day]["by_measure"][k]
            for tag, field, p95 in (("gain", "improvement", e["p95_gain"]),
                                    ("best", "measures_best", e["p95_abs_best"])):
                if p95 is None:
                    continue
                vals = [abs(w[field][k]) for w in wl if w[field][k] is not None]
                qabove[k][tag]["windows"] += len(vals)
                qabove[k][tag]["above"] += int(sum(1 for v in vals if v > p95))
    for k in MEASURES:
        qsum["by_measure"][k]["gain_above_day_null_p95"] = qabove[k]["gain"]["above"]
        qsum["by_measure"][k]["share_gain_above_day_null_p95"] = (
            r4(qabove[k]["gain"]["above"] / qabove[k]["gain"]["windows"])
            if qabove[k]["gain"]["windows"] else None)
        qsum["by_measure"][k]["best_above_day_null_p95"] = qabove[k]["best"]["above"]
        qsum["by_measure"][k]["share_best_above_day_null_p95"] = (
            r4(qabove[k]["best"]["above"] / qabove[k]["best"]["windows"])
            if qabove[k]["best"]["windows"] else None)
    qlv = [w["level_at_best"]["median_m"] for w in quiet if w["level_at_best"]]
    qsum["level_median_m"] = r1(np.median(qlv)) if qlv else None
    nsum = {"windows": len(noisy)}
    for k in MEASURES:
        imp = [w["improvement"][k] for w in noisy if w["improvement"][k] is not None]
        nsum[k] = {"gain_median": r4(np.median(imp)) if imp else None,
                   "windows_improved": int(sum(1 for v in imp if v > 0))}
    qsum["excluded_contrast"] = nsum
    report["quiet"] = qsum
    print("\nquiet subset (no lattice hop): %d of %d windows" % (len(quiet), len(rows_out)))
    for k in MEASURES:
        e = qsum["by_measure"][k]
        print("  %-13s |m| 0 %s -> best %s, gain %s, improved %d/%d, "
              "|m|(best) above null p95 %d/%d, gain above null p95 %d/%d" % (
                  k, e["abs_zero_median"], e["abs_best_median"], e["gain_median"],
                  e["windows_improved"], e["windows"], e["best_above_day_null_p95"],
                  e["windows"], e["gain_above_day_null_p95"], e["windows"]))

    # ---------------------------------------------------------------- verdict
    s = report["summary"]["by_measure"]
    n = report["null"]["overall"]
    null_adjacent = report["null"]["adjacent"]
    shape_share = n["spearman"]["observed_best_share"]      # |rho(best)| above the day-null p95
    gain_share = n["spearman"]["observed_share_above"]      # improvement above the day-null p95
    zero_share = n["spearman"]["observed_zero_share"]       # |rho(0)| above the day-null p95
    obs_eq = report["shifts"]["adjacent_equal_share"]
    obs_tol = report["shifts"]["adjacent_within_tol_share"]
    verdict = {
        "spearman_gain_median": s["spearman"]["gain_median"],
        "increment_gain_median": s["increment"]["gain_median"],
        "pearson_gain_median": s["pearson"]["gain_median"],
        "share_windows_improved_spearman": s["spearman"]["share_improved"],
        "decisions": {
            "declared_rule":
                "two counts against the wrong-day null, both with 5 %% expected under the null: "
                "(1) the share of windows whose |Spearman| at the chosen shift beats their own day's "
                "null p95; (2) the share whose improvement over zero lag beats the null p95 of the same "
                "improvement. The shape is counted as separated from the wrong-day reference when (1) "
                "is at least %.2f; the shift is counted as explaining it when (2) is above %.2f. "
                "Neighbouring-window consistency is quoted against the null's own consistency."
                % (SHAPE_MIN_SHARE, GAIN_MAX_SHARE),
            "share_best_above_null_p95": shape_share,
            "share_gain_above_null_p95": gain_share,
            "share_zero_above_null_p95": zero_share,
            "adjacent_equal_observed": obs_eq,
            "adjacent_equal_null": null_adjacent["equal_share"],
            "adjacent_within_tol_observed": obs_tol,
            "adjacent_within_tol_null": null_adjacent["within_tol_share"]},
        "shape_separated_from_null": bool(shape_share is not None and shape_share >= SHAPE_MIN_SHARE),
        "gain_beyond_null": bool(gain_share is not None and gain_share > GAIN_MAX_SHARE),
        "shift_repeats_beyond_null": bool(obs_eq is not None and null_adjacent["equal_share"] is not None
                                          and obs_eq > null_adjacent["equal_share"]),
        "level_median_m": report["level"]["median_m"],
        "reading": None}
    if verdict["shape_separated_from_null"] and verdict["gain_beyond_null"]:
        verdict["reading"] = ("the dynamics agree at the chosen shift and the shift adds beyond the "
                              "wrong-day null")
    elif verdict["shape_separated_from_null"] and not verdict["gain_beyond_null"]:
        verdict["reading"] = ("the shape at the chosen shift is above the wrong-day reference, but the "
                              "improvement over zero lag is inside the day null: the agreement sits in "
                              "the dynamics already visible at zero lag, and the shift itself is a "
                              "search maximum. The level difference is a level/spatial matter, not a "
                              "disagreement of dynamics")
    else:
        verdict["reading"] = ("the shape at the chosen shift does not separate from the wrong-day null: "
                              "the best shift is a search maximum, not a shared dynamics")
    report["verdict"] = verdict
    print("\nverdict: %s" % verdict["reading"])
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print("wrote %s" % OUT.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
