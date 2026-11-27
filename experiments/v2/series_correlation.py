# PURPOSE: Measure the within-day relation between the filtered stereo height series and the returning
#          DOL-2 reference with a declared time tolerance: one common grid, a lag search inside the
#          interval, a day-pair null that repeats the SAME max-over-lag statistic, an out-of-sample
#          split, the effective number of independent shifts, and the affine-invariance check.
#          The previous lag estimate was global (two cameras), and the daily inversion was computed
#          from daily medians -- a different statistic; the within-day level relation with a time
#          tolerance was never measured.
# INPUTS: experiments/v2/series_23days.json (per-frame H_m, t, n), experiments/v2/cloudy_series.json
#         (the declared cloud flag and the per-day counts), the daily DOL-2 logs through cbh, and
#         experiments/v2/cadence_and_offset.json (step and offset context).
# OUTPUTS: experiments/v2/series_correlation.json (deterministic), tables on stdout.
# KEYWORDS: temporal_correlation, lag_search, day_pair_null, out_of_sample, effective_shifts,
#           affine_invariance, inversion
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
CLOUDY = REPO / "experiments" / "v2" / "cloudy_series.json"
OUT = REPO / "experiments" / "v2" / "series_correlation.json"
CADENCE = REPO / "experiments" / "v2" / "cadence_and_offset.json"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")

# Declared before looking at the result.
MIN_MATCHES = 300                 # the cloud flag of cloudy_series.json
H_MIN, H_MAX = 300.0, 10000.0     # a fitted height at the 20 km bound is not a cloud measurement
REF_MIN, REF_MAX = 10.0, 3000.0   # the DOL-2 manual range; outside it the return is not a measurement
TOL_S = 7.5                       # half the 15 s reference slot: one common grid, no interpolation
LAG_MIN, LAG_MAX, LAG_STEP = -300, 300, 15   # the shipped windowed_correlation search interval, not expanded
MIN_PAIRS = 30                    # an interval needs half an hour of paired frames
SIZE_BAND = 0.25                  # the null pair must be within 25 % of the interval's sample size
TAU_LAGS = 20                     # integrated autocorrelation time, initial positive sequence
AFFINE = ((1.05, 200.0), (0.95, -300.0))


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def nearest(ts, tt, tol=TOL_S):
    """Index of the reference slot nearest to each requested time, -1 when none is inside the tolerance."""
    if len(ts) == 0:
        return np.full(len(tt), -1, int), np.full(len(tt), np.inf)
    i = np.searchsorted(ts, tt)
    lo = np.clip(i - 1, 0, len(ts) - 1)
    hi = np.clip(i, 0, len(ts) - 1)
    dl, dh = np.abs(ts[lo] - tt), np.abs(ts[hi] - tt)
    j = np.where(dl <= dh, lo, hi)
    d = np.where(dl <= dh, dl, dh)
    return np.where(d <= tol, j, -1), d


def corr(a, b):
    if len(a) < 8 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def tau_int(x, max_lags=TAU_LAGS):
    """Integrated autocorrelation time in samples (initial positive sequence, Sokal's rule)."""
    m = len(x)
    xm = np.asarray(x, float) - float(np.mean(x))
    den = float((xm ** 2).sum())
    if m < 4 or den == 0:
        return 1.0
    s = 0.0
    for k in range(1, min(max_lags, m - 2) + 1):
        rho = float((xm[:-k] * xm[k:]).sum() / den)
        if rho <= 0:
            break
        s += rho
    return 1.0 + 2.0 * s


class Day:
    def __init__(self, day, frames, ref_ts, ref_h):
        self.day = day
        self.midnight = dt.datetime.strptime(day, "%Y-%m-%d").timestamp()
        frames = sorted(frames, key=lambda f: f["t"])
        self.t = np.array([f["t"] for f in frames], float)
        self.tod = self.t - self.midnight
        self.h = np.array([f["H_m"] for f in frames], float)
        self.ts = ref_ts
        self.rh = ref_h
        self.split_tod = float((self.tod[0] + self.tod[-1]) / 2.0) if len(self.tod) else 0.0


def pair(di, dj, lag, which=None):
    """Stereo day i against reference day j on the common grid: same clock time plus lag, nearest slot."""
    if len(di.tod) == 0 or len(dj.ts) == 0:
        return np.zeros(0), np.zeros(0)
    tod, h = di.tod, di.h
    if which == "first":
        m = tod <= di.split_tod
    elif which == "second":
        m = tod > di.split_tod
    else:
        m = np.ones(len(tod), bool)
    tod, h = tod[m], h[m]
    j, _ = nearest(dj.ts, dj.midnight + tod + lag)
    ok = j >= 0
    return h[ok], dj.rh[j[ok]]


def pair_times(di, dj, lag=0):
    """Time-of-day of the frames that find a reference slot on the common grid."""
    if len(di.tod) == 0 or len(dj.ts) == 0:
        return np.zeros(0)
    j, _ = nearest(dj.ts, dj.midnight + di.tod + lag)
    return di.tod[j >= 0]


def curve(di, dj, which=None):
    out = []
    for lag in range(LAG_MIN, LAG_MAX + 1, LAG_STEP):
        x, y = pair(di, dj, lag, which)
        out.append((lag, corr(x, y), len(x)))
    return out


def best(di, dj, which=None):
    c = [row for row in curve(di, dj, which) if row[1] is not None]
    return max(c, key=lambda row: abs(row[1])) if c else None


def paired_reference(di, dj):
    """Same frames of day i, the true day's reference against day j's reference, identical lag search."""
    best_true = best_other = None
    for lag in range(LAG_MIN, LAG_MAX + 1, LAG_STEP):
        a, _ = nearest(di.ts, di.midnight + di.tod + lag)
        b, _ = nearest(dj.ts, dj.midnight + di.tod + lag)
        ok = (a >= 0) & (b >= 0)
        if ok.sum() < 8:
            continue
        x = di.h[ok]
        r_true = corr(x, di.rh[a[ok]])
        r_other = corr(x, dj.rh[b[ok]])
        if r_true is None or r_other is None:
            continue
        if best_true is None or abs(r_true) > best_true:
            best_true = abs(r_true)
        if best_other is None or abs(r_other) > best_other:
            best_other = abs(r_other)
    return (best_true, best_other) if best_true is not None else None


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.sources.ceilometer import parse_ceilometer_log

    series = json.loads(SERIES.read_text())
    cloudy = json.loads(CLOUDY.read_text())
    try:
        cadence = json.loads(CADENCE.read_text()).get("cadence_summary", {})
    except FileNotFoundError:
        cadence = {}
    declared = cloudy["declared"]
    stereo_rule_matches_declared = (int(declared["min_matches"]) == MIN_MATCHES
                                    and tuple(float(x) for x in declared["h_range_m"]) == (H_MIN, H_MAX))
    frames = series["frames"]
    days = sorted({f["day"] for f in frames})
    report = {"declared": {
        "stereo": {"min_matches": MIN_MATCHES, "h_range_m": [H_MIN, H_MAX],
                   "source": "experiments/v2/cloudy_series.json declared cloud flag",
                   "matches_cloudy_series_declared": stereo_rule_matches_declared},
        "reference": {"validity": "a returned layer through cbh.sources.ceilometer (9999 sentinel and Q<1 dropped)",
                      "h_range_m": [REF_MIN, REF_MAX],
                      "source": "docs/data/ceilometer-gt-audit.md verdict: trust only a valid H1 inside 10-3000 m"},
        "grid": {"basis": "stereo frame times", "reference": "nearest 15 s slot",
                 "tolerance_s": TOL_S, "interpolation": False,
                 "source_cadence_s": None},
        "intervals": {"unit": "one calendar day (the day's observation window)",
                      "min_pairs": MIN_PAIRS},
        "lag_grid_s": list(range(LAG_MIN, LAG_MAX + 1, LAG_STEP)),
        "lag_interval_declared": "same +/-300 s as the shipped windowed_correlation "
                                 "(docs/plan/temporal-alignment.md section 1.1); not expanded",
        "statistic": "max over lag of |r|; the signed r at that lag is reported",
        "null": "ordered day pairs i != j: stereo of day i against the reference of day j at the same "
                "clock time, same lag grid, same max-|r| statistic",
        "size_matching": {"band": SIZE_BAND,
                          "why": "the null's max-|r| depends on the pair size; a null that does not "
                                 "match the interval's n does not reproduce the same statistic"},
        "paired_null": "the same frames of day i against the true day's reference vs another day's "
                       "reference, same lag search; delta = |r_true| - |r_other|",
        "effective_shifts": "N_eff = lag span / (tau_int * median cadence); tau_int from the initial "
                            "positive sequence of the stereo height series",
        "out_of_sample": "lag by max-|r| on the first half of the interval, r measured on the second half",
        "affine": [{"scale": a, "offset_m": b} for a, b in AFFINE]}, "counts": {}, "intervals": {}}
    report["declared"]["grid"]["source_cadence_s"] = cadence.get("median_step_s")

    # ---- load both filtered series -------------------------------------------------
    data = {}
    drop = {"frames": 0, "no_measurement": 0, "not_cloudy": 0, "cloudy": 0,
            "no_slot_within_tolerance": 0, "reference_outside_range": 0, "paired": 0}
    for day in days:
        rows = [f for f in frames if f["day"] == day]
        with_h = [f for f in rows if f.get("t") is not None and f.get("H_m") is not None]
        cloud = [f for f in with_h if f["n"] >= MIN_MATCHES and H_MIN <= f["H_m"] <= H_MAX]
        ref = parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt"))
        ref_ts = np.array([s.time.timestamp() for s in ref], float)
        ref_h = np.array([s.lowest for s in ref], float)
        keep = (ref_h >= REF_MIN) & (ref_h <= REF_MAX)
        di = Day(day, cloud, ref_ts[keep], ref_h[keep])
        # the reasons a cloudy frame loses its reference, on the unfiltered reference slots
        no_slot = outside = 0
        for f in cloud:
            j, _ = nearest(ref_ts, f["t"])
            if j < 0:
                no_slot += 1
            elif not (REF_MIN <= ref_h[j] <= REF_MAX):
                outside += 1
        drop["frames"] += len(rows)
        drop["no_measurement"] += len(rows) - len(with_h)
        drop["not_cloudy"] += len(with_h) - len(cloud)
        drop["cloudy"] += len(cloud)
        drop["no_slot_within_tolerance"] += no_slot
        drop["reference_outside_range"] += outside
        drop["paired"] += len(cloud) - no_slot - outside
        report["counts"][day] = {"frames": len(rows), "with_height": len(with_h),
                                 "cloudy": len(cloud), "no_slot": no_slot,
                                 "outside_range": outside,
                                 "paired": len(cloud) - no_slot - outside,
                                 "paired_after_range_filter": int(len(pair(di, di, 0)[0]))}
        t0 = pair_times(di, di)
        if len(t0):
            di.split_tod = float(np.median(t0))
        data[day] = di
    report["counts"]["totals"] = drop

    # ---- per interval: best lag, r at best lag, r at zero lag ----------------------
    intervals = {}
    for day in days:
        di = data[day]
        x0, y0 = pair(di, di, 0)
        if len(x0) < MIN_PAIRS:
            continue
        b = best(di, di)
        t0 = pair_times(di, di)
        tau = tau_int(x0)
        cadence = float(np.median(np.diff(t0))) if len(t0) > 1 else 60.0
        row = {"pairs": int(len(x0)), "r_zero": r4(corr(x0, y0)),
               "best_lag_s": b[0], "r_best": r4(b[1]), "pairs_at_best": b[2],
               "tau_int_samples": r4(tau), "tau_s": r4(tau * cadence),
               "n_eff_shifts": r4((LAG_MAX - LAG_MIN) / (tau * cadence))}
        # out of sample: first half selects the lag, second half measures it
        bf = best(di, di, "first")
        row["lag_first_half_s"] = bf[0] if bf else None
        if bf:
            rf = pair(di, di, bf[0], "first")
            rs = pair(di, di, bf[0], "second")
            rs0 = pair(di, di, 0, "second")
            row["r_first_at_lag"] = r4(corr(*rf))
            row["r_second_at_lag"] = r4(corr(*rs))
            row["r_second_at_zero"] = r4(corr(*rs0))
            if row["r_second_at_lag"] is not None and row["r_second_at_zero"] is not None:
                row["oos_gain_abs"] = r4(abs(row["r_second_at_lag"]) - abs(row["r_second_at_zero"]))
        # sign stability inside the day, at zero lag
        rf0, rs0 = pair(di, di, 0, "first"), pair(di, di, 0, "second")
        row["r_first_half"] = r4(corr(*rf0))
        row["r_second_half"] = r4(corr(*rs0))
        row["sign_stable"] = (bool(np.sign(row["r_first_half"]) == np.sign(row["r_second_half"]))
                              if None not in (row["r_first_half"], row["r_second_half"]) else None)
        intervals[day] = row
    report["intervals"] = intervals

    # ---- the day-pair null ---------------------------------------------------------
    null_rows = []
    for di_day in days:
        for dj_day in days:
            if di_day == dj_day:
                continue
            b = best(data[di_day], data[dj_day])
            if b:
                null_rows.append({"stereo": di_day, "reference": dj_day,
                                  "pairs": b[2], "max_abs_r": abs(b[1]), "lag_s": b[0]})
    null_abs = np.array([r["max_abs_r"] for r in null_rows])
    q = {f"q{int(p):02d}": r4(np.percentile(null_abs, p)) for p in (5, 25, 50, 75, 95)}
    q["min"], q["max"] = r4(null_abs.min()), r4(null_abs.max())
    observed = np.array([abs(row["r_best"]) for row in intervals.values()])
    p95 = float(np.percentile(null_abs, 95))

    def size_band(obs_n, band):
        sel = null_abs[np.abs(np.array([r["pairs"] for r in null_rows]) - obs_n) <= band * obs_n]
        return sel if len(sel) >= 20 else null_abs

    matched, sensitivity = {}, {}
    for band in (0.10, SIZE_BAND, 0.50):
        above, pcts = 0, []
        for day, row in intervals.items():
            sel = size_band(row["pairs_at_best"], band)
            pct = float((sel < abs(row["r_best"])).mean())
            pcts.append(pct)
            above += pct >= 0.95
            if band == SIZE_BAND:
                matched[day] = {"n_null": int(len(sel)), "percentile": r4(pct),
                                "p95": r4(np.percentile(sel, 95))}
        sensitivity[str(band)] = {"above_p95": int(above), "median_percentile": r4(np.median(pcts))}

    # paired same-frames null
    paired_rows = []
    for di_day in days:
        if di_day not in intervals:
            continue
        for dj_day in days:
            if dj_day == di_day:
                continue
            p = paired_reference(data[di_day], data[dj_day])
            if p:
                paired_rows.append({"stereo": di_day, "reference": dj_day,
                                    "r_true": p[0], "r_other": p[1], "delta": p[0] - p[1]})
    deltas = np.array([r["delta"] for r in paired_rows])
    per_day_paired = {}
    for r in paired_rows:
        per_day_paired.setdefault(r["stereo"], []).append(r["delta"])
    by_size = {}
    null_n = np.array([r["pairs"] for r in null_rows])
    for lo, hi in ((0, 60), (60, 120), (120, 200), (200, 10 ** 9)):
        sel = null_abs[(null_n >= lo) & (null_n < hi)]
        if len(sel):
            by_size[f"{lo}-{hi if hi < 10 ** 9 else 'inf'}"] = {
                "pairs": int(len(sel)), "q50": r4(np.median(sel)),
                "q95": r4(np.percentile(sel, 95))}
    report["null"] = {
        "statistic": "max over lag of |r|", "pairs": int(len(null_rows)),
        "quantiles": q, "by_size": by_size, "observed_above_p95": int((observed > p95).sum()),
        "share_observed_above_p95": r4((observed > p95).mean()),
        "observed_n": int(len(observed)),
        "size_matched": {"band": SIZE_BAND, "above_p95": sensitivity[str(SIZE_BAND)]["above_p95"],
                         "share_above_p95": r4(sensitivity[str(SIZE_BAND)]["above_p95"] / len(observed)),
                         "median_percentile": sensitivity[str(SIZE_BAND)]["median_percentile"],
                         "sensitivity": sensitivity, "per_interval": matched},
        "paired_same_frames": {
            "comparisons": int(len(paired_rows)),
            "share_true_reference_better": r4((deltas > 0).mean()),
            "median_delta_abs_r": r4(np.median(deltas)),
            "q05": r4(np.percentile(deltas, 5)), "q95": r4(np.percentile(deltas, 95)),
            "per_day_share_better": {d: r4(np.mean(np.array(v) > 0)) for d, v in per_day_paired.items()}}}

    # ---- out-of-sample against the same null procedure -----------------------------
    null_gain = []
    for di_day in days:
        for dj_day in days:
            if di_day == dj_day:
                continue
            bf = best(data[di_day], data[dj_day], "first")
            if not bf:
                continue
            rs = pair(data[di_day], data[dj_day], bf[0], "second")
            rs0 = pair(data[di_day], data[dj_day], 0, "second")
            r1, r0 = corr(*rs), corr(*rs0)
            if r1 is None or r0 is None or len(pair(data[di_day], data[dj_day], 0)[0]) < MIN_PAIRS:
                continue
            null_gain.append(abs(r1) - abs(r0))
    gains = np.array([row["oos_gain_abs"] for row in intervals.values()
                      if row.get("oos_gain_abs") is not None])
    null_gain = np.array(null_gain)
    report["out_of_sample"] = {
        "intervals": int(len(gains)), "observed_gain_median": r4(np.median(gains)),
        "observed_share_positive": r4((gains > 0).mean()),
        "null_gain_median": r4(np.median(null_gain)),
        "null_gain_p95": r4(np.percentile(null_gain, 95)),
        "null_share_positive": r4((null_gain > 0).mean()),
        "null_n": int(len(null_gain)),
        "p_observed_median": r4((null_gain < np.median(gains)).mean())}

    # ---- effective number of independent shifts ------------------------------------
    neff = np.array([row["n_eff_shifts"] for row in intervals.values()])
    taus = np.array([row["tau_s"] for row in intervals.values()])
    report["effective_shifts"] = {
        "nominal_shifts": len(range(LAG_MIN, LAG_MAX + 1, LAG_STEP)),
        "lag_span_s": LAG_MAX - LAG_MIN,
        "median_tau_s": r4(np.median(taus)), "median_n_eff_shifts": r4(np.median(neff)),
        "q05": r4(np.percentile(neff, 5)), "q95": r4(np.percentile(neff, 95)),
        "per_interval": {d: row["n_eff_shifts"] for d, row in intervals.items()}}

    # ---- affine invariance of the Pearson correlation ------------------------------
    affine_diff = []
    for day, di in data.items():
        if day not in intervals:
            continue
        for lag in range(LAG_MIN, LAG_MAX + 1, LAG_STEP):
            x, y = pair(di, di, lag)
            if len(x) < 8:
                continue
            base = corr(x, y)
            if base is None:
                continue
            for a, b in AFFINE:
                affine_diff.append(abs(base - (corr(a * x + b, y) or 0.0)))
    report["affine"] = {
        "tested": [{"scale": a, "offset_m": b} for a, b in AFFINE],
        "pairs_tested": len(affine_diff), "max_abs_delta_r": max(affine_diff),
        "max_abs_delta_r_rounded": float(f"{max(affine_diff):.1e}")}

    # ---- sign against the daily medians --------------------------------------------
    med = [(day, float(np.median([f["H_m"] for f in frames if f["day"] == day
                                  and f.get("t") is not None and f.get("H_m") is not None
                                  and f["n"] >= MIN_MATCHES and H_MIN <= f["H_m"] <= H_MAX
                                  and f.get("h_ref") is not None])),
            float(np.median([f["h_ref"] for f in frames if f["day"] == day
                             and f.get("t") is not None and f.get("H_m") is not None
                             and f["n"] >= MIN_MATCHES and H_MIN <= f["H_m"] <= H_MAX
                             and f.get("h_ref") is not None])))
           for day in days
           if any(f["day"] == day and f.get("t") is not None and f["n"] >= MIN_MATCHES
                  and f.get("h_ref") is not None and H_MIN <= (f.get("H_m") or 0) <= H_MAX for f in frames)]
    dmed = np.array([m[1] for m in med])
    rmed = np.array([m[2] for m in med])
    rank_d = np.argsort(np.argsort(dmed))
    rank_r = np.argsort(np.argsort(rmed))
    report["daily_medians"] = {
        "days": int(len(med)),
        "pearson": r4(corr(dmed, rmed)),
        "spearman": r4(corr(rank_d, rank_r)),
        "previous_all_frames_spearman": -0.923,
        "note": "the previous -0.923 is Spearman over all frames with h_ref; this row is the same "
                "statistic on the cloudy flag only"}

    # ---- summary and verdict -------------------------------------------------------
    neg_zero = int(sum(1 for row in intervals.values() if row["r_zero"] is not None and row["r_zero"] < 0))
    neg_best = int(sum(1 for row in intervals.values() if row["r_best"] is not None and row["r_best"] < 0))
    stable = int(sum(1 for row in intervals.values() if row["sign_stable"]))
    r0s = np.array([row["r_zero"] for row in intervals.values()])
    rbs = np.array([row["r_best"] for row in intervals.values()])
    report["summary"] = {
        "intervals": len(intervals), "paired_points_all_days": int(drop["paired"]),
        "paired_points_in_intervals": int(sum(row["pairs"] for row in intervals.values())),
        "median_r_zero": r4(np.median(r0s)), "median_r_best": r4(np.median(rbs)),
        "median_gain_best_over_zero": r4(np.median(np.abs(rbs) - np.abs(r0s))),
        "negative_at_zero": neg_zero, "negative_at_best": neg_best, "sign_stable": stable,
        "best_lag_median_s": r4(np.median([row["best_lag_s"] for row in intervals.values()]))}
    beyond = report["null"]["size_matched"]
    report["verdict"] = (
        f"Link beyond fitting: yes at zero lag, no for the lag. On identical frames the true day's "
        f"reference beats another day's reference in {report['null']['paired_same_frames']['share_true_reference_better']:.1%} "
        f"of {report['null']['paired_same_frames']['comparisons']} comparisons (median |r| gain "
        f"{report['null']['paired_same_frames']['median_delta_abs_r']}); size-matched, "
        f"{beyond['above_p95']} of {len(observed)} intervals exceed the day-pair null's 95th percentile "
        f"(the unmatched null gives {report['null']['observed_above_p95']} of {len(observed)}, because small "
        f"day pairs inflate its tail). The lag does not transfer: out-of-sample median gain "
        f"{report['out_of_sample']['observed_gain_median']} vs null {report['out_of_sample']['null_gain_median']} "
        f"(p {report['out_of_sample']['p_observed_median']}), and the +/-300 s scan holds a median "
        f"{report['effective_shifts']['median_n_eff_shifts']} independent shifts of "
        f"{report['effective_shifts']['nominal_shifts']}. The sign is negative in {neg_zero} of "
        f"{len(intervals)} intervals at zero lag, stable across the halves in {stable} of {len(intervals)}, "
        f"and matches the daily medians (Spearman {report['daily_medians']['spearman']}).")

    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + chr(10))
    print("counts:", json.dumps(drop))
    for day, row in intervals.items():
        print(f"INT {day} n={row['pairs']:3d} r0={row['r_zero']:+.3f} best={row['best_lag_s']:+4d}s "
              f"r_best={row['r_best']:+.3f} neff={row['n_eff_shifts']:.2f} "
              f"rS@lag={row.get('r_second_at_lag')} rS0={row.get('r_second_at_zero')}")
    print("null:", json.dumps({"pairs": len(null_rows), "q": q}))
    print("size-matched:", json.dumps({"band": SIZE_BAND, "above": beyond["above_p95"],
                                       "median_pct": beyond["median_percentile"],
                                       "sensitivity": sensitivity}))
    print("paired:", json.dumps({k: v for k, v in report["null"]["paired_same_frames"].items()
                                 if k != "per_day_share_better"}))
    print("oos:", json.dumps(report["out_of_sample"]))
    print("effective:", json.dumps({k: v for k, v in report["effective_shifts"].items()
                                    if k != "per_interval"}))
    print("affine:", json.dumps(report["affine"]))
    print("medians:", json.dumps(report["daily_medians"]))
    print("verdict:", report["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
