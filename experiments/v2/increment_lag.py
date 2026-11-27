# PURPOSE: Measure the stereo / ceilometer relation by first differences, not levels, and estimate the
#          lag in rolling windows instead of one number per day. A physical lag (instrument separation
#          projected on the wind, divided by speed) must be slow from window to window; a search maximum
#          over a noise curve gives independent values. The lag grid is the declared +/-5 min at 10 s.
#          The stereo series is 60 s; the reference has 15 s slots, so shifting the reference on the
#          10 s grid is an interpolation of the reference only - no stereo resampling, no new matcher.
# INPUTS: experiments/v2/series_23days.json (per-frame H_m, h_ref, stamps, days.clear_day),
#         experiments/v2/cloudy_series.json (declared cloud flag and counts),
#         experiments/v2/phase_lag.json (earlier global estimates), the DOL-2 logs through cbh,
#         docs/data/ceilometer-gt-audit.md (instrument separation),
#         docs/research/v2-final-report.md sections 11, 17-20 (cadence, transfer speed, old lags).
# OUTPUTS: experiments/v2/increment_lag.json, tables on stdout.
# KEYWORDS: first_differences, rolling_window, lag, intermittency, sign_change, day_null, ceilometer,
#           spatial_offset, advection
from __future__ import annotations

import datetime as dt
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
CLOUDY = REPO / "experiments" / "v2" / "cloudy_series.json"
PHASE = REPO / "experiments" / "v2" / "phase_lag.json"
OUT = REPO / "experiments" / "v2" / "increment_lag.json"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
UTC = dt.timezone.utc

# declared before the scan and not changed afterwards
WINDOW_S = 3600          # 60 stereo increments at the 60 s cadence
STEP_S = 1800            # half a window; 15 windows per 08:00-16:00 day
WINDOW_SLOTS = WINDOW_S // 60
STEP_SLOTS = STEP_S // 60
LAG_MAX_S = 300
LAG_STEP_S = 10
LAGS_S = list(range(-LAG_MAX_S, LAG_MAX_S + 1, LAG_STEP_S))
SERIES_CADENCE_S = 60
REFERENCE_CADENCE_S = 15
MIN_PAIRS = 20
RNG_SEED = 20261126
N_BOOT = 2000

# geometry, from the project's own files: the ceilometer and the rig midpoint share a building; the
# exact offset is unknown, 10/25/50 m are the plausible offsets in ceilometer-gt-audit.md section 5.
SEPARATION_NOMINAL_M = 25.0
SEPARATION_RANGE_M = (10.0, 50.0)
SPEED_RANGE_MS = (11.1, 12.0)   # v2-final-report.md section 18, measured transfer speed
WIND_DATA_AVAILABLE = False     # docs/briefing.md section 3.1: meteo covers 2023-2024 only


def day_midnight(day: str) -> float:
    return dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=UTC).timestamp()


def frame_time(frame) -> float:
    if "t" in frame:
        return float(frame["t"])
    stamp = str(frame["stamp"]).replace("img-", "")
    return dt.datetime.strptime(stamp, "%Y-%m-%dT%H-%M-%S").replace(tzinfo=UTC).timestamp()


def pearson(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < 3:
        return np.nan, n
    a, b = a[ok], b[ok]
    if float(a.std()) == 0.0 or float(b.std()) == 0.0:
        return np.nan, n
    return float(np.corrcoef(a, b)[0, 1]), n


def build_day(frames, day, is_cloud, track_day, physical_gate, parse_ceilometer_log):
    """Stereo height on minute slots; the reference is evaluated at the exact frame times shifted by tau."""
    midnight = day_midnight(day)
    H = np.full(1441, np.nan)
    T = np.full(1441, np.nan)
    stored_ref = np.full(1441, np.nan)
    for frame in frames:
        if not (is_cloud(frame) and frame.get("h_ref") is not None):
            continue
        t = frame_time(frame)
        slot = int(round((t - midnight) / 60.0))
        if 0 <= slot < 1441:
            H[slot] = frame["H_m"]
            T[slot] = t
            stored_ref[slot] = frame["h_ref"]
    dH = np.full(1441, np.nan)
    dH[:-1] = H[1:] - H[:-1]

    samples = sorted(parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")),
                     key=lambda s: s.time)
    slots, _events = track_day(samples, physical_gate())
    times = np.array([s["t"] for s in slots], float)
    h = np.array([np.nan if s["h1"] is None else s["h1"] for s in slots], float)

    # compare the re-derived reference with the stored h_ref at the frame times (a check, not a fit)
    ref_check = []
    ok_t = np.isfinite(T)
    ref_at_t = np.full(1441, np.nan)
    ref_at_t[ok_t] = np.interp(T[ok_t], times, h)
    ok_ref = ok_t & np.isfinite(stored_ref)
    ref_check = np.abs(ref_at_t[ok_ref] - stored_ref[ok_ref]).tolist()

    # reference increments over the same actual stereo interval, shifted by every declared tau
    t_next = np.concatenate([T[1:], [np.nan]])
    ok_next = np.isfinite(t_next)
    dR = {}
    for tau in LAGS_S:
        a = np.full(1441, np.nan)
        b = np.full(1441, np.nan)
        a[ok_t] = np.interp(T[ok_t] + tau, times, h)
        b[ok_next] = np.interp(t_next[ok_next] + tau, times, h)
        dR[tau] = b - a
    return {"dH": dH, "dR": dR, "stored_ref": stored_ref, "ref_check": ref_check}


def window_lags(dH, dR):
    """Best lag per rolling window; ties: smaller |lag|, then negative lag."""
    out = []
    for start in range(480, 901, STEP_SLOTS):
        ks = np.arange(start, start + WINDOW_SLOTS)
        best = None
        for tau in LAGS_S:
            r, n = pearson(dH[ks], dR[tau][ks])
            if np.isnan(r) or n < MIN_PAIRS:
                continue
            key = (r, -abs(tau), -tau)
            if best is None or key > best[0]:
                best = (key, tau, r, n)
        if best:
            out.append({"start_slot": start, "start_s": start * 60,
                        "lag_s": best[1], "r": round(float(best[2]), 4), "n": int(best[3])})
    return out


def adjacent_pairs(seq):
    return [(a["lag_s"], b["lag_s"]) for a, b in zip(seq, seq[1:])]


def pair_stats(pairs):
    if not pairs:
        return {"n": 0, "r": None, "mean_abs_change_s": None,
                "same_lag_fraction": None, "sign_changes": 0, "sign_change_fraction": None}
    a = np.array([p[0] for p in pairs], float)
    b = np.array([p[1] for p in pairs], float)
    r, _ = pearson(a, b)
    both = a * b != 0
    changes = int(np.sum(a[both] * b[both] < 0))
    return {"n": len(pairs), "r": None if np.isnan(r) else round(r, 4),
            "mean_abs_change_s": round(float(np.mean(np.abs(a - b))), 1),
            "same_lag_fraction": round(float(np.mean(a == b)), 3),
            "sign_changes": changes,
            "sign_change_fraction": round(changes / int(both.sum()), 3) if both.sum() else None}


def sign_agreement(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & (x != 0) & (y != 0)
    n = int(ok.sum())
    if n == 0:
        return None, 0
    return round(float(np.mean(np.sign(x[ok]) == np.sign(y[ok]))), 4), n


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.reference.layers import physical_gate, track_day
    from cbh.sources.ceilometer import parse_ceilometer_log

    series = json.loads(SERIES.read_text())
    cloudy = json.loads(CLOUDY.read_text())
    phase = json.loads(PHASE.read_text())
    declared = cloudy["declared"]
    min_matches = int(declared["min_matches"])
    h_min, h_max = (float(v) for v in declared["h_range_m"])
    counts = cloudy["counts"]

    def is_cloud(frame):
        return (frame.get("n", 0) >= min_matches
                and isinstance(frame.get("H_m"), (int, float))
                and h_min <= frame["H_m"] <= h_max)

    days = sorted(series["days"])
    frames_by_day = {d: [f for f in series["frames"] if f["day"] == d] for d in days}
    clear_days = [d for d in days if series["days"][d].get("clear_day")]

    built = {}
    for day in days:
        built[day] = build_day(frames_by_day[day], day, is_cloud, track_day, physical_gate,
                               parse_ceilometer_log)
    # every clean frame produces one within-day difference except the last one of each run
    clean_frames = sum(int(np.isfinite(built[d]["stored_ref"]).sum()) for d in days)
    cloudy_total = sum(counts[d]["cloudy"] for d in days)
    if clean_frames != cloudy_total:
        print(f"clean frames {clean_frames} != cloudy_series.json {cloudy_total}", file=sys.stderr)
        return 2
    ref_diffs = [x for d in days for x in built[d]["ref_check"]]
    print(f"frames {len(series['frames'])}; clean stereo {clean_frames} (matches cloudy_series.json); "
          f"23 days with reference re-derived; max |stored h_ref - 10 s interpolation| "
          f"{max(ref_diffs):.3f} m")
    print(f"clear days {', '.join(clear_days)}; stereo cadence 60 s; reference slots 15 s; "
          f"lag grid -{LAG_MAX_S}..+{LAG_MAX_S} s step {LAG_STEP_S} s ({len(LAGS_S)} lags)")

    # ------------------------------------------------------------ zero-lag differences
    zero = {"per_day": {}, "all_dH": [], "all_dR": []}
    for day in days:
        dH = built[day]["dH"]
        dR = built[day]["dR"][0]
        ok = np.isfinite(dH) & np.isfinite(dR)
        r, n = pearson(dH[ok], dR[ok])
        zero["per_day"][day] = {"r": None if np.isnan(r) else round(r, 4), "n": n,
                                "kind": "clear" if day in clear_days else "cloudy"}
        zero["all_dH"].append(dH[ok])
        zero["all_dR"].append(dR[ok])
    A = np.concatenate(zero["all_dH"])
    B = np.concatenate(zero["all_dR"])
    r_all, n_all = pearson(A, B)
    print(f"\nzero-lag first differences: r={r_all:.4f}, n={n_all}")
    print(f"{'day':11s} {'kind':6s} {'n':>5s} {'r':>8s}")
    for day in days:
        e = zero["per_day"][day]
        rr = "-" if e["r"] is None else f"{e['r']:.4f}"
        print(f"{day:11s} {e['kind']:6s} {e['n']:5d} {rr:>8s}")

    changed = (A != 0) | (B != 0)
    both_changed = (A != 0) & (B != 0)
    r_changed, n_changed = pearson(A[changed], B[changed])
    r_both, n_both = pearson(A[both_changed], B[both_changed])
    large = (np.abs(A) >= 100.0) | (np.abs(B) >= 100.0)
    r_large, n_large = pearson(A[large], B[large])
    both_zero = int(np.sum((A == 0) & (B == 0)))
    print(f"conditional (at least one changed): n={n_changed}, r={r_changed:.4f}; "
          f"both changed n={n_both}, r={r_both:.4f}; both zero {both_zero}")

    same_frac, same_n = sign_agreement(A, B)
    per_day_sign = {}
    for day in days:
        f, n = sign_agreement(built[day]["dH"], built[day]["dR"][0])
        per_day_sign[day] = {"fraction": f, "n": n}
    print(f"sign agreement: {same_frac:.4f} of {same_n} both-nonzero intervals")

    # ------------------------------------------------------------ rolling windows
    obs = {d: window_lags(built[d]["dH"], built[d]["dR"]) for d in days}
    active = [d for d in days if obs[d]]
    observed_max_r = [w["r"] for d in active for w in obs[d]]
    observed_lags = [w["lag_s"] for d in active for w in obs[d]]
    obs_pairs = [p for d in active for p in adjacent_pairs(obs[d])]
    obs_pair_stats = pair_stats(obs_pairs)

    per_day = {}
    print("\nper-day window lags (window 60 min, step 30 min):")
    print(f"{'day':11s} {'kind':6s} {'nwin':>4s} {'median_s':>8s} {'range_s':>7s} {'std_s':>6s} "
          f"{'edge':>4s} {'chg':>3s} {'both':>5s}")
    for day in days:
        lags = [w["lag_s"] for w in obs[day]]
        if lags:
            med = float(np.median(lags))
            rng = int(max(lags) - min(lags))
            std = float(np.std(lags, ddof=1)) if len(lags) > 1 else 0.0
            edge = int(sum(1 for x in lags if abs(x) == LAG_MAX_S))
            changes = sum(1 for a, b in zip(lags, lags[1:]) if a * b < 0)
            both = any(x < 0 for x in lags) and any(x > 0 for x in lags)
            per_day[day] = {"kind": "clear" if day in clear_days else "cloudy",
                            "windows": len(lags), "median_s": med, "range_s": rng,
                            "std_s": round(std, 1), "edge": edge,
                            "sign_changes": changes, "both_signs": both,
                            "lags_s": lags}
            print(f"{day:11s} {per_day[day]['kind']:6s} {len(lags):4d} {med:8.0f} {rng:7d} "
                  f"{std:6.1f} {edge:4d} {changes:4d} {str(both):>5s}")
    print(f"windows total {len(observed_lags)}; adjacent pairs {obs_pair_stats['n']}; "
          f"adjacent lag r={obs_pair_stats['r']}, mean |delta|={obs_pair_stats['mean_abs_change_s']} s, "
          f"sign changes {obs_pair_stats['sign_changes']}/{obs_pair_stats['n']} "
          f"({obs_pair_stats['sign_change_fraction']})")

    # ------------------------------------------------------------ null by days
    # donor reference of day j against the stereo increments of day i, same clock slots and windows
    pair_seqs = {}
    null_max_r = []
    ordered_pairs = 0
    for i, j in itertools.permutations(active, 2):
        seq = window_lags(built[i]["dH"], built[j]["dR"])
        if not seq:
            continue
        ordered_pairs += 1
        pair_seqs[(i, j)] = seq
        null_max_r.extend(w["r"] for w in seq)
    null_p95 = float(np.percentile(null_max_r, 95))
    above = int(sum(1 for r in observed_max_r if r > null_p95))
    fraction_above = above / len(observed_max_r)
    print(f"\nday null: {ordered_pairs} ordered day pairs, {len(null_max_r)} null windows; "
          f"max-r p95={null_p95:.4f}; observed {above}/{len(observed_max_r)} above p95 "
          f"({fraction_above:.3f})")

    # pooled null for adjacent-window lag correlation and sign changes: one random donor per day
    rng = random.Random(RNG_SEED)
    null_adj_r, null_sign = [], []
    for _ in range(N_BOOT):
        pairs = []
        for day in active:
            donors = [j for j in active if j != day and (day, j) in pair_seqs]
            if donors:
                pairs.extend(adjacent_pairs(pair_seqs[(day, rng.choice(donors))]))
        st = pair_stats(pairs)
        if st["r"] is not None:
            null_adj_r.append(st["r"])
        if st["sign_change_fraction"] is not None:
            null_sign.append(st["sign_change_fraction"])
    adj_p95 = float(np.percentile(null_adj_r, 95))
    adj_p = float(np.mean(np.asarray(null_adj_r) >= obs_pair_stats["r"]))
    sign_p95 = float(np.percentile(null_sign, 95))
    sign_p = float(np.mean(np.asarray(null_sign) >= obs_pair_stats["sign_change_fraction"]))
    print(f"adjacent lag r={obs_pair_stats['r']} vs null p95={adj_p95:.3f}, p={adj_p:.3f}; "
          f"sign-change fraction={obs_pair_stats['sign_change_fraction']} vs null p95={sign_p95:.3f}, "
          f"p={sign_p:.3f}")

    # direction null: day i stereo increments against day j reference increments
    null_dir = []
    for i, j in itertools.permutations(active, 2):
        f, n = sign_agreement(built[i]["dH"], built[j]["dR"][0])
        if f is not None and n >= 20:
            null_dir.append(f)
    dir_p95 = float(np.percentile(null_dir, 95))
    dir_p = float(np.mean(np.asarray(null_dir) >= same_frac))
    print(f"direction agreement {same_frac:.4f} (n={same_n}) vs day-null p95={dir_p95:.4f}, p={dir_p:.3f}")

    # groups and sign changes
    hist = {str(k): int(observed_lags.count(k)) for k in LAGS_S}
    neg = int(sum(1 for x in observed_lags if x < 0))
    pos = int(sum(1 for x in observed_lags if x > 0))
    zero_count = int(sum(1 for x in observed_lags if x == 0))
    days_both = [d for d in active if any(x < 0 for x in per_day[d]["lags_s"])
                 and any(x > 0 for x in per_day[d]["lags_s"])]
    days_sign_change = []
    for d in active:
        lags = per_day[d]["lags_s"]
        ch = sum(1 for a, b in zip(lags, lags[1:]) if a * b < 0)
        if ch:
            days_sign_change.append((d, ch))
    print(f"lags: negative {neg}, zero {zero_count}, positive {pos}; "
          f"days with both signs {len(days_both)}/{len(active)}; "
          f"days with a sign change {len(days_sign_change)}; "
          f"edge {sum(1 for x in observed_lags if abs(x) == LAG_MAX_S)}/{len(observed_lags)}")

    # ------------------------------------------------------------ geometry prediction
    v_lo, v_hi = SPEED_RANGE_MS
    s_lo, s_hi = SEPARATION_RANGE_M
    pred_lo = s_lo / v_hi
    pred_hi = s_hi / v_lo
    pred_nom = SEPARATION_NOMINAL_M / ((v_lo + v_hi) / 2.0)
    print(f"geometry: separation {s_lo:.0f}-{s_hi:.0f} m (nominal {SEPARATION_NOMINAL_M:.0f} m, "
          f"ceilometer audit section 5); speed {v_lo}-{v_hi} m/s (v2-final-report section 18); "
          f"predicted |lag| {pred_lo:.2f}-{pred_hi:.2f} s (nominal {pred_nom:.2f} s); wind data: no")

    report = {
        "declared": {
            "window_s": WINDOW_S, "step_s": STEP_S, "lag_window_s": LAG_MAX_S,
            "lag_step_s": LAG_STEP_S, "lags_s": LAGS_S,
            "stereo_cadence_s": SERIES_CADENCE_S,
            "reference_cadence_s": REFERENCE_CADENCE_S,
            "min_pairs": MIN_PAIRS, "boot": N_BOOT, "seed": RNG_SEED,
            "cloud_flag": declared["cloud_flag"],
            "note": ("the reference is shifted on the 10 s grid by interpolation of its 15 s slots; "
                     "the stereo increments stay 60 s wide, no stereo resampling")},
        "counts": {"frames": len(series["frames"]), "clean_stereo": clean_frames,
                   "cloudy_series_total": cloudy_total,
                   "days_with_windows": len(active), "windows": len(observed_lags),
                   "ordered_day_pairs": ordered_pairs,
                   "max_stored_href_minus_interp_m": round(float(max(ref_diffs)), 3)},
        "zero_lag": {
            "per_day": zero["per_day"],
            "pooled": {"r": round(r_all, 4), "n": n_all},
            "conditional_any_changed": {"r": None if np.isnan(r_changed) else round(r_changed, 4),
                                         "n": n_changed, "both_zero_intervals": both_zero},
            "conditional_both_changed": {"r": None if np.isnan(r_both) else round(r_both, 4), "n": n_both},
            "conditional_100m": {"r": None if np.isnan(r_large) else round(r_large, 4), "n": n_large},
            "direction": {"same_sign_fraction": same_frac, "n": same_n, "per_day": per_day_sign,
                          "day_null_p95": round(dir_p95, 4), "p": round(dir_p, 4)}},
        "windows": {
            "per_day": per_day,
            "pooled": {"windows": len(observed_lags),
                       "max_r_median": round(float(np.median(observed_max_r)), 4),
                       "max_r_p95": round(float(np.percentile(observed_max_r, 95)), 4),
                       "lags_histogram_s": hist, "negative": neg, "zero": zero_count, "positive": pos,
                       "edge_windows": int(sum(1 for x in observed_lags if abs(x) == LAG_MAX_S)),
                       "adjacent": obs_pair_stats, "days_with_both_signs": len(days_both),
                       "days_with_sign_change": len(days_sign_change)}},
        "null": {
            "ordered_day_pairs": ordered_pairs, "null_windows": len(null_max_r),
            "max_r_p95": round(null_p95, 4),
            "observed_above_p95": above, "observed_windows": len(observed_max_r),
            "fraction_above_p95": round(fraction_above, 4),
            "adjacent_r_p95": round(adj_p95, 4), "adjacent_p": round(adj_p, 4),
            "sign_change_p95": round(sign_p95, 4), "sign_change_p": round(sign_p, 4)},
        "geometry": {
            "separation_m": {"nominal": SEPARATION_NOMINAL_M, "range": list(SEPARATION_RANGE_M),
                             "source": "docs/data/ceilometer-gt-audit.md section 5: rig midpoint and ceilometer on one building, exact offset unknown"},
            "wind_data_available": WIND_DATA_AVAILABLE,
            "wind_source": "docs/briefing.md section 3.1: meteo1/meteo2 cover 2023-2024 only, no wind for the image sessions",
            "speed_m_s": {"range": list(SPEED_RANGE_MS),
                          "source": "docs/research/v2-final-report.md section 18: measured transfer speed 11.1-12.0 m/s"},
            "predicted_lag_s": {"min": round(pred_lo, 2), "max": round(pred_hi, 2),
                                "nominal": round(pred_nom, 2)},
            "lag_step_s": LAG_STEP_S,
            "testable": False,
            "why": ("predicted 0.8-4.5 s is inside one 10 s lag step; sign is unknown without wind "
                    "direction")},
        "prior_phase_lag": {d: phase["days"][d]["phase"] for d in phase.get("days", {})},
        "verdict": {
            "increment_relation": ("none: pooled r={:.4f} (n={}); conditional unchanged; sign agreement "
                                   "{:.4f} of {}".format(r_all, n_all, same_frac, same_n)),
            "lag_physical": ("not supported: adjacent lag r={} vs null p95={} (p={}); "
                             "only {}/{} windows above the day-null p95".format(
                                 obs_pair_stats["r"], round(adj_p95, 3), round(adj_p, 3),
                                 above, len(observed_max_r))),
            "direction": "no agreement: signs match in {:.1f}% of both-nonzero intervals".format(100 * same_frac),
            "article": ("First differences of stereo height and ceilometer H1 are uncorrelated "
                        "(r={:.3f}, n={}); the signs match in {:.1f}%. Window lags are broad and "
                        "not smoother than the day null (adjacent r={}, null p95={}, p={}), so the "
                        "lag is consistent with a search maximum, not with a slowly varying physical "
                        "shift. A physical shift is 0.8-4.5 s from a 10-50 m separation and 11-12 m/s "
                        "transfer, inside one 10 s lag step.").format(
                            r_all, n_all, 100 * same_frac, obs_pair_stats["r"], round(adj_p95, 3),
                            round(adj_p, 3))},
    }
    print("\nverdict:", report["verdict"]["increment_relation"])
    print("         ", report["verdict"]["lag_physical"])
    print("         ", report["verdict"]["direction"])
    print("         ", report["verdict"]["article"])
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print("wrote", OUT.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())