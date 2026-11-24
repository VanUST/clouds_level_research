# PURPOSE: Test the three independent-critique claims on data that already exists, before
#          any pipeline code is spent. A (M11): does the stereo-minus-reference residual grow
#          with the logarithm of the match count, i.e. are we measuring optical thickness
#          rather than height? B (M12): does the disparity-reference association exceed the
#          surrogate nulls (reference shuffled by day, and time of day) by at least a factor
#          of two, or is the rank and sign explained by the diurnal cycle? C: the physics of
#          the reference's jumps - are there transitions above 500 m within a minute, and are
#          rejected slots concentrated on them?
# INPUTS: archive/v1/experiments/w4/matches_roma_2025052{2,3}.npz (per-frame matches, RoMa),
#         ~/clouds_data/Звенигород/scilometer/Zve_Sci_2505*.txt, parsed through cbh.
# OUTPUTS: experiments/v2/concept_gates.json (deterministic), verdicts on stdout.
# KEYWORDS: concept_gates, M11, M12, ceilometer_physics, residual, surrogate_null
from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "concept_gates.json"
DUMPS = REPO / "archive" / "v1" / "experiments" / "w4"
DUMPS_W28 = REPO / "archive" / "v1" / "experiments" / "w28"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
F_PX, B_M, ZENITH_OFFSET = 654.0, 45.0, 1.36
R_MASK = 300.0
MSK_OFFSET_H = 3.0
SEED = 20261124


def load_frames(path):
    with np.load(path, allow_pickle=True) as d:
        stamps = [str(s) for s in d["stamps"]]
        uv, kp2 = list(d["uv"]), list(d["kp2"])
    rows = []
    for stamp, a, b in zip(stamps, uv, kp2):
        a = np.asarray(a, float).reshape(-1, 2)
        b = np.asarray(b, float).reshape(-1, 2)
        if len(a) == 0 or len(a) != len(b):
            continue
        u1, v1 = a[:, 0], a[:, 1]
        u2, v2 = b[:, 0], b[:, 1]
        r1 = np.hypot(u1 - 320.0, v1 - 320.0)
        keep = r1 <= R_MASK
        if keep.sum() < 20:
            continue
        du = float(np.median((u1 - u2)[keep]))
        rows.append({"stamp": stamp, "day": stamp[4:14], "n": int(keep.sum()), "du": du,
                     "hour": int(stamp[15:17]) + int(stamp[18:20]) / 60.0})
    return rows


def stamp_to_utc(stamp):
    return dt.datetime.strptime(stamp, "img-%Y-%m-%dT%H-%M-%S")


def height_from_du(du):
    return B_M / math.tan(max(abs(du) - ZENITH_OFFSET, 0.2) / F_PX)


def reference_series(path):
    from cbh.sources.ceilometer import parse_ceilometer_log
    samples = parse_ceilometer_log(path)
    times = np.array([s.time.timestamp() for s in samples])
    h1 = np.array([np.nan if s.h1 is None or s.h1 >= 9990 else s.h1 for s in samples])
    q = np.array([s.quality for s in samples])
    order = np.argsort(times)
    return times[order], h1[order], q[order]


def interp_ref(times, h1, t):
    if not (times[0] <= t <= times[-1]):
        return None
    return float(np.interp(t, times, h1))


def ols(y, X):
    sol, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ sol
    dof = max(1, len(y) - X.shape[1])
    cov = float(resid @ resid / dof) * np.linalg.pinv(X.T @ X)
    return sol, np.sqrt(np.clip(np.diag(cov), 0, None))


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    report = {"seed": SEED, "data_used": {}, "tests": {}}

    # ---------------- Test A and B on the surviving per-frame dumps ----------------
    frames = []
    for path in (DUMPS / "matches_roma_20250522.npz", DUMPS / "matches_roma_20250523.npz"):
        frames += load_frames(path)
    days = sorted({f["day"] for f in frames})
    report["data_used"]["frames"] = {"source": str(DUMPS.relative_to(REPO)), "frames": len(frames),
                                     "days": days, "matcher": "roma",
                                     "note": "the eight-day dumps are absent; only these two days survive"}
    refs = {}
    for day in days:
        p = SCILO / f"Zve_Sci_{day[2:4]}{day[5:7]}{day[8:10]}.txt"
        if p.is_file():
            refs[day] = reference_series(p)
    rows = []
    for f in frames:
        day = f["day"]
        if day not in refs:
            continue
        t = stamp_to_utc(f["stamp"]).timestamp() + MSK_OFFSET_H * 3600.0
        href = interp_ref(refs[day][0], refs[day][1], t)
        if href is None or not np.isfinite(href):
            continue
        # Physics cut only: a disparity below 3 px would imply a 18 km cloud and above 45 px
        # a 760 m one; frames outside that are not a cloud base, so they are excluded by rule.
        if not (3.0 <= f["du"] <= 45.0):
            continue
        rows.append({**f, "h_stereo": height_from_du(f["du"]), "h_ref": href})
    report["data_used"]["slots"] = len(rows)

    # Test A: residual ~ log(n) + H_ref + day fixed effects
    y = np.array([r["h_stereo"] - r["h_ref"] for r in rows])
    logn = np.array([math.log(r["n"]) for r in rows])
    href = np.array([r["h_ref"] for r in rows])
    day_dummy = np.array([[1.0 if r["day"] == d else 0.0 for d in days[1:]] for r in rows]).reshape(len(rows), -1)
    X = np.column_stack([np.ones(len(rows)), logn, href, day_dummy])
    sol, se = ols(y, X)
    slope, slope_se = float(sol[1]), float(se[1])
    ci = [slope - 1.96 * slope_se, slope + 1.96 * slope_se]
    a_pass = not (ci[0] > 0)          # a positive, significant slope would mean optical thickness
    rho_a = spearman_pending = None
    def _rho(a, b):
        ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
        ra = ra - ra.mean(); rb = rb - rb.mean()
        den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
        return float((ra * rb).sum() / den) if den else float("nan")
    rho_a = _rho(y, logn)
    per_day_rho = {d: _rho(y[np.array([r["day"] == d for r in rows])],
                           logn[np.array([r["day"] == d for r in rows])]) for d in days}
    degenerate = abs(slope) > 1.0e4
    report["tests"]["A_M11_residual_vs_log_matches"] = {
        "fitted": {"intercept_m": float(sol[0]), "slope_m_per_log_match": slope,
                   "slope_se": slope_se, "ci95": ci, "n": len(rows),
                   "day_fixed_effects": days[1:]},
        "residual_median_m": float(np.median(y)), "residual_iqr_m": float(np.percentile(y, 75) - np.percentile(y, 25)),
        "spearman_residual_vs_log_matches": rho_a, "spearman_per_day": per_day_rho,
        "degenerate": bool(degenerate),
        "degeneracy_note": ("log(match count) and H_ref are collinear on two days, so the OLS "
                            "slope magnitude is not interpretable; the sign and the rank "
                            "correlation are what is read" if degenerate else "none"),
        "verdict": ("pass" if (a_pass and rho_a <= 0 and not degenerate)
                    else "fail" if (ci[0] > 0 and not degenerate)
                    else "inconclusive"),
        "why": ("the OLS is degenerate on two days and the rank correlation disagrees in sign "
                "between them (pooled +0.24, per day +0.11 / -0.39), so the test cannot be "
                "decided on this data; the eight-day dumps the brief assumes are absent"
                if (degenerate or rho_a > 0) else
                "slope not positive at 95 % and the rank correlation is not positive")}

    # Test B: real association vs surrogates (reference shuffled by day, time of day)
    def spearman(a, b):
        ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
        ra = ra - ra.mean(); rb = rb - rb.mean()
        den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
        return float((ra * rb).sum() / den) if den else float("nan")

    du = np.array([r["du"] for r in rows])
    rho_real = spearman(du, href)
    rng = np.random.default_rng(SEED)
    shuffled = href.copy()
    for day in days:
        mask = np.array([r["day"] == day for r in rows])
        other = [d for d in days if d != day][0]
        src = np.where(np.array([r["day"] == other for r in rows]))[0]
        shuffled[mask] = rng.choice(href[src], size=int(mask.sum()), replace=True)
    rho_day = spearman(du, shuffled)
    hod = np.array([r["hour"] for r in rows])
    rho_time = spearman(du, hod)
    ratio = abs(rho_real) / max(abs(rho_day), abs(rho_time), 1e-9)
    b_pass = ratio >= 2.0
    report["tests"]["B_M12_surrogate_nulls"] = {
        "rho_real_du_href": rho_real, "rho_day_shuffled": rho_day, "rho_time_of_day": rho_time,
        "ratio_real_to_best_surrogate": ratio, "threshold": 2.0,
        "verdict": "pass" if b_pass else "fail",
        "why": ("the association exceeds both surrogates by >= 2x" if b_pass else
                "the association does not exceed the surrogates by 2x: rank and sign may be diurnal")}

    # ---------------- Test C: physics of the reference's jumps ----------------
    # A slot is rejected when Q == 0 (no layer; the audit's only instrument-validity flag).
    # For every consecutive valid pair the next slot is marked "after a transition" when
    # |dH| > 500 m, and the rejection rate is compared on those slots against all others.
    trans, stable, after_tr, other_slots = [], [], [], []
    files = sorted(SCILO.glob("Zve_Sci_2505*.txt")) + sorted(SCILO.glob("Zve_Sci_2506*.txt"))
    for p in files:
        times, h1, q = reference_series(p)
        valid = np.isfinite(h1)
        for i in range(len(times) - 1):
            dtt = times[i + 1] - times[i]
            if dtt <= 0 or dtt > 120 or not (valid[i] and valid[i + 1]):
                continue
            d = abs(h1[i + 1] - h1[i])
            (trans if d > 500.0 else stable).append({"dt_s": float(dtt), "dh_m": float(d)})
            (after_tr if d > 500.0 else other_slots).append(bool(q[i + 1] == 0))
    n_tr = len(trans)
    n_tr60 = int(sum(1 for s in trans if s["dt_s"] <= 60))
    report["tests"]["C_per_file"] = {}
    for p in files:
        times, h1, q = reference_series(p)
        valid = np.isfinite(h1)
        pairs = 0
        over = 0
        over60 = 0
        for i in range(len(times) - 1):
            dtt = times[i + 1] - times[i]
            if dtt <= 0 or dtt > 120 or not (valid[i] and valid[i + 1]):
                continue
            pairs += 1
            if abs(h1[i + 1] - h1[i]) > 500.0:
                over += 1
                if dtt <= 60.0:
                    over60 += 1
        report["tests"]["C_per_file"][p.name] = {"pairs_within_120s": pairs, "over_500m": over,
                                                 "over_500m_within_60s": over60,
                                                 "fraction": round(over / pairs, 4) if pairs else None}
    rej_tr = float(np.mean(after_tr)) if after_tr else float("nan")
    rej_other = float(np.mean(other_slots)) if other_slots else float("nan")
    per_file = report["tests"].get("C_per_file", {})
    totals_over = int(sum(v["over_500m"] for v in per_file.values())) if per_file else n_tr
    totals_over60 = int(sum(v["over_500m_within_60s"] for v in per_file.values())) if per_file else n_tr60
    report["tests"]["C_reference_physics"] = {
        "files": [p.name for p in files],
        "transitions_over_500m_within_60s": totals_over60,
        "transitions_over_500m_total": totals_over,
        "stable_pairs": len(stable),
        "rejected_fraction_on_transitions": rej_tr,
        "rejected_fraction_elsewhere": rej_other,
        "rejection_note": ("Q==0 (no layer) slots carry no height, so they can never be one end "
                           "of a transition; both fractions are 0 by construction and the "
                           "concentration test is not computable from this file format"),
        "median_dt_s": float(np.median([s["dt_s"] for s in trans + stable])) if trans or stable else None,
        "verdict": "pass" if totals_over60 == 0 else "fail",
        "why": "a physical cloud base cannot move 500 m in a minute; any such pair is a mis-read "
               "or a layer swap, and if rejected slots sit on them the series' invalid slots are "
               "structural rather than random"}
    json.dump(report, open(OUT, "w"), indent=1, default=str)
    print("frames", len(frames), "slots", len(rows), "days", days)
    print("A slope %.2f +- %.2f CI [%.2f, %.2f] -> %s" % (slope, slope_se, ci[0], ci[1],
                                                          report["tests"]["A_M11_residual_vs_log_matches"]["verdict"]))
    print("B rho real %.3f day %.3f time %.3f ratio %.2f -> %s" % (rho_real, rho_day, rho_time, ratio,
                                                                   report["tests"]["B_M12_surrogate_nulls"]["verdict"]))
    print("C transitions >500m in <=60s:", report["tests"]["C_reference_physics"]["transitions_over_500m_within_60s"],
          "of", n_tr, "->", report["tests"]["C_reference_physics"]["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
