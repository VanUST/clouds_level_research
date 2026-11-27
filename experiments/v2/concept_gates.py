# PURPOSE: The three concept gates, measured correctly. A (M11): does the stereo-minus-
#          reference residual grow with log(match count) once H_ref and the day are held
#          fixed - and is the regression degenerate (condition number, within-day spread of
#          log n)? B (M12): the real disparity-reference association against a REAL null -
#          day permutation over eight days (>=1000 permutations) and a within-day reference
#          shift of up to one hour - with the ratio to the 95th percentile named. C: the
#          reference's jumps, counted on the raw series and on the adopted 45 s hysteresis
#          series (500 m, 3 slots, concatenated), because the raw 2.9 % of jumps are layer
#          switches, not advection.
# INPUTS: ~/.cache/cbh/multiday/dumps/<day>_<matcher>.npz (restored from the archives by
#         experiments/gt/multiday_invariance.py --stage sample|match); the daily DOL-2 files
#         parsed through cbh.sources.ceilometer.
# OUTPUTS: experiments/v2/concept_gates.json (deterministic, seed 20261124), verdicts on stdout.
# KEYWORDS: concept_gates, M11, M12, hysteresis, permutation_null, degenerate_regression
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "concept_gates.json"
DUMPS = Path.home() / ".cache" / "cbh" / "multiday" / "dumps"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
DAYS = ["2025-05-15", "2025-05-18", "2025-05-21", "2025-05-24",
        "2025-05-28", "2025-05-31", "2025-06-03", "2025-06-06"]
MATCHERS = ("roma", "kornia_loftr")
F_PX, B_M, ZENITH_OFFSET = 654.0, 45.0, 1.36

sys.path.insert(0, str(REPO / "src"))
from cbh.conventions import (  # noqa: E402  (the convention itself, not a copy of its numbers)
    CROP_PX,
    R_MASK_PX as R_MASK,
    crop_origin,
    sensor_centre,
)

ORIG_PX = 1920                                   # the archive's frozen sensor size, px
CROP_CENTRE = CROP_PX / 2.0                      # the crop's own centre, in crop pixels
# The archive cropped around CAMERA 1 (the sensor centre); the current dumps crop around camera 2
# (694, 645). The difference is c2 - c1 and does not enter du, which is why it went unnoticed.
_CORNER = crop_origin(sensor_centre(ORIG_PX), CROP_PX)
CROP_ORIGIN = int(_CORNER[0])                    # 640 px on both axes of the square crop
MSK_OFFSET_S = 3 * 3600.0
SEED = 20261124
N_PERM, N_SHIFT = 2000, 2000
JUMP_M, JUMP_SLOTS, JUMP_DT_S = 500.0, 3, 60.0


def dump_frames(path):
    """Per frame: stamp, match count, median crop disparity and the matches themselves, carried
    into the full 1920 frame the model works in.  kp1/kp2 are stored in the 640 centre crop
    (multiday_invariance.py: center_crop of the 1920 image), so the frame offset is
    crop_origin(sensor_centre(), CROP_PX) = 640 px on both axes; du is unchanged by the shift."""
    with np.load(path, allow_pickle=True) as d:
        keys = set(d.files)
        stamps = [str(s) for s in d["stamps"]]
        a_key = "kp1" if "kp1" in keys else "uv"
        a_list, b_list = list(d[a_key]), list(d["kp2"])
    out = []
    for stamp, a, b in zip(stamps, a_list, b_list):
        a = np.asarray(a, float).reshape(-1, 2)
        b = np.asarray(b, float).reshape(-1, 2)
        if len(a) == 0 or len(a) != len(b):
            continue
        du = a[:, 0] - b[:, 0]                       # crop coordinates: the shift cancels
        r = np.hypot(a[:, 0] - CROP_CENTRE, a[:, 1] - CROP_CENTRE)
        keep = r <= R_MASK
        if keep.sum() < 20:
            continue
        out.append({"stamp": stamp, "n": int(keep.sum()), "du": float(np.median(du[keep])),
                    "u1": a[:, 0][keep] + CROP_ORIGIN, "v1": a[:, 1][keep] + CROP_ORIGIN,
                    "du_all": du[keep]})
    return out


def hysteresis_day(date):
    """The adopted series (docs/data/ceilometer-gt-audit.md §4): the level holds until a
    >500 m change persists 3 slots; a gap (sentinel / no layer) resets the streak."""
    from cbh.sources.ceilometer import parse_ceilometer_log
    path = SCILO / ("Zve_Sci_" + date.replace("-", "")[2:] + ".txt")
    samples = sorted(parse_ceilometer_log(path), key=lambda s: s.time)
    times, base, streak = [], [], 0
    level = None
    for s in samples:
        h = s.h1
        if h is None or h >= 9990:
            times.append(s.time.timestamp()); base.append(np.nan if level is None else level)
            candidate, streak = None, 0
            continue
        if level is None:
            level = h
        elif abs(h - level) > JUMP_M:
            streak += 1
            if streak >= JUMP_SLOTS:
                level = h
                streak = 0
        else:
            streak = 0
        times.append(s.time.timestamp()); base.append(level)
    return np.array(times), np.array(base, float)


def rho(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    rx = rx - rx.mean(); ry = ry - ry.mean()
    den = math.sqrt(float((rx ** 2).sum() * (ry ** 2).sum()))
    return float((rx * ry).sum() / den) if den else float("nan")


def height(du):
    """The closed formula H = B / tan((|du| - 1.36) / f). Kept only as the record of what
    h_stereo used to be; the rows below take h_stereo from the pipeline's own fit."""
    return B_M / math.tan(max(abs(du) - ZENITH_OFFSET, 0.2) / F_PX)


def build_rows(series, params):
    """One row per matched frame.  h_stereo is the robust fit on that frame's own matches
    (fit_height, the full fisheye projection); h_closed keeps the closed formula for the
    before/after record in experiments/v2/roll_fix.json."""
    from cbh.geometry.fit import fit_height
    rows, refused = [], 0
    for date in DAYS:
        if date not in series:
            continue
        times, base = series[date]
        for matcher in MATCHERS:
            path = DUMPS / f"{date}_{matcher}.npz"
            if not path.is_file():
                continue
            for f in dump_frames(path):
                if not (3.0 <= f["du"] <= 45.0):
                    continue
                t = dt.datetime.strptime(f["stamp"], "img-%Y-%m-%dT%H-%M-%S").timestamp() + MSK_OFFSET_S
                if not (times[0] <= t <= times[-1]):
                    continue
                href = float(np.interp(t, times, base))
                if not np.isfinite(href):
                    continue
                fit = fit_height(f["u1"], f["v1"], f["du_all"], np.ones(len(f["du_all"])),
                                 params, min_matches=50)
                ok = fit.get("status") == "ok"
                refused += 0 if ok else 1
                rows.append({"day": date, "matcher": matcher, "n": f["n"], "du": f["du"],
                             "h_stereo": float(fit["H_m"]) if ok else None,
                             "h_closed": height(f["du"]),
                             "rms_px": float(fit["rms_px"]) if ok else None, "h_ref": href, "t": t})
    return rows, refused


def ols(y, X):
    sol, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ sol
    dof = max(1, len(y) - X.shape[1])
    cov = float(resid @ resid / dof) * np.linalg.pinv(X.T @ X)
    return sol, np.sqrt(np.clip(np.diag(cov), 0, None)), float(np.linalg.cond(X))


def test_a(rows, matcher):
    # the residual needs a stereo height, so only the frames the fit accepted enter here
    sub = [r for r in rows if r["matcher"] == matcher and r["h_stereo"] is not None]
    if len(sub) < 50:
        return {"verdict": "inconclusive", "why": f"only {len(sub)} slots for {matcher}"}
    days = sorted({r["day"] for r in sub})
    y = np.array([r["h_stereo"] - r["h_ref"] for r in sub])
    logn = np.array([math.log(r["n"]) for r in sub])
    href = np.array([r["h_ref"] for r in sub])
    dummies = np.array([[1.0 if r["day"] == d else 0.0 for d in days[1:]] for r in sub]).reshape(len(sub), -1)
    X = np.column_stack([np.ones(len(sub)), logn, href, dummies])
    sol, se, cond = ols(y, X)
    # Scale-free collinearity: unit-norm columns, so the condition number measures
    # dependence between regressors rather than the units of metres and dummies.
    norms = np.linalg.norm(X, axis=0); norms[norms == 0] = 1.0
    cond_scaled = float(np.linalg.cond(X / norms))
    slope, slope_se = float(sol[1]), float(se[1])
    ci = [slope - 1.96 * slope_se, slope + 1.96 * slope_se]
    per_day = {}
    for d in days:
        m = np.array([r["day"] == d for r in sub])
        if m.sum() < 20:
            continue
        Xd = np.column_stack([np.ones(int(m.sum())), logn[m], href[m]])
        sd, sde, _ = ols(y[m], Xd)
        per_day[d] = {"slope": float(sd[1]), "se": float(sde[1]), "n": int(m.sum()),
                      "log_n_sd": float(logn[m].std())}
    logn_spread = float(np.median([v["log_n_sd"] for v in per_day.values()])) if per_day else float("nan")
    signs = [v["slope"] for v in per_day.values() if np.isfinite(v["slope"])]
    degenerate = bool(cond_scaled > 1e4 or logn_spread < 0.05)
    if degenerate:
        verdict, why = "inconclusive", (f"degenerate: scaled condition number {cond_scaled:.3g}, "
                                        f"median within-day log n sd {logn_spread:.3f}")
    elif ci[0] > 0:
        verdict, why = "fail", "residual grows significantly with log(match count)"
    elif ci[1] < 0:
        verdict, why = "pass", "residual falls with log(match count); no optical-thickness growth"
    else:
        verdict, why = "pass", "slope indistinguishable from zero at 95 %"
    return {"matcher": matcher, "n": len(sub), "days": days,
            "slope_m_per_log_match": slope, "slope_se": slope_se, "ci95": ci,
            "condition_number": cond, "condition_number_scaled": cond_scaled,
            "median_within_day_log_n_sd": logn_spread,
            "degenerate": degenerate, "per_day_slope": per_day,
            "sign_consistent": bool(all(s > 0 for s in signs) or all(s < 0 for s in signs)),
            "residual_median_m": float(np.median(y)),
            "rho_residual_logn": rho(y, logn), "verdict": verdict, "why": why}


def test_b(rows, matcher):
    sub = [r for r in rows if r["matcher"] == matcher]
    if len(sub) < 50:
        return {"verdict": "inconclusive", "why": f"only {len(sub)} slots for {matcher}"}
    days = sorted({r["day"] for r in sub})
    if len(days) < 8:
        return {"verdict": "inconclusive", "why": f"only {len(days)} days; day permutation is not a null"}
    du = np.array([r["du"] for r in sub])
    ref = np.array([r["h_ref"] for r in sub])
    real = rho(du, ref)
    rng = np.random.default_rng(SEED)
    day_idx = np.array([days.index(r["day"]) for r in sub])
    # Null 1: permute the day -> reference block mapping (>=1000 permutations).
    null_day = []
    blocks = [np.where(day_idx == i)[0] for i in range(len(days))]
    for _ in range(N_PERM):
        perm = rng.permutation(len(days))
        shuffled = ref.copy()
        for i, j in enumerate(perm):
            src = ref[blocks[j]]
            shuffled[blocks[i]] = rng.choice(src, size=len(blocks[i]), replace=True)
        null_day.append(rho(du, shuffled))
    # Null 2: shift the reference within each day by up to one hour.
    null_shift = []
    for _ in range(N_SHIFT):
        shifted = ref.copy()
        for b in blocks:
            if len(b) < 3:
                continue
            k = int(rng.integers(-3600 // 180, 3600 // 180 + 1))   # 180 s cadence
            shifted[b] = np.roll(ref[b], k)
        null_shift.append(rho(du, shifted))
    pooled = np.array(null_day + null_shift)
    p95 = float(np.percentile(np.abs(pooled), 95))
    ratio = abs(real) / p95 if p95 else float("nan")
    verdict = "pass" if ratio >= 2.0 else "fail"
    return {"matcher": matcher, "n": len(sub), "days": len(days),
            "rho_real": real,
            "null_day": {"mean": float(np.mean(null_day)), "p95_abs": float(np.percentile(np.abs(null_day), 95)),
                         "permutations": N_PERM},
            "null_shift_1h": {"mean": float(np.mean(null_shift)),
                              "p95_abs": float(np.percentile(np.abs(null_shift), 95)),
                              "shifts": N_SHIFT},
            "null_pooled_p95_abs": p95, "ratio_real_to_p95": ratio, "threshold": 2.0,
            "verdict": verdict,
            "why": ("the real association exceeds the 95th percentile of the nulls by >= 2x"
                    if verdict == "pass" else
                    "the real association does not exceed the null 95th percentile by 2x")}


def test_c():
    raw_pairs = raw_over = raw_over60 = 0
    sm_pairs = sm_over = sm_over60 = 0
    per_file = {}
    files = sorted(SCILO.glob("Zve_Sci_250[5-9]*.txt")) + sorted(SCILO.glob("Zve_Sci_251*.txt"))
    for p in files:
        date = "20" + p.stem.split("_")[-1][:2] + "-" + p.stem.split("_")[-1][2:4] + "-" + p.stem.split("_")[-1][4:6]
        try:
            from cbh.sources.ceilometer import parse_ceilometer_log
            samples = parse_ceilometer_log(p)
        except Exception:
            continue
        times = np.array([s.time.timestamp() for s in samples])
        h1 = np.array([np.nan if s.h1 is None or s.h1 >= 9990 else s.h1 for s in samples], float)
        order = np.argsort(times)
        times, h1 = times[order], h1[order]
        # smoothed series over the same day
        level, streak, sm = None, 0, []
        for h in h1:
            if not np.isfinite(h):
                streak = 0; sm.append(np.nan if level is None else level); continue
            if level is None:
                level = h
            elif abs(h - level) > JUMP_M:
                streak += 1
                if streak >= JUMP_SLOTS:
                    level = h; streak = 0
            else:
                streak = 0
            sm.append(level)
        sm = np.array(sm, float)
        n_raw = n_sm = 0
        for i in range(len(times) - 1):
            dtt = times[i + 1] - times[i]
            if dtt <= 0 or dtt > 120:
                continue
            if np.isfinite(h1[i]) and np.isfinite(h1[i + 1]):
                raw_pairs += 1
                if abs(h1[i + 1] - h1[i]) > JUMP_M:
                    raw_over += 1
                    if dtt <= JUMP_DT_S:
                        raw_over60 += 1
            if np.isfinite(sm[i]) and np.isfinite(sm[i + 1]):
                sm_pairs += 1
                if abs(sm[i + 1] - sm[i]) > JUMP_M:
                    sm_over += 1
                    if dtt <= JUMP_DT_S:
                        sm_over60 += 1
        per_file[p.name] = {"raw_over_500m": raw_over, "smoothed_over_500m": sm_over}
    verdict = "pass" if sm_over60 == 0 else "fail"
    return {"files": len(files), "raw": {"pairs": raw_pairs, "over_500m": raw_over,
                                         "over_500m_within_60s": raw_over60},
            "smoothed_500m_3slots": {"pairs": sm_pairs, "over_500m": sm_over,
                                     "over_500m_within_60s": sm_over60},
            "per_file": per_file, "verdict": verdict,
            "why": ("the smoothed, concatenated series has no jump above 500 m in a minute"
                    if verdict == "pass" else
                    "the smoothed series still jumps above 500 m within a minute")}


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.params import load
    params = load(CALIB)
    series = {}
    for date in DAYS:
        p = SCILO / ("Zve_Sci_" + date.replace("-", "")[2:] + ".txt")
        if p.is_file():
            series[date] = hysteresis_day(date)
    rows, refused = build_rows(series, params)
    dumps = sorted(p.name for p in DUMPS.glob("*.npz")) if DUMPS.is_dir() else []
    report = {"seed": SEED, "dumps": {"dir": str(DUMPS), "files": dumps, "count": len(dumps)},
              "slots": len(rows), "tests": {}}
    if rows:
        fitted = [r for r in rows if r["h_stereo"] is not None]
        hs = np.array([r["h_stereo"] for r in fitted])
        hc = np.array([r["h_closed"] for r in fitted])
        report["h_stereo"] = {
            "rows": len(rows), "fitted": len(fitted), "refused": refused,
            "median_fit_m": round(float(np.median(hs)), 1),
            "median_closed_m": round(float(np.median(hc)), 1),
            "median_abs_diff_m": round(float(np.median(np.abs(hs - hc))), 1),
            "p90_abs_diff_m": round(float(np.percentile(np.abs(hs - hc), 90)), 1),
            "median_ratio_fit_over_closed": round(float(np.median(hs / hc)), 3),
            "crop_origin_px": CROP_ORIGIN,
            "why": "h_stereo is fit_height on the frame's own matches through the full fisheye "
                   "model; h_closed keeps the closed formula B/tan((|du|-1.36)/f) for the record"}
    report["tests"]["A_M11"] = {m: test_a(rows, m) for m in MATCHERS}
    report["tests"]["A_M11"] = {m: test_a(rows, m) for m in MATCHERS}
    report["tests"]["B_M12"] = {m: test_b(rows, m) for m in MATCHERS}
    report["tests"]["C_reference_physics"] = test_c()
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(f"dumps {len(dumps)} slots {len(rows)} fitted {report.get('h_stereo', {}).get('fitted')} "
          f"refused {refused}")
    if "h_stereo" in report:
        print("h_stereo (m):", report["h_stereo"])
    for m in MATCHERS:
        a, b = report["tests"]["A_M11"][m], report["tests"]["B_M12"][m]
        print(f"A[{m}] {a.get('slope_m_per_log_match')} +- {a.get('slope_se')} "
              f"cond={a.get('condition_number')} -> {a['verdict']}")
        print(f"B[{m}] rho={b.get('rho_real')} null95={b.get('null_pooled_p95_abs')} "
              f"ratio={b.get('ratio_real_to_p95')} -> {b['verdict']}")
    c = report["tests"]["C_reference_physics"]
    print(f"C raw>60s={c['raw']['over_500m_within_60s']} smoothed>60s={c['smoothed_500m_3slots']['over_500m_within_60s']} -> {c['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
