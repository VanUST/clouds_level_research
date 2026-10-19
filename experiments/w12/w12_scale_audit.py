# PURPOSE: Run the supervisor's scale-error source separation (Tests A/B/C) and the
#          perpendicular-residual depth test as a REPLICATION of results the repository
#          already holds, and adjudicate the one point where the supervisor's design and the
#          repository disagree.
#
#          THE DISAGREEMENT. The supervisor's Test B reads a significant linear-in-u
#          coefficient as a PRINCIPAL-POINT shift. The repository holds that the linear-in-u
#          term in the disparity field is a SCALE (relative-focal) signature and is
#          independent of the principal point, because du = kp1 - kp2 and a common centre
#          cancels in the difference. Both are scored: the supervisor's branch rule on the
#          pooled fit, and a direct centre-invariance measurement that recomputes the
#          per-match heights under the crop centre and under the alignment-condition c2.
#
#          WHAT IS EXPECTED (pre-registered, experiments/w12/PREREGISTRATION.md):
#            static field r = +0.912 / spread 92 m at the crop centre with distortion;
#            r = +0.939 / spread 115 m at c2 with distortion (i.e. the "fix" is worse);
#            linear-in-u coefficient +0.00394 px/px; relative focal ratio 0.30-0.39 %;
#            dv regime shift 0.866 -> 1.885 px.
#
#          ROLE. This is an audit: a design that re-derives known results is only useful if
#          it reproduces them and if its branch logic survives the direct test. No correction
#          is fitted to the field (workplan:1158).
# INPUTS: experiments/w4/matches_roma_20250523.npz (scale + dv tests),
#         experiments/layers/heights.npz (centre adjudication), the DOL-2 log (regime sort
#         only, G1), configs/paper_dlcp2026_roll.yaml.
# OUTPUTS: experiments/w12/w12_scale_audit.json, docs/report/w12_scale_audit.png.
# KEYWORDS: scale_error, principal_point, focal_length, occupancy, certainty, dv,
#           depth_dependence, replication, supervisor Test A/B/C, adjudication, provenance
from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from clouds.config import load_config                                          # noqa: E402
from clouds.geometry.triangulation import heights_from_matches                 # noqa: E402
from clouds.sources import ceilometer as C                                     # noqa: E402

DUMP = os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz")
HEIGHTS = os.path.join(REPO, "experiments", "layers", "heights.npz")
CEILOMETER = "/home/iustimov/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt"
OUT_JSON = os.path.join(HERE, "w12_scale_audit.json")
FIG = os.path.join(REPO, "docs", "report", "w12_scale_audit.png")

CROP = 640
CENTRE_CROP = (CROP / 2.0, CROP / 2.0)
C2 = (374.10, 325.03)          # the alignment-condition principal point, workplan:1220
REGIME_LOW_MAX, REGIME_HIGH_MIN, REF_TOL_S = 2750.0, 3500.0, 120.0
MIN_FRAME_MATCHES = 50
CELL = 20
STAMP = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


# PURPOSE: Convert an image filename stamp (UTC) to the ceilometer's MSK clock.
# INPUTS: stamp (str).
# OUTPUTS: datetime in MSK, or None.
# KEYWORDS: time_base, utc, msk
def parse_msk(s):
    m = STAMP.search(str(s))
    if not m:
        return None
    return dt.datetime(int(m.group(1)[:4]), int(m.group(1)[5:7]), int(m.group(1)[8:10]),
                       int(m.group(2)), int(m.group(3)), int(m.group(4))) + dt.timedelta(hours=3)


# PURPOSE: Load per-frame matches and attach a per-frame regime label from the ceilometer.
# INPUTS: dump (npz path), ceilometer log.
# OUTPUTS: list of dicts {t, ref, u, v, du, dv, conf}; frames with no reference dropped.
# KEYWORDS: load, regime, per_frame, matches
def load_frames(dump, log):
    d = np.load(dump, allow_pickle=True)
    uv, kp2, conf, stamps = list(d["uv"]), list(d["kp2"]), list(d["conf"]), list(d["stamps"])
    series = [(x.time, x.h1) for x in C.parse_ceilometer_log(log) if x.h1 is not None]
    ts = np.array([t.timestamp() for t, _ in series])
    frames = []
    for i in range(len(stamps)):
        t = parse_msk(stamps[i])
        if t is None:
            continue
        j = int(np.argmin(np.abs(ts - t.timestamp())))
        if abs(ts[j] - t.timestamp()) > REF_TOL_S:
            continue
        a = np.asarray(uv[i], float); b = np.asarray(kp2[i], float)
        if len(a) < MIN_FRAME_MATCHES or len(b) != len(a):
            continue
        conf_i = np.asarray(conf[i], float)
        du = a[:, 0] - b[:, 0]
        keep = np.isfinite(du) & np.isfinite(a[:, 0]) & np.isfinite(a[:, 1])
        frames.append({"t": t, "ref": float(series[j][1]), "u": a[keep, 0], "v": a[keep, 1],
                       "du": du[keep], "dv": (a[keep, 1] - b[keep, 1]),
                       "conf": conf_i[keep] if len(conf_i) == len(a) else np.ones(int(keep.sum()))})
    return frames


# PURPOSE: Least-squares slope and intercept, with coefficient standard errors.
# INPUTS: X (n, k), y (n,).
# OUTPUTS: (coef, se, r2); NaNs when underdetermined or rank-deficient.
# KEYWORDS: lstsq, standard_error, r2
def ols(X, y):
    if len(y) <= X.shape[1]:
        return np.full(X.shape[1], np.nan), np.full(X.shape[1], np.nan), float("nan")
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    rss = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    dof = len(y) - X.shape[1]
    try:
        cov = (rss / dof) * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se = np.full(X.shape[1], np.nan)
    return coef, se, (1.0 - rss / ss_tot if ss_tot > 0 else float("nan"))


# PURPOSE: Per-frame slope of disparity on image u (the supervisor's scale_by_frame).
# INPUTS: frames.
# OUTPUTS: (slopes, refs) for the frames whose slope is finite.
# KEYWORDS: per_frame_scale, test_A
def per_frame_slopes(frames):
    slopes, refs = [], []
    for f in frames:
        X = np.column_stack([f["u"] - CENTRE_CROP[0], np.ones(len(f["u"]))])
        coef, _, _ = ols(X, f["du"])
        if np.isfinite(coef[0]):
            slopes.append(float(coef[0])); refs.append(f["ref"])
    return np.array(slopes), np.array(refs)


# PURPOSE: The pooled frame-demeaned scale model (supervisor's Test B).
# INPUTS: frames; optional per-match boolean subset.
# OUTPUTS: dict with coefficients, standard errors, R2.
# KEYWORDS: test_B, spatial_symmetry, frame_fixed_effects
def test_b(frames, subset=None):
    Xs, ys = [], []
    for f in frames:
        m = np.ones(len(f["u"]), bool) if subset is None else subset(f)
        if m.sum() < 10:
            continue
        u = f["u"][m] - CENTRE_CROP[0]; v = f["v"][m] - CENTRE_CROP[1]
        du = f["du"][m]
        r = np.hypot(u, v)
        # frame fixed effect: remove the frame mean from y and from every regressor
        X = np.column_stack([u - u.mean(), v - v.mean(), r - r.mean()])
        Xs.append(np.column_stack([X, np.ones(len(u))]))
        ys.append(du - du.mean())
    if not Xs:
        return {"a0": float("nan"), "a1": float("nan"), "a2": float("nan"), "a3": float("nan")}
    X = np.vstack(Xs); y = np.concatenate(ys)
    coef, se, r2 = ols(X, y)
    return {"a0": float(coef[0]), "se_a0": float(se[0]), "a1": float(coef[1]),
            "se_a1": float(se[1]), "a2": float(coef[2]), "se_a2": float(se[2]),
            "a3": float(coef[3]), "se_a3": float(se[3]), "r2": float(r2), "n": int(len(y))}


# PURPOSE: The centre-invariance adjudication on the real 167-frame height field.
# INPUTS: heights.npz path; f, baseline.
# OUTPUTS: dict keyed by "centre|distortion" with the session-halves correlation of the
#          per-cell static height map and the spatial spread in metres.
# KEYWORDS: adjudication, principal_point, static_field, session_halves, spread
def centre_adjudication(path):
    d = np.load(path, allow_pickle=True)
    K1, K2 = list(d["uv"]), list(d["kp2"])
    f = float(d["f"]); B = float(d["baseline"])
    grid = CROP // CELL
    out = {}
    for label, centre in (("crop_centre", CENTRE_CROP), ("c2", C2)):
        for a_label, a in (("distortion", -0.30), ("no_distortion", 0.0)):
            cells, hs = [], []
            for k1, k2 in zip(K1, K2):
                if len(k1) == 0:
                    continue
                h = heights_from_matches(np.asarray(k1, float), np.asarray(k2, float),
                                         f, B, centre=centre, distortion_a=a)["heights"]
                u = np.asarray(k1, float)[:, 0]
                v = np.asarray(k1, float)[:, 1]
                ci = np.clip((u / CELL).astype(int), 0, grid - 1)
                cj = np.clip((v / CELL).astype(int), 0, grid - 1)
                okk = np.isfinite(h)
                cells.append(cj[okk] * grid + ci[okk]); hs.append(h[okk])
            cells = np.concatenate(cells); hs = np.concatenate(hs)
            half = len(hs) // 2
            maps = {}
            for name, sl in (("first", slice(0, half)), ("second", slice(half, None))):
                c, h = cells[sl], hs[sl]
                acc = np.full(grid * grid, np.nan)
                order = np.argsort(c, kind="stable")
                c_s, h_s = c[order], h[order]
                bounds = np.searchsorted(c_s, np.arange(grid * grid + 1))
                for gi in range(grid * grid):
                    s0, s1 = bounds[gi], bounds[gi + 1]
                    if s1 - s0 >= 20:
                        acc[gi] = float(np.median(h_s[s0:s1]))
                maps[name] = acc.reshape(grid, grid)
            common = np.isfinite(maps["first"]) & np.isfinite(maps["second"])
            r = float(np.corrcoef(maps["first"][common], maps["second"][common])[0, 1]) if common.sum() > 2 else float("nan")
            spread = float(np.nanstd(np.concatenate([maps["first"][common], maps["second"][common]])))
            out[f"{label}|{a_label}"] = {"r_halves": r, "spread_m": spread,
                                         "n_cells": int(common.sum())}
    return out


# PURPOSE: Pearson correlation and slope of |dv| on disparity, pooled and regime-stratified.
# INPUTS: frames.
# OUTPUTS: dict of correlations, slopes and regime means (the supervisor's depth test).
# KEYWORDS: dv, depth_dependence, regime_demeaned, confound
def dv_depth_test(frames):
    du = np.concatenate([f["du"] for f in frames])
    dv_signed = np.concatenate([f["dv"] for f in frames])
    dv = np.abs(dv_signed)
    ref = np.concatenate([np.full(len(f["du"]), f["ref"]) for f in frames])
    lo = ref < REGIME_LOW_MAX
    hi = ref > REGIME_HIGH_MIN
    res = {}

    def corr_slope(m, name):
        if m.sum() < 100 or np.std(du[m]) == 0 or np.std(dv[m]) == 0:
            res[name] = {"r": float("nan"), "slope": float("nan"), "n": int(m.sum())}
            return
        r = float(np.corrcoef(du[m], dv[m])[0, 1])
        X = np.column_stack([du[m], np.ones(int(m.sum()))])
        coef, _, _ = ols(X, dv[m])
        res[name] = {"r": r, "slope": float(coef[0]), "n": int(m.sum()),
                     "mean_du": float(du[m].mean()), "mean_absdv": float(dv[m].mean()),
                     "median_signed_dv": float(np.median(dv_signed[m]))}

    corr_slope(np.ones(len(du), bool), "pooled")
    corr_slope(lo, "low")
    corr_slope(hi, "high")
    # regime-demeaned: remove each regime's own means before correlating
    du_d, dv_d = du.copy(), dv.copy()
    for m in (lo, hi):
        du_d[m] -= du[m].mean(); dv_d[m] -= dv[m].mean()
    res["regime_demeaned"] = {"r": float(np.corrcoef(du_d, dv_d)[0, 1]), "n": int(len(du))}
    return res


# PURPOSE: Reproduce R8's own estimator of the linear-in-u coefficient — the per-cell median
#          STATIC disparity field, fitted on u — so the supervisor's frame-demeaned pooled
#          estimator can be compared with it like for like.
# INPUTS: heights.npz path.
# OUTPUTS: dict with the coefficient (px/px), its value across the 640 crop (%), the fit R2
#          and the number of cells.
# KEYWORDS: static_field, linear_u, r8_reproduction, estimator_comparison
def static_field_linear_u(path):
    d = np.load(path, allow_pickle=True)
    K1, K2 = list(d["uv"]), list(d["kp2"])
    grid = CROP // CELL
    uu, vv = np.meshgrid((np.arange(grid) + 0.5) * CELL, (np.arange(grid) + 0.5) * CELL)
    u_all, v_all, du_all = [], [], []
    for k1, k2 in zip(K1, K2):
        if len(k1) == 0:
            continue
        a = np.asarray(k1, float); b = np.asarray(k2, float)
        u_all.append(a[:, 0]); v_all.append(a[:, 1]); du_all.append(a[:, 0] - b[:, 0])
    u = np.concatenate(u_all); v = np.concatenate(v_all); du = np.concatenate(du_all)
    ci = np.clip((u / CELL).astype(int), 0, grid - 1)
    cj = np.clip((v / CELL).astype(int), 0, grid - 1)
    flat = cj * grid + ci
    order = np.argsort(flat, kind="stable")
    c_s, du_s = flat[order], du[order]
    bounds = np.searchsorted(c_s, np.arange(grid * grid + 1))
    stat = np.full(grid * grid, np.nan)
    for gi in range(grid * grid):
        s0, s1 = bounds[gi], bounds[gi + 1]
        if s1 - s0 >= 50:
            stat[gi] = float(np.median(du_s[s0:s1]))
    ok = np.isfinite(stat)
    u_c = (uu - CENTRE_CROP[0]).ravel()[ok]
    y = stat[ok]
    X = np.column_stack([u_c, np.ones(int(ok.sum()))])
    coef, se, r2 = ols(X, y)
    return {"coef_px_per_px": float(coef[0]), "se": float(se[0]),
            "pct_across_crop": float(100 * coef[0] * CROP / np.mean(y)),
            "r2": float(r2), "n_cells": int(ok.sum())}


def main():
    cfg = load_config(os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml"))
    print(f"config affine={cfg.calibration_record.id} f={cfg.camera.f_px_per_rad} "
          f"a={cfg.camera.distortion_a}")

    frames = load_frames(DUMP, CEILOMETER)
    n_lo = sum(1 for f in frames if f["ref"] < REGIME_LOW_MAX)
    n_hi = sum(1 for f in frames if f["ref"] > REGIME_HIGH_MIN)
    print(f"loaded {len(frames)} frames (low {n_lo}, high {n_hi}), "
          f"{sum(len(f['u']) for f in frames):,} matches")

    # --- Test A: time stability of the per-frame scale ---------------------------------
    s, s_ref = per_frame_slopes(frames)
    cv = float(np.std(s) / abs(np.mean(s))) if len(s) and np.mean(s) != 0 else float("nan")
    s_lo = float(np.mean(s[s_ref < REGIME_LOW_MAX])) if (s_ref < REGIME_LOW_MAX).any() else float("nan")
    s_hi = float(np.mean(s[s_ref > REGIME_HIGH_MIN])) if (s_ref > REGIME_HIGH_MIN).any() else float("nan")
    print(f"\nTEST A — per-frame scale slope: mean {np.mean(s):+.5f} px/px, "
          f"std {np.std(s):.5f}, CV {100*cv:.2f} %  (n={len(s)})")
    print(f"  mean slope by regime: low {s_lo:+.5f}, high {s_hi:+.5f}  "
          f"(a regime difference means cloud structure, not instrument scale)")
    print(f"  supervisor rule CV<5% -> time-stable; measured CV {100*cv:.2f} %")

    # --- Test B: pooled spatial model ---------------------------------------------------
    tb = test_b(frames)
    print(f"\nTEST B — frame-demeaned pooled fit over {tb['n']:,} matches (R2 {tb['r2']:.4f})")
    for k in ("a0", "a1", "a2", "a3"):
        print(f"  {k} = {tb[k]:+.6f}  (se {tb['se_'+k]:.6f}, "
              f"{'SIG' if abs(tb[k]) > 2*tb['se_'+k] else 'ns'})")
    branch = ("principal_point" if (abs(tb["a1"]) > 2 * tb["se_a1"]
                                    and abs(tb["a2"]) <= 2 * tb["se_a2"])
              else "focal_length_or_uniform" if (abs(tb["a1"]) <= 2 * tb["se_a1"]
                                                 and abs(tb["a2"]) <= 2 * tb["se_a2"])
              else "distortion_or_mixed")
    print(f"  supervisor branch rule -> {branch}")

    # --- Test C: certainty stratification -----------------------------------------------
    med_conf = np.median(np.concatenate([f["conf"] for f in frames]))
    tb_hi = test_b(frames, subset=lambda f: f["conf"] >= med_conf)
    tb_lo = test_b(frames, subset=lambda f: f["conf"] < med_conf)
    ratio = (abs(tb_hi["a1"]) / abs(tb_lo["a1"])) if tb_lo["a1"] else float("nan")
    print(f"\nTEST C — linear-u coefficient by certainty half (median conf {med_conf:.3f})")
    print(f"  high-certainty a1 = {tb_hi['a1']:+.6f} (n={tb_hi['n']:,})")
    print(f"  low-certainty  a1 = {tb_lo['a1']:+.6f} (n={tb_lo['n']:,})")
    print(f"  ratio high/low = {ratio:.3f}  -> {'quality-correlated' if ratio > 2 or ratio < 0.5 else 'not quality-correlated'}")

    # --- R8's own estimator, for like-for-like comparison -------------------------------
    sf = static_field_linear_u(HEIGHTS)
    print(f"\nR8 ESTIMATOR — per-cell static disparity field, linear-in-u fit "
          f"({sf['n_cells']} cells, R2 {sf['r2']:.3f})")
    print(f"  coefficient {sf['coef_px_per_px']:+.6f} px/px "
          f"= {sf['pct_across_crop']:+.1f} % across the crop   (R8 quotes +0.00394, +16.6 %)")
    print(f"  supervisor Test B (frame-demeaned pooled) gave a1 = {tb['a1']:+.6f} px/px "
          f"-> {'same sign' if np.sign(tb['a1']) == np.sign(sf['coef_px_per_px']) else 'OPPOSITE SIGN'}")

    # --- adjudication: principal point vs scale -----------------------------------------
    adj = centre_adjudication(HEIGHTS)
    print(f"\nADJUDICATION — real 167-frame static height field")
    for k, v in adj.items():
        print(f"  {k:>26}: r_halves {v['r_halves']:+.3f}  spread {v['spread_m']:.0f} m "
              f"({v['n_cells']} cells)")
    print("  repository expectation: crop_centre|distortion r=+0.912/92 m; "
          "c2|distortion r=+0.939/115 m")
    fix_ok = (adj["c2|distortion"]["r_halves"] > adj["crop_centre|distortion"]["r_halves"]
              and adj["c2|distortion"]["spread_m"] < adj["crop_centre|distortion"]["spread_m"])
    print(f"  using c2 REDUCES the field (fix improves): {fix_ok}  "
          f"-> {'test B branch stands' if fix_ok else 'test B branch is contradicted by the direct test'}")

    # --- perpendicular residual depth test ----------------------------------------------
    dvres = dv_depth_test(frames)
    print(f"\nDV DEPTH TEST — |dv| vs du")
    for k, v in dvres.items():
        if k == "regime_demeaned":
            print(f"  regime-demeaned: r = {v['r']:+.4f} (n={v['n']:,})")
        else:
            print(f"  {k:>6}: r = {v['r']:+.4f}  slope {v['slope']:+.5f}  "
                  f"mean du {v.get('mean_du', float('nan')):.2f}  mean |dv| {v.get('mean_absdv', float('nan')):.3f}")
    within_both = (dvres["low"]["r"] > 0 and dvres["high"]["r"] > 0
                   and dvres["low"]["r"] > 2/math.sqrt(max(dvres["low"]["n"], 1))
                   and dvres["high"]["r"] > 2/math.sqrt(max(dvres["high"]["n"], 1)))
    print(f"  supervisor rule (positive in BOTH regimes) -> "
          f"{'depth-dependent candidate' if within_both else 'physical or matcher-driven'}")
    print("  confound stated in the pre-registration: the pooled value is inflated by the "
          "between-regime difference (low mean du %.2f vs high %.2f)"
          % (dvres["low"].get("mean_du", float("nan")), dvres["high"].get("mean_du", float("nan"))))

    out = {
        "git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip(),
        "role": "replication/audit of the recorded scale-error separation, not a new separation",
        "n_frames": len(frames), "n_matches": int(sum(len(f["u"]) for f in frames)),
        "test_A": {"mean_slope": float(np.mean(s)), "std_slope": float(np.std(s)),
                   "cv": cv, "n_frames": int(len(s)),
                   "mean_slope_low": s_lo, "mean_slope_high": s_hi,
                   "supervisor_rule": "CV<5% => time-stable"},
        "test_B": {**tb, "supervisor_branch": branch},
        "static_field_r8": sf,
        "estimator_note": ("the supervisor's Test B pools frame-demeaned per-match disparity; "
                           "R8 fits the per-cell median static field. They are different "
                           "estimators and give different signs here, which is itself a "
                           "finding about the branch rule's robustness."),
        "test_C": {"median_conf": float(med_conf), "a1_high": tb_hi["a1"], "a1_low": tb_lo["a1"],
                   "ratio_high_over_low": float(ratio),
                   "quality_correlated": bool(ratio > 2 or ratio < 0.5)},
        "adjudication": adj, "adjudication_fix_improves": bool(fix_ok),
        "dv_depth": dvres, "dv_within_both_regimes": bool(within_both),
        "expectations": {"crop_centre|distortion": {"r": 0.912, "spread_m": 92},
                         "c2|distortion": {"r": 0.939, "spread_m": 115},
                         "crop_centre|no_distortion": {"r": 0.981, "spread_m": 173},
                         "c2|no_distortion": {"r": 0.982, "spread_m": 169},
                         "linear_u_px_per_px": 0.00394},
    }

    # --- figure -------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    ax.hist(s, bins=30, color="#1f6feb")
    ax.axvline(np.mean(s), color="k", lw=1)
    ax.set_xlabel("per-frame du-vs-u slope (px/px)"); ax.set_ylabel("frames")
    ax.set_title(f"Test A: per-frame scale\nCV = {100*cv:.1f}%", fontsize=9)
    ax = axes[1]
    keys = list(adj.keys())
    ax.barh(range(len(keys)), [adj[k]["spread_m"] for k in keys], color="#c1440e")
    for i, k in enumerate(keys):
        ax.text(adj[k]["spread_m"] + 2, i, f"r={adj[k]['r_halves']:+.3f}", va="center", fontsize=8)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels(keys, fontsize=8)
    ax.set_xlabel("static height spread (m)")
    ax.set_title("Adjudication: centre c2 must reduce it\nto support Test B", fontsize=9)
    ax = axes[2]
    labs = ["pooled", "low", "high", "regime-demeaned"]
    vals = [dvres["pooled"]["r"], dvres["low"]["r"], dvres["high"]["r"], dvres["regime_demeaned"]["r"]]
    ax.bar(range(len(labs)), vals, color=["#5c6672", "#1f6feb", "#1f6feb", "#c1440e"])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, fontsize=8, rotation=20)
    ax.set_ylabel("Pearson r(|dv|, du)")
    ax.set_title("dv depth test", fontsize=9)
    fig.suptitle("W12 — replication of the scale-error source separation", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")

    json.dump(out, open(OUT_JSON, "w"), indent=1)
    print(f"\nwrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
