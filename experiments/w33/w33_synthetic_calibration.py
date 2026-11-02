#!/usr/bin/env python
# PURPOSE: Test what happens to the cloud-base retrieval if the static linear-in-u
#          disparity gradient is assumed to be a rectification error and the calibration is
#          synthetically adjusted to remove it.
#
#          The gradient is fitted from the image coordinates alone (no ceilometer): per frame,
#          the median disparity is removed, the frame-demeaned matches are pooled into 20 px
#          cells, and the cell medians are regressed on (u-320) and (v-320). A horizontal
#          scale k = -b_u applied to camera 1's rectified coordinates nulls the u term by
#          construction. The same matches are then re-triangulated and the level, the level
#          inversion, the dynamics and the low/high-regime levels are re-measured.
#
#          The test is run in-sample (a sensitivity sweep), out of sample (5 contiguous
#          folds with a 300 s embargo, plus two half-splits), and as a full affine variant
#          that also nulls the linear v terms of du and dv. An ANTI variant (k = +b_u)
#          doubles the gradient and is the falsification control.
#
#          WHY THE ANALYTIC TRANSFORM IS VALID: an affine re-rectification of camera 1 maps
#          the stored correspondence (u1, v1) to A(u1, v1) exactly. The companion script
#          w33_validate_matcher.py re-rectifies 140 frames, re-runs RoMa and shows that the
#          static slope and the level move as the analytic transform predicts.
# INPUTS: --dump (8 h RoMa match dump), --w4 (2.22 h consistency dump), the DOL-2 log,
#         configs/paper_dlcp2026_roll.yaml (calibration identity + geometry).
# OUTPUTS: w33_result.json, w33_calibration_u_null.json, run_manifest.json, run.log,
#          docs/report/w33_synthetic_calibration.png.
# KEYWORDS: W33, synthetic calibration, rectification error, u-gradient, static field,
#           level inversion, out-of-sample, cross-validation, dose-response
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys

import numpy as np
from scipy.stats import spearmanr, t as tdist

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))

from clouds.config import load_config                                        # noqa: E402
from clouds.geometry.triangulation import heights_from_matches               # noqa: E402
from clouds.provenance import start_run                                      # noqa: E402
from clouds.sources import ceilometer as C                                   # noqa: E402

# --- fixed geometry and analysis constants ------------------------------------------------
CROP = 640.0
CENTRE = CROP / 2.0
CELL = 20.0
GRID = int(CROP / CELL)
F_PX = 654.0
B_M = 45.0
DIST_A = -0.30
BIN_S = 300.0
MIN_MATCHES = 100
MIN_REF = 3
OFFSET_S = 3 * 3600.0
LOW_REGIME_M = 3000.0
ST = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")

DEFAULT_DUMP = os.path.join(REPO, "experiments", "w28",
                            "matches_roma_full_20250523.npz")
DEFAULT_W4 = os.path.join(REPO, "experiments", "w4",
                          "matches_roma_20250523.npz")
DEFAULT_LOG = os.path.join("/home/iustimov/clouds_data", "Звенигород",
                           "scilometer", "Zve_Sci_250523.txt")
OUT_JSON = os.path.join(HERE, "w33_result.json")
CAL_JSON = os.path.join(HERE, "w33_calibration_u_null.json")
FIG = os.path.join(REPO, "docs", "report", "w33_synthetic_calibration.png")


# PURPOSE: Parse the UTC stamp embedded in an image filename.
# INPUTS: s (str) — a stamp such as "img-2025-05-23T08-00-00".
# OUTPUTS: naive datetime in UTC, or None when the pattern is absent.
# KEYWORDS: time, parse, stamp
def parse_stamp(s):
    m = ST.search(str(s))
    if not m:
        return None
    return dt.datetime(int(m.group(1)[:4]), int(m.group(1)[5:7]), int(m.group(1)[8:10]),
                       int(m.group(2)), int(m.group(3)), int(m.group(4)))


# PURPOSE: Build the DOL-2 reference series on the UTC clock.
# INPUTS: log path (str). The log is MSK; the established offset is +3 h.
# OUTPUTS: sorted list of (utc_timestamp, h1) and the timestamp array. Slots without
#          an H1 are dropped; no value is interpolated.
# KEYWORDS: ceilometer, reference, clock_offset, H1
def load_reference(log):
    series = C.parse_ceilometer_log(log)
    rows = sorted((x.time.timestamp() - OFFSET_S, float(x.h1))
                  for x in series if x.h1 is not None)
    return rows, np.array([t for t, _ in rows], float)


# PURPOSE: Pre-bin the reference exactly as W28 does, so the binned level series is
#          comparable to R-72 without re-reading the log in the scoring function.
# INPUTS: reference rows; bin width in seconds.
# OUTPUTS: dict bin_key -> median H1, for bins with at least MIN_REF samples.
# KEYWORDS: reference, binning, provenance, W28
def reference_bins(rows, bin_s=BIN_S):
    bins = {}
    for t, h in rows:
        bins.setdefault(int(t // bin_s), []).append(h)
    return {k: float(np.median(v)) for k, v in bins.items() if len(v) >= MIN_REF}


# PURPOSE: Effective sample size of an autocorrelated series (lag-1 AR(1) approximation),
#          the project's standard n_eff (R-72, W28).
# INPUTS: x (1-D array-like).
# OUTPUTS: float >= 1. Returns 1 for a constant or a series shorter than 4.
# KEYWORDS: n_eff, autocorrelation, effective_sample_size
def neff(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 4 or np.std(x) == 0:
        return 1.0
    r1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    r1 = max(min(r1, 0.999), -0.999)
    return max(1.0, len(x) * (1.0 - r1) / (1.0 + r1))


# PURPOSE: Two-sided p-value of a Spearman rho evaluated at an effective sample size.
# INPUTS: rho (float), n_eff (float).
# OUTPUTS: float in [0,1]. Clamps |rho| below 1 so the t statistic is finite.
# KEYWORDS: p_value, n_eff, spearman
def p_at_neff(rho, n_eff_value):
    df = max(float(n_eff_value) - 2.0, 1.0)
    rr = min(abs(float(rho)), 0.999999)
    t_stat = rr * np.sqrt(df / max(1.0 - rr * rr, 1e-12))
    return float(2.0 * (1.0 - tdist.cdf(t_stat, df)))


# PURPOSE: Critical |rho| at p = 0.05 for a given effective sample size.
# INPUTS: n_eff (float), alpha (float).
# OUTPUTS: float; the detection floor used by R-72 (0.370 at n_eff = 28.5).
# KEYWORDS: detection_floor, critical_rho
def critical_rho(n_eff_value, alpha=0.05):
    df = max(float(n_eff_value) - 2.0, 1.0)
    tc = float(tdist.ppf(1.0 - alpha / 2.0, df))
    return tc / np.sqrt(tc * tc + df)


# PURPOSE: Load a RoMa match dump and hoist its object arrays.
# INPUTS: path (str).
# OUTPUTS: (stamps, uv, kp2), each a Python list. The hoist matters: an NpzFile
#          decompresses a member on every __getitem__, and the loops here index it
#          thousands of times.
# KEYWORDS: load, npz, hoist, RoMa
def load_dump(path):
    d = np.load(path, allow_pickle=True)
    stamps = list(d["stamps"])
    uv = list(d["uv"])
    kp2 = list(d["kp2"])
    return stamps, uv, kp2


# PURPOSE: Return the reference value nearest to a frame time, within a tolerance.
# INPUTS: t (datetime), rows (list of (timestamp, h1)), ts (array), tol_s (float).
# OUTPUTS: float H1, or NaN when the nearest slot is farther than tol_s.
# KEYWORDS: reference, nearest, time_alignment
def nearest_reference(t, rows, ts, tol_s=120.0):
    j = np.searchsorted(ts, t.timestamp())
    cand = [x for x in (j - 1, j) if 0 <= x < len(ts)]
    if not cand:
        return float("nan")
    jj = min(cand, key=lambda k: abs(ts[k] - t.timestamp()))
    if abs(ts[jj] - t.timestamp()) > tol_s:
        return float("nan")
    return float(rows[jj][1])


# PURPOSE: Fit the static disparity field — the part that is fixed to the image rather
#          than moving with the cloud — and return its linear terms.
#
#          For each selected frame the frame median is removed from du and dv, so the fit
#          cannot see the level (the cloud) and measures only the static shape. The
#          frame-demeaned matches are pooled into 20 px cells, each cell's median is taken,
#          and those 1024 cell medians are regressed on (u-c), (v-c) and a constant.
# INPUTS: uv, kp2 (lists of Nx2), indices (frame indices to use), optional
#         params_by_frame (a dict or per-frame list of affine corrections applied before
#         fitting), subsample (matches per frame), min_cell (matches per cell), seed.
# OUTPUTS: dict with du coefficients [u, v, const], dv coefficients, R^2 for each,
#          spans across the crop, static standard deviations, and the cell arrays used
#          for the figure. Empty cells are skipped; a field with no cell above min_cell
#          raises ValueError rather than returning a silent zero.
# KEYWORDS: static_field, calibration, u_gradient, cell_median, regression
def fit_static(uv, kp2, indices, params_by_frame=None, subsample=2000,
               min_cell=2000, seed=33):
    rng = np.random.default_rng(seed)
    cids, ddu, ddv = [], [], []
    for i in indices:
        a = np.asarray(uv[i], float)
        b = np.asarray(kp2[i], float)
        if len(a) < MIN_MATCHES:
            continue
        if params_by_frame is not None:
            p = params_by_frame[i] if isinstance(params_by_frame, list) else params_by_frame
            a = apply_params(a, p)
        du = a[:, 0] - b[:, 0]
        dv = a[:, 1] - b[:, 1]
        ok = np.isfinite(du) & np.isfinite(dv)
        if ok.sum() < MIN_MATCHES:
            continue
        a = a[ok]
        du = du[ok]
        dv = dv[ok]
        med_du = float(np.median(du))
        med_dv = float(np.median(dv))
        idx = np.arange(len(du))
        if len(du) > subsample:
            idx = rng.choice(len(du), subsample, replace=False)
        u = a[idx, 0]
        v = a[idx, 1]
        ci = (np.clip((v // CELL).astype(int), 0, GRID - 1) * GRID
              + np.clip((u // CELL).astype(int), 0, GRID - 1))
        cids.append(ci)
        ddu.append(du[idx] - med_du)
        ddv.append(dv[idx] - med_dv)
    if not cids:
        raise ValueError("fit_static: no usable frames")
    cid = np.concatenate(cids)
    ddu = np.concatenate(ddu)
    ddv = np.concatenate(ddv)
    # Adapt the per-cell floor to the number of pooled matches: a quick or short run
    # has fewer than 2000 matches in every cell, and an absolute floor would leave no
    # cells at all. The full run still uses 2000.
    min_cell_eff = int(min(min_cell, max(50, len(cid) // (GRID * GRID * 2))))
    order = np.argsort(cid)
    cs = cid[order]
    ds = ddu[order]
    es = ddv[order]
    bounds = np.searchsorted(cs, np.arange(GRID * GRID + 1))
    uu, vv, zd, ze, nn = [], [], [], [], []
    for k in range(GRID * GRID):
        n = int(bounds[k + 1] - bounds[k])
        if n < min_cell_eff:
            continue
        uu.append(((k % GRID) + 0.5) * CELL - CENTRE)
        vv.append(((k // GRID) + 0.5) * CELL - CENTRE)
        zd.append(float(np.median(ds[bounds[k]:bounds[k + 1]])))
        ze.append(float(np.median(es[bounds[k]:bounds[k + 1]])))
        nn.append(n)
    if len(uu) < 10:
        raise ValueError(f"fit_static: only {len(uu)} cells above {min_cell_eff} matches")
    uu = np.array(uu)
    vv = np.array(vv)
    zd = np.array(zd)
    ze = np.array(ze)
    X = np.stack([uu, vv, np.ones_like(uu)], axis=1)
    cd, *_ = np.linalg.lstsq(X, zd, rcond=None)
    ce, *_ = np.linalg.lstsq(X, ze, rcond=None)
    pred_d = X @ cd
    pred_e = X @ ce
    ss_d = float(np.sum((zd - zd.mean()) ** 2))
    ss_e = float(np.sum((ze - ze.mean()) ** 2))
    return {
        "n_cells": int(len(uu)),
        "n_frames": int(len(indices)),
        "du_u": float(cd[0]), "du_v": float(cd[1]), "du_c": float(cd[2]),
        "dv_u": float(ce[0]), "dv_v": float(ce[1]), "dv_c": float(ce[2]),
        "du_span_u_px": float(cd[0] * CROP),
        "du_span_v_px": float(cd[1] * CROP),
        "dv_span_u_px": float(ce[0] * CROP),
        "dv_span_v_px": float(ce[1] * CROP),
        "du_r2": float(1.0 - np.sum((zd - pred_d) ** 2) / ss_d) if ss_d > 0 else float("nan"),
        "dv_r2": float(1.0 - np.sum((ze - pred_e) ** 2) / ss_e) if ss_e > 0 else float("nan"),
        "static_sd_du_px": float(np.std(zd)),
        "static_sd_dv_px": float(np.std(ze)),
        "u_cell": uu.tolist(), "v_cell": vv.tolist(),
        "du_cell": zd.tolist(), "dv_cell": ze.tolist(),
    }


# PURPOSE: Solve for the horizontal scale that makes the measured static u-gradient
#          zero, not merely the scale that cancels the first linear fit.
#
#          A one-step k = -b is not exact: the frame demean is applied after the correction,
#          and the corrected coordinates change the cell assignment, so the cell-median
#          slope of the corrected field is not zero (measured: 0.58 px left from a 4.73 px
#          ramp). The operational definition of "the calibration that eliminates the
#          gradient" is therefore the fixed point
#              k <- k - b_res(k),
#          where b_res(k) is the cell-median slope fitted on the corrected coordinates.
#          The iteration is over the same one-parameter family and uses no reference.
# INPUTS: uv, kp2, indices, subsample, min_cell, tol_px, max_iter.
# OUTPUTS: (k, final_static, history) — k is the scale; final_static is the fit on the
#          corrected coordinates; history records each iteration's k, b_res and span.
# KEYWORDS: fixed_point, calibration, u_gradient, nulling, iteration
def fit_u_null(uv, kp2, indices, subsample=2000, min_cell=2000, tol_px=0.01,
               max_iter=8):
    k = 0.0
    history = []
    final = None
    for it in range(max_iter):
        p = {"ku": k, "kv": 0.0, "s": 0.0, "r": 0.0, "tu": 0.0, "tv": 0.0}
        st = fit_static(uv, kp2, indices, params_by_frame=p,
                        subsample=subsample, min_cell=min_cell)
        history.append({"iteration": it, "k": float(k),
                        "residual_slope": float(st["du_u"]),
                        "residual_span_px": float(st["du_span_u_px"])})
        final = st
        if abs(st["du_span_u_px"]) < tol_px:
            break
        k += -float(st["du_u"])
    return float(k), final, history


# PURPOSE: Apply a synthetic affine correction to camera 1's rectified coordinates.
#          The transform is a horizontal/vertical scale plus shear about the crop centre
#          and a translation; a plain horizontal scale leaves k_v, s, r at zero.
# INPUTS: a (Nx2 array), p (dict or None with ku, kv, s, r, tu, tv), c (centre).
# OUTPUTS: (N,2) corrected coordinates. p=None is the identity; a zero dict is also
#          accepted and returns the input unchanged in value.
# KEYWORDS: affine, rectification, scale, shear, synthetic_calibration
def apply_params(a, p, c=CENTRE):
    if p is None:
        return a
    ku = float(p.get("ku", 0.0)); kv = float(p.get("kv", 0.0))
    s = float(p.get("s", 0.0)); r = float(p.get("r", 0.0))
    tu = float(p.get("tu", 0.0)); tv = float(p.get("tv", 0.0))
    if ku == 0.0 and kv == 0.0 and s == 0.0 and r == 0.0 and tu == 0.0 and tv == 0.0:
        return a
    u = a[:, 0]
    v = a[:, 1]
    u2 = c + (1.0 + ku) * (u - c) + s * (v - c) + tu
    v2 = c + (1.0 + kv) * (v - c) + r * (u - c) + tv
    return np.stack([u2, v2], axis=1)


# PURPOSE: Median disparity over a set of frames under a correction, used to choose the
#          translation that makes a variant level-preserving.
# INPUTS: uv, kp2, indices, params (dict).
# OUTPUTS: float median du over all usable matches in those frames.
# KEYWORDS: level_preserving, median, calibration
def pooled_median_du(uv, kp2, indices, params):
    vals = []
    for i in indices:
        a = apply_params(np.asarray(uv[i], float), params)
        b = np.asarray(kp2[i], float)
        du = a[:, 0] - b[:, 0]
        du = du[np.isfinite(du)]
        if len(du) >= MIN_MATCHES:
            vals.append(du)
    if not vals:
        return float("nan")
    return float(np.median(np.concatenate(vals)))


# PURPOSE: Build the correction parameters for a named variant from a fitted static field.
# INPUTS: static (fit_static output), family (str), uv/kp2/indices for the
#         level-preserving translation.
# OUTPUTS: dict of affine parameters. Families:
#          none, u_scale, u_scale_level, anti, double, full, offset_only.
# KEYWORDS: correction_family, scale, affine, level_preserving
def make_params(static, family, uv=None, kp2=None, indices=None, k_u=None):
    # k_u, when given, is the operational scale (the fixed point). Without it the
    # one-step scale -du_u is used.
    k_primary = float(k_u) if k_u is not None else -float(static["du_u"])
    b_uv = float(static["du_v"])
    b_vv = float(static["dv_v"])
    b_vu = float(static["dv_u"])
    if family == "none":
        return {"ku": 0.0, "kv": 0.0, "s": 0.0, "r": 0.0, "tu": 0.0, "tv": 0.0}
    if family == "u_scale":
        return {"ku": k_primary, "kv": 0.0, "s": 0.0, "r": 0.0, "tu": 0.0, "tv": 0.0}
    if family == "u_scale_level":
        p = {"ku": k_primary, "kv": 0.0, "s": 0.0, "r": 0.0, "tu": 0.0, "tv": 0.0}
        before = pooled_median_du(uv, kp2, indices, p)
        p["tu"] = float(before - pooled_median_du(uv, kp2, indices, p))
        return p
    if family == "anti":
        # the opposite scale: it doubles the observed gradient
        return {"ku": -k_primary, "kv": 0.0, "s": 0.0, "r": 0.0, "tu": 0.0, "tv": 0.0}
    if family == "double":
        # twice the nulling scale: it reverses the gradient
        return {"ku": 2.0 * k_primary, "kv": 0.0, "s": 0.0, "r": 0.0,
                "tu": 0.0, "tv": 0.0}
    if family == "offset_only":
        # a constant disparity offset with no scale: the placebo that changes the level
        # but not the gradient
        return {"ku": 0.0, "kv": 0.0, "s": 0.0, "r": 0.0,
                "tu": -float(static["du_c"]), "tv": 0.0}
    if family == "full":
        p = {"ku": k_primary, "s": -b_uv, "kv": -b_vv, "r": -b_vu,
             "tu": 0.0, "tv": 0.0}
        before_u = pooled_median_du(uv, kp2, indices, p)
        p["tu"] = float(before_u - pooled_median_du(uv, kp2, indices, p))
        return p
    raise ValueError(f"unknown correction family: {family}")


# PURPOSE: Score one correction variant on the same basis as W28/R-72: 300 s bins,
#          per-bin median and mean of the pooled per-match disparity, Spearman rho
#          against the reference, n_eff, and the n_eff-adjusted p-value.
#
#          Also returns per-frame medians and the regime split, which the level
#          inversion is actually about: low regime is reference H1 < 3000 m.
# INPUTS: uv, kp2, stamps, ref_rows, ref_ts, ref_bins, params_by_frame (dict or list),
#         frame_mask (optional bool array; only these frames are scored), name.
# OUTPUTS: dict of metrics; see the keys written into w33_result.json. A variant with
#          no bins returns {"error": ...} rather than a partially filled result.
# KEYWORDS: evaluate, binned, level, dynamics, regime, inversion
def evaluate(uv, kp2, stamps, ref_rows, ref_ts, ref_bins, params_by_frame,
             frame_mask=None, name=""):
    times = [parse_stamp(s) for s in stamps]
    bins = {}
    rows = []
    for i in range(len(stamps)):
        if frame_mask is not None and not frame_mask[i]:
            continue
        a = np.asarray(uv[i], float)
        if len(a) < MIN_MATCHES:
            continue
        p = params_by_frame[i] if isinstance(params_by_frame, list) else params_by_frame
        a = apply_params(a, p)
        b = np.asarray(kp2[i], float)
        du = a[:, 0] - b[:, 0]
        dv = a[:, 1] - b[:, 1]
        ok = np.isfinite(du) & np.isfinite(dv)
        if ok.sum() < MIN_MATCHES:
            continue
        a = a[ok]
        du = du[ok]
        dv = dv[ok]
        key = int(times[i].timestamp() // BIN_S)
        bins.setdefault(key, []).append(du)
        rows.append({
            "i": int(i), "t": times[i], "key": key,
            "n": int(len(du)),
            "med_du": float(np.median(du)),
            "mean_du": float(np.mean(du)),
            "med_dv": float(np.median(dv)),
            "med_u": float(np.median(a[:, 0])),
            "iqr_du": float(np.percentile(du, 75) - np.percentile(du, 25)),
            "ref": nearest_reference(times[i], ref_rows, ref_ts),
        })
    binned = []
    for key in sorted(bins):
        du = np.concatenate(bins[key])
        if len(du) < MIN_MATCHES or key not in ref_bins:
            continue
        binned.append((key, float(np.median(du)), float(np.mean(du)), float(ref_bins[key])))
    if len(binned) < 5:
        return {"name": name, "error": "fewer than 5 usable bins"}
    v_med = np.array([x[1] for x in binned])
    v_mean = np.array([x[2] for x in binned])
    ref = np.array([x[3] for x in binned])
    n_ref = neff(ref)
    stats = {}
    for nm, v in (("median", v_med), ("mean", v_mean)):
        rho, p = spearmanr(v, ref)
        rd, pd = spearmanr(np.diff(v), np.diff(ref))
        n_stat = neff(v)
        stats[nm] = {
            "level_rho": float(rho), "level_p": float(p),
            "level_p_neff": p_at_neff(rho, n_stat),
            "n_eff_stat": float(n_stat),
            "dyn_rho": float(rd), "dyn_p": float(pd),
            "dyn_p_neff": p_at_neff(rd, n_stat),
        }
    # per-frame regime split; the reference is the nearest slot, not the bin median
    fr_med = np.array([r["med_du"] for r in rows], float)
    fr_mu = np.array([r["med_u"] for r in rows], float)
    fr_mdv = np.array([r["med_dv"] for r in rows], float)
    fr_ref = np.array([r["ref"] for r in rows], float)
    fr_iqr = np.array([r["iqr_du"] for r in rows], float)
    ok = np.isfinite(fr_ref) & np.isfinite(fr_med)
    low = ok & (fr_ref < LOW_REGIME_M)
    high = ok & (fr_ref >= LOW_REGIME_M)
    heights = F_PX * B_M / fr_med
    out = {
        "name": name,
        "n_frames_scored": int(ok.sum()),
        "n_bins": int(len(binned)),
        "n_eff_ref": float(n_ref),
        "critical_abs_rho_p05": float(critical_rho(n_ref)),
        "median": stats["median"],
        "mean": stats["mean"],
        "median_du_px": float(np.median(fr_med[ok])),
        "median_height_m": float(F_PX * B_M / np.median(fr_med[ok])),
        "frame_median_du_std_px": float(np.std(fr_med[ok])),
        "frame_median_du_iqr_px": float(np.percentile(fr_med[ok], 75)
                                        - np.percentile(fr_med[ok], 25)),
        "within_frame_iqr_median_px": float(np.median(fr_iqr[ok])),
        "low_regime": {
            "n": int(low.sum()),
            "median_du_px": float(np.median(fr_med[low])) if low.sum() else float("nan"),
            "median_height_m": float(np.median(heights[low])) if low.sum() else float("nan"),
            "median_ref_m": float(np.median(fr_ref[low])) if low.sum() else float("nan"),
            "bias_m": (float(np.median(heights[low]) - np.median(fr_ref[low]))
                       if low.sum() else float("nan")),
            "median_u_px": float(np.median(fr_mu[low])) if low.sum() else float("nan"),
            "median_dv_px": float(np.median(fr_mdv[low])) if low.sum() else float("nan"),
        },
        "high_regime": {
            "n": int(high.sum()),
            "median_du_px": float(np.median(fr_med[high])) if high.sum() else float("nan"),
            "median_height_m": float(np.median(heights[high])) if high.sum() else float("nan"),
            "median_ref_m": float(np.median(fr_ref[high])) if high.sum() else float("nan"),
            "bias_m": (float(np.median(heights[high]) - np.median(fr_ref[high]))
                       if high.sum() else float("nan")),
            "median_u_px": float(np.median(fr_mu[high])) if high.sum() else float("nan"),
            "median_dv_px": float(np.median(fr_mdv[high])) if high.sum() else float("nan"),
        },
        "regime_shift_du_px": (float(np.median(fr_med[high]) - np.median(fr_med[low]))
                               if low.sum() and high.sum() else float("nan")),
        "regime_shift_dv_px": (float(np.median(fr_mdv[high]) - np.median(fr_mdv[low]))
                               if low.sum() and high.sum() else float("nan")),
        "median_u_all_px": float(np.median(fr_mu[ok])),
        "low_high_u_diff_px": (float(np.median(fr_mu[high]) - np.median(fr_mu[low]))
                               if low.sum() and high.sum() else float("nan")),
        "response_ratio": (float((np.percentile(heights[ok], 90)
                                  - np.percentile(heights[ok], 10))
                                 / max(np.percentile(fr_ref[ok], 90)
                                       - np.percentile(fr_ref[ok], 10), 1e-9))
                           if ok.sum() > 10 else float("nan")),
    }
    # the correction's own effect on the per-frame median, for the mechanism section
    if name != "baseline":
        base_med = np.array([np.median(np.asarray(uv[r["i"]], float)[:, 0]
                                       - np.asarray(kp2[r["i"]], float)[:, 0])
                             for r in rows], float)
        base_med = np.where(np.isfinite(base_med), base_med, np.nan)
        delta = fr_med - base_med
        good = np.isfinite(delta) & np.isfinite(fr_ref)
        out["correction_effect"] = {
            "delta_median_du_mean_px": float(np.mean(delta[good])) if good.sum() else float("nan"),
            "delta_median_du_std_px": float(np.std(delta[good])) if good.sum() else float("nan"),
            "delta_median_du_rho_ref": (float(spearmanr(delta[good], fr_ref[good])[0])
                                        if good.sum() > 5 and np.std(delta[good]) > 0
                                        else float("nan")),
        }
    # the scored 300 s series, for a figure that shows what the rho is computed on
    out["_binned"] = {
        "t": [float(k * BIN_S) for k, _, _, _ in binned],
        "med_du": [float(x[1]) for x in binned],
        "mean_du": [float(x[2]) for x in binned],
        "ref": [float(x[3]) for x in binned],
    }
    # store the per-frame series for the mechanism panel
    out["_series"] = {
        "t": [r["t"].isoformat() for r in rows],
        "med_du": fr_med.tolist(), "ref": fr_ref.tolist(),
        "med_u": fr_mu.tolist(), "med_dv": fr_mdv.tolist(),
    }
    return out


# PURPOSE: Fit the u-null scale on training frames and apply it to held-out frames:
#          the primary out-of-sample test.
#
#          Five contiguous folds (time blocks, not a random permutation: the reference
#          decorrelates over ~267 s and a random fold leaks near-duplicates). The scale for
#          a test frame is fitted on frames at least 300 s away from the test block.
# INPUTS: uv, kp2, stamps, folds (list of index arrays), subsample.
# OUTPUTS: dict with the five k values, the assembled out-of-fold metrics, and the
#          per-fold static spans. The per-frame parameter list is not returned; the
#          metrics are what the result reports.
# KEYWORDS: cross_validation, out_of_sample, embargo, folds, scale
def out_of_fold(uv, kp2, stamps, fold_count=5, embargo_s=300.0, subsample=1000):
    n = len(stamps)
    times = [parse_stamp(s) for s in stamps]
    tstamp = np.array([t.timestamp() for t in times])
    folds = np.array_split(np.arange(n), fold_count)
    params = [None] * n
    ks = []
    spans = []
    for test in folds:
        test_set = set(int(x) for x in test)
        t0 = tstamp[test[0]]
        t1 = tstamp[test[-1]]
        train = [i for i in range(n)
                 if i not in test_set
                 and abs(tstamp[i] - t0) > embargo_s
                 and abs(tstamp[i] - t1) > embargo_s]
        k, static, _hist = fit_u_null(uv, kp2, train, subsample=subsample,
                                     min_cell=500, tol_px=0.05)
        p = {"ku": k, "kv": 0.0, "s": 0.0, "r": 0.0,
             "tu": 0.0, "tv": 0.0}
        ks.append(p["ku"])
        spans.append(float(static["du_span_u_px"]))
        for i in test:
            params[int(i)] = p
    return {"fold_k": ks, "fold_static_span_px": spans,
            "k_mean": float(np.mean(ks)), "k_iqr": float(np.percentile(ks, 75)
                                                         - np.percentile(ks, 25)),
            "params_by_frame": params}


# PURPOSE: Fit on one half and score the other, in both directions. This is a stronger
#          transfer test than the 5-fold OOF because the two halves are far apart in time
#          and differ in cloud regime.
# INPUTS: uv, kp2, stamps, ref_rows, ref_ts, ref_bins, frac (split fraction).
# OUTPUTS: dict with both directions, each with its fitted k and the held-out metrics.
# KEYWORDS: half_split, transfer, out_of_sample
def half_split(uv, kp2, stamps, ref_rows, ref_ts, ref_bins, frac=0.5):
    n = len(stamps)
    cut = int(n * frac)
    out = {}
    for label, train, test in (
        ("first_to_second", np.arange(0, cut), np.arange(cut, n)),
        ("second_to_first", np.arange(cut, n), np.arange(0, cut)),
    ):
        k, static, _hist = fit_u_null(uv, kp2, list(train), subsample=1500,
                                     min_cell=500, tol_px=0.05)
        p = {"ku": k, "kv": 0.0, "s": 0.0, "r": 0.0,
             "tu": 0.0, "tv": 0.0}
        mask = np.zeros(n, dtype=bool)
        mask[test] = True
        r = evaluate(uv, kp2, stamps, ref_rows, ref_ts, ref_bins, p,
                     frame_mask=mask, name=f"half_{label}")
        r.pop("_series", None)
        r.pop("_binned", None)
        out[label] = {"k": float(p["ku"]), "train_n": int(len(train)),
                      "test_n": int(len(test)),
                      "train_static_span_px": float(static["du_span_u_px"]),
                      "test_metrics": r}
    return out


# PURPOSE: Height at three image columns from the fitted static profile, both by the
#          paraxial formula and by exact triangulation. This makes the spatial effect of
#          the correction explicit: a 4.8 px ramp is a ±300–400 m tilt across the crop.
# INPUTS: med_du (float), slope (float), label (str).
# OUTPUTS: list of dicts for u = 0, 320, 640.
# KEYWORDS: height_field, triangulation, u_gradient, spatial_effect
def height_profile(med_du, slope, label):
    out = []
    for u in (0.0, 160.0, 320.0, 480.0, 640.0):
        du = med_du + slope * (u - CENTRE)
        # paraxial
        h_par = F_PX * B_M / du if abs(du) > 1e-6 else float("inf")
        # exact: a synthetic correspondence at (u, 320) with horizontal disparity du
        kp1 = np.array([[u, CENTRE]])
        kp2 = np.array([[u - du, CENTRE]])
        h_exact = float(heights_from_matches(kp1, kp2, F_PX, B_M,
                                             centre=(CENTRE, CENTRE),
                                             distortion_a=DIST_A)["heights"][0])
        out.append({"label": label, "u_px": float(u), "du_px": float(du),
                    "height_paraxial_m": float(h_par),
                    "height_exact_m": h_exact})
    return out


# PURPOSE: Write the modified full-frame calibration matrix for the u-null scale. The
#          matrix is A_full @ M with A_full a horizontal scale about x = 960, so a
#          camera-1 rectification with it reproduces the synthetic correction.
# INPUTS: k (float), output path.
# OUTPUTS: dict written to disk (and returned) with the matrix and its provenance.
# KEYWORDS: calibration, affine, artefact, provenance
def write_calibration(k, out_path):
    cfg = load_config(os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml"))
    M = np.array(cfg.calibration_record.matrix_2x3, float)
    A = np.array([[1.0 + k, 0.0, -k * 960.0],
                  [0.0, 1.0, 0.0],
                  [0.0, 0.0, 1.0]], float)
    M3 = np.vstack([M, [0.0, 0.0, 1.0]])
    Mp = (A @ M3)[:2]
    out = {
        "id": "2025-05-22_affine_old_u_null_w33",
        "status": "synthetic_experiment_not_for_production",
        "base_calibration": cfg.calibration_record.id,
        "k_u": float(k),
        "purpose": ("Synthetic horizontal scale applied to camera 1's rectified frame to "
                    "null the static linear u-gradient fitted on the 8 h RoMa dump. This "
                    "is a counterfactual, not a re-calibration: it is not fitted against "
                    "the ceilometer and it is not claimed to be the true calibration."),
        "matrix_2x3": [[float(v) for v in row] for row in Mp],
        "matrix_3x3": [[float(v) for v in row] for row in np.vstack([Mp, [0, 0, 1]])],
        "A_full": [[float(v) for v in row] for row in A],
        "base_matrix_2x3": [[float(v) for v in row] for row in M],
        "provenance": "experiments/w33/w33_synthetic_calibration.py",
    }
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1)
    return out


# PURPOSE: Draw the four-panel result figure: the static profile before/after, the
#          per-frame level against the reference before/after, the dose-response of the
#          level and dynamics correlations to the scale, and the height profile.
# INPUTS: baseline and corrected metrics, the sweep, the height profiles.
# OUTPUTS: PNG at FIG. Presentation only; no number is computed here.
# KEYWORDS: figure, static_field, inversion, dose_response, height
def make_figure(base, corr, static_base, static_corr, sweep, profiles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.2))

    # (a) static profile: median du in 20 px u-bins, frame-demeaned, before/after
    ax = axes[0]
    for static, lab, color in ((static_base, "shipped", "#1f6feb"),
                               (static_corr, "u-null", "#c1440e")):
        u = np.array(static["u_cell"])
        du = np.array(static["du_cell"])
        order = np.argsort(u)
        # the cell medians are 2-D; collapse to a u-profile by binning 40 px
        bins = np.arange(0, CROP + 1, 40)
        idx = np.digitize(u + CENTRE, bins) - 1
        prof_u, prof = [], []
        for b in range(len(bins) - 1):
            m = idx == b
            if m.sum() >= 3:
                prof_u.append((bins[b] + bins[b + 1]) / 2)
                prof.append(float(np.median(du[m])))
        ax.plot(prof_u, prof, "o-", ms=3, color=color, label=lab)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("image u (px)")
    ax.set_ylabel("frame-demeaned du (px)")
    ax.set_title("(a) static u-gradient", fontsize=9)
    ax.legend(fontsize=8)

    # (b) the scored 300 s series: median du against the reference bin median
    ax = axes[1]
    for m, lab, color in ((base, "shipped", "#1f6feb"), (corr, "u-null", "#c1440e")):
        s = m["_binned"]
        ref = np.array(s["ref"], float)
        du = np.array(s["med_du"], float)
        ok = np.isfinite(ref) & np.isfinite(du)
        ax.plot(ref[ok], du[ok], "o", ms=3.5, alpha=0.75, color=color, label=lab)
    ax.set_xlabel("DOL-2 H1, 300 s bin median (m)")
    ax.set_ylabel("median du, 300 s bin (px)")
    ax.set_title(f"(b) level: rho {base['median']['level_rho']:+.3f} -> "
                 f"{corr['median']['level_rho']:+.3f}", fontsize=9)
    ax.legend(fontsize=8)

    # (c) dose-response
    ax = axes[2]
    ks = np.array([s["k"] for s in sweep])
    rho = np.array([s["level_rho"] for s in sweep])
    dyn = np.array([s["dyn_rho"] for s in sweep])
    ax.plot(ks * 1000, rho, "o-", color="#1f6feb", label="level rho")
    ax.plot(ks * 1000, dyn, "s--", color="#c1440e", label="dynamics rho")
    ax.axvline(0, color="k", lw=0.8, ls=":")
    ax.axvline(-7.5, color="#5b3a99", lw=1.0, ls="--", label="u-null k*")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("synthetic scale k (x 10^-3)")
    ax.set_ylabel("Spearman rho")
    ax.set_title("(c) dose-response", fontsize=9)
    ax.legend(fontsize=7)

    # (d) height profile
    ax = axes[3]
    for prof, lab, color in ((profiles["baseline"], "shipped", "#1f6feb"),
                             (profiles["u_scale"], "u-null", "#c1440e")):
        u = [p["u_px"] for p in prof]
        h = [p["height_exact_m"] for p in prof]
        ax.plot(u, h, "o-", color=color, label=lab)
    ax.set_xlabel("image u (px)")
    ax.set_ylabel("height (m), exact triangulation")
    ax.set_title("(d) height field across the crop", fontsize=9)
    ax.legend(fontsize=8)

    fig.suptitle("W33 — synthetically removing the static u-gradient by calibration", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# PURPOSE: Run the whole experiment: baseline, static fit, correction variants, sweep,
#          out-of-sample CV, half-splits, height profiles, figure, JSON and manifest.
# INPUTS: argv (argparse: --dump, --w4, --quick, --no-fig).
# OUTPUTS: w33_result.json, w33_calibration_u_null.json, a provenance run directory,
#          docs/report/w33_synthetic_calibration.png.
# KEYWORDS: main, experiment, synthetic_calibration, result
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump", default=DEFAULT_DUMP)
    ap.add_argument("--w4", default=DEFAULT_W4)
    ap.add_argument("--quick", action="store_true",
                    help="every 10th frame only; for a smoke test, not a result")
    ap.add_argument("--no-fig", action="store_true")
    args = ap.parse_args()

    cfg = load_config(os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml"))
    run = start_run(HERE, "w33-synthetic-calibration", "w33_synthetic_calibration.py",
                    sys.argv, REPO, cfg)
    run.add_input("match_dump", args.dump)
    run.add_input("w4_dump", args.w4)
    run.add_input("ceilometer", DEFAULT_LOG)
    run.record("purpose", question=("does synthetically nulling the static linear u-gradient "
                                    "by a calibration scale change the level inversion?"))

    rows, ref_ts = load_reference(DEFAULT_LOG)
    ref_bins = reference_bins(rows)
    print(f"reference: {len(rows)} slots, {len(ref_bins)} 300 s bins")
    stamps, uv, kp2 = load_dump(args.dump)
    if args.quick:
        keep = list(range(0, len(stamps), 10))
        stamps = [stamps[i] for i in keep]
        uv = [uv[i] for i in keep]
        kp2 = [kp2[i] for i in keep]
    n = len(stamps)
    print(f"dump: {n} frames, {stamps[0]} .. {stamps[-1]}")
    run.record("counts", frames=n)

    print("\n[1/6] baseline")
    base = evaluate(uv, kp2, stamps, rows, ref_ts, ref_bins, None, name="baseline")
    print(f"  bins {base['n_bins']}, n_eff {base['n_eff_ref']:.1f}, "
          f"level rho {base['median']['level_rho']:+.3f} "
          f"(p_eff {base['median']['level_p_neff']:.4f}), "
          f"dyn rho {base['median']['dyn_rho']:+.3f}")

    print("\n[2/6] static field and correction variants")
    static_base = fit_static(uv, kp2, range(n))
    b_u = static_base["du_u"]
    print(f"  static u-slope {b_u:+.6f} -> span {static_base['du_span_u_px']:+.3f} px; "
          f"dv v-span {static_base['dv_span_v_px']:+.3f} px")
    k_star, static_corr, null_history = fit_u_null(uv, kp2, range(n))
    print(f"  one-step k1 = {-b_u:+.6f}; u-null fixed point k* = {k_star:+.6f} "
          f"({k_star*100:+.3f} %), residual span {static_corr['du_span_u_px']:+.4f} px")
    variants = {}
    for family in ("u_scale", "u_scale_level", "anti", "double", "full", "offset_only"):
        p = make_params(static_base, family, uv, kp2, list(range(n)), k_u=k_star)
        r = evaluate(uv, kp2, stamps, rows, ref_ts, ref_bins, p, name=family)
        r["params"] = p
        variants[family] = r
        print(f"  {family:>14s}: ku {p['ku']:+.6f}  level rho {r['median']['level_rho']:+.3f} "
              f"(p_eff {r['median']['level_p_neff']:.4f})  dyn {r['median']['dyn_rho']:+.3f}  "
              f"med_du {r['median_du_px']:.3f}")
    # static field after the primary correction (static_corr is the fixed point's fit)
    print(f"  after u-null: static u-span {static_corr['du_span_u_px']:+.3f} px, "
          f"static sd {static_corr['static_sd_du_px']:.3f} px")

    print("\n[3/6] k sweep (dose-response)")
    sweep = []
    for factor in (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0):
        k = factor * k_star
        p = {"ku": k, "kv": 0.0, "s": 0.0, "r": 0.0, "tu": 0.0, "tv": 0.0}
        r = evaluate(uv, kp2, stamps, rows, ref_ts, ref_bins, p, name=f"k_{k:+.5f}")
        sweep.append({"k": float(k), "factor": float(factor),
                      "level_rho": float(r["median"]["level_rho"]),
                      "level_p_neff": float(r["median"]["level_p_neff"]),
                      "dyn_rho": float(r["median"]["dyn_rho"]),
                      "dyn_p_neff": float(r["median"]["dyn_p_neff"]),
                      "median_du_px": float(r["median_du_px"]),
                      "regime_shift_du_px": float(r["regime_shift_du_px"])})
        print(f"  k {k:+.5f} (x{factor:+.1f}): level {r['median']['level_rho']:+.3f}  "
              f"dyn {r['median']['dyn_rho']:+.3f}  med_du {r['median_du_px']:.3f}")

    print("\n[4/6] out-of-sample: 5 contiguous folds + half-splits")
    oof = out_of_fold(uv, kp2, stamps)
    oof_metrics = evaluate(uv, kp2, stamps, rows, ref_ts, ref_bins,
                           oof["params_by_frame"], name="oof_u_scale")
    oof.pop("params_by_frame")
    print(f"  fold k: {['%+.5f' % x for x in oof['fold_k']]}")
    print(f"  OOF: level {oof_metrics['median']['level_rho']:+.3f} "
          f"(p_eff {oof_metrics['median']['level_p_neff']:.4f}), "
          f"dyn {oof_metrics['median']['dyn_rho']:+.3f}")
    halves = half_split(uv, kp2, stamps, rows, ref_ts, ref_bins)
    for lab, h in halves.items():
        print(f"  {lab}: k {h['k']:+.5f}, level "
              f"{h['test_metrics']['median']['level_rho']:+.3f}")

    print("\n[5/6] height profiles")
    profiles = {
        "baseline": height_profile(base["median_du_px"], b_u, "baseline"),
        "u_scale": height_profile(variants["u_scale"]["median_du_px"], 0.0, "u_scale"),
        "full": height_profile(variants["full"]["median_du_px"], 0.0, "full"),
    }

    # the consistency arm: same static fit and correction on the 2.22 h dump
    print("\n[6/6] 2.22 h consistency arm")
    w4 = None
    if os.path.exists(args.w4):
        s4, u4, k4 = load_dump(args.w4)
        st4 = fit_static(u4, k4, range(len(s4)))
        p4 = {"ku": -float(st4["du_u"]), "kv": 0.0, "s": 0.0, "r": 0.0,
              "tu": 0.0, "tv": 0.0}
        b4 = evaluate(u4, k4, s4, rows, ref_ts, ref_bins, None, name="w4_baseline")
        c4 = evaluate(u4, k4, s4, rows, ref_ts, ref_bins, p4, name="w4_u_scale")
        b4.pop("_series", None)
        c4.pop("_series", None)
        w4 = {"static": {k: v for k, v in st4.items()
                         if not isinstance(v, list)},
              "k": float(p4["ku"]), "baseline": b4, "u_scale": c4}
        print(f"  W4: k {p4['ku']:+.5f}, level "
              f"{b4['median']['level_rho']:+.3f} -> {c4['median']['level_rho']:+.3f}")

    # assemble the result
    clean = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    result = {
        "round": "W33",
        "question": ("does synthetically removing the static linear u-gradient by a "
                     "calibration scale change the level inversion?"),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dump": os.path.basename(args.dump),
        "n_frames": n,
        "geometry": {"f_px_per_rad": F_PX, "baseline_m": B_M,
                     "crop_px": CROP, "centre_px": CENTRE,
                     "distortion_a": DIST_A},
        "static_base": {k: v for k, v in static_base.items() if not isinstance(v, list)},
        "static_after_u_scale": {k: v for k, v in static_corr.items()
                                 if not isinstance(v, list)},
        "k_star": float(k_star),
        "k_one_step": float(-b_u),
        "null_history": null_history,
        "calibration": write_calibration(k_star, CAL_JSON),
        "baseline": clean(base),
        "variants": {k: clean(v) for k, v in variants.items()},
        "sweep": sweep,
        "out_of_sample": {"folds": oof, "oof_metrics": clean(oof_metrics),
                          "half_splits": halves},
        "height_profiles": profiles,
        "w4_consistency": w4,
        "decision": {},  # filled below
    }
    # decision rule from the pre-registration
    rho0 = base["median"]["level_rho"]
    rho1 = oof_metrics["median"]["level_rho"]
    crit = base["critical_abs_rho_p05"]
    sweep_rhos = [s["level_rho"] for s in sweep]
    decision = {
        "P1_static_span_after_px": static_corr["du_span_u_px"],
        "P1_pass": bool(abs(static_corr["du_span_u_px"]) < 0.1),
        "P2_delta_level_du_px": float(variants["u_scale"]["median_du_px"]
                                      - base["median_du_px"]),
        "P2_pass": bool(abs(variants["u_scale"]["median_du_px"]
                            - base["median_du_px"]) < 0.25),
        "P3_rho_base": float(rho0), "P3_rho_oof": float(rho1),
        "P3_delta_rho": float(rho1 - rho0),
        "P3_critical_abs_rho": float(crit),
        "P3_pass": bool(abs(rho1 - rho0) < 0.10 and rho1 > 0
                        and oof_metrics["median"]["level_p_neff"] < 0.05),
        "P3_refuted_if_below_critical": bool(abs(rho1) < crit),
        "P4_dyn_rho_oof": float(oof_metrics["median"]["dyn_rho"]),
        "P4_pass": bool(abs(oof_metrics["median"]["dyn_rho"]) < 0.30
                        or oof_metrics["median"]["dyn_p_neff"] > 0.05),
        "P5_fold_k_iqr": float(oof["k_iqr"]),
        "P5_pass": bool(oof["k_iqr"] < 0.25 * abs(k_star)),
        "P6_sweep_rho_range": float(max(sweep_rhos) - min(sweep_rhos)),
        "P6_pass": bool(max(sweep_rhos) - min(sweep_rhos) < 0.10),
        "verdict": "",
    }
    if decision["P3_pass"] and decision["P3_delta_rho"] > 0:
        decision["verdict"] = ("NULL: removing the static u-gradient does not remove the "
                               "level inversion; it slightly strengthens it. The gradient is "
                               "a static beta term, the inversion a temporal alpha term.")
    elif decision["P3_refuted_if_below_critical"]:
        decision["verdict"] = ("REFUTATION OF THE NULL: the corrected inversion falls below "
                               "the detection floor; the static gradient is a candidate cause.")
    else:
        decision["verdict"] = ("INCONCLUSIVE under the pre-registered rule; see the metrics.")
    result["decision"] = decision
    print(f"\nVERDICT: {decision['verdict']}")
    print(f"  P3: rho {rho0:+.3f} -> {rho1:+.3f} (delta {rho1-rho0:+.3f}, "
          f"critical {crit:.3f})")

    # write JSON and figure
    with open(OUT_JSON, "w") as fh:
        json.dump(result, fh, indent=1, default=float)
    if not args.no_fig:
        make_figure(base, oof_metrics, static_base, static_corr, sweep, profiles)
        print(f"\nwrote {OUT_JSON}\nwrote {CAL_JSON}\nwrote {FIG}")
    else:
        print(f"\nwrote {OUT_JSON}\nwrote {CAL_JSON}")
    run.record("results", verdict=decision["verdict"],
               rho_base=rho0, rho_oof=rho1, k_star=k_star,
               static_span_after=static_corr["du_span_u_px"])
    run.close("ok")


if __name__ == "__main__":
    main()
