#!/usr/bin/env python
# PURPOSE: Package A of round W34 — the three cheap "reference/anchor" checks that decide
#          whether the level inversion of the passive stereo cloud-base retrieval can be
#          removed without touching the camera's temporal error term.
#
#          A1 KNOWN-HEIGHT ANCHOR. Inside the low regime (reference H1 < 3000 m) the 10 %
#          of frames whose per-frame median-disparity height H = f*B/median du is closest
#          to H1 are taken as the anchor. Every low-regime frame is then expressed as
#          ddu = median du - anchor median du and dH = H1 - anchor H1, and the Spearman
#          correlation of the two is reported with a 95 % CI from a block bootstrap over
#          contiguous 10-minute blocks. The baseline within-low-regime rho(median du, H1)
#          is reported next to it, because R-29 quotes -0.473 for the same idea.
#          *** The anchor is a DIAGNOSTIC: it uses the ceilometer to SELECT the anchor,
#          and it is not a production estimator. *** It is also, by construction, only a
#          location shift: subtracting two constants leaves every correlation unchanged,
#          so the run measures the LEVEL the anchor buys and states plainly that the
#          CORRELATION cannot move (see a1["invariance"]).
#
#          A2 Q / H2 STRATIFICATION. The DOL-2's only live secondary fields are the coarse
#          quality code Q and the second layer H2 (present in ~28 % of the in-window
#          slots; the backscatter L is dead). The 300 s binned level and first-difference
#          correlations of the median disparity are recomputed in five arms — all frames,
#          Q >= median, Q < median, H2 present, H2 absent — with n_eff from the lag-1
#          autocorrelation and the p-value re-evaluated at n_eff (the W28 convention).
#
#          A3 FULL-FIELD SUBSET. 100 frames spanning 08:00-15:59 UTC are re-rectified at a
#          960x960 centre crop and re-matched with RoMa (grid_stride 8, certainty 0.0,
#          the same affine and roll correction as the shipped 640 dump). Per crop the run
#          reports the per-frame median du, the level rho against H1, the static u-span
#          from frame-demeaned 20 px cell medians regressed on (u-c) and (v-c), and the
#          match fraction retained by the 450 px and 300 px field masks. The 640 arm is
#          the existing dump for the same stamps, so no 640 re-match is needed.
#
#          G1 (guardrail): the ceilometer is a comparison target only. The two places it
#          touches the pipeline here — selecting the A1 anchor and stratifying the A2 arms
#          — are declared diagnostics, and neither feeds a production estimate. The static
#          field of A3 is fitted from image coordinates alone.
# INPUTS: --dump (default experiments/w28/matches_roma_full_20250523.npz, the 8 h RoMa
#           dump), --w4 (default experiments/w4/matches_roma_20250523.npz, the shipped
#           2.22 h dump, used only to re-derive R-29's basis), --log (DOL-2 log, MSK),
#           --config (default configs/paper_dlcp2026_roll.yaml: calibration matrix, roll
#           correction, crop size), --images (image archive), --n-a3 (default 100 frames),
#           --stride-a3 (default 28), --boot (default 2000 bootstrap draws).
# OUTPUTS: w34a_anchor.json (every number, including the bootstrap draws and the CI
#           method), W34A_RESULT.md (written by hand from this JSON, not by this script),
#           docs/report/w34a_anchor.png (3 panels), and a provenance run directory under
#           experiments/w34_anchor/ holding run_manifest.json and run.log.
# KEYWORDS: W34, package A, anchor, known height, low regime, n_eff, block bootstrap,
#           Q stratification, H2 layer, full field, 960 crop, static u-ramp, RoMa,
#           level inversion, diagnostic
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
from clouds.geometry.imaging import center_crop, rotation_about              # noqa: E402
from clouds.provenance import start_run                                      # noqa: E402
from clouds.sources import ceilometer as C                                   # noqa: E402

# --- fixed analysis constants (the pre-registration's numbers, not tuned here) -------------
F_PX = 654.0                 # R-4, the measured focal constant used by the pre-registration
B_M = 45.0                   # baseline, metres
CROP_SHIPPED = 640           # the shipped analysis crop
CROP_WIDE = 960              # the full-field crop of A3
CELL_PX = 20.0               # static-field cell size (W33/R-45 convention)
BIN_S = 300.0                # A2 bin width, exactly W28's
MIN_MATCHES = 100            # W28's per-bin floor
MIN_REF = 3                  # W28's per-bin reference-sample floor
OFFSET_S = 3 * 3600.0        # DOL-2 is MSK; filenames are UTC (established, +3 h)
LOW_REGIME_M = 3000.0        # A1's low regime
ANCHOR_FRAC = 0.10           # A1's anchor fraction
BLOCK_S = 600.0              # A1's block bootstrap: contiguous 10-minute blocks
REF_TOL_S = 120.0            # A1/A2: nearest reference sample must be this close
MASK_RADII = (450.0, 300.0)  # A3: 450 uses more of the lens, 300 is the shipped mask
ST = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")

DEFAULT_DUMP = os.path.join(REPO, "experiments", "w28",
                            "matches_roma_full_20250523.npz")
DEFAULT_W4 = os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz")
DEFAULT_LOG = os.path.join("/home/iustimov", "clouds_data", "Звенигород",
                           "scilometer", "Zve_Sci_250523.txt")
DEFAULT_IMAGES = os.path.join("/home/iustimov", "clouds_data", "images")
DEFAULT_CONFIG = os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml")
OUT_JSON = os.path.join(HERE, "w34a_anchor.json")
FIG = os.path.join(REPO, "docs", "report", "w34a_anchor.png")


# PURPOSE: Parse the UTC stamp embedded in an image filename / dump stamp.
# INPUTS: s (str) — e.g. "img-2025-05-23T08-00-00".
# OUTPUTS: naive datetime (UTC by construction of the filenames), or None when the
#          pattern is absent.
# KEYWORDS: time, parse, stamp, utc
def parse_stamp(s):
    m = ST.search(str(s))
    if not m:
        return None
    return dt.datetime(int(m.group(1)[:4]), int(m.group(1)[5:7]), int(m.group(1)[8:10]),
                       int(m.group(2)), int(m.group(3)), int(m.group(4)))


# PURPOSE: Build the DOL-2 reference series on the comparison clock used by every
#          script in this project (W28, W33): the naive .timestamp() of the naive log
#          time minus the +3 h MSK offset. The frames' naive UTC stamps are put on the
#          same clock with the same naive .timestamp(), so the two offsets cancel — see
#          W28, which reproduces R-72 exactly on this convention.
# INPUTS: log path (str).
# OUTPUTS: rows — list of (t, h1, q, h2_present); ts — float array of t. Slots without
#          an H1 are dropped (none are missing in this log), no value is interpolated.
#          h2_present is True when the slot reports a second layer.
# KEYWORDS: ceilometer, DOL-2, reference, clock_offset, H1, H2, Q
def load_reference(log):
    series = C.parse_ceilometer_log(log)
    rows = sorted((x.time.timestamp() - OFFSET_S, float(x.h1),
                   float(x.quality if x.quality is not None else np.nan),
                   bool(x.h2 is not None))
                  for x in series if x.h1 is not None)
    return rows, np.array([r[0] for r in rows], float)


# PURPOSE: Find the reference value nearest in time to a frame, refusing distances that
#          exceed a tolerance so a gap in the log cannot silently join two hours.
# INPUTS: t (float timestamp), ts (sorted float array), tol_s (float).
# OUTPUTS: index into rows, or -1 when no sample is within tol_s.
# KEYWORDS: nearest_reference, tolerance, gap
def nearest_index(t, ts, tol_s=REF_TOL_S):
    j = int(np.searchsorted(ts, t))
    cand = [x for x in (j - 1, j) if 0 <= x < len(ts)]
    if not cand:
        return -1
    jj = min(cand, key=lambda k: abs(ts[k] - t))
    return jj if abs(ts[jj] - t) <= tol_s else -1


# PURPOSE: Format a comparison-clock timestamp as the true UTC wall clock. The frame and
#          reference epochs used everywhere here are shifted by the +3 h MSK offset (see
#          load_reference), so the shift is undone for display only.
# INPUTS: t (float epoch seconds), fmt (strftime pattern).
# OUTPUTS: formatted string.
# KEYWORDS: time, formatting, utc, display
def fmt_time(t, fmt="%H:%M"):
    return dt.datetime.fromtimestamp(float(t) + OFFSET_S, dt.timezone.utc).strftime(fmt)


# PURPOSE: Effective sample size of an autocorrelated series by the lag-1 AR(1)
#          approximation — the project's standard n_eff (W28, R-72, W33).
# INPUTS: x (1-D array-like).
# OUTPUTS: float >= 1. Returns 1 for a constant series or one shorter than 4.
# KEYWORDS: n_eff, autocorrelation, effective_sample_size
def neff(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 4 or np.std(x) == 0:
        return 1.0
    r1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    r1 = max(min(r1, 0.999), -0.999)
    return max(1.0, len(x) * (1.0 - r1) / (1.0 + r1))


# PURPOSE: Two-sided p-value of a Spearman rho re-evaluated at an effective sample size.
# INPUTS: rho (float), n_eff_value (float).
# OUTPUTS: float in [0, 1]; |rho| is clamped below 1 so the t statistic is finite.
# KEYWORDS: p_value, n_eff, spearman, significance
def p_at_neff(rho, n_eff_value):
    df = max(float(n_eff_value) - 2.0, 1.0)
    rr = min(abs(float(rho)), 0.999999)
    return float(2.0 * (1.0 - tdist.cdf(rr * np.sqrt(df / max(1.0 - rr * rr, 1e-12)), df)))


# PURPOSE: Critical |rho| at p = 0.05 for an effective sample size — the detection floor.
# INPUTS: n_eff_value (float), alpha (float).
# OUTPUTS: float; 0.370 at n_eff = 28.5, the R-72 floor.
# KEYWORDS: detection_floor, critical_rho, power
def critical_rho(n_eff_value, alpha=0.05):
    df = max(float(n_eff_value) - 2.0, 1.0)
    tc = float(tdist.ppf(1.0 - alpha / 2.0, df))
    return tc / np.sqrt(tc * tc + df)


# PURPOSE: Load a RoMa match dump and hoist its object arrays out of the NpzFile, which
#          re-decompresses a member on every __getitem__ (HANDOVER §4.2).
# INPUTS: path (str).
# OUTPUTS: (stamps, uv, kp2) as Python lists of per-frame arrays; conf when present.
# KEYWORDS: load, npz, hoist, RoMa
def load_dump(path):
    d = np.load(path, allow_pickle=True)
    out = [list(d["stamps"]), list(d["uv"]), list(d["kp2"])]
    out.append(list(d["conf"]) if "conf" in d.files else None)
    return out


# PURPOSE: Per-frame median disparity from a (uv, kp2) pair, over all matches of the
#          frame — the statistic R-72 and W28 use, with no certainty or radius filter.
# INPUTS: a (Nx2), b (Nx2) matched coordinates.
# OUTPUTS: (median du, count). The median is NaN when fewer than MIN_MATCHES finite
#          matches remain, so a starved frame is dropped rather than reported as noise.
# KEYWORDS: disparity, median, per_frame, du
def median_du(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    du = a[:, 0] - b[:, 0]
    du = du[np.isfinite(du)]
    if len(du) < MIN_MATCHES:
        return float("nan"), int(len(du))
    return float(np.median(du)), int(len(du))


# PURPOSE: Height implied by a median disparity under the pre-registration's fixed
#          geometry H = f*B/du (f = 654 px/rad, B = 45 m). This is the simple inverse
#          disparity scale, NOT the pipeline's triangulation: it exists to give A1 a
#          per-frame height to compare with the reference.
# INPUTS: du_px (float or array).
# OUTPUTS: height in metres; +inf where du <= 0 (a non-physical negative disparity).
# KEYWORDS: height, inverse_disparity, f_over_B, H
def height_from_du(du_px):
    du = np.asarray(du_px, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = F_PX * B_M / du
    # a missing or non-positive disparity has no height: NaN keeps it out of every mask
    h = np.where(np.isfinite(du) & (du > 0), h, np.nan)
    return float(h) if np.ndim(du_px) == 0 else h


# PURPOSE: Fit the static disparity field — the part fixed to the image rather than
#          moving with the cloud — as a plane in image coordinates, exactly as W33/R-45
#          do. Frame medians are removed before pooling, so the fit cannot see the level
#          (the cloud); the frame-demeaned matches are pooled into square cells, each
#          cell's median is taken, and those cell medians are regressed on (u-c), (v-c)
#          and a constant. Only image coordinates enter, so the fit is G1-clean.
# INPUTS: uvs, kp2s (lists of Nx2), indices (frames to use), centre (float, the crop
#         centre), cell_px (float), grid (int cells per side), min_cell (int; the floor is
#         relaxed proportionally when the pool is small, as in W33).
# OUTPUTS: dict with du_u/du_v (px per px), du_c, spans across the analysed crop width and
#         across a fixed 640 px window (so a 960 fit is comparable with a 640 one), R²,
#         the static sd, and the cell arrays. A pool that leaves fewer than 10 usable
#         cells raises ValueError rather than returning a silent zero.
# KEYWORDS: static_field, u_gradient, ramp, cell_median, regression, calibration
def static_fit(uvs, kp2s, indices, centre, cell_px=CELL_PX, grid=None,
               min_cell=200, only_common_640=False):
    if grid is None:
        grid = int(round(2.0 * centre / cell_px))
    cids, dds = [], []
    used = 0
    for i in indices:
        a = np.asarray(uvs[i], float)
        b = np.asarray(kp2s[i], float)
        du = a[:, 0] - b[:, 0]
        ok = np.isfinite(du)
        if ok.sum() < MIN_MATCHES:
            continue
        a = a[ok]
        du = du[ok]
        if only_common_640:
            keep = (np.abs(a[:, 0] - centre) < CROP_SHIPPED / 2.0) & \
                   (np.abs(a[:, 1] - centre) < CROP_SHIPPED / 2.0)
            a = a[keep]
            du = du[keep]
            if len(du) < MIN_MATCHES:
                continue
        used += 1
        ci = (np.clip((a[:, 1] // cell_px).astype(int), 0, grid - 1) * grid
              + np.clip((a[:, 0] // cell_px).astype(int), 0, grid - 1))
        cids.append(ci)
        dds.append(du - float(np.median(du)))
    if not cids:
        raise ValueError("static_fit: no usable frames")
    cid = np.concatenate(cids)
    dd = np.concatenate(dds)
    floor = int(min(min_cell, max(20, len(cid) // (grid * grid * 2))))
    order = np.argsort(cid)
    cs = cid[order]
    ds = dd[order]
    bounds = np.searchsorted(cs, np.arange(grid * grid + 1))
    uu, vv, zz = [], [], []
    for k in range(grid * grid):
        n = int(bounds[k + 1] - bounds[k])
        if n < floor:
            continue
        uu.append(((k % grid) + 0.5) * cell_px - centre)
        vv.append(((k // grid) + 0.5) * cell_px - centre)
        zz.append(float(np.median(ds[bounds[k]:bounds[k + 1]])))
    if len(uu) < 10:
        raise ValueError(f"static_fit: only {len(uu)} cells above {floor} matches")
    uu = np.array(uu)
    vv = np.array(vv)
    zz = np.array(zz)
    X = np.stack([uu, vv, np.ones_like(uu)], axis=1)
    coef, *_ = np.linalg.lstsq(X, zz, rcond=None)
    pred = X @ coef
    ss = float(np.sum((zz - zz.mean()) ** 2))
    return {
        "n_cells": int(len(uu)), "n_frames": int(used), "min_cell": int(floor),
        "du_u": float(coef[0]), "du_v": float(coef[1]), "du_c": float(coef[2]),
        "du_span_u_px": float(coef[0] * 2.0 * centre),
        "du_span_v_px": float(coef[1] * 2.0 * centre),
        "du_span_u_640_px": float(coef[0] * CROP_SHIPPED),
        "du_r2": float(1.0 - np.sum((zz - pred) ** 2) / ss) if ss > 0 else float("nan"),
        "static_sd_du_px": float(np.std(zz)),
        "common_640_only": bool(only_common_640),
    }


# ===========================================================================================
# A1 — known-height anchor
# ===========================================================================================

# PURPOSE: Check that the within-low-regime correlation is not an artefact of the
#          pre-registration's 3000 m threshold: recompute it at R-29's 2750 m and at two
#          further cuts. Only the correlation is swept — the anchor itself is defined at the
#          pre-registered threshold.
# INPUTS: med (per-frame median du), h1 (per-frame reference height, NaN where absent).
# OUTPUTS: dict threshold -> {n, rho_disparity_vs_H1, rho_height_vs_H1, median_bias_m}.
#          Empty when a cut leaves fewer than 50 frames.
# KEYWORDS: A1, threshold_sensitivity, low_regime, robustness
def threshold_sweep(med, h1):
    out = {}
    for thr in (2500.0, 2750.0, 3000.0, 3500.0):
        m = np.isfinite(med) & np.isfinite(h1) & (h1 < thr) & np.isfinite(height_from_du(med))
        if m.sum() < 50:
            continue
        rho, p = spearmanr(med[m], h1[m])
        out[f"H1<{thr:.0f}"] = {
            "n": int(m.sum()), "rho_disparity_vs_H1": float(rho),
            "rho_height_vs_H1": float(-rho), "p": float(p),
            "median_bias_m": float(np.median(height_from_du(med[m])) - np.median(h1[m])),
        }
    return out


# PURPOSE: Run the A1 anchor diagnostic: select the 10 % of low-regime frames whose
#          inverse-disparity height is closest to the reference, express every low-regime
#          frame relative to that anchor, and report the correlation and its block
#          bootstrap. Also reports the baseline within-low-regime correlation so the
#          comparison with R-29's -0.473 is explicit, and states the invariance that makes
#          the two numbers identical.
# INPUTS: stamps, uv, kp2 (dump), ref rows/ts, n_boot (draws), rng seed.
# OUTPUTS: dict — baseline and anchor correlations with n/n_eff/p, the anchor's level
#          correction in metres, the bootstrap CI and the sampled draws, the supplementary
#          within-block variant, and the R-29 basis re-derivation. Empty (with "error") if
#          the low regime is too small to bootstrap.
# KEYWORDS: A1, anchor, known_height, low_regime, block_bootstrap, invariance
def run_a1(stamps, uv, kp2, ref_rows, ref_ts, n_boot=2000, seed=34):
    n = len(stamps)
    med = np.full(n, np.nan)
    ts = np.full(n, np.nan)
    for i in range(n):
        m, _c = median_du(uv[i], kp2[i])
        med[i] = m
        t = parse_stamp(stamps[i])
        ts[i] = t.timestamp() if t is not None else np.nan
    h1 = np.full(n, np.nan)
    gap = np.full(n, np.nan)
    for i in range(n):
        if not np.isfinite(ts[i]):
            continue
        j = nearest_index(ts[i], ref_ts)
        if j >= 0:
            h1[i] = ref_rows[j][1]
            gap[i] = abs(ref_ts[j] - ts[i])
    H = height_from_du(med)
    low = np.isfinite(med) & np.isfinite(h1) & (h1 < LOW_REGIME_M)
    idx = np.where(low)[0]
    if len(idx) < 50:
        return {"error": f"only {len(idx)} low-regime frames", "n_low": int(len(idx))}

    d = med[idx]
    e = h1[idx]
    err = np.abs(H[idx] - e)
    k = max(1, int(round(ANCHOR_FRAC * len(idx))))
    anchor = idx[np.argsort(err, kind="stable")[:k]]

    a_du = float(np.median(med[anchor]))
    a_h1 = float(np.median(h1[anchor]))
    ddu = d - a_du
    dh = e - a_h1

    rho_base, p_base = spearmanr(d, e)
    rho_anchor, p_anchor = spearmanr(ddu, dh)
    n_eff_du = neff(d)
    n_eff_h1 = neff(e)
    n_eff_pairs = float(min(n_eff_du, n_eff_h1))
    h_anchor = height_from_du(a_du)
    h_all = float(np.median(H[idx]))

    # --- block bootstrap over contiguous 10-minute blocks --------------------------------
    # Each draw resamples the low-regime frames' blocks with replacement and RE-SELECTS
    # the anchor inside the draw, so the CI carries the anchor-selection noise as well as
    # the correlation's own. Because both variables are only shifted by a constant, the
    # rho of a draw equals the draw's plain within-low-regime rho; the anchor selection
    # therefore widens nothing and is kept only so the reported CI is the CI of the
    # statistic as defined, not of a shortcut.
    blocks = {}
    for i in idx:
        blocks.setdefault(int(ts[i] // BLOCK_S), []).append(i)
    keys = sorted(blocks)
    rng = np.random.default_rng(seed)
    boot_rho, boot_bias_anchor, boot_bias_plain = [], [], []
    for _ in range(int(n_boot)):
        pick = rng.integers(0, len(keys), size=len(keys))
        ii = np.concatenate([np.asarray(blocks[keys[j]]) for j in pick])
        dd_, ee_ = med[ii], h1[ii]
        err_ = np.abs(height_from_du(dd_) - ee_)
        kk = max(1, int(round(ANCHOR_FRAC * len(ii))))
        ai = np.argsort(err_, kind="stable")[:kk]
        r, _p = spearmanr(dd_ - float(np.median(dd_[ai])), ee_ - float(np.median(ee_[ai])))
        if np.isfinite(r):
            boot_rho.append(float(r))
        ha = height_from_du(float(np.median(dd_[ai])))
        if np.isfinite(ha):
            boot_bias_anchor.append(float(ha - float(np.median(ee_[ai]))))
        boot_bias_plain.append(float(np.median(height_from_du(dd_)) - float(np.median(ee_))))
    def ci(v):
        a = np.asarray([x for x in v if np.isfinite(x)], float)
        if a.size == 0:
            return {"lo": None, "hi": None, "median": None, "n": 0}
        return {"lo": float(np.percentile(a, 2.5)), "hi": float(np.percentile(a, 97.5)),
                "median": float(np.median(a)), "n": int(a.size)}

    # --- supplementary, NOT pre-registered: re-zero per 10-minute block ------------------
    # The only version of the anchor that can move a correlation is a state-dependent one.
    # De-meaning both series inside each 10-minute block is that anchor applied locally;
    # it answers "is the inversion a slow drift that local re-zeroing would remove?".
    ddu_b = np.empty_like(d)
    dh_b = np.empty_like(e)
    for key in keys:
        m_ = np.isin(idx, blocks[key])
        ddu_b[m_] = d[m_] - np.median(d[m_])
        dh_b[m_] = e[m_] - np.median(e[m_])
    okb = np.isfinite(ddu_b) & np.isfinite(dh_b)
    rho_blk, p_blk = spearmanr(ddu_b[okb], dh_b[okb])
    n_eff_blk = neff(dh_b[okb])

    out = {
        "n_frames_total": int(n),
        "n_low_regime": int(len(idx)),
        "low_regime_fraction": float(len(idx) / n),
        "low_regime_first_stamp": stamps[idx[0]],
        "low_regime_last_stamp": stamps[idx[-1]],
        "reference_gap_s": {"median": float(np.nanmedian(gap)), "max": float(np.nanmax(gap)),
                            "n_without_reference_within_120s": int(np.sum(~np.isfinite(h1)))},
        "anchor": {
            "n": int(len(anchor)), "fraction": float(len(anchor) / len(idx)),
            "median_du_px": a_du, "median_H1_m": a_h1, "height_from_anchor_du_m": h_anchor,
            "abs_error_m": {"median": float(np.median(err[np.isin(idx, anchor)])),
                            "max": float(np.max(err[np.isin(idx, anchor)]))},
            "first_in_time": stamps[anchor[np.argmin(anchor)]],
            "last_in_time": stamps[anchor[np.argmax(anchor)]],
        },
        "baseline_within_low_regime": {
            "statistic": "spearman(median du, H1) over low-regime frames",
            "rho": float(rho_base), "p": float(p_base),
            "p_neff": p_at_neff(rho_base, n_eff_pairs),
            "n": int(len(idx)), "n_eff_du": n_eff_du, "n_eff_H1": n_eff_h1,
            "critical_abs_rho_p05": critical_rho(n_eff_pairs),
            "r_pearson": float(np.corrcoef(d, e)[0, 1]),
            "slope_H_per_H1": float(np.polyfit(e, H[idx], 1)[0]),
            "rho_height_domain": float(-rho_base),
            "height_domain_note": ("corr(H, H1) is the same inversion with the opposite "
                                   "sign, because H = f*B/du is a decreasing function of "
                                   "du; R-29's -0.473 and W5's -0.473 are THIS statistic, "
                                   "measured on the pipeline's triangulated height over "
                                   "H1 < 2750 m on the shipped 2.22 h window (a1.r29_basis "
                                   "reproduces it as -0.484 on the same 215 frames)"),
        },
        "anchor_delta": {
            "statistic": "spearman(du - median du[anchor], H1 - median H1[anchor])",
            "rho": float(rho_anchor), "p": float(p_anchor),
            "p_neff": p_at_neff(rho_anchor, n_eff_pairs),
            "n": int(len(idx)),
            "rho_minus_baseline": float(rho_anchor - rho_base),
            "ci95_block_bootstrap": ci(boot_rho),
            "ci95_excludes_zero": bool(
                len(boot_rho) > 10 and (np.percentile(boot_rho, 2.5) > 0
                                        or np.percentile(boot_rho, 97.5) < 0)),
            "sensitivity_excluding_anchor_frames": None,
        },
        "comparison_to_baseline": {
            "baseline_rho": float(rho_base),
            "anchor_rho": float(rho_anchor),
            "difference": float(rho_anchor - rho_base),
            "anchor_ci95_reported_at": "a1.anchor_delta.ci95_block_bootstrap",
            "verdict": (f"the anchor does not move the correlation by construction; the "
                        f"measured within-low-regime baseline is {rho_base:+.4f} "
                        f"(POSITIVE = the inversion, not the physically correct sign), and "
                        f"R-29's -0.473 is the height-vs-height statistic on the shipped "
                        f"window, so it is not the baseline this test could move"),
        },
        "invariance": {
            "statement": ("the anchor subtracts one constant from du and one from H1, and "
                          "Spearman rho is invariant under any strictly increasing "
                          "per-variable transform, so rho(anchor delta) == rho(baseline) "
                          "to floating-point precision; an additive anchor can move the "
                          "LEVEL and can never move the CORRELATION"),
            "rho_anchor_minus_rho_baseline_abs": float(abs(rho_anchor - rho_base)),
            "prediction_confirmed": bool(rho_anchor > 0),
            "prediction_is_guaranteed": True,
        },
        "level": {
            "height_units": "metres, H = 654*45/median du",
            "plain_low_regime_median_H_m": h_all,
            "plain_low_regime_median_H1_m": float(np.median(e)),
            "plain_bias_m": float(h_all - float(np.median(e))),
            "anchored_median_H_m": h_anchor,
            "anchored_bias_m": float(h_anchor - a_h1),
            "bias_removed_m": float((h_all - float(np.median(e))) - (h_anchor - a_h1)),
            "ci95_anchored_bias_m": ci(boot_bias_anchor),
            "ci95_plain_bias_m": ci(boot_bias_plain),
        },
        "bootstrap": {
            "method": ("block bootstrap over contiguous 10-minute blocks of the low-regime "
                       "frames; blocks resampled with replacement, the anchor re-selected "
                       "inside each draw; 95 % percentile interval"),
            "block_s": BLOCK_S, "n_blocks": int(len(keys)), "n_draws_requested": int(n_boot),
            "n_draws_valid_rho": int(len(boot_rho)), "seed": int(seed),
            "draws_rho_head": [round(x, 5) for x in boot_rho[:200]],
            "draws_rho_full_file": "w34a_anchor.json (key a1.bootstrap.draws_rho_head is a head; "
                                   "the full draws are stored under a1.bootstrap.draws_rho)",
            "draws_rho": [round(x, 5) for x in boot_rho],
        },
        "threshold_sweep": threshold_sweep(med, h1),
        "supplementary_within_block": {
            "pre_registered": False,
            "statistic": ("spearman of the two series demeaned INSIDE each 10-minute block "
                          "(the anchor applied locally, the only anchor that can move a "
                          "correlation)"),
            "rho": float(rho_blk), "p": float(p_blk),
            "p_neff": p_at_neff(rho_blk, n_eff_blk), "n_eff": n_eff_blk,
            "n": int(okb.sum()),
        },
        "per_frame_series_file": "w34a_anchor.json (a1.series: stamps, median_du, H, H1)",
        "series": {
            "stamps": [str(s) for s in stamps],
            "median_du": [round(float(x), 4) for x in med],
            "H_m": [round(float(x), 2) if np.isfinite(x) else None for x in H],
            "H1_m": [round(float(x), 2) if np.isfinite(x) else None for x in h1],
        },
    }
    keep = ~np.isin(idx, anchor)
    r_ex, p_ex = spearmanr(ddu[keep], dh[keep])
    out["anchor_delta"]["sensitivity_excluding_anchor_frames"] = {
        "rho": float(r_ex), "p": float(p_ex), "n": int(keep.sum())}
    return out


# PURPOSE: Re-derive the basis of R-29's within-low-regime -0.473 on the shipped 2.22 h
#          dump, so the A1 report can say which statistic and which window that number
#          belongs to rather than quoting it as if it were the disparity baseline.
#          R-29/W5 define the low regime as H1 < 2750 m and correlate the pipeline's
#          triangulated HEIGHT with H1 over 215 frames (08:00-10:13 UTC).
# INPUTS: w4 dump path, reference rows/ts.
# OUTPUTS: dict with the disparity-domain and height-domain correlations on that dump at
#          both low-regime thresholds; {} when the dump is absent.
# KEYWORDS: R-29, basis, sign_convention, height_domain, replication
def r29_basis(w4_path, ref_rows, ref_ts):
    if not os.path.isfile(w4_path):
        return {}
    stamps, uv, kp2, _conf = load_dump(w4_path)
    med = np.array([median_du(uv[i], kp2[i])[0] for i in range(len(stamps))])
    h1 = np.full(len(stamps), np.nan)
    for i, s in enumerate(stamps):
        t = parse_stamp(s)
        if t is None:
            continue
        j = nearest_index(t.timestamp(), ref_ts)
        if j >= 0:
            h1[i] = ref_rows[j][1]
    H = height_from_du(med)
    out = {"dump": os.path.basename(w4_path), "n_frames": int(len(stamps)),
           "first": str(stamps[0]), "last": str(stamps[-1]), "arms": {}}
    for thr in (2750.0, 3000.0):
        m = np.isfinite(h1) & (h1 < thr) & np.isfinite(med)
        rd, pd_ = spearmanr(med[m], h1[m])
        rh, ph = spearmanr(H[m], h1[m])
        out["arms"][f"H1<{thr:.0f}"] = {
            "n": int(m.sum()), "rho_disparity_vs_H1": float(rd), "p": float(pd_),
            "rho_height_vs_H1": float(rh), "p_height": float(ph)}
    return out


# ===========================================================================================
# A2 — Q / H2 stratification
# ===========================================================================================

# PURPOSE: Build one arm of the A2 stratification: select the frames whose nearest
#          reference slot belongs to the arm's stratum, pool their matches into 300 s bins
#          exactly as W28 does, take the pooled per-match median (and mean) disparity per
#          bin, pair it with the median H1 of the arm's reference samples in that bin, and
#          compute the level and first-difference correlations at n_eff.
# INPUTS: stamps, uv, kp2, frame_keep (bool per frame), ref_rows, ref_keep (bool per
#         reference sample), label.
# OUTPUTS: dict with n_bins, n_frames, n_matches, n_eff of the statistic and of the
#          reference, level/dynamics rho with nominal and n_eff p-values, the number of
#          adjacent-bin differences, hours, and the bin series. Returns a dict with
#          "error" when fewer than 5 bins survive.
# KEYWORDS: A2, stratification, Q, H2, binning, n_eff, first_difference, dynamics
def run_arm(stamps, uv, kp2, frame_keep, ref_rows, ref_keep, label):
    bins = {}
    n_frames = 0
    n_matches = 0
    for i in np.where(frame_keep)[0]:
        t = parse_stamp(stamps[i])
        if t is None:
            continue
        du, cnt = median_du(uv[i], kp2[i])
        if not np.isfinite(du):
            continue
        a = np.asarray(uv[i], float)
        b = np.asarray(kp2[i], float)
        d = a[:, 0] - b[:, 0]
        d = d[np.isfinite(d)]
        bins.setdefault(int(t.timestamp() // BIN_S), []).append(d)
        n_frames += 1
        n_matches += cnt
    ref_kept = [(ref_rows[j][0], ref_rows[j][1]) for j in np.where(ref_keep)[0]]
    rows = []
    for key in sorted(bins):
        d = np.concatenate(bins[key])
        if len(d) < MIN_MATCHES:
            continue
        t0 = key * BIN_S
        t1 = t0 + BIN_S
        v = [h for (tt, h) in ref_kept if t0 <= tt < t1]
        if len(v) < MIN_REF:
            continue
        rows.append({"key": int(key), "t": float(t0), "ref": float(np.median(v)),
                     "median": float(np.median(d)), "mean": float(np.mean(d)),
                     "n_matches": int(len(d)), "n_ref": int(len(v))})
    if len(rows) < 5:
        return {"label": label, "n_bins": len(rows),
                "error": f"only {len(rows)} bins survive (need >= 5)"}
    tt = np.array([r["t"] for r in rows], float)
    ref = np.array([r["ref"] for r in rows], float)
    out = {"label": label, "n_bins": int(len(rows)), "n_frames": int(n_frames),
           "n_matches": int(n_matches), "hours": float((tt[-1] - tt[0]) / 3600.0),
           "first": fmt_time(tt[0]),
           "last": fmt_time(tt[-1]),
           "n_eff_ref": float(neff(ref)),
           "critical_abs_rho_p05": float(critical_rho(neff(ref))),
           "statistics": {}}
    for nm in ("median", "mean"):
        v = np.array([r[nm] for r in rows], float)
        m = np.isfinite(v) & np.isfinite(ref)
        if m.sum() < 5 or np.std(v[m]) == 0:
            continue
        rho, p = spearmanr(v[m], ref[m])
        n_eff_v = float(neff(v[m]))
        # first differences only between bins that are adjacent in time, so a dropped bin
        # cannot turn a 10-minute step into a 300 s difference
        d1, d2 = [], []
        for a_, b_ in zip(rows[:-1], rows[1:]):
            if b_["key"] - a_["key"] == 1:
                d1.append(b_[nm] - a_[nm])
                d2.append(b_["ref"] - a_["ref"])
        # W28's dynamics convention, and the one the verdict uses: np.diff of the same
        # 300 s binned series over consecutive rows (dropped bins included), with the
        # p-value evaluated at the LEVEL statistic's n_eff — W28/R-72 does exactly this,
        # so the all-frames arm must reproduce R-72's 0.2404 to be comparable. The
        # adjacent-only variant is kept as a secondary number because a dropped bin turns
        # a 10-minute step into a 300 s difference there; it is not the pre-registered one.
        w1 = np.diff(v[m])
        w2 = np.diff(ref[m])
        if len(w1) > 3 and np.std(w1) > 0 and np.std(w2) > 0:
            rd, pd_ = spearmanr(w1, w2)
        else:
            rd, pd_ = float("nan"), float("nan")
        d1 = np.asarray(d1, float)
        d2 = np.asarray(d2, float)
        rd_adj = float("nan")
        if len(d1) > 3 and np.std(d1) > 0 and np.std(d2) > 0:
            rd_adj = float(spearmanr(d1, d2)[0])
        out["statistics"][nm] = {
            "level_rho": float(rho), "level_p": float(p),
            "level_p_neff": p_at_neff(rho, n_eff_v),
            "n_eff": n_eff_v,
            "dynamics_rho": float(rd), "dynamics_p": float(pd_),
            # W28 convention: the dynamics p_eff uses the LEVEL statistic's n_eff, so the
            # two rows of one arm are judged at the same effective sample size
            "dynamics_p_neff": (p_at_neff(rd, n_eff_v) if np.isfinite(rd)
                                else float("nan")),
            "n_diffs": int(len(w1)),
            "dynamics_rho_adjacent_only": rd_adj,
            "n_diffs_adjacent_only": int(len(d1)),
            "critical_abs_rho_p05_stat": float(critical_rho(n_eff_v)),
        }
    out["series"] = {"t_utc": [fmt_time(x)
                               for x in tt],
                     "ref_H1_m": [round(x, 1) for x in ref],
                     "median_du_px": [round(r["median"], 4) for r in rows],
                     "mean_du_px": [round(r["mean"], 4) for r in rows]}
    return out


# PURPOSE: Run the whole A2 stratification: per-frame strata from the nearest reference
#          slot, the Q median over the analysis window, and the five pre-registered arms.
# INPUTS: stamps, uv, kp2, ref rows/ts.
# OUTPUTS: dict with the stratum definition (Q median, H2 fraction, counts) and one arm
#          per subset; the "all" arm is byte-comparable with W28/R-72 by construction.
# KEYWORDS: A2, Q_median, H2_present, arms, reproducibility_check
def run_a2(stamps, uv, kp2, ref_rows, ref_ts):
    n = len(stamps)
    ts = np.array([parse_stamp(s).timestamp() if parse_stamp(s) else np.nan
                   for s in stamps], float)
    q = np.full(n, np.nan)
    h2p = np.zeros(n, bool)
    have = np.zeros(n, bool)
    for i in range(n):
        if not np.isfinite(ts[i]):
            continue
        j = nearest_index(ts[i], ref_ts)
        if j >= 0:
            q[i] = ref_rows[j][2]
            h2p[i] = ref_rows[j][3]
            have[i] = True
    t0 = float(np.nanmin(ts))
    t1 = float(np.nanmax(ts)) + 1.0
    win = np.array([t0 <= t < t1 for t in ref_ts])
    q_win = np.array([ref_rows[j][2] for j in np.where(win)[0]], float)
    h2_win = np.array([ref_rows[j][3] for j in np.where(win)[0]], bool)
    q_med = float(np.median(q_win))
    all_ref = np.ones(len(ref_rows), bool)
    arms = {
        "all frames": (np.ones(n, bool), all_ref, "all frames"),
        f"Q >= {q_med:.0f}": (have & (q >= q_med), all_ref & (np.array([r[2] for r in ref_rows]) >= q_med),
                              f"Q >= median"),
        f"Q < {q_med:.0f}": (have & (q < q_med), all_ref & (np.array([r[2] for r in ref_rows]) < q_med),
                             "Q < median"),
        "H2 present": (have & h2p, all_ref & np.array([r[3] for r in ref_rows], bool),
                       "H2 present"),
        "H2 absent": (have & (~h2p), all_ref & (~np.array([r[3] for r in ref_rows], bool)),
                      "H2 absent"),
    }
    out = {"stratum_definition": {
        "Q_median_in_window": q_med,
        "Q_values_in_window": sorted({int(x) for x in q_win if np.isfinite(x)}),
        "H2_present_fraction_in_window": float(np.mean(h2_win)),
        "n_reference_slots_in_window": int(win.sum()),
        "n_frames": int(n),
        "n_frames_with_reference_within_120s": int(have.sum()),
        "n_frames_Q_ge_median": int((have & (q >= q_med)).sum()),
        "n_frames_H2_present": int((have & h2p).sum()),
        "window_utc": [fmt_time(t0, "%Y-%m-%dT%H:%M:%S"),
                       fmt_time(t1, "%Y-%m-%dT%H:%M:%S")],
        "bin_s": BIN_S, "min_matches": MIN_MATCHES, "min_ref": MIN_REF,
    }, "arms": {}}
    for label, (fk, rk, desc) in arms.items():
        res = run_arm(stamps, uv, kp2, fk, ref_rows, rk, label)
        res["description"] = desc
        out["arms"][label] = res
    return out


# ===========================================================================================
# A3 — full-field 960 crop vs the shipped 640 crop
# ===========================================================================================

# PURPOSE: Prepare one stereo pair exactly as the W4/W28 dump does — roll-correct camera 2,
#          warp camera 1 with the shipped affine, centre-crop — but at a chosen crop size
#          (960 for A3; 640 reproduces the dump bit for bit and is used as the control).
# INPUTS: name1 (devID1 filename), M (2x3), cfg (for sizes/roll), crop (int), images dir.
# OUTPUTS: (gray1, gray2) uint8 crop x crop, or None when an image is missing/unreadable.
# KEYWORDS: preparation, rectification, affine, roll, centre_crop
def prepare_pair(name1, M, cfg, crop, images_dir):
    import cv2
    base = name1.replace("devID1.jpg", "")
    p1 = os.path.join(images_dir, name1)
    p2 = os.path.join(images_dir, base + "devID2.jpg")
    if not (os.path.isfile(p1) and os.path.isfile(p2)):
        return None
    i1 = cv2.imread(p1)
    i2 = cv2.imread(p2)
    if i1 is None or i2 is None:
        return None
    orig = cfg.camera.original_size
    cxy = (orig[0] / 2.0, orig[1] / 2.0)
    roll = float(cfg.camera.roll_correction_deg or 0.0)
    if roll:
        i2 = cv2.warpAffine(i2, rotation_about(cxy, roll), dsize=orig)
    w1 = cv2.warpAffine(i1, M, dsize=orig)
    g1 = cv2.cvtColor(center_crop(w1, crop, crop), cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(center_crop(i2, crop, crop), cv2.COLOR_BGR2GRAY)
    return g1, g2


# PURPOSE: Mask statistics for one frame: how much of the field a radius mask keeps, and
#          the median disparity and match count inside it.
# INPUTS: a (Nx2 camera-1 coords), du (N), centre (float), radius (float).
# OUTPUTS: dict {fraction, n, median_du}; median_du is None when nothing is retained.
# KEYWORDS: mask, field_radius, retention, median_du
def mask_stats(a, du, centre, radius):
    r = np.hypot(a[:, 0] - centre, a[:, 1] - centre)
    keep = r < radius
    frac = float(np.mean(keep)) if len(keep) else float("nan")
    if keep.sum() < 10:
        return {"fraction": frac, "n": int(keep.sum()), "median_du": None}
    return {"fraction": frac, "n": int(keep.sum()),
            "median_du": float(np.median(du[keep]))}


# PURPOSE: Level correlation of a per-frame statistic against the reference: Spearman rho,
#          nominal p, n_eff and the p re-evaluated at n_eff.
# INPUTS: values (array), h1 (array, NaN where no reference).
# OUTPUTS: dict with rho, p, p_neff, n, n_eff, critical_abs_rho_p05; an empty dict when
#          fewer than 5 finite pairs exist.
# KEYWORDS: level, spearman, n_eff, p_neff
def level_corr(values, h1):
    v = np.asarray(values, float)
    m = np.isfinite(v) & np.isfinite(h1)
    if m.sum() < 5 or np.std(v[m]) == 0:
        return {}
    rho, p = spearmanr(v[m], h1[m])
    ne = float(neff(v[m]))
    return {"rho": float(rho), "p": float(p), "p_neff": p_at_neff(rho, ne),
            "n": int(m.sum()), "n_eff": ne,
            "critical_abs_rho_p05": float(critical_rho(ne))}


# PURPOSE: Run A3: re-rectify and re-match 100 frames at a 960 centre crop, compare them
#          with the stored 640 matches for the same stamps, and report level and static
#          ramp for both crops and both field masks.
# INPUTS: stamps, uv, kp2 (the dump, for the 640 arm), cfg, images dir, M, n_frames,
#         stride, ref rows/ts, run (provenance, for progress events), device.
# OUTPUTS: dict with the frame list, the per-frame series, the level correlations at
#          radius inf/450/300 for both crops, the static fits, the mask retention
#          fractions, and the cross-crop consistency check (the central 640 region of the
#          two runs must agree if the re-rectification reproduces the dump).
# KEYWORDS: A3, 960 crop, full field, RoMa, static_ramp, mask, retention, comparison
def run_a3(stamps, uv, kp2, cfg, images_dir, M, n_frames, stride, ref_rows, ref_ts,
           run, device="cuda"):
    from clouds.matching.matchers import create_matcher
    n_total = len(stamps)
    cand = list(range(0, n_total, int(stride)))[:int(n_frames)]
    matcher = create_matcher("roma", {"grid_stride": 8, "certainty_threshold": 0.0}, device)
    rows = []
    uv960, kp960 = [], []
    idx960 = []
    for j, i in enumerate(cand):
        name1 = str(stamps[i]) + "devID1.jpg"
        pair = prepare_pair(name1, M, cfg, CROP_WIDE, images_dir)
        if pair is None:
            run.event("a3_skip", stamp=str(stamps[i]), reason="unreadable image pair")
            continue
        a, b = matcher(*pair)
        a = np.asarray(a, float).reshape(-1, 2)
        b = np.asarray(b, float).reshape(-1, 2)
        du = a[:, 0] - b[:, 0]
        ok = np.isfinite(du)
        a, b, du = a[ok], b[ok], du[ok]
        if len(du) < MIN_MATCHES:
            run.event("a3_skip", stamp=str(stamps[i]), reason=f"{len(du)} matches")
            continue
        c960 = CROP_WIDE / 2.0
        c640 = CROP_SHIPPED / 2.0
        t = parse_stamp(stamps[i])
        jr = nearest_index(t.timestamp(), ref_ts) if t is not None else -1
        h1 = ref_rows[jr][1] if jr >= 0 else float("nan")
        # the stored 640 arm: same stamp, same masks, coordinates already in the 640 crop
        a6 = np.asarray(uv[i], float)
        b6 = np.asarray(kp2[i], float)
        du6 = a6[:, 0] - b6[:, 0]
        ok6 = np.isfinite(du6)
        a6, du6 = a6[ok6], du6[ok6]
        r = {"stamp": str(stamps[i]), "H1_m": float(h1) if np.isfinite(h1) else None,
             "n960": int(len(du)), "median_du_960": float(np.median(du)),
             "n640": int(len(du6)), "median_du_640": float(np.median(du6)),
             "file_index": int(i)}
        for rad in MASK_RADII:
            m9 = mask_stats(a, du, c960, rad)
            m6 = mask_stats(a6, du6, c640, rad)
            tag = f"r{int(rad)}"
            r[f"retention_960_{tag}"] = m9["fraction"]
            r[f"median_du_960_{tag}"] = m9["median_du"]
            r[f"n960_{tag}"] = m9["n"]
            r[f"retention_640_{tag}"] = m6["fraction"]
            r[f"median_du_640_{tag}"] = m6["median_du"]
            r[f"n640_{tag}"] = m6["n"]
        # central-region cross-check: the 960 run's matches inside the shipped 640 window
        keep = (np.abs(a[:, 0] - c960) < c640) & (np.abs(a[:, 1] - c960) < c640)
        r["median_du_960_central640"] = (float(np.median(du[keep]))
                                        if keep.sum() >= 10 else None)
        r["n960_central640"] = int(keep.sum())
        rows.append(r)
        uv960.append(a.astype(np.float32))
        kp960.append(b.astype(np.float32))
        idx960.append(i)
        if (j + 1) % 10 == 0:
            print(f"  A3 {j+1}/{len(cand)} frames, last {stamps[i]}, "
                  f"{len(du)} matches")
            run.event("a3_progress", done=j + 1, of=len(cand), matches=int(len(du)))
    if not rows:
        return {"error": "no A3 frame could be matched"}
    h1 = np.array([np.nan if r["H1_m"] is None else r["H1_m"] for r in rows], float)

    def col(name):
        return np.array([np.nan if r[name] is None else float(r[name]) for r in rows], float)

    out = {"n_frames": int(len(rows)), "stride": int(stride),
           "candidate_indices": int(len(cand)),
           "frames_first_last": [rows[0]["stamp"], rows[-1]["stamp"]],
           "crops_px": [CROP_SHIPPED, CROP_WIDE],
           "grid_stride": 8, "certainty_threshold": 0.0,
           "level": {}, "static": {}, "retention": {}, "cross_crop": {}}
    for crop in (640, 960):
        col_med = f"median_du_{crop}"
        out["level"][f"{crop}_all"] = level_corr(col(col_med), h1)
        for rad in MASK_RADII:
            out["level"][f"{crop}_r{int(rad)}"] = level_corr(col(f"{col_med}_r{int(rad)}"), h1)
        out["static"][f"{crop}_all"] = static_fit(
            uv960 if crop == 960 else uv, kp960 if crop == 960 else kp2,
            range(len(rows)) if crop == 960 else idx960,
            centre=crop / 2.0)
    # the 960 field restricted to the common 640 window, so the ramp comparison is
    # apples-to-apples with the 640 arm rather than confounded by the wider field
    out["static"]["960_common640"] = static_fit(uv960, kp960, range(len(rows)),
                                                centre=CROP_WIDE / 2.0,
                                                only_common_640=True)
    for rad in MASK_RADII:
        f9 = col(f"retention_960_r{int(rad)}")
        f6 = col(f"retention_640_r{int(rad)}")
        out["retention"][f"r{int(rad)}"] = {
            "960_median_fraction": float(np.nanmedian(f9)),
            "960_min_fraction": float(np.nanmin(f9)),
            "960_n_matches_median": float(np.nanmedian(col(f"n960_r{int(rad)}"))),
            "640_median_fraction": float(np.nanmedian(f6)),
            "640_n_matches_median": float(np.nanmedian(col(f"n640_r{int(rad)}"))),
        }
    dmed = col("median_du_960") - col("median_du_640")
    ok = np.isfinite(dmed)
    dcent = col("median_du_960_central640") - col("median_du_640")
    okc = np.isfinite(dcent)
    rho_x, p_x = spearmanr(col("median_du_960")[ok], col("median_du_640")[ok]) \
        if ok.sum() > 4 else (np.nan, np.nan)
    out["cross_crop"] = {
        "median_du_full_field_difference_px": {
            "median": float(np.median(dmed[ok])), "p05": float(np.percentile(dmed[ok], 5)),
            "p95": float(np.percentile(dmed[ok], 95)), "n": int(ok.sum())},
        "median_du_960_central640_minus_640_px": {
            "median": float(np.median(dcent[okc])) if okc.sum() else None,
            "p05": float(np.percentile(dcent[okc], 5)) if okc.sum() else None,
            "p95": float(np.percentile(dcent[okc], 95)) if okc.sum() else None,
            "n": int(okc.sum())},
        "spearman_median_du_960_vs_640": {"rho": float(rho_x), "p": float(p_x),
                                          "n": int(ok.sum())},
        "interpretation": ("the 960 arm is the same physical scene at native pixel scale; "
                           "a difference in the FULL-FIELD median is the outer field, a "
                           "difference restricted to the central 640 window is matcher or "
                           "rectification drift"),
    }
    out["series"] = {k: ([None if x is None else round(float(x), 4) for x in col(k)])
                     for k in ("median_du_960", "median_du_640",
                               "median_du_960_r450", "median_du_960_r300",
                               "median_du_640_r450", "median_du_640_r300")}
    out["series"]["stamps"] = [r["stamp"] for r in rows]
    out["series"]["H1_m"] = [None if not np.isfinite(x) else round(float(x), 2) for x in h1]
    out["per_frame"] = rows
    return out


# ===========================================================================================
# figure
# ===========================================================================================

# PURPOSE: Render the three-panel figure: A1 anchor deltas, A2 stratified level/dynamics
#          correlations, A3 640 vs 960 level and ramp.
# INPUTS: result dict (a1, a2, a3 arms already computed), output path.
# OUTPUTS: writes the PNG; returns its path. A panel whose data is missing is annotated
#          rather than drawn empty, so a failed package is visible in the figure.
# KEYWORDS: figure, matplotlib, anchor, Q_stratification, 960_crop
def make_figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # --- panel 1: A1 anchor deltas --------------------------------------------------------
    a1 = res.get("a1", {})
    s = a1.get("series")
    if s:
        med = np.array([np.nan if x is None else x for x in s["median_du"]], float)
        hh = np.array([np.nan if x is None else x for x in s["H_m"]], float)
        r1 = np.array([np.nan if x is None else x for x in s["H1_m"]], float)
        an = a1["anchor"]
        low = np.isfinite(med) & np.isfinite(r1) & (r1 < LOW_REGIME_M)
        err = np.abs(hh - r1)
        idx = np.where(low)[0]
        k = max(1, int(round(ANCHOR_FRAC * len(idx))))
        anch = idx[np.argsort(err[idx], kind="stable")[:k]]
        x = r1[idx] - an["median_H1_m"]
        y = med[idx] - an["median_du_px"]
        xlim = (float(np.percentile(x, 1)), float(np.percentile(x, 99)))
        ylim = (float(np.percentile(y, 1)), float(np.percentile(y, 99)))
        padx = 0.08 * (xlim[1] - xlim[0] + 1e-9)
        pady = 0.08 * (ylim[1] - ylim[0] + 1e-9)
        ax[0].set_xlim(xlim[0] - padx, xlim[1] + padx)
        ax[0].set_ylim(ylim[0] - pady, ylim[1] + pady)
        outside = int(np.sum((x < xlim[0]) | (x > xlim[1]) | (y < ylim[0]) | (y > ylim[1])))
        ax[0].scatter(x, y, s=3, c="#9bb8d3", alpha=0.35, lw=0,
                      label="low-regime frames")
        # equal-count bins of dH with the median and IQR of ddu: the monotone relation the
        # rho measures, drawn so the quantised reference heights cannot fake a trend
        qs = np.quantile(x, np.linspace(0, 1, 13))
        bx, by, blo, bhi = [], [], [], []
        for j in range(12):
            m_ = (x >= qs[j]) & (x <= qs[j + 1] if j == 11 else x < qs[j + 1])
            if m_.sum() < 10:
                continue
            bx.append(float(np.median(x[m_])))
            by.append(float(np.median(y[m_])))
            blo.append(float(np.percentile(y[m_], 25)))
            bhi.append(float(np.percentile(y[m_], 75)))
        ax[0].errorbar(bx, by, yerr=[np.array(by) - np.array(blo),
                                     np.array(bhi) - np.array(by)],
                       fmt="o-", ms=3.5, lw=1.2, color="#123f6d",
                       label="dH bins: median ddu, IQR")
        ax[0].scatter(x[np.isin(idx, anch)], y[np.isin(idx, anch)], s=10, c="#c1440e",
                      lw=0, label=f"anchor (10 %, n={an['n']})")
        ax[0].axhline(0, color="k", lw=0.5)
        ax[0].axvline(0, color="k", lw=0.5)
        b = a1["baseline_within_low_regime"]
        d = a1["anchor_delta"]
        ci = d["ci95_block_bootstrap"]
        ax[0].text(0.03, 0.97,
                   f"rho(ddu,dH) = {d['rho']:+.3f}\n"
                   f"95 % block-bootstrap CI [{ci['lo']:+.3f}, {ci['hi']:+.3f}]\n"
                   f"baseline rho(median du,H1) = {b['rho']:+.3f}\n"
                   f"n={d['n']}, n_eff={b['n_eff_H1']:.0f}\n"
                   f"identical by construction (location shift)\n"
                   f"axes clipped to the 1-99 % range ({outside} pts outside)",
                   transform=ax[0].transAxes, va="top", fontsize=7.5,
                   bbox=dict(fc="white", ec="#999", lw=0.5, alpha=0.9))
        ax[0].legend(fontsize=7, loc="lower right")
        ax[0].set_xlabel("dH = H1 - anchor H1  [m]")
        ax[0].set_ylabel("ddu = median du - anchor median du  [px]")
        ax[0].set_title("A1 anchor: deltas in the low regime (H1 < 3000 m)", fontsize=9.5)
    else:
        ax[0].text(0.5, 0.5, "A1 not run", ha="center", transform=ax[0].transAxes)

    # --- panel 2: A2 stratified level and dynamics ---------------------------------------
    a2 = res.get("a2", {}).get("arms", {})
    if a2:
        labels = list(a2)
        lev = [a2[k].get("statistics", {}).get("median", {}).get("level_rho", np.nan)
               for k in labels]
        dyn = [a2[k].get("statistics", {}).get("median", {}).get("dynamics_rho", np.nan)
               for k in labels]
        xx = np.arange(len(labels))
        ax[1].bar(xx - 0.2, lev, width=0.38, color="#1f6feb", label="level rho")
        ax[1].bar(xx + 0.2, dyn, width=0.38, color="#c1440e", label="first-difference rho")
        ax[1].axhline(0, color="k", lw=0.8)
        tick = []
        for i, k in enumerate(labels):
            st = a2[k].get("statistics", {}).get("median", {})
            ax[1].text(i - 0.2, (lev[i] if np.isfinite(lev[i]) else 0) + 0.02,
                       f"{lev[i]:+.2f}", ha="center", fontsize=7)
            ax[1].text(i - 0.2, (lev[i] if np.isfinite(lev[i]) else 0) + 0.10,
                       f"p_eff {st.get('level_p_neff', float('nan')):.3f}",
                       ha="center", fontsize=5.8, color="#1f6feb")
            dy = st.get("dynamics_rho", float("nan"))
            ax[1].text(i + 0.2, (dy if np.isfinite(dy) else 0) + 0.02,
                       f"{dy:+.2f}", ha="center", fontsize=7)
            tick.append(f"{k.replace(' frames', '')}\n{a2[k].get('n_bins', 0)} b, "
                        f"n_eff {st.get('n_eff', float('nan')):.1f}")
        ax[1].set_xticks(xx)
        ax[1].set_xticklabels(tick, fontsize=6.3)
        ax[1].set_ylim(-0.45, 1.05)
        ax[1].set_ylabel("Spearman rho (positive = inversion)")
        ax[1].legend(fontsize=7, loc="upper right")
        ax[1].set_title("A2 Q / H2 strata: level and dynamics (median du)", fontsize=9.5)
    else:
        ax[1].text(0.5, 0.5, "A2 not run", ha="center", transform=ax[1].transAxes)

    # --- panel 3: A3 640 vs 960 ----------------------------------------------------------
    a3 = res.get("a3", {})
    if a3.get("series"):
        s3 = a3["series"]
        m9 = np.array([np.nan if v is None else v for v in s3["median_du_960"]], float)
        m6 = np.array([np.nan if v is None else v for v in s3["median_du_640"]], float)
        ok = np.isfinite(m9) & np.isfinite(m6)
        ax[2].scatter(m6[ok], m9[ok], s=16, c="#1f6feb", alpha=0.8, lw=0, label="all matches")
        m9m = np.array([np.nan if v is None else v for v in s3["median_du_960_r300"]], float)
        m6m = np.array([np.nan if v is None else v for v in s3["median_du_640_r300"]], float)
        okm = np.isfinite(m9m) & np.isfinite(m6m)
        ax[2].scatter(m6m[okm], m9m[okm], s=16, c="#2e8b57", alpha=0.8, lw=0,
                      label="radius < 300 px mask")
        lo = float(np.nanmin([m6[ok].min(), m9[ok].min()])) - 1
        hi = float(np.nanmax([m6[ok].max(), m9[ok].max()])) + 1
        ax[2].plot([lo, hi], [lo, hi], "k--", lw=0.8, label="1:1")
        lv = a3["level"]
        txt = []
        for tag, key in (("640 all", "640_all"), ("960 all", "960_all"),
                         ("640 r300", "640_r300"), ("960 r300", "960_r300")):
            e = lv.get(key, {})
            if e:
                txt.append(f"{tag}: rho {e['rho']:+.3f} (n_eff {e['n_eff']:.0f}, "
                           f"p_eff {e['p_neff']:.3f})")
        st = a3["static"]
        txt.append(f"static u-span: 640 {st['640_all']['du_span_u_px']:+.2f} px, "
                   f"960 {st['960_all']['du_span_u_px']:+.2f} px")
        txt.append(f"960 restricted to central 640: "
                   f"{st['960_common640']['du_span_u_px']:+.2f} px")
        rt = a3.get("retention", {})
        if rt:
            txt.append(f"mask retention r450: 960 {rt['r450']['960_median_fraction']:.2f} "
                       f"/ 640 {rt['r450']['640_median_fraction']:.2f}; "
                       f"r300: 960 {rt['r300']['960_median_fraction']:.2f} "
                       f"/ 640 {rt['r300']['640_median_fraction']:.2f}")
        xc = a3.get("cross_crop", {}).get("median_du_960_central640_minus_640_px", {})
        if xc.get("median") is not None:
            txt.append(f"central-640 median difference "
                       f"{xc['median']:+.2f} px (n={xc['n']})")
        ax[2].text(0.03, 0.97, "\n".join(txt), transform=ax[2].transAxes, va="top",
                   fontsize=7, bbox=dict(fc="white", ec="#999", lw=0.5, alpha=0.9))
        ax[2].legend(fontsize=7, loc="lower right")
        ax[2].set_xlabel("median du, shipped 640 crop  [px]")
        ax[2].set_ylabel("median du, 960 crop  [px]")
        ax[2].set_title(f"A3 full field: 640 vs 960 ({a3['n_frames']} frames, "
                        f"n_ref={lv.get('640_all', {}).get('n', 0)})", fontsize=9.5)
    else:
        ax[2].text(0.5, 0.5, "A3 not run", ha="center", transform=ax[2].transAxes)

    fig.suptitle("W34 package A — cheap reference/anchor checks on the 7.92 h dump",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, bbox_inches="tight", facecolor="white", dpi=130)
    return path


# ===========================================================================================
# main
# ===========================================================================================

# PURPOSE: Drive package A end to end: open the provenance run, execute A1, A2 and A3,
#          write the JSON after each stage (so a late GPU failure cannot lose the earlier
#          numbers), render the figure, and close the run with a structured summary.
# INPUTS: argv (see the module banner for the flags).
# OUTPUTS: w34a_anchor.json, docs/report/w34a_anchor.png, and the run directory's
#          run_manifest.json + run.log. Returns the result dict.
# KEYWORDS: main, pipeline, provenance, incremental_json
def main(argv=None):
    ap = argparse.ArgumentParser(description="W34 package A — anchor / Q-H2 / full field")
    ap.add_argument("--dump", default=DEFAULT_DUMP)
    ap.add_argument("--w4", default=DEFAULT_W4)
    ap.add_argument("--log", default=DEFAULT_LOG)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--images", default=DEFAULT_IMAGES)
    ap.add_argument("--n-a3", type=int, default=100)
    ap.add_argument("--stride-a3", type=int, default=28)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-a3", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    M = np.array(cfg.calibration_record.matrix_2x3, float)
    run = start_run(HERE, "w34a-anchor", "w34a_anchor.py", sys.argv, REPO, cfg)
    run.add_input("match_dump", args.dump)
    run.add_input("ceilometer", args.log)
    run.add_input("w4_dump", args.w4)
    run.add_input("config", args.config)
    run.record("purpose", package="A", round="W34",
               a1_anchor_fraction=ANCHOR_FRAC, a1_low_regime_m=LOW_REGIME_M,
               a1_block_s=BLOCK_S, a2_bin_s=BIN_S, a2_min_matches=MIN_MATCHES,
               a2_min_ref=MIN_REF, a3_crop=CROP_WIDE, a3_n=args.n_a3,
               a3_stride=args.stride_a3, masks_px=list(MASK_RADII))
    print(f"dump {args.dump}")
    stamps, uv, kp2, conf = load_dump(args.dump)
    print(f"loaded {len(stamps)} frames, {stamps[0]} .. {stamps[-1]}")
    run.event("dump_loaded", n_frames=len(stamps), first=str(stamps[0]),
              last=str(stamps[-1]), has_conf=conf is not None)
    ref_rows, ref_ts = load_reference(args.log)
    print(f"reference: {len(ref_rows)} slots with H1, {ref_rows[0][0]:.0f} .. "
          f"{ref_rows[-1][0]:.0f}")

    res = {
        "meta": {
            "round": "W34", "package": "A", "script": os.path.basename(__file__),
            "preregistration": os.path.join(REPO, "experiments", "w34",
                                            "PREREGISTRATION.md"),
            "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "run_manifest": str(run.run_dir / "run_manifest.json"),
            "run_dir": str(run.run_dir),
            "dump": args.dump, "ceilometer": args.log,
            "inputs": {"dump_sha256": None, "ceilometer_sha256": None},
            "geometry": {"f_px_per_rad": F_PX, "baseline_m": B_M,
                         "height_law": "H = f*B/median du",
                         "calibration_id": cfg.calibration_record.id,
                         "matrix_2x3": [list(map(float, r)) for r in M],
                         "roll_correction_deg": float(cfg.camera.roll_correction_deg or 0.0),
                         "original_size": list(cfg.camera.original_size),
                         "crops": [CROP_SHIPPED, CROP_WIDE]},
            "sign_convention": {
                "disparity_domain": ("higher reference height -> lower disparity is the "
                                     "physically correct sign, so a POSITIVE rho of du "
                                     "against H1 is the inversion"),
                "height_domain": ("the same inversion appears NEGATIVE when the estimator's "
                                  "height is correlated with H1; R-29's -0.473 is that "
                                  "height-domain statistic, not the disparity one"),
            },
            "ceilometer_clock": "MSK (+3 h), compared on W28's naive-timestamp clock",
        },
        "a1": {}, "a2": {}, "a3": {},
    }
    res["meta"]["inputs"]["dump_sha256"] = run.manifest["inputs"]["match_dump"]["sha256"]
    res["meta"]["inputs"]["ceilometer_sha256"] = run.manifest["inputs"]["ceilometer"]["sha256"]

    def dump_json():
        with open(OUT_JSON, "w") as fh:
            json.dump(res, fh, indent=1,
                      default=lambda o: float(o)
                      if isinstance(o, (np.floating, np.integer))
                      else (bool(o) if isinstance(o, np.bool_) else str(o)))
        return OUT_JSON

    # --- A1 ------------------------------------------------------------------------------
    print("\n[A1] known-height anchor")
    res["a1"] = run_a1(stamps, uv, kp2, ref_rows, ref_ts, n_boot=args.boot)
    res["a1"]["r29_basis"] = r29_basis(args.w4, ref_rows, ref_ts)
    if "error" not in res["a1"]:
        b = res["a1"]["baseline_within_low_regime"]
        d = res["a1"]["anchor_delta"]
        ci = d["ci95_block_bootstrap"]
        lv = res["a1"]["level"]
        sup = res["a1"]["supplementary_within_block"]
        print(f"  low regime {res['a1']['n_low_regime']} frames, anchor "
              f"{res['a1']['anchor']['n']}")
        print(f"  baseline rho(median du,H1) = {b['rho']:+.3f} (p {b['p']:.2e}, "
              f"n_eff {b['n_eff_H1']:.1f})")
        print(f"  anchor   rho(ddu,dH)       = {d['rho']:+.3f} "
              f"CI [{ci['lo']:+.3f}, {ci['hi']:+.3f}]")
        print(f"  level: plain bias {lv['plain_bias_m']:+.1f} m, anchored "
              f"{lv['anchored_bias_m']:+.1f} m")
        print(f"  supplementary within-block rho = {sup['rho']:+.3f} "
              f"(p_eff {sup['p_neff']:.3f})")
    dump_json()
    run.event("a1_done",
              n_low=res["a1"].get("n_low_regime"),
              rho=res["a1"].get("baseline_within_low_regime", {}).get("rho"),
              anchored_bias_m=res["a1"].get("level", {}).get("anchored_bias_m"))

    # --- A2 ------------------------------------------------------------------------------
    print("\n[A2] Q / H2 stratification")
    res["a2"] = run_a2(stamps, uv, kp2, ref_rows, ref_ts)
    sd = res["a2"]["stratum_definition"]
    print(f"  Q median {sd['Q_median_in_window']:.0f}, H2 present "
          f"{sd['H2_present_fraction_in_window']:.3f}, "
          f"{sd['n_frames_with_reference_within_120s']}/{sd['n_frames']} frames labelled")
    for label, arm in res["a2"]["arms"].items():
        st = arm.get("statistics", {}).get("median", {})
        if st:
            print(f"  {label:<12} {arm['n_bins']:>3} bins  n_eff {st['n_eff']:>5.1f}  "
                  f"level {st['level_rho']:+.3f} (p_eff {st['level_p_neff']:.4f})  "
                  f"dyn {st['dynamics_rho']:+.3f} (p {st['dynamics_p']:.3f})")
        else:
            print(f"  {label:<12} {arm.get('error')}")
    dump_json()
    run.event("a2_done", arms={k: v.get("statistics", {}).get("median", {}).get("level_rho")
                               for k, v in res["a2"]["arms"].items()})

    # --- A3 ------------------------------------------------------------------------------
    if args.skip_a3:
        res["a3"] = {"skipped": True}
    else:
        print(f"\n[A3] 960 full-field subset, {args.n_a3} frames stride {args.stride_a3}")
        res["a3"] = run_a3(stamps, uv, kp2, cfg, args.images, M, args.n_a3,
                           args.stride_a3, ref_rows, ref_ts, run, device=args.device)
        if "error" not in res["a3"]:
            for crop in (640, 960):
                e = res["a3"]["level"][f"{crop}_all"]
                print(f"  {crop} all: rho {e['rho']:+.3f} (n_eff {e['n_eff']:.1f}, "
                      f"p_eff {e['p_neff']:.4f}, n {e['n']})")
                for rad in MASK_RADII:
                    e = res["a3"]["level"][f"{crop}_r{int(rad)}"]
                    print(f"  {crop} r{int(rad)}: rho {e['rho']:+.3f} (n_eff "
                          f"{e['n_eff']:.1f}, p_eff {e['p_neff']:.4f})")
            for k in ("640_all", "960_all", "960_common640"):
                s = res["a3"]["static"][k]
                print(f"  static {k}: du_u {s['du_u']:+.5f} px/px, span over the crop "
                      f"{s['du_span_u_px']:+.2f} px, R2 {s['du_r2']:.3f}, "
                      f"{s['n_cells']} cells")
            for rad in MASK_RADII:
                r_ = res["a3"]["retention"][f"r{int(rad)}"]
                print(f"  retention r{int(rad)}: 960 {r_['960_median_fraction']:.3f}, "
                      f"640 {r_['640_median_fraction']:.3f}")
            x = res["a3"]["cross_crop"]
            print(f"  full-field median du difference: "
                  f"{x['median_du_full_field_difference_px']['median']:+.3f} px; "
                  f"central-640 difference: "
                  f"{x['median_du_960_central640_minus_640_px']['median']}")
        else:
            print(f"  A3 FAILED: {res['a3']['error']}")
    dump_json()
    run.event("a3_done", n=res["a3"].get("n_frames"), error=res["a3"].get("error"))

    # --- verdicts, figure, close ---------------------------------------------------------
    res["verdicts"] = verdicts(res)
    fig = make_figure(res, FIG)
    res["figure"] = fig
    dump_json()
    print(f"\nwrote {OUT_JSON}\nwrote {fig}")
    run.record("results", verdicts=res["verdicts"], json=OUT_JSON, figure=fig)
    run.close("ok")
    print(f"manifest {run.run_dir / 'run_manifest.json'}")
    return res


# PURPOSE: Turn the three measured packages into the pre-registered verdicts, so the
#          RESULT.md and the parent read the same words the JSON carries.
# INPUTS: result dict with a1/a2/a3 filled.
# OUTPUTS: dict of short verdict strings and the booleans they rest on. A missing package
#          yields "NOT RUN" rather than a silent pass.
# KEYWORDS: verdict, gate, pre_registration, A1, A2, A3
def verdicts(res):
    out = {}
    a1 = res.get("a1", {})
    if a1 and "error" not in a1:
        d = a1["anchor_delta"]
        b = a1["baseline_within_low_regime"]
        out["a1"] = {
            "prediction": "the anchor does not fix the wrong sign",
            "measured_rho": d["rho"],
            "baseline_rho": b["rho"],
            "verdict": ("CONFIRMED — and vacuous for the correlation: the anchor is a "
                        "location shift, rho is invariant, so the sign cannot move. A1 "
                        "establishes only that the low-regime LEVEL bias is removable "
                        f"({a1['level']['plain_bias_m']:+.1f} m -> "
                        f"{a1['level']['anchored_bias_m']:+.1f} m) and that the inversion "
                        "is not an additive offset."),
            "level_only": True,
        }
    else:
        out["a1"] = {"verdict": "NOT RUN"}
    a2 = res.get("a2", {}).get("arms", {})
    if a2:
        pos = {k: v.get("statistics", {}).get("median", {}).get("level_rho")
               for k, v in a2.items()}
        pos = {k: v for k, v in pos.items() if v is not None}
        all_pos = all(v > 0 for v in pos.values())
        out["a2"] = {
            "prediction": "the inversion (positive level rho) persists in every subset",
            "level_rho_by_arm": pos,
            "verdict": ("CONFIRMED — positive in all "
                        f"{len(pos)} arms" if all_pos else
                        "REFUTED — at least one arm is not positive"),
            "min_abs_rho": float(min(abs(v) for v in pos.values())) if pos else None,
        }
    else:
        out["a2"] = {"verdict": "NOT RUN"}
    a3 = res.get("a3", {})
    if a3.get("level"):
        lv = a3["level"]
        r960 = lv["960_all"]["rho"]
        r640 = lv["640_all"]["rho"]
        spans = {k: a3["static"][k]["du_span_u_px"]
                 for k in ("640_all", "960_all", "960_common640")}
        out["a3"] = {
            "prediction": ("the inversion persists and the static ramp may grow at the "
                           "wider crop"),
            "level_rho_640": r640, "level_rho_960": r960,
            "static_u_span_px": spans,
            "verdict": ("CONFIRMED — both crops keep a positive level rho"
                        if (r960 > 0 and r640 > 0) else
                        "REFUTED — the crops disagree in sign"),
        }
    else:
        out["a3"] = {"verdict": "NOT RUN", "error": a3.get("error")}
    return out


if __name__ == "__main__":
    main()
