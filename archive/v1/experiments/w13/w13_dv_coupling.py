# PURPOSE: Decide whether the W12 finding — r(|dv|, du) ~ +0.26 WITHIN both regimes — is a
#          depth-dependent geometric defect or a position-dependent residual-rectification /
#          calibration artefact.
#
#          THE TWO ESTIMATORS, both pre-committed in experiments/w13/PREREGISTRATION.md:
#            r_res     — subtract a per-cell static (du, dv) field (W9's fit_cell family,
#                        EXTENDED to dv) and recompute the within-regime correlation;
#            r_partial — partial correlation of |dv| and du controlling linear (u, v),
#                        with no subtraction.
#          They bracket the effect: r_res removes structure at any spatial scale, r_partial
#          only its linear part. r_partial persisting while r_res collapses means the
#          coupling is spatially structured at a scale the linear control misses, which is a
#          position-dependent artefact rather than a depth effect.
#
#          OUT OF SAMPLE. The per-cell field is fitted on one contiguous half of the frames
#          and applied to the other (both directions pooled), never fitted and scored on the
#          same frames. G3 is respected: no parameter is chosen on the scored data.
#
#          ALSO PRE-REGISTERED: per-cell slope homogeneity (a global baseline term must have
#          one slope everywhere) and a session-half stability mirror of the paper's own
#          two-halves criterion for the static field.
# INPUTS: experiments/w4/matches_roma_20250523.npz, the DOL-2 log (regime sort only, G1).
# OUTPUTS: experiments/w13/w13_dv_coupling.json, docs/report/w13_dv_coupling.png.
# KEYWORDS: dv, depth_dependence, residual_rectification, partial_correlation, slope
#           homogeneity, static field, session halves, candidate not cause
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "experiments", "w12"))
# Reuse W12's loader so the frame set, regime labels and match preparation are identical.
from w12_scale_audit import (DUMP, CEILOMETER, REGIME_LOW_MAX, REGIME_HIGH_MIN,  # noqa: E402
                             load_frames, ols)

CELL, GRID = 20, 32          # the W9 cell scheme
HOMOG_CELL = 80              # 8 x 8 cells for the slope-homogeneity test (pre-registered)
MIN_HOMOG_MATCHES = 200
OUT_JSON = os.path.join(HERE, "w13_dv_coupling.json")
FIG = os.path.join(REPO, "docs", "report", "w13_dv_coupling.png")


# PURPOSE: Flatten the per-frame matches into pooled arrays plus a frame index.
# INPUTS: frames (W12 loader output).
# OUTPUTS: dict of pooled arrays u, v, du, dv_abs, dv_signed, ref, frame_idx.
# KEYWORDS: pooling, flatten, match_arrays
def flatten(frames):
    u = np.concatenate([f["u"] for f in frames])
    v = np.concatenate([f["v"] for f in frames])
    du = np.concatenate([f["du"] for f in frames])
    dv = np.concatenate([f["dv"] for f in frames])
    ref = np.concatenate([np.full(len(f["u"]), f["ref"]) for f in frames])
    fid = np.concatenate([np.full(len(f["u"]), i) for i, f in enumerate(frames)])
    return {"u": u, "v": v, "du": du, "dv": dv, "dv_abs": np.abs(dv),
            "ref": ref, "fid": fid}


# PURPOSE: Within-regime Pearson r(|dv|, du), and the partial r controlling linear (u, v).
# INPUTS: pooled arrays; regime mask selector.
# OUTPUTS: dict {regime: {"r":, "n":}}, and the same for the partial correlation.
# KEYWORDS: within_regime, correlation, partial_correlation
def partial_r(x, y, Z):
    """Pearson r between x and y after removing the linear span of Z's columns."""
    A = np.column_stack([Z, np.ones(len(x))])
    cx, *_ = np.linalg.lstsq(A, x, rcond=None)
    cy, *_ = np.linalg.lstsq(A, y, rcond=None)
    rx, ry = x - A @ cx, y - A @ cy
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def regime_corrs(x, y, ref, u, v, partial=False):
    out = {}
    for name, m in (("low", ref < REGIME_LOW_MAX), ("high", ref > REGIME_HIGH_MIN),
                    ("pooled", np.ones(len(ref), bool))):
        if m.sum() < 100:
            out[name] = {"r": float("nan"), "n": int(m.sum())}
            continue
        if partial:
            r = partial_r(x[m], y[m], np.column_stack([u[m], v[m]]))
        else:
            r = float(np.corrcoef(x[m], y[m])[0, 1]) if np.std(x[m]) and np.std(y[m]) else float("nan")
        out[name] = {"r": float(r), "n": int(m.sum())}
    return out


def main():
    frames = load_frames(DUMP, CEILOMETER)
    print(f"loaded {len(frames)} frames, {sum(len(f['u']) for f in frames):,} matches")
    P = flatten(frames)

    # --- r_raw / r_partial --------------------------------------------------------------
    r_raw = regime_corrs(P["dv_abs"], P["du"], P["ref"], P["u"], P["v"], partial=False)
    r_partial = regime_corrs(P["dv_abs"], P["du"], P["ref"], P["u"], P["v"], partial=True)
    print("\nRAW r(|dv|, du):      low %+.4f (n %d)  high %+.4f (n %d)" %
          (r_raw["low"]["r"], r_raw["low"]["n"], r_raw["high"]["r"], r_raw["high"]["n"]))
    print("PARTIAL r control(u,v): low %+.4f        high %+.4f" %
          (r_partial["low"]["r"], r_partial["high"]["r"]))

    # --- r_res: out-of-sample per-cell static (du, dv) ---------------------------------
    cell = np.clip((P["u"] / CELL).astype(int), 0, GRID - 1) * GRID \
        + np.clip((P["v"] / CELL).astype(int), 0, GRID - 1)
    half = len(frames) // 2
    fids = [np.arange(0, half), np.arange(half, len(frames))]
    du_res, dv_res, ref_res, u_res, v_res = [], [], [], [], []
    fit_info = []
    for tr, te in ((fids[0], fids[1]), (fids[1], fids[0])):
        tr_mask = np.isin(P["fid"], tr)
        n_cells = GRID * GRID
        sdu = np.bincount(cell[tr_mask], weights=P["du"][tr_mask], minlength=n_cells)
        sdv = np.bincount(cell[tr_mask], weights=P["dv"][tr_mask], minlength=n_cells)
        n = np.bincount(cell[tr_mask], minlength=n_cells)
        good = n >= 5
        du_off = np.zeros(n_cells); dv_off = np.zeros(n_cells)
        du_off[good] = sdu[good] / n[good]
        dv_off[good] = sdv[good] / n[good]
        te_mask = np.isin(P["fid"], te)
        du_res.append(P["du"][te_mask] - du_off[cell[te_mask]])
        dv_res.append(P["dv"][te_mask] - dv_off[cell[te_mask]])
        ref_res.append(P["ref"][te_mask])
        u_res.append(P["u"][te_mask]); v_res.append(P["v"][te_mask])
        fit_info.append({"cells_fitted": int(good.sum()), "train_frames": int(len(tr))})
    du_res = np.concatenate(du_res); dv_res = np.concatenate(dv_res)
    ref_res = np.concatenate(ref_res); u_res = np.concatenate(u_res); v_res = np.concatenate(v_res)
    r_res = regime_corrs(np.abs(dv_res), du_res, ref_res, u_res, v_res, partial=False)
    print("OUT-OF-SAMPLE r_res:   low %+.4f (n %d)  high %+.4f (n %d)" %
          (r_res["low"]["r"], r_res["low"]["n"], r_res["high"]["r"], r_res["high"]["n"]))

    # --- pre-committed reading rule -----------------------------------------------------
    def classify(rp, rr):
        if rp >= 0.15 and rr >= 0.15:
            return "depth_dependent_geometric_candidate"
        if rp >= 0.15 and rr < 0.05:
            return "position_dependent_artefact (spatially structured beyond the linear control)"
        if rp < 0.05 and rr < 0.05:
            return "position_dependent_artefact (static pattern re-expressing itself)"
        return "inconclusive"
    verdicts = {nm: classify(r_partial[nm]["r"], r_res[nm]["r"]) for nm in ("low", "high")}
    print(f"\nPRE-COMMITTED VERDICT  low: {verdicts['low']}")
    print(f"                       high: {verdicts['high']}")

    # --- slope homogeneity --------------------------------------------------------------
    hc = np.clip((P["u"] / HOMOG_CELL).astype(int), 0, 7) * 8 \
        + np.clip((P["v"] / HOMOG_CELL).astype(int), 0, 7)
    slopes, su, sv, counts = [], [], [], []
    for c in range(64):
        m = hc == c
        if m.sum() < MIN_HOMOG_MATCHES:
            continue
        du_c, dv_c, ref_c = P["du"][m], P["dv_abs"][m], P["ref"][m]
        # remove each regime's own means, so the slope is not the between-regime difference
        y = dv_c.copy(); x = du_c.copy()
        for rg in (ref_c < REGIME_LOW_MAX, ref_c > REGIME_HIGH_MIN):
            if rg.sum() > 10:
                y[rg] -= y[rg].mean(); x[rg] -= x[rg].mean()
        coef, se, _ = ols(np.column_stack([x, np.ones(len(x))]), y)
        if np.isfinite(coef[0]) and np.isfinite(se[0]) and se[0] > 0:
            slopes.append(float(coef[0])); su.append(int(c % 8)); sv.append(int(c // 8))
            counts.append(int(m.sum()))
    slopes = np.array(slopes)
    if len(slopes) > 3:
        pooled = float(np.average(slopes, weights=counts))
        # Q heterogeneity: needs per-cell SE, recompute quickly is overkill; use spread-based
        iqr = float(np.percentile(slopes, 75) - np.percentile(slopes, 25))
        med = float(np.median(slopes))
        rho_u = float(spearmanr(su, slopes).statistic)
        rho_v = float(spearmanr(sv, slopes).statistic)
        position_dependent = bool(iqr > 0.5 * abs(med) or abs(rho_u) >= 0.3 or abs(rho_v) >= 0.3)
        homog = {"n_cells": len(slopes), "median_slope": med, "iqr": iqr,
                 "rho_slope_u": rho_u, "rho_slope_v": rho_v,
                 "position_dependent": position_dependent}
        print(f"\nSLOPE HOMOGENEITY: {len(slopes)} cells, median {med:+.4f}, IQR {iqr:.4f}, "
              f"rho(slope,u) {rho_u:+.2f}, rho(slope,v) {rho_v:+.2f}")
        print(f"  pre-committed rule -> position-dependent: {position_dependent}")
    else:
        homog = {"n_cells": len(slopes)}
        print("\nSLOPE HOMOGENEITY: too few cells")

    # --- Amendment B: session-half stability -------------------------------------------
    def per_frame_slope(idx):
        out = []
        for i in idx:
            f = frames[i]
            if len(f["du"]) < 50:
                out.append(np.nan); continue
            X = np.column_stack([f["du"], np.ones(len(f["du"]))])
            coef, _, _ = ols(X, np.abs(f["dv"]))
            out.append(float(coef[0]))
        return np.array(out)
    a, b = per_frame_slope(fids[0]), per_frame_slope(fids[1])
    m = np.isfinite(a) & np.isfinite(b)
    cross_r = float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 5 else float("nan")
    def regmix(idx):
        r = np.array([frames[i]["ref"] for i in idx])
        return {"low_frac": float((r < REGIME_LOW_MAX).mean()),
                "high_frac": float((r > REGIME_HIGH_MIN).mean())}
    stable = bool(np.isfinite(cross_r) and cross_r >= 0.7)
    print(f"\nAMENDMENT B (session halves): cross-half r = {cross_r:+.3f}  "
          f"-> {'stable/geometric candidate' if stable else 'not stable'}")
    print(f"  regime mix half1 {regmix(fids[0])}, half2 {regmix(fids[1])}")

    out = {
        "git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip(),
        "r_raw": r_raw, "r_partial": r_partial, "r_res": r_res,
        "r_res_fit": fit_info, "verdict_by_regime": verdicts,
        "slope_homogeneity": homog,
        "amendment_B": {"cross_half_r": cross_r, "stable": stable,
                        "regime_mix_half1": regmix(fids[0]), "regime_mix_half2": regmix(fids[1])},
        "note": ("a positive residual result is a CANDIDATE, not a cause; a vertical-baseline "
                 "explanation additionally requires Bz > 0, which no measurement here can "
                 "establish without the site fact"),
    }
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    # --- figure -------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    labels = ["raw", "partial", "res"]
    low = [r_raw["low"]["r"], r_partial["low"]["r"], r_res["low"]["r"]]
    high = [r_raw["high"]["r"], r_partial["high"]["r"], r_res["high"]["r"]]
    x = np.arange(3)
    ax.bar(x - 0.2, low, 0.4, color="#1f6feb", label="low")
    ax.bar(x + 0.2, high, 0.4, color="#c1440e", label="high")
    ax.axhline(0.15, color="k", ls=":", lw=1); ax.axhline(0.05, color="k", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.legend(fontsize=8)
    ax.set_ylabel("r(|dv|, du)"); ax.set_title("Coupling under three estimators", fontsize=9)
    ax = axes[1]
    ax.hist(slopes, bins=20, color="#5c6672")
    ax.set_xlabel("per-cell |dv|-on-du slope"); ax.set_ylabel("cells")
    ax.set_title(f"Slope homogeneity\nposition-dependent: {homog.get('position_dependent')}", fontsize=9)
    ax = axes[2]
    ax.scatter(a[m], b[m], s=4, alpha=0.5, color="#1f6feb")
    ax.set_xlabel("per-frame slope, half 1"); ax.set_ylabel("per-frame slope, half 2")
    ax.set_title(f"Half stability: r = {cross_r:+.2f}", fontsize=9)
    fig.suptitle("W13-A — is the Δv–du coupling depth-dependent or position-dependent?",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
