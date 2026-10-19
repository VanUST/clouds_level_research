# PURPOSE: The decomposition the paper's static-field section needs but does not currently
#          state: split the retrieved disparity field into a LEVEL, a STATIC SPATIAL map, a
#          TEMPORAL effect and WITHIN-CELL SCATTER, on three match populations, and report the
#          height equivalent of each term.
#
#          WHY IT IS NEEDED. Paper section 8 reports that a linear u-gradient "accounts for
#          66 % of the variance", which is easy to misread as 66 % of the field. It is 66 % of
#          the STATIC MAP's variance (1 - (0.486/0.837)^2 in r8_static_field.json). The static
#          map is itself only ~5 % of the level. This script makes the denominators explicit
#          and adds the height-domain numbers, which the paper does not report.
#
#          WHY ROBUST STATISTICS. The per-match disparity is heavy-tailed (R-63: the top 1 %
#          carries 110 % of the third moment), so a second-moment ANOVA is dominated by a few
#          mismatched matches and is not well-posed. Every term here is a MEDIAN or an IQR.
#
#          POPULATIONS. The static map's amplitude depends on which matches it is measured on:
#          the clustered pipeline output (heights.npz, 167 frames, the R-16 basis) and the raw
#          RoMa grid (W4 386 frames; W28 8 h). Reporting one without the other is how the
#          "66 %" and the "0.84 px" get quoted as if they were the whole field.
#
# INPUTS: experiments/layers/heights.npz, experiments/w4/matches_roma_20250523.npz,
#         experiments/w28/matches_roma_full_20250523.npz.
# OUTPUTS: experiments/w32/w32_decomposition.json, docs/report/w32_decomposition.png.
# KEYWORDS: W32, decomposition, level, static_field, temporal, scatter, robust, height_equivalent,
#           u_gradient, population
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT_JSON = os.path.join(HERE, "w32_decomposition.json")
FIG = os.path.join(REPO, "docs", "report", "w32_decomposition.png")

CELL = 20.0
GRID = 32
CENTRE = 320.0
F_PX, B_M = 654.0, 45.0


def frame_effects(uv_list, kp2_list, stride=1, nsub=None, seed=0):
    """Per-frame median disparity and the frame-demeaned per-cell median map."""
    rng = np.random.default_rng(seed)
    alpha, cids, dus = [], [], []
    for i in range(0, len(uv_list), stride):
        a = np.asarray(uv_list[i], float)
        b = np.asarray(kp2_list[i], float)
        if len(a) < 200:
            continue
        if nsub:
            s = rng.choice(len(a), min(nsub, len(a)), replace=False)
            a, b = a[s], b[s]
        du = a[:, 0] - b[:, 0]
        alpha.append(float(np.median(du)))
        cid = (np.clip((a[:, 1] / CELL).astype(int), 0, GRID - 1) * GRID
               + np.clip((a[:, 0] / CELL).astype(int), 0, GRID - 1))
        cids.append(cid)
        dus.append(du - alpha[-1])          # frame-demeaned before any cell pooling
    return np.array(alpha), np.concatenate(cids), np.concatenate(dus)


def cell_effect(cids, dus_demeaned, min_n=200):
    o = np.argsort(cids)
    c = cids[o]; d = dus_demeaned[o]
    bnd = np.searchsorted(c, np.arange(GRID * GRID + 1))
    vals, ids, ns = [], [], []
    for k in range(GRID * GRID):
        n = bnd[k + 1] - bnd[k]
        if n < min_n:
            continue
        vals.append(float(np.median(d[bnd[k]:bnd[k + 1]])))
        ids.append(k); ns.append(int(n))
    return np.array(vals), np.array(ids), np.array(ns), c, d, bnd


def run(name, uv_list, kp2_list, f_px, stride, nsub=None, scale_note=""):
    alpha, cids, dd = frame_effects(uv_list, kp2_list, stride, nsub)
    beta, ids, ns, c_sorted, d_sorted, bnd = cell_effect(cids, dd)
    # residual scatter inside cell (frame-demeaned): median IQR over cells
    iqr = []
    for k in range(GRID * GRID):
        n = bnd[k + 1] - bnd[k]
        if n < 200:
            continue
        seg = d_sorted[bnd[k]:bnd[k + 1]]
        iqr.append(float(np.percentile(seg, 75) - np.percentile(seg, 25)))
    # the level: median of the per-frame medians
    mu = float(np.median(alpha))
    sd_beta = float(np.std(beta))
    sd_alpha = float((np.percentile(alpha, 75) - np.percentile(alpha, 25)) / 1.349)
    iqr_eps = float(np.median(iqr))
    # within-beta u-R2
    u_cell = ((ids % GRID) + 0.5) * CELL
    A = np.vstack([u_cell - CENTRE, np.ones_like(u_cell)]).T
    coef, *_ = np.linalg.lstsq(A, beta, rcond=None)
    pred = A @ coef
    u_r2 = float(1.0 - np.sum((beta - pred) ** 2) / np.sum((beta - beta.mean()) ** 2))
    H_level = f_px * B_M / mu
    frac = lambda px: float(px / mu)          # dH/H = -ddu/du
    out = {
        "population": name, "n_frames": int(len(alpha)), "n_cells": int(len(beta)),
        "level_du_px": mu, "level_height_m": float(H_level),
        "static_sd_px": sd_beta, "static_u_r2_within_beta": u_r2,
        "static_u_span_px_across_crop": float(coef[0] * 640.0),
        "temporal_robust_sd_px": sd_alpha, "scatter_median_iqr_px": iqr_eps,
        "height_equivalent_m": {
            "static_sd": float(frac(sd_beta) * H_level),
            "static_u_span_across_crop": float(abs(coef[0] * 640.0) / mu * H_level),
            "temporal_robust_sd": float(frac(sd_alpha) * H_level),
            "scatter_iqr": float(frac(iqr_eps) * H_level)},
        "shares_of_robust_width": {
            "static": float(sd_beta ** 2 / (sd_beta ** 2 + sd_alpha ** 2 + (iqr_eps / 1.349) ** 2)),
            "temporal": float(sd_alpha ** 2 / (sd_beta ** 2 + sd_alpha ** 2 + (iqr_eps / 1.349) ** 2)),
            "scatter": float((iqr_eps / 1.349) ** 2 / (sd_beta ** 2 + sd_alpha ** 2 + (iqr_eps / 1.349) ** 2))},
        "note": scale_note,
    }
    print(f"\n{name}: {out['n_frames']} frames, {out['n_cells']} cells")
    print(f"  level mu            {mu:7.2f} px  -> {H_level:7.0f} m")
    print(f"  static beta         sd {sd_beta:5.2f} px -> {out['height_equivalent_m']['static_sd']:5.0f} m"
          f"   (within-beta u-R2 {u_r2:.3f}, u-span {coef[0]*640:+.2f} px ->"
          f" {out['height_equivalent_m']['static_u_span_across_crop']:5.0f} m)")
    print(f"  temporal alpha      sd {sd_alpha:5.2f} px -> {out['height_equivalent_m']['temporal_robust_sd']:5.0f} m")
    print(f"  scatter eps         IQR {iqr_eps:5.2f} px -> {out['height_equivalent_m']['scatter_iqr']:5.0f} m")
    return out, beta, u_cell, alpha, mu


def main():
    results = []
    figdata = []

    d = np.load(os.path.join(REPO, "experiments", "layers", "heights.npz"), allow_pickle=True)
    r, beta, u_cell, alpha, mu = run("clustered pipeline output (R-16 basis)",
                                     list(d["uv"]), list(d["kp2"]), float(d["f"]), 1, None,
                                     "167 frames, the basis of the paper's 66 % figure")
    results.append(r); figdata.append(("clustered\n167 frames", beta, u_cell, alpha, mu))

    d = np.load(os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz"),
                allow_pickle=True)
    r, beta, u_cell, alpha, mu = run("raw RoMa grid, 2.22 h", list(d["uv"]), list(d["kp2"]),
                                     F_PX, 1, 6000, "386 frames, the basis of the refutations")
    results.append(r); figdata.append(("raw grid\n2.22 h", beta, u_cell, alpha, mu))

    d = np.load(os.path.join(REPO, "experiments", "w28", "matches_roma_full_20250523.npz"),
                allow_pickle=True)
    r, beta, u_cell, alpha, mu = run("raw RoMa grid, 8 h", list(d["uv"]), list(d["kp2"]),
                                     F_PX, 3, 6000, "W28 dump, stride 3")
    results.append(r); figdata.append(("raw grid\n8 h", beta, u_cell, alpha, mu))

    json.dump({"terms": {"level": "mu = median per-frame median disparity",
                         "static": "beta(cell) = median over frames of (du - frame median)",
                         "temporal": "alpha(frame) = median du per frame",
                         "scatter": "eps = IQR of (du - frame median) inside a cell"},
               "populations": results,
               "caveat": ("the second moment of the per-match disparity is tail-dominated "
                          "(R-63), so no variance decomposition is reported; all terms are "
                          "medians or IQRs"),
               "git": __import__("subprocess").run(
                   ["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                   capture_output=True, text=True).stdout.strip()},
              open(OUT_JSON, "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    lab = [f[0] for f in figdata]
    x = np.arange(len(lab)); w = 0.26
    for j, (key, nm, col) in enumerate((("static_sd_px", "static β", "#c1440e"),
                                        ("temporal_robust_sd_px", "temporal α", "#1f6feb"),
                                        ("scatter_median_iqr_px", "scatter ε (IQR)", "#5b3a99"))):
        axes[0].bar(x + (j - 1) * w, [p[key] for p in results], w, label=nm, color=col)
    axes[0].set_xticks(x); axes[0].set_xticklabels(lab, fontsize=8)
    axes[0].set_ylabel("width (px)"); axes[0].legend(fontsize=8)
    axes[0].set_title("Terms of the decomposition", fontsize=9)
    for (nm, beta, u_cell, alpha, mu), col in zip(figdata, ("#1f6feb", "#c1440e", "#2a9d8f")):
        axes[1].plot(u_cell, beta, ".", ms=3, color=col, label=nm.replace("\n", " "))
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xlabel("cell u (px)"); axes[1].set_ylabel("static β (px)")
    axes[1].set_title("The static map is a $u$-ramp", fontsize=9); axes[1].legend(fontsize=7)
    himp = [p["height_equivalent_m"] for p in results]
    for j, (key, nm, col) in enumerate((("static_sd", "static β", "#c1440e"),
                                        ("temporal_robust_sd", "temporal α", "#1f6feb"),
                                        ("scatter_iqr", "scatter ε", "#5b3a99"))):
        axes[2].bar(x + (j - 1) * w, [h[key] for h in himp], w, label=nm, color=col)
    axes[2].set_xticks(x); axes[2].set_xticklabels(lab, fontsize=8)
    axes[2].set_ylabel("height equivalent (m)"); axes[2].legend(fontsize=8)
    axes[2].set_title("Same terms in metres at the measured level", fontsize=9)
    fig.suptitle("W32 - what produces the measured height: level, static map, response, scatter",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
