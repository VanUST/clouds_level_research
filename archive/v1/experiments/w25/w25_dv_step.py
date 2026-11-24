# PURPOSE: Decide whether the +0.41 px regime step in vertical disparity (dv) is a RESIDUAL
#          GEOMETRY COUPLING (dv responds to du through a residual epipolar angle, and du itself
#          changes between regimes) or a MATCHER OFFSET (a level shift at matched geometry).
#
#          dv IS IN THE RECTIFIED SPACE. dump_matches.py warps camera 1 by the affine, roll
#          corrects camera 2, centre-crops both, and matches those — so dv = uv[:,1] - kp2[:,1] is
#          an epipolar violation, not a raw-frame artefact.
#
#          THE TWO PREDICTIONS ARE OPPOSITE, which is what makes this decidable:
#            coupling -> the dv-on-du SLOPE differs by regime and the step VANISHES at matched du;
#            offset   -> the slope is the SAME and the step PERSISTS at matched du.
#
#          Sampling is already excluded at 0 %: the regime centroids agree to < 0.02 px, so the
#          matches cannot be drawn from different parts of the static dv field (mean +1.69 px,
#          std 1.13 px).
# INPUTS: experiments/w4/matches_roma_20250523.npz, the DOL-2 log (regime labels only, G1).
# OUTPUTS: experiments/w25/w25_dv_step.json, docs/report/w25_dv_step.png.
# KEYWORDS: dv_step, epipolar_violation, geometry_coupling, matcher_offset, matched_du,
#           residual_rectification, slope_test, bootstrap
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from clouds.sources import ceilometer as C                                     # noqa: E402

DUMP = os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz")
LOG = "/home/iustimov/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt"
OUT_JSON = os.path.join(HERE, "w25_dv_step.json")
FIG = os.path.join(REPO, "docs", "report", "w25_dv_step.png")

REGIME_LOW_MAX, REGIME_HIGH_MIN, REF_TOL_S = 2750.0, 3500.0, 120.0
DU_BINS = np.array([0.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 200.0])
DU_LABELS = ["0-8", "8-10", "10-12", "12-14", "14-16", "16-20", "20+"]
MIN_BIN = 150
MIN_FRAMES = 20
D_UNCOND = 0.410
FRAC_OFFSET, FRAC_COUPLING = 0.7, 0.3
N_BOOT = 10000
ST = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


def main():
    d = np.load(DUMP, allow_pickle=True)
    series = [(x.time, x.h1) for x in C.parse_ceilometer_log(LOG) if x.h1 is not None]
    ts = np.array([t.timestamp() for t, _ in series])
    frames = []
    for i in range(len(d["stamps"])):
        m = ST.search(str(d["stamps"][i]))
        if not m:
            continue
        t = dt.datetime(int(m.group(1)[:4]), int(m.group(1)[5:7]), int(m.group(1)[8:10]),
                        int(m.group(2)), int(m.group(3)), int(m.group(4))) + dt.timedelta(hours=3)
        j = int(np.argmin(np.abs(ts - t.timestamp())))
        if abs(ts[j] - t.timestamp()) > REF_TOL_S:
            continue
        a = np.asarray(d["uv"][i], float); b = np.asarray(d["kp2"][i], float)
        if len(a) < 100:
            continue
        du = a[:, 0] - b[:, 0]; dv = a[:, 1] - b[:, 1]
        ok = np.isfinite(du) & np.isfinite(dv)
        du, dv = du[ok], dv[ok]
        if du.size < 100:
            continue
        X = np.column_stack([du, np.ones_like(du)])
        c, *_ = np.linalg.lstsq(X, dv, rcond=None)
        frames.append({"ref": float(series[j][1]), "du": du, "dv": dv,
                       "beta": float(c[0]), "alpha": float(c[1]),
                       "med_dv": float(np.median(dv))})
    low = np.array([f["ref"] < REGIME_LOW_MAX for f in frames])
    high = np.array([f["ref"] > REGIME_HIGH_MIN for f in frames])
    print(f"frames {len(frames)} (low {int(low.sum())}, high {int(high.sum())})")

    # --- slope test ------------------------------------------------------------------
    beta = {"low": np.array([f["beta"] for f in frames if f["ref"] < REGIME_LOW_MAX]),
            "high": np.array([f["beta"] for f in frames if f["ref"] > REGIME_HIGH_MIN])}
    alpha = {"low": np.array([f["alpha"] for f in frames if f["ref"] < REGIME_LOW_MAX]),
             "high": np.array([f["alpha"] for f in frames if f["ref"] > REGIME_HIGH_MIN])}
    rng = np.random.default_rng(20261016)
    db = beta["high"].mean() - beta["low"].mean()
    boot = [rng.choice(beta["high"], beta["high"].size).mean()
            - rng.choice(beta["low"], beta["low"].size).mean() for _ in range(N_BOOT)]
    db_ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    da = alpha["high"].mean() - alpha["low"].mean()
    print(f"\nslope dv~du: low {beta['low'].mean():+.5f}  high {beta['high'].mean():+.5f}  "
          f"delta {db:+.5f}  CI95 [{db_ci[0]:+.5f}, {db_ci[1]:+.5f}]")
    print(f"intercept   : low {alpha['low'].mean():+.4f}  high {alpha['high'].mean():+.4f}  "
          f"delta {da:+.4f} px")
    du_level = float(np.median(np.concatenate([f["du"] for f in frames])))
    needed = D_UNCOND / du_level
    print(f"du level {du_level:.2f} px -> a coupling would need |delta beta| ~ {needed:.5f} "
          f"(theta ~ {np.degrees(np.arctan(needed)):.2f} deg)")

    # --- matched-du comparison (primary) ---------------------------------------------
    prof = {}
    for name, sel in (("low", low), ("high", high)):
        vals = [[] for _ in DU_LABELS]
        for fi in np.where(sel)[0]:
            f = frames[fi]
            b = np.clip(np.searchsorted(DU_BINS, f["du"], side="right") - 1, 0, len(DU_LABELS) - 1)
            for k in range(len(DU_LABELS)):
                x = f["dv"][b == k]
                if x.size >= MIN_BIN:
                    vals[k].append(float(np.median(x)))
        prof[name] = {"median": [float(np.median(v)) if len(v) >= MIN_FRAMES else float("nan")
                                 for v in vals],
                      "n_frames": [len(v) for v in vals]}
    diffs = []
    print("\nmatched-du dv comparison:")
    for k, lab in enumerate(DU_LABELS):
        a_, b_ = prof["low"]["median"][k], prof["high"]["median"][k]
        if np.isfinite(a_) and np.isfinite(b_):
            diffs.append(b_ - a_)
            print(f"  du {lab:>6} px: low {a_:+.3f}  high {b_:+.3f}  diff {b_-a_:+.3f}")
    d_matched = float(np.median(diffs)) if diffs else float("nan")
    frac = abs(d_matched) / D_UNCOND
    print(f"\nD_matched {d_matched:+.4f} px over {len(diffs)} bins vs D_uncond {D_UNCOND:.3f} "
          f"-> {100*frac:.0f}%")

    if frac >= FRAC_OFFSET:
        verdict = (f"MATCHER OFFSET — the dv step persists at matched du "
                   f"({100*frac:.0f}% of the unconditional step)")
    elif frac <= FRAC_COUPLING:
        verdict = (f"GEOMETRY COUPLING — the dv step vanishes at matched du "
                   f"({100*frac:.0f}% survives)")
    else:
        verdict = f"MIXED — {100*frac:.0f}% of the step survives at matched du"
    slope_says = ("slope differs (coupling corroborated)" if db_ci[0] > 0 or db_ci[1] < 0
                  else "slope equal (offset corroborated)")
    print(f"VERDICT: {verdict}; {slope_says}")

    out = {"git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
           "n_frames": len(frames), "n_low": int(low.sum()), "n_high": int(high.sum()),
           "du_bins": DU_BINS.tolist(), "du_level_px": du_level,
           "slope": {"low": float(beta["low"].mean()), "high": float(beta["high"].mean()),
                     "delta": float(db), "ci95": [db_ci[0], db_ci[1]],
                     "needed_for_coupling": float(needed)},
           "intercept": {"low": float(alpha["low"].mean()), "high": float(alpha["high"].mean()),
                         "delta": float(da)},
           "profile": prof, "D_matched": d_matched, "D_uncond": D_UNCOND,
           "fraction_surviving": float(frac), "slope_says": slope_says, "verdict": verdict}
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    xc = 0.5 * (DU_BINS[:-1] + DU_BINS[1:])
    for name, col in (("low", "#1f6feb"), ("high", "#c1440e")):
        axes[0].plot(xc, prof[name]["median"], "o-", color=col, label=f"{name} median dv")
    axes[0].set_xscale("log"); axes[0].set_xlabel("within-frame disparity du (px)")
    axes[0].set_ylabel("median dv (px)")
    axes[0].set_title("dv at matched du", fontsize=9); axes[0].legend(fontsize=8)
    lab = [l for l, a_, b_ in zip(DU_LABELS, prof["low"]["median"], prof["high"]["median"])
           if np.isfinite(a_) and np.isfinite(b_)]
    dv_ = [b_ - a_ for a_, b_ in zip(prof["low"]["median"], prof["high"]["median"])
           if np.isfinite(a_) and np.isfinite(b_)]
    axes[1].bar(np.arange(len(lab)), dv_, color="#5b3a99")
    axes[1].axhline(D_UNCOND, color="k", ls="--", lw=1, label=f"unconditional {D_UNCOND:+.2f} px")
    axes[1].set_xticks(np.arange(len(lab))); axes[1].set_xticklabels(lab, fontsize=8)
    axes[1].set_xlabel("du bin (px)"); axes[1].set_ylabel("dv step, high − low (px)")
    axes[1].set_title(f"step at matched du — {verdict.split(' —')[0].lower()}", fontsize=9)
    axes[1].legend(fontsize=8)
    fig.suptitle("W25 — geometry coupling or matcher offset in the dv step?", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
