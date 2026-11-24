# PURPOSE: Decompose the bulk inversion — the stereo's own median du moving 12.40 -> 14.19 px
#          between regimes while the reference rises — into a RIGID LOCATION SHIFT of the whole
#          disparity distribution versus a POPULATION/SHAPE change.
#
#          WHY THIS AND NOT THE CENTROID. The spatial-sampling hypothesis is refuted by
#          measurement before coding: the matched points' mean u differs by +0.02 px between
#          regimes (median u identical), so the +16.6 % u-scale can carry at most ~0.08 px of the
#          +1.785 px shift. RoMa emits a fixed grid over the whole crop (R-25), so sampling is
#          spatially identical by construction.
#
#          THE SHIFT FUNCTION. For each frame, the quantile vector of du on a fixed q grid.
#          Reduced by the median across frames within each regime, giving Qbar_low(q) and
#          Qbar_high(q), and Delta(q) = Qbar_high(q) - Qbar_low(q). A constant Delta(q) is a
#          rigid translation; varying Delta(q) is a population/shape change. Thresholds are
#          fixed in experiments/w21/PREREGISTRATION.md.
#
#          Functional: per-frame quantiles, median across frames.
# INPUTS: experiments/w15/w15_geometry_cache.npz, the DOL-2 log (regime sort only, G1).
# OUTPUTS: experiments/w21/w21_shift_function.json, docs/report/w21_shift_function.png.
# KEYWORDS: shift_function, doksum, location_shift, population_change, bulk_inversion,
#           low_height_mass, rigid_translation, bulk_displacement
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

CACHE = os.path.join(REPO, "experiments", "w15", "w15_geometry_cache.npz")
OUT_JSON = os.path.join(HERE, "w21_shift_function.json")
FIG = os.path.join(REPO, "docs", "report", "w21_shift_function.png")

REGIME_LOW_MAX, REGIME_HIGH_MIN = 2750.0, 3500.0
Q_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)
Q_CORE = (0.10, 0.90)
Q_MID = (0.25, 0.75)
LOW_MASS_DU = 16.0
FLAT_RIGID, FLAT_POP = 0.5, 1.0


def main():
    z = np.load(CACHE, allow_pickle=True)
    du = list(z["du"]); ref = z["ref"]
    low = ref < REGIME_LOW_MAX; high = ref > REGIME_HIGH_MIN
    print(f"frames {len(du)}: low {int(low.sum())}, high {int(high.sum())}")

    qs = {name: np.array([[float(np.quantile(du[i], q)) for q in Q_GRID]
                          for i in np.where(sel)[0]]) for name, sel in (("low", low), ("high", high))}
    qbar = {k: np.nanmedian(v, axis=0) for k, v in qs.items()}
    delta = qbar["high"] - qbar["low"]

    core = (Q_GRID >= Q_CORE[0]) & (Q_GRID <= Q_CORE[1])
    mid = (Q_GRID >= Q_MID[0]) & (Q_GRID <= Q_MID[1])
    flatness = float(np.max(np.abs(delta[core] - delta[core].mean())))
    shape_rms = float(np.sqrt(np.mean((delta[core] - delta[Q_GRID.tolist().index(0.50)]) ** 2)))
    mid_rms = float(np.sqrt(np.mean((delta[mid] - delta[Q_GRID.tolist().index(0.50)]) ** 2)))
    if flatness <= FLAT_RIGID:
        verdict = f"RIGID LOCATION SHIFT (flatness {flatness:.3f} px <= {FLAT_RIGID})"
    elif flatness > FLAT_POP:
        verdict = f"POPULATION/SHAPE CHANGE (flatness {flatness:.3f} px > {FLAT_POP})"
    else:
        verdict = f"MIXED (flatness {flatness:.3f} px between {FLAT_RIGID} and {FLAT_POP})"

    p_low_mass = {name: float(np.nanmedian([float(np.mean(du[i] >= LOW_MASS_DU))
                                            for i in np.where(sel)[0]]))
                  for name, sel in (("low", low), ("high", high))}
    med = {name: float(np.nanmedian([float(np.median(du[i])) for i in np.where(sel)[0]]))
           for name, sel in (("low", low), ("high", high))}
    p99 = {name: float(np.nanmedian([float(np.quantile(du[i], 0.99)) for i in np.where(sel)[0]]))
           for name, sel in (("low", low), ("high", high))}

    print("\nshift function Delta(q) = Qbar_high(q) - Qbar_low(q):")
    for q, d in zip(Q_GRID, delta):
        print(f"  q={q:.2f}  low {np.interp(q, Q_GRID, qbar['low']):6.3f}  "
              f"high {np.interp(q, Q_GRID, qbar['high']):6.3f}  Delta {d:+6.3f}")
    print(f"\nmedian du: low {med['low']:.3f} -> high {med['high']:.3f}  ({med['high']-med['low']:+.3f} px)")
    print(f"p99 du   : low {p99['low']:.3f} -> high {p99['high']:.3f}  ({p99['high']-p99['low']:+.3f} px)")
    print(f"low-height mass P(du >= {LOW_MASS_DU:g}): low {p_low_mass['low']:.3f} -> "
          f"high {p_low_mass['high']:.3f}  ({p_low_mass['high']-p_low_mass['low']:+.3f})")
    print(f"\nflatness {flatness:.3f} px | shape_rms {shape_rms:.3f} px | mid_mass_rms {mid_rms:.3f} px")
    print(f"VERDICT: {verdict}")

    out = {"git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
           "n_frames": len(du), "n_low": int(low.sum()), "n_high": int(high.sum()),
           "q_grid": Q_GRID.tolist(), "qbar_low": qbar["low"].tolist(),
           "qbar_high": qbar["high"].tolist(), "delta": delta.tolist(),
           "flatness": flatness, "shape_rms": shape_rms, "mid_mass_rms": mid_rms,
           "median_du": med, "p99_du": p99,
           "low_height_mass_threshold_px": LOW_MASS_DU, "low_height_mass": p_low_mass,
           "thresholds": {"rigid": FLAT_RIGID, "population": FLAT_POP},
           "verdict": verdict}
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].plot(Q_GRID, qbar["low"], "o-", color="#1f6feb", label="low")
    axes[0].plot(Q_GRID, qbar["high"], "o-", color="#c1440e", label="high")
    axes[0].set_xlabel("quantile q of per-frame du"); axes[0].set_ylabel("du (px)")
    axes[0].set_title("Regime quantile functions", fontsize=9); axes[0].legend(fontsize=8)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].plot(Q_GRID, delta, "o-", color="#5b3a99")
    axes[1].fill_between(Q_GRID, delta[Q_GRID.tolist().index(0.50)] - FLAT_RIGID,
                         delta[Q_GRID.tolist().index(0.50)] + FLAT_RIGID,
                         color="#5b3a99", alpha=0.12, label=f"±{FLAT_RIGID} px rigid band")
    axes[1].set_xlabel("quantile q"); axes[1].set_ylabel("$\\Delta(q)$ = high − low (px)")
    axes[1].set_title(f"Shift function — {verdict.split(' (')[0].lower()}", fontsize=9)
    axes[1].legend(fontsize=8)
    fig.suptitle("W21 — is the bulk displacement rigid, or a population change?", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
