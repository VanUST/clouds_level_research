# PURPOSE: Decompose the surviving skewness collapse (per-frame 1.669 -> 0.483) into an
#          EXTREME-TAIL dominance change versus a BULK change — bandwidth-free, and therefore
#          not exposed to the W18 defects (a sign-convention inversion and a metre-vs-pixel
#          bandwidth floor).
#
#          WHY NOT MODE-FINDING (pre-registered in experiments/w19/PREREGISTRATION.md):
#            - the two ceilometer layers map to du 12.21 px and 7.59 px (separation 4.63 px),
#              while the per-frame sd is 4.03 px, so separation/sd = 1.15 — far below the ~2 a
#              two-component mixture needs to be bimodal; a KDE returns one mode regardless;
#            - the top 1 % of matches carries 105 % (low) / 69 % (high) of the third moment, and
#              a density-mode statistic lives on the bulk.
#
#          THE METRICS. For each frame, z = (du - mean)/sd:
#            tail_share(r) = sum(z^3 for the top r % of matches) / sum(z^3)   r in 0.5,1,2,5
#            clipped skew = skew after winsorising at p99 / p95 / p90
#            tail location = p99, p99.9 in du and the paraxial height f*B/du
#          Reduced by the median across frames within each regime.
#
#          The KDE mode family is reported as a descriptive secondary with an explicit
#          PIXEL-unit bandwidth set, fixing W18's unit defect.
# INPUTS: experiments/w15/w15_geometry_cache.npz, the DOL-2 log (regime labels only, G1).
# OUTPUTS: experiments/w19/w19_tail_decomposition.json, docs/report/w19_tail_decomposition.png.
# KEYWORDS: skewness_collapse, extreme_tail, tail_dominance, third_moment, winsorised_skew,
#           bandwidth_free, w18_correction, mode_secondary
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from clouds.pipeline.analyze import lowest_prominent_mode                      # noqa: E402

CACHE = os.path.join(REPO, "experiments", "w15", "w15_geometry_cache.npz")
OUT_JSON = os.path.join(HERE, "w19_tail_decomposition.json")
FIG = os.path.join(REPO, "docs", "report", "w19_tail_decomposition.png")

F_PX, B_M = 654.0, 45.0
REGIME_LOW_MAX, REGIME_HIGH_MIN = 2750.0, 3500.0
TAIL_RS = (0.5, 1.0, 2.0, 5.0)
BANDWIDTHS = (0.5, 0.75, 1.0, 1.5, None)     # None = the function's Silverman default
MIN_MATCHES = 100


# PURPOSE: Moment skewness of a 1-D sample.
# INPUTS: x (1-D array).
# OUTPUTS: float skewness; NaN for degenerate input.
# KEYWORDS: skewness, moments
def skew_of(x):
    if x.size < 3:
        return float("nan")
    s = x.std()
    if s <= 0:
        return float("nan")
    return float((((x - x.mean()) / s) ** 3).mean())


# PURPOSE: Fraction of the third moment carried by the top r % of matches.
# INPUTS: x (1-D); r (percent, 0 < r < 100).
# OUTPUTS: float share (can exceed 1 when the rest contributes negatively); NaN if degenerate.
# KEYWORDS: tail_share, third_moment, extreme_tail
def tail_share(x, r):
    if x.size < 100:
        return float("nan")
    s = x.std()
    if s <= 0:
        return float("nan")
    z3 = (((x - x.mean()) / s) ** 3)
    tot = z3.sum()
    if tot == 0:
        return float("nan")
    thr = np.percentile(x, 100.0 - r)
    return float(z3[x >= thr].sum() / tot)


def main():
    z = np.load(CACHE, allow_pickle=True)
    du = list(z["du"]); ref = z["ref"]
    n = len(du)
    low = ref < REGIME_LOW_MAX; high = ref > REGIME_HIGH_MIN
    print(f"frames {n}: low {int(low.sum())}, high {int(high.sum())}")

    agg = {}
    for name, sel in (("low", low), ("high", high)):
        idx = np.where(sel)[0]
        rec = {f"tail_share_{r:g}": [] for r in TAIL_RS}
        rec.update({"skew_raw": [], "skew_clip_p99": [], "skew_clip_p95": [], "skew_clip_p90": [],
                    "p99_du": [], "p999_du": [], "median_du": []})
        for i in idx:
            d = du[i]
            if d.size < MIN_MATCHES:
                continue
            rec["skew_raw"].append(skew_of(d))
            for r in TAIL_RS:
                rec[f"tail_share_{r:g}"].append(tail_share(d, r))
            for q, key in ((99, "skew_clip_p99"), (95, "skew_clip_p95"), (90, "skew_clip_p90")):
                rec[key].append(skew_of(np.clip(d, None, np.percentile(d, q))))
            rec["p99_du"].append(float(np.percentile(d, 99)))
            rec["p999_du"].append(float(np.percentile(d, 99.9)))
            rec["median_du"].append(float(np.median(d)))
        agg[name] = {k: float(np.nanmedian(v)) for k, v in rec.items()}
        agg[name]["p99_height_m"] = F_PX * B_M / agg[name]["p99_du"] if agg[name]["p99_du"] else float("nan")
        agg[name]["p999_height_m"] = F_PX * B_M / agg[name]["p999_du"] if agg[name]["p999_du"] else float("nan")

    d_tail = agg["high"]["tail_share_1"] - agg["low"]["tail_share_1"]        # percentage points
    d_clip = agg["high"]["skew_clip_p99"] - agg["low"]["skew_clip_p99"]
    if abs(d_tail) * 100 >= 15.0 and abs(d_clip) <= 0.5:
        verdict = ("EXTREME-TAIL DOMINANCE CHANGE — the top-1 % share of the third moment falls "
                   f"{100*d_tail:+.1f} pp between regimes while the clipped (bulk) skewness is "
                   f"stable ({d_clip:+.2f})")
    elif abs(d_clip) > 0.5:
        verdict = (f"BULK CHANGE — the clipped skewness itself moves {d_clip:+.2f}")
    else:
        verdict = "INCONCLUSIVE — neither the tail share nor the clipped skewness moves enough"
    layering = bool(abs(agg["low"]["p99_du"] - F_PX * B_M / 3880.0) < 1.0)

    print("\nper-regime medians (per-frame statistic, median across frames):")
    for name in ("low", "high"):
        a = agg[name]
        print(f"  {name:>4}: skew raw {a['skew_raw']:+.3f} | clip p99 {a['skew_clip_p99']:+.3f} "
              f"p95 {a['skew_clip_p95']:+.3f} p90 {a['skew_clip_p90']:+.3f}")
        print(f"        tail_share: " + "  ".join(f"{r:g}% {100*a[f'tail_share_{r:g}']:.0f}%" for r in TAIL_RS))
        print(f"        p99 {a['p99_du']:.2f} px -> {a['p99_height_m']:.0f} m ; "
              f"p99.9 {a['p999_du']:.2f} px -> {a['p999_height_m']:.0f} m")
    print(f"\ntop-1% share delta {100*d_tail:+.1f} pp ; clipped-skew delta {d_clip:+.2f}")
    print(f"VERDICT: {verdict}")
    print(f"layering branch (low p99 at H2 expected du 7.59 px): {layering}  [expected False]")

    # --- secondary: KDE mode family, PIXEL units (W18 D2 fixed) ------------------------
    modes = {}
    for bw in BANDWIDTHS:
        lab = "silverman" if bw is None else f"{bw:g}px"
        modes[lab] = {}
        for name, sel in (("low", low), ("high", high)):
            counts, nmodes = [], []
            for i in np.where(sel)[0]:
                d = du[i]
                if d.size < MIN_MATCHES:
                    continue
                _, info = lowest_prominent_mode(d, bandwidth_m=bw)
                prominent = [m for m in info.get("modes", [])
                             if m["share"] >= 0.10 and m["n"] >= 50]
                counts.append(len(prominent))
                nmodes.append(float(info.get("bandwidth_m", np.nan)) if bw is None else bw)
            modes[lab][name] = {"frac_frames_ge2": float(np.mean([c >= 2 for c in counts])) if counts else float("nan"),
                                "median_n_modes": float(np.median(counts)) if counts else float("nan"),
                                "n_frames": len(counts)}
        print(f"  mode bw {lab:>10}: low >=2 modes in {100*modes[lab]['low']['frac_frames_ge2']:.1f}% "
              f"of frames, high {100*modes[lab]['high']['frac_frames_ge2']:.1f}%")

    out = {"git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
           "n_frames": n, "n_low": int(low.sum()), "n_high": int(high.sum()),
           "f_px": F_PX, "baseline_m": B_M, "height_conversion": "paraxial f*B/du (approximate)",
           "tail_rs": list(TAIL_RS), "bandwidths_px": [None if b is None else b for b in BANDWIDTHS],
           "by_regime": agg, "delta_tail_share_1pp": 100 * d_tail, "delta_clipped_skew": d_clip,
           "verdict": verdict, "layering_branch": layering, "mode_secondary": modes}
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(len(TAIL_RS))
    for name, col in (("low", "#1f6feb"), ("high", "#c1440e")):
        axes[0].plot(x, [100 * agg[name][f"tail_share_{r:g}"] for r in TAIL_RS], "o-",
                     color=col, label=name)
    axes[0].axhline(100, color="k", ls=":", lw=1)
    axes[0].set_xticks(x); axes[0].set_xticklabels([f"{r:g}%" for r in TAIL_RS])
    axes[0].set_xlabel("top r % of matches"); axes[0].set_ylabel("share of the third moment (%)")
    axes[0].set_title("Extreme-tail dominance", fontsize=9); axes[0].legend(fontsize=8)
    ks = ["skew_raw", "skew_clip_p99", "skew_clip_p95", "skew_clip_p90"]
    xk = np.arange(len(ks))
    axes[1].bar(xk - 0.2, [agg["low"][k] for k in ks], 0.4, color="#1f6feb", label="low")
    axes[1].bar(xk + 0.2, [agg["high"][k] for k in ks], 0.4, color="#c1440e", label="high")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(xk); axes[1].set_xticklabels(["raw", "clip p99", "clip p95", "clip p90"], fontsize=8)
    axes[1].set_ylabel("skewness"); axes[1].set_title("Bulk (winsorised) skewness", fontsize=9)
    axes[1].legend(fontsize=8)
    labs = list(modes.keys())
    axes[2].bar(np.arange(len(labs)) - 0.2, [100 * modes[l]["low"]["frac_frames_ge2"] for l in labs],
                0.4, color="#1f6feb", label="low")
    axes[2].bar(np.arange(len(labs)) + 0.2, [100 * modes[l]["high"]["frac_frames_ge2"] for l in labs],
                0.4, color="#c1440e", label="high")
    axes[2].set_xticks(np.arange(len(labs))); axes[2].set_xticklabels(labs, fontsize=8, rotation=20)
    axes[2].set_ylabel("% frames with >= 2 prominent modes")
    axes[2].set_title("Mode secondary (pixel units)", fontsize=9); axes[2].legend(fontsize=8)
    fig.suptitle("W19 — is the skewness collapse an extreme-tail dominance change?", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
