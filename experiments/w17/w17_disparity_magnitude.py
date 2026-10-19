# PURPOSE: Test whether the W15 edge-stratum widening in the high regime is a matcher-resolution
#          / disparity-magnitude effect or a regime-specific one — WITHOUT the circularity of
#          binning by du and then measuring the spread of du.
#
#          THE NON-CIRCULAR METRIC. |dv| — the perpendicular epipolar residual — is the error
#          proxy and is independent of du in the ideal stereo model. Matches are binned by du
#          (fixed edges, pre-registered), and the |dv| DISTRIBUTION is compared between regimes
#          within each du bin. If |dv| tracks du only, the regime ratio is ~1 at matched
#          disparity and the W15 effect is magnitude-driven; if the ratio stays >= 1.2, the
#          effect is regime-specific.
#
#          DIRECTION. The recorded measured disparity is 12.27 px (low) -> 14.07 px (high), so
#          the high regime has the LARGER measured disparity. A "spread grows at small
#          disparity" resolution confound therefore predicts the OPPOSITE direction, which
#          makes this a two-sided falsifier.
#
#          Functional: per-frame statistic, median across frames (the W16 basis).
# INPUTS: experiments/w15/w15_geometry_cache.npz, experiments/w4/matches_roma_20250523.npz,
#         the DOL-2 log (regime sort only, G1).
# OUTPUTS: experiments/w17/w17_disparity_magnitude.json, docs/report/w17_disparity_magnitude.png.
# KEYWORDS: disparity_magnitude, matcher_resolution, delta_v, non_circular, matched_bins,
#           regime_specific, edge_stratum, w13_extension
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

CACHE = os.path.join(REPO, "experiments", "w15", "w15_geometry_cache.npz")
DUMP = os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz")
CEILOMETER = "/home/iustimov/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt"
OUT_JSON = os.path.join(HERE, "w17_disparity_magnitude.json")
FIG = os.path.join(REPO, "docs", "report", "w17_disparity_magnitude.png")

DU_EDGES = np.array([0.0, 6.0, 9.0, 12.0, 15.0, 20.0, 30.0, 200.0])
DU_LABELS = ["0-6", "6-9", "9-12", "12-15", "15-20", "20-30", "30-200"]
S4 = 3
REGIME_LOW_MAX, REGIME_HIGH_MIN, REF_TOL_S = 2750.0, 3500.0, 120.0
MIN_BIN = 200
MIN_FRAMES = 30
ST = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


# PURPOSE: Median |dv| and p90 |dv| per du bin, per regime, for one stratum mask set.
# INPUTS: du, dvabs, masks (per frame), regime masks.
# OUTPUTS: dict regime -> {"median": [...], "p90": [...], "n": [...]}.
# KEYWORDS: matched_bins, dv_distribution, per_frame
def binned_dv(du, dvabs, masks, low, high):
    out = {}
    for name, sel in (("low", low), ("high", high)):
        med = [[] for _ in DU_LABELS]; p90 = [[] for _ in DU_LABELS]
        nn = [[] for _ in DU_LABELS]
        for fi in np.where(sel)[0]:
            d = du[fi]; v = dvabs[fi]; m = masks[fi]
            b = np.clip(np.searchsorted(DU_EDGES, d, side="right") - 1, 0, len(DU_LABELS) - 1)
            for k in range(len(DU_LABELS)):
                x = v[m & (b == k) & np.isfinite(v)]
                if x.size >= MIN_BIN:
                    med[k].append(float(np.median(x)))
                    p90[k].append(float(np.percentile(x, 90)))
                nn[k].append(int(x.size))
        out[name] = {"median": [float(np.nanmedian(z)) if np.any(np.isfinite(z)) else float("nan")
                                for z in med],
                     "p90": [float(np.nanmedian(z)) if np.any(np.isfinite(z)) else float("nan")
                             for z in p90],
                     "n": [int(np.nanmedian(z)) if z else 0 for z in nn],
                     "n_frames": [int(np.sum(np.isfinite(z))) for z in med]}
    return out


def main():
    z = np.load(CACHE, allow_pickle=True)
    du = list(z["du"]); ref = z["ref"]
    mag_lab = list(z[f"mag{S4}"]); ap_lab = list(z[f"ap{S4}"])
    n = len(du)
    d = np.load(DUMP, allow_pickle=True)
    stamps = list(d["stamps"])
    series = [(x.time, x.h1) for x in C.parse_ceilometer_log(CEILOMETER) if x.h1 is not None]
    ts = np.array([t.timestamp() for t, _ in series])

    dvabs = []
    oi = 0
    for i in range(len(stamps)):
        m = ST.search(str(stamps[i]))
        if not m:
            continue
        t = dt.datetime(int(m.group(1)[:4]), int(m.group(1)[5:7]), int(m.group(1)[8:10]),
                        int(m.group(2)), int(m.group(3)), int(m.group(4))) + dt.timedelta(hours=3)
        j = int(np.argmin(np.abs(ts - t.timestamp())))
        if abs(ts[j] - t.timestamp()) > REF_TOL_S:
            continue
        a = np.asarray(d["uv"][i], float); b = np.asarray(d["kp2"][i], float)
        if len(a) < 100 or len(b) != len(a):
            continue
        ok = np.isfinite(a[:, 0] - b[:, 0])
        if ok.sum() < 100:
            continue
        dvabs.append(np.abs(a[ok, 1] - b[ok, 1]))
        oi += 1
    assert oi == n, f"alignment mismatch {oi} vs {n}"
    print(f"aligned |dv| for {len(dvabs)} frames")

    low = ref < REGIME_LOW_MAX; high = ref > REGIME_HIGH_MIN
    print(f"regimes: low {int(low.sum())}, high {int(high.sum())}")
    print(f"measured median du: low {np.median(np.concatenate([du[i] for i in np.where(low)[0]])):.2f} "
          f"high {np.median(np.concatenate([du[i] for i in np.where(high)[0]])):.2f}")

    res = {"du_edges": DU_EDGES.tolist(), "min_bin": MIN_BIN,
           "metric": "|dv| (perpendicular residual), independent of du"}
    for key, lab in (("mag2", [mag_lab[i] == 2 for i in range(n)]),
                     ("ap2", [ap_lab[i] == 2 for i in range(n)])):
        res[key] = binned_dv(du, dvabs, lab, low, high)
        ratio = []
        for k in range(len(DU_LABELS)):
            mh = res[key]["high"]["median"][k]; ml = res[key]["low"]["median"][k]
            nf_h = res[key]["high"]["n_frames"][k]; nf_l = res[key]["low"]["n_frames"][k]
            if (np.isfinite(mh) and np.isfinite(ml) and ml > 0 and nf_h >= MIN_FRAMES and nf_l >= MIN_FRAMES):
                ratio.append((DU_LABELS[k], float(mh / ml)))
        res[key]["R_by_bin"] = ratio
        rvals = [r for _, r in ratio]
        res[key]["R_median"] = float(np.median(rvals)) if rvals else float("nan")
        res[key]["verdict"] = ("regime_specific" if rvals and np.median(rvals) >= 1.2 else
                               "magnitude_driven" if rvals and np.median(rvals) <= 1.1 and max(rvals) <= 1.2
                               else "mixed")
        # secondary: within-regime slope of |dv| on du, restricted to THIS stratum
        slopes = {}
        for rg, sel in (("low", low), ("high", high)):
            idx = np.where(sel)[0]
            xs = np.concatenate([du[i][lab[i]] for i in idx])
            ys = np.concatenate([dvabs[i][lab[i]] for i in idx])
            A = np.column_stack([xs, np.ones_like(xs)])
            coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
            resid = ys - A @ coef
            se = float(np.sqrt((resid @ resid) / (len(ys) - 2) * np.linalg.inv(A.T @ A)[0, 0]))
            slopes[rg] = {"slope": float(coef[0]), "se": se, "n": int(len(ys))}
        res[key]["slope_dv_on_du"] = slopes

    print("\nmatched-bin ratios R = median|dv|_high / median|dv|_low:")
    for key in ("mag2", "ap2"):
        rr = ", ".join(f"{b}={r:.2f}" for b, r in res[key]["R_by_bin"])
        print(f"  {key}: {rr}")
        print(f"     median R {res[key]['R_median']:.3f} -> {res[key]['verdict']}")
        for rg in ("low", "high"):
            s = res[key]["slope_dv_on_du"][rg]
            print(f"     slope|dv|~du {rg}: {s['slope']:+.4f} +/- {s['se']:.4f}")

    out = {"git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
           "n_frames": n, "n_low": int(low.sum()), "n_high": int(high.sum()),
           "target_basis": "per-frame statistic, median across frames",
           "results": res}
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xc = 0.5 * (DU_EDGES[:-1] + DU_EDGES[1:])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, key, lab in ((axes[0], "mag2", "edge stratum (top gradient tercile)"),
                         (axes[1], "ap2", "aperture-limited stratum")):
        for rg, col in (("low", "#1f6feb"), ("high", "#c1440e")):
            ax.plot(xc, res[key][rg]["median"], "o-", color=col, label=f"{rg} median |dv|")
        ax.set_xscale("log"); ax.set_xlabel("within-frame disparity du (px)")
        ax.set_ylabel("median |dv| (px)")
        ax.set_title(f"{lab}\nmedian R {res[key]['R_median']:.2f} -> {res[key]['verdict']}", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("W17-B — is the edge excess disparity-magnitude driven?  |dv| at matched du",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
