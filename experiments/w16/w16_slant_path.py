# PURPOSE: Test the slant-path-extinction corollary on existing data, before any renderer is
#          built. Slant path length through a horizontal layer grows with the ray's zenith
#          angle, hence with image radius r in a zenith fisheye. If the high-regime widening
#          is extinction acting at cloud boundaries in a translucent layer, the high-regime
#          EDGE-stratum spread must grow with r, while the low regime (a thick opaque surface)
#          must not.
#
#          THIS IS THE GATE for the volumetric renderer (W16 Part B2). It costs minutes on
#          data already on disk; if it fails, Part B2 is never built.
#
#          CONTROLS, both pre-registered:
#            (1) STATIC FIELD — the +16.6 % u-scale is known (R-16) and radius explains ~25 %
#                of the static field, so a radial trend is expected from calibration alone.
#                A per-cell static disparity field is fitted on one contiguous half of the
#                frames and subtracted from the other (both directions pooled), and the radial
#                profile is recomputed on the residual.
#            (2) MATCHER FLAG — RoMa certainty at the edge strata, by regime and radial bin, to
#                say whether the wide edges are FLAGGED by the matcher or CONFIDENTLY WRONG.
#
#          The functional is the W15 one: per-frame statistic, median across frames.
# INPUTS: experiments/w15/w15_geometry_cache.npz, experiments/w4/matches_roma_20250523.npz
#         (for conf), the DOL-2 log (regime sort only, G1).
# OUTPUTS: experiments/w16/w16_slant_path.json, docs/report/w16_slant_path.png.
# KEYWORDS: slant_path, extinction, image_radius, edge_stratum, disparity_spread,
#           volumetric_cloud, static_field_control, matcher_flag, gate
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
OUT_JSON = os.path.join(HERE, "w16_slant_path.json")
FIG = os.path.join(REPO, "docs", "report", "w16_slant_path.png")

CENTRE = (320.0, 320.0)
R_EDGES = np.array([0.0, 113.0, 160.0, 213.0, 278.0, 453.0])
R_LABELS = ["0-113", "113-160", "160-213", "213-278", "278-453"]
S4 = 3                       # cache scale index for sigma = 10.8 px (65 px window)
REGIME_LOW_MAX, REGIME_HIGH_MIN, REF_TOL_S = 2750.0, 3500.0, 120.0
MIN_BIN = 50
CELL = 20
ST = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


# PURPOSE: Median per-frame span of one stratum within each radial bin, by regime.
# INPUTS: du list; masks per frame; rbin per frame; regime masks low/high.
# OUTPUTS: dict regime -> {"span": [5], "skew": [5], "n": [5]}, medians across frames.
# KEYWORDS: radial_profile, per_frame, median_across_frames
def radial_profile(du, masks, rbin, low, high):
    out = {}
    for name, sel in (("low", low), ("high", high)):
        per_span = [[] for _ in R_LABELS]
        per_n = [[] for _ in R_LABELS]
        for fi in np.where(sel)[0]:
            d = du[fi]; m = masks[fi]; rb = rbin[fi]
            for b in range(len(R_LABELS)):
                x = d[m & (rb == b)]
                per_span[b].append(float(np.percentile(x, 99) - np.percentile(x, 1))
                                   if x.size >= MIN_BIN else np.nan)
                per_n[b].append(int(x.size))
        out[name] = {"span": [float(np.nanmedian(v)) if np.any(np.isfinite(v)) else float("nan")
                              for v in per_span],
                     "n": [int(np.nanmedian(v)) for v in per_n]}
    return out


def main():
    z = np.load(CACHE, allow_pickle=True)
    du = list(z["du"]); u = list(z["u"]); v = list(z["v"]); ref = z["ref"]
    mag_lab = list(z[f"mag{S4}"]); ap_lab = list(z[f"ap{S4}"])
    n = len(du)
    print(f"cache frames {n}")

    # rebuild the same frame subset in the same order to align conf from the dump
    d = np.load(DUMP, allow_pickle=True)
    stamps = list(d["stamps"]); conf_dump = list(d["conf"])
    series = [(x.time, x.h1) for x in C.parse_ceilometer_log(CEILOMETER) if x.h1 is not None]
    ts = np.array([t.timestamp() for t, _ in series])
    oi = 0; conf = []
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
        du_i = a[:, 0] - b[:, 0]
        fin = np.isfinite(du_i)
        if fin.sum() < 100:
            continue
        # the cache filtered by isfinite(du) on the same arrays
        ok = fin
        conf.append(np.asarray(conf_dump[i], float)[ok])
        oi += 1
    assert oi == n, f"frame alignment mismatch {oi} vs {n}"
    print(f"aligned conf for {len(conf)} frames")

    low = ref < REGIME_LOW_MAX; high = ref > REGIME_HIGH_MIN
    r = [np.hypot(u[i] - CENTRE[0], v[i] - CENTRE[1]) for i in range(n)]
    rbin = [np.clip(np.searchsorted(R_EDGES, r[i], side="right") - 1, 0, len(R_LABELS) - 1)
            for i in range(n)]
    mag2 = [mag_lab[i] == 2 for i in range(n)]
    ap2 = [ap_lab[i] == 2 for i in range(n)]

    res = {"r_edges": R_EDGES.tolist(), "centre": CENTRE, "scale": "S4 (sigma 10.8 px)"}
    for key, masks in (("mag2", mag2), ("ap2", ap2)):
        res[key] = {"raw": radial_profile(du, masks, rbin, low, high)}
        prof = res[key]["raw"]
        for rg in ("low", "high"):
            s = prof[rg]["span"]
            res[key][f"R_out_in_{rg}"] = float(s[-1] / s[0]) if s[0] else float("nan")
        if key == "ap2":
            conf_prof = {}
            for rg, sel in (("low", low), ("high", high)):
                per = [[] for _ in R_LABELS]
                for fi in np.where(sel)[0]:
                    c = conf[fi]; m = masks[fi]; rb = rbin[fi]
                    for b in range(len(R_LABELS)):
                        x = c[m & (rb == b)]
                        if x.size >= MIN_BIN:
                            per[b].append(float(np.median(x)))
                conf_prof[rg] = [float(np.nanmedian(p)) if p else float("nan") for p in per]
            res[key]["conf_by_radius"] = conf_prof

    # static-field control: per-cell median du fitted on one half, applied to the other
    cell = [np.clip((u[i] / CELL).astype(int), 0, 31) * 32
            + np.clip((v[i] / CELL).astype(int), 0, 31) for i in range(n)]
    half = n // 2
    du_res = [None] * n
    for tr, te in ((np.arange(0, half), np.arange(half, n)), (np.arange(half, n), np.arange(0, half))):
        ncell = 1024
        s = np.bincount(np.concatenate([cell[i] for i in tr]),
                        weights=np.concatenate([du[i] for i in tr]), minlength=ncell)
        c = np.bincount(np.concatenate([cell[i] for i in tr]), minlength=ncell)
        off = np.where(c >= 5, s / np.maximum(c, 1), 0.0)
        for i in te:
            du_res[i] = du[i] - off[cell[i]]
    res["static_control"] = {"fit": "one contiguous half, applied to the other, both ways pooled"}
    for key, masks in (("mag2", mag2), ("ap2", ap2)):
        res[key]["residual"] = radial_profile(du_res, masks, rbin, low, high)
        prof = res[key]["residual"]
        for rg in ("low", "high"):
            s = prof[rg]["span"]
            res[key][f"R_out_in_residual_{rg}"] = float(s[-1] / s[0]) if s[0] else float("nan")

    # pre-committed gate
    verdicts = {}
    for key in ("mag2", "ap2"):
        rhi = res[key]["R_out_in_high"]; rlo = res[key]["R_out_in_low"]
        rres = res[key]["R_out_in_residual_high"]
        ok = (np.isfinite(rhi) and rhi >= 1.5 and np.isfinite(rlo) and rlo <= 1.2
              and np.isfinite(rres) and rres >= 1.3)
        inverted = (np.isfinite(rlo) and rlo >= 1.5 and np.isfinite(rhi) and rhi <= 1.2)
        verdicts[key] = "PASS" if ok else ("INVERTED" if inverted else "FAIL")
    gate = "PASS" if any(v == "PASS" for v in verdicts.values()) else (
        "INVERTED" if any(v == "INVERTED" for v in verdicts.values()) else "FAIL")
    res["gate_verdict"] = gate; res["gate_by_stratum"] = verdicts

    print("\nradial profiles (median per-frame span, px):")
    for key in ("mag2", "ap2"):
        for rg in ("low", "high"):
            print(f"  {key} {rg:>4} raw {np.round(res[key]['raw'][rg]['span'],1).tolist()}")
            print(f"  {key} {rg:>4} res {np.round(res[key]['residual'][rg]['span'],1).tolist()}")
        print(f"  {key}: R_out/in low {res[key]['R_out_in_low']:.2f} high {res[key]['R_out_in_high']:.2f} "
              f"(residual high {res[key]['R_out_in_residual_high']:.2f}) -> {verdicts[key]}")
    print(f"\nGATE: {gate}")
    print("matcher certainty at ap2 by radius (low | high):")
    for rg in ("low", "high"):
        print(f"  {rg:>4} {np.round(res['ap2']['conf_by_radius'][rg],4).tolist()}")

    out = {"git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
           "n_frames": n, "n_low": int(low.sum()), "n_high": int(high.sum()),
           "target_basis": "per-frame statistic, median across frames",
           "results": res}
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    xc = 0.5 * (R_EDGES[:-1] + R_EDGES[1:])
    for ax, key, lab in ((axes[0], "mag2", "edge stratum (top gradient tercile)"),
                         (axes[1], "ap2", "aperture-limited stratum")):
        for rg, col in (("low", "#1f6feb"), ("high", "#c1440e")):
            ax.plot(xc, res[key]["raw"][rg]["span"], "o-", color=col, label=f"{rg} raw")
            ax.plot(xc, res[key]["residual"][rg]["span"], "s--", color=col, alpha=0.6,
                    label=f"{rg} static-subtracted")
        ax.set_xlabel("image radius r (px)"); ax.set_ylabel("median per-frame span (px)")
        ax.set_title(f"{lab}\nR_out/in low {res[key]['R_out_in_low']:.2f}, "
                     f"high {res[key]['R_out_in_high']:.2f} → {verdicts[key]}", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("W16-A — slant-path gate: does the high-regime edge spread grow with radius?",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
