# PURPOSE: Test whether the disparity distribution's shape change is a MIXTURE SHIFT over
#          per-match local geometry — gradient magnitude (edge vs interior) and gradient
#          orientation relative to the epipolar axis (the aperture problem) — rather than a
#          global texture effect (ruled out by W14) or the small-scale orientation coupling
#          (ruled out by W6 at Sobel ksize=3).
#
#          WHY FOUR SCALES. The 81.5 px texture DECORRELATION LENGTH is the feature scale, not
#          the edge width, so a 3 px kernel sits far below cloud morphology. The four
#          Gaussian-derivative scales (sigma 0.5, 1.5, 5.5, 10.8 px) span it and are all
#          reported; the max-across-scales statistic carries a null that permutes the
#          geometry<->disparity association and maximises across the same four scales.
#
#          WHY PER-FRAME STRATA. W14 showed that pooling matches across frames within a
#          regime reverses the skewness sign. Every stratum statistic here is computed WITHIN
#          a frame and reduced by the median across frames.
#
#          THE APERTURE AXIS. For a rectified pair the epipolar direction is u. With gradient
#          (gx, gy), a = |gy|/|g| = 1 means the gradient runs along v, i.e. a horizontal edge
#          parallel to the epipolar line, for which horizontal disparity is unobservable. W6
#          measured this coupling at 3 px and got rho = -0.0001 (p = 0.906); W15 asks whether
#          that null holds at the wide scales and whether the shape (not just the residual)
#          is stratum-specific.
#
#          RELIABILITY. The per-match geometry is cached to w15_geometry_cache.npz so a re-run
#          does not repeat the image stage, and the permutation null uses a manual moment
#          skewness because scipy's per-call overhead dominated the runtime.
# INPUTS: experiments/w4/matches_roma_20250523.npz, the raw JPEGs, the versioned affine/roll/
#         crop, the DOL-2 log (regime sort only, G1).
# OUTPUTS: experiments/w15/w15_geometry_cache.npz, experiments/w15/w15_local_geometry.json,
#          docs/report/w15_local_geometry.png.
# KEYWORDS: local_gradient, aperture_problem, edge_orientation, mixture_shift, shape_mechanism,
#           multi_scale, permutation_null, max_across_scales, W6_extension
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from clouds.config import load_config                                          # noqa: E402
from clouds.geometry.imaging import center_crop, rotation_about                # noqa: E402
from clouds.sources import ceilometer as C                                     # noqa: E402

DUMP = os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz")
CEILOMETER = "/home/iustimov/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt"
IMAGES = "/home/iustimov/clouds_data/images"
CACHE = os.path.join(HERE, "w15_geometry_cache.npz")
OUT_JSON = os.path.join(HERE, "w15_local_geometry.json")
FIG = os.path.join(REPO, "docs", "report", "w15_local_geometry.png")

SCALES = [0.5, 1.5, 5.5, 10.8]      # Gaussian sigma in px, pre-registered
SCALE_LABELS = ["3px", "9px", "33px", "65px"]
APERTURE_EDGES = (0.5, 0.866)
REGIME_LOW_MAX, REGIME_HIGH_MIN, REF_TOL_S = 2750.0, 3500.0, 120.0
MIN_STRATUM = 50
N_NULL = 100
ST = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


# PURPOSE: Moment skewness, faster than scipy's per-call path in a hot loop.
# INPUTS: x (1-D array).
# OUTPUTS: float skewness; NaN when x is empty or has zero variance.
# KEYWORDS: skewness, moments, fast
def fast_skew(x):
    if x.size < 3:
        return float("nan")
    m = x.mean(); s = x.std()
    if s <= 0:
        return float("nan")
    return float((((x - m) / s) ** 3).mean())


# PURPOSE: Span = p99 - p1 in one partitioning call.
# INPUTS: x (1-D array).
# OUTPUTS: float span; NaN when empty.
# KEYWORDS: span, percentiles
def span_of(x):
    if x.size < 3:
        return float("nan")
    lo, hi = np.percentile(x, [1, 99])
    return float(hi - lo)


# PURPOSE: Build (or load) the per-frame local-geometry cache.
# INPUTS: none.
# OUTPUTS: dict with du, u, v, ref arrays and, per scale, integer stratum labels.
# KEYWORDS: cache, geometry, build
def build_or_load_cache():
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        print(f"loaded cache {CACHE}")
        n = len(z["ref"])
        labels = [{"mag": list(z[f"mag{s}"]), "ap": list(z[f"ap{s}"])} for s in range(len(SCALES))]
        return {"du": list(z["du"]), "u": list(z["u"]), "v": list(z["v"]),
                "ref": z["ref"], "labels": labels, "n": n}

    cfg = load_config(os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml"))
    M = np.array(cfg.calibration_record.matrix_2x3)
    roll = float(cfg.camera.roll_correction_deg or 0.0)
    crop = cfg.camera.target_size[0]; orig = cfg.camera.original_size
    d = np.load(DUMP, allow_pickle=True)
    stamps = list(d["stamps"])
    series = [(x.time, x.h1) for x in C.parse_ceilometer_log(CEILOMETER) if x.h1 is not None]
    ts = np.array([t.timestamp() for t, _ in series])

    du_l, u_l, v_l, ref_l = [], [], [], []
    mags = [[] for _ in SCALES]; aps = [[] for _ in SCALES]
    t0 = time.time()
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
        i1 = cv2.imread(os.path.join(IMAGES, str(stamps[i]) + "devID1.jpg"))
        if i1 is None:
            continue
        g1 = cv2.cvtColor(center_crop(cv2.warpAffine(i1, M, dsize=orig), crop, crop),
                          cv2.COLOR_BGR2GRAY)
        du = a[:, 0] - b[:, 0]
        fin = np.isfinite(du)
        u, v, du = a[fin, 0], a[fin, 1], du[fin]
        if du.size < 100:
            continue
        u_l.append(u.astype(np.float32)); v_l.append(v.astype(np.float32))
        du_l.append(du.astype(np.float32)); ref_l.append(float(series[j][1]))
        ui = np.clip(np.round(u).astype(int), 0, crop - 1)
        vi = np.clip(np.round(v).astype(int), 0, crop - 1)
        for s, sigma in enumerate(SCALES):
            blur = cv2.GaussianBlur(g1, (0, 0), sigma)
            gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
            gxi, gyi = gx[vi, ui], gy[vi, ui]
            mag = np.hypot(gxi, gyi)
            ap = np.abs(gyi) / np.maximum(mag, 1e-9)
            q1, q2 = np.percentile(mag, [33.333, 66.667])
            mlab = np.where(mag <= q1, 0, np.where(mag <= q2, 1, 2)).astype(np.int8)
            alab = np.where(ap < APERTURE_EDGES[0], 0,
                            np.where(ap <= APERTURE_EDGES[1], 1, 2)).astype(np.int8)
            mags[s].append(mlab); aps[s].append(alab)
        if len(du_l) % 100 == 0:
            print(f"  geometry {len(du_l)}  {time.time()-t0:.0f}s")
    save = {"du": np.array(du_l, dtype=object), "u": np.array(u_l, dtype=object),
            "v": np.array(v_l, dtype=object), "ref": np.array(ref_l, float)}
    for s in range(len(SCALES)):
        save[f"mag{s}"] = np.array(mags[s], dtype=object)
        save[f"ap{s}"] = np.array(aps[s], dtype=object)
    np.savez_compressed(CACHE, **save)
    print(f"wrote cache {CACHE} ({time.time()-t0:.0f}s)")
    return {"du": du_l, "u": u_l, "v": v_l, "ref": np.array(ref_l, float),
            "labels": [{"mag": mags[s], "ap": aps[s]} for s in range(len(SCALES))],
            "n": len(du_l)}


def main():
    t0 = time.time()
    D = build_or_load_cache()
    n = D["n"]
    du = D["du"]; ref = D["ref"]
    low = ref < REGIME_LOW_MAX
    high = ref > REGIME_HIGH_MIN
    print(f"frames {n}: low {int(low.sum())}, high {int(high.sum())}")

    def aggregate(key):
        out = {}
        for s, lab in enumerate(SCALE_LABELS):
            out[lab] = {}
            for regime, sel in (("low", low), ("high", high)):
                per = [[], [], []]; frac = [[], [], []]
                for fi in np.where(sel)[0]:
                    L = D["labels"][s][key][fi]
                    d = du[fi]
                    for k in (0, 1, 2):
                        mk = L == k
                        per[k].append((fast_skew(d[mk]), span_of(d[mk]))
                                      if mk.sum() >= MIN_STRATUM else (np.nan, np.nan))
                        frac[k].append(float(mk.mean()))
                out[lab][regime] = {
                    "skew": [float(np.nanmedian([p[k][0] for p in per])) for k in (0, 1, 2)],
                    "span": [float(np.nanmedian([p[k][1] for p in per])) for k in (0, 1, 2)],
                    "frac": [float(np.nanmedian(f)) for f in frac]}
        out["delta_by_scale"] = {}
        for lab in SCALE_LABELS:
            out["delta_by_scale"][lab] = {
                "dspan": {r: out[lab][r]["span"][2] - out[lab][r]["span"][0] for r in ("low", "high")},
                "dskew": {r: out[lab][r]["skew"][2] - out[lab][r]["skew"][0] for r in ("low", "high")}}
        out["M_span"] = max(abs(out["delta_by_scale"][l]["dspan"][r])
                            for l in SCALE_LABELS for r in ("low", "high"))
        out["M_skew"] = max(abs(out["delta_by_scale"][l]["dskew"][r])
                            for l in SCALE_LABELS for r in ("low", "high"))
        return out

    def null_M(key, n_draw=N_NULL):
        """Permute the geometry labels within each frame (one permutation per frame, reused
        across the four scales), keep the masks, and recompute the SAME statistic as the
        observation: the regime median across frames of each stratum's span/skew, then
        top minus bottom, maximised across scales and regimes."""
        rng = np.random.default_rng(20261016)
        ms, mk = [], []
        for _ in range(n_draw):
            perms = {int(fi): rng.permutation(du[fi].size) for fi in np.where(low | high)[0]}
            dspan_max = dskew_max = 0.0
            for s in range(len(SCALES)):
                for regime, sel in (("low", low), ("high", high)):
                    per_span = [[], [], []]; per_skew = [[], [], []]
                    for fi in np.where(sel)[0]:
                        dp = du[fi][perms[int(fi)]]
                        L = D["labels"][s][key][fi]
                        for k in (0, 1, 2):
                            x = dp[L == k]
                            if x.size >= MIN_STRATUM:
                                per_skew[k].append(fast_skew(x)); per_span[k].append(span_of(x))
                    a = [float(np.nanmedian(z)) if z else np.nan for z in per_span]
                    b = [float(np.nanmedian(z)) if z else np.nan for z in per_skew]
                    if np.isfinite(a[0]) and np.isfinite(a[2]):
                        dspan_max = max(dspan_max, abs(a[2] - a[0]))
                    if np.isfinite(b[0]) and np.isfinite(b[2]):
                        dskew_max = max(dskew_max, abs(b[2] - b[0]))
            ms.append(dspan_max); mk.append(dskew_max)
        return float(np.percentile(ms, 97.5)), float(np.percentile(mk, 97.5))

    results = {}
    for key, name in (("mag", "gradient_magnitude_terciles"), ("ap", "aperture_bins")):
        print(f"\n{name} ... ({time.time()-t0:.0f}s)")
        agg = aggregate(key)
        thr_span, thr_skew = null_M(key)
        agg["null_span_97_5"] = thr_span; agg["null_skew_97_5"] = thr_skew
        agg["M_span_exceeds_null"] = bool(agg["M_span"] > thr_span)
        agg["M_skew_exceeds_null"] = bool(agg["M_skew"] > thr_skew)
        results[name] = agg
        print(f"  M_span {agg['M_span']:.3f} (null {thr_span:.3f}) -> {agg['M_span_exceeds_null']}")
        print(f"  M_skew {agg['M_skew']:.3f} (null {thr_skew:.3f}) -> {agg['M_skew_exceeds_null']}")
        for lab in SCALE_LABELS:
            d = agg["delta_by_scale"][lab]
            print(f"    {lab:>5}: dspan {d['dspan']['low']:+.2f}/{d['dspan']['high']:+.2f}  "
                  f"dskew {d['dskew']['low']:+.2f}/{d['dskew']['high']:+.2f}")

    ov = {r: float(np.nanmedian([span_of(du[fi]) for fi in np.where(sel)[0]]))
          for r, sel in (("low", low), ("high", high))}
    mix = {"overall_span": ov, "observed_dspan": ov["high"] - ov["low"], "by_scale": {}}
    for lab in SCALE_LABELS:
        fl = results["gradient_magnitude_terciles"][lab]["low"]["frac"]
        fh = results["gradient_magnitude_terciles"][lab]["high"]["frac"]
        sl = results["gradient_magnitude_terciles"][lab]["low"]["span"]
        pred = float(sum((fh[i] - fl[i]) * sl[i] for i in range(3)))
        mix["by_scale"][lab] = {"frac_low": fl, "frac_high": fh,
                                "predicted_dspan_from_mixture": pred,
                                "fraction_of_observed_dspan": (pred / mix["observed_dspan"]
                                                               if mix["observed_dspan"] else float("nan"))}
    print(f"\noverall span low {ov['low']:.2f} high {ov['high']:.2f}  dspan {mix['observed_dspan']:+.2f}")
    for lab in SCALE_LABELS:
        m = mix["by_scale"][lab]
        print(f"  mixture {lab:>5}: predicted dspan {m['predicted_dspan_from_mixture']:+.2f} "
              f"= {100*m['fraction_of_observed_dspan']:.0f}% of observed")

    out = {"git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
           "n_frames": n, "n_low": int(low.sum()), "n_high": int(high.sum()),
           "scales_sigma_px": SCALES, "aperture_edges": APERTURE_EDGES, "n_null": N_NULL,
           "w6_prior": {"rho_perpcos_absdv": -0.00010167902573526373, "p": 0.9058880911143824,
                        "scale": "Sobel ksize=3"},
           "results": results, "mixture_decomposition": mix}
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, name, lab in ((axes[0], "gradient_magnitude_terciles", "gradient-magnitude terciles"),
                          (axes[1], "aperture_bins", "aperture bins")):
        r = results[name]
        x = np.arange(len(SCALE_LABELS))
        for lg, col in ((0, "#1f6feb"), (2, "#c1440e")):
            ax.plot(x, [r[l]["low"]["span"][lg] for l in SCALE_LABELS], "o-", color=col,
                    label=f"low, stratum {lg}")
            ax.plot(x, [r[l]["high"]["span"][lg] for l in SCALE_LABELS], "s--", color=col, alpha=0.6,
                    label=f"high, stratum {lg}")
        ax.set_xticks(x); ax.set_xticklabels(SCALE_LABELS)
        ax.set_xlabel("Gaussian-derivative scale"); ax.set_ylabel("median per-frame span (px)")
        ax.set_title(f"{lab}\nM_span {r['M_span']:.2f} vs null {r['null_span_97_5']:.2f}", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("W15 — is the shape change a local-geometry mixture shift?  2025-05-23", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {OUT_JSON} and {FIG}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
