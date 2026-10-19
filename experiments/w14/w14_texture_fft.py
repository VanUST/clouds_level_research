# PURPOSE: Test the supervisor's Vector 1 — whether the disparity distribution's shape is a
#          MATCHER-TEXTURE COUPLING or a physical atmospheric effect — with the two corrections
#          recorded in experiments/w14/PREREGISTRATION.md (addenda A2 and A3).
#
#          THE CORRECTIONS THAT SHAPE THIS SCRIPT.
#            A2 — absolute high-frequency power is a CONTRAST proxy (the overcast and broken
#                 regimes differ in contrast by construction), so the primary texture metric is
#                 the NORMALISED high-frequency fraction; absolute power is secondary.
#            A3 — the paper's "84 % skewness collapse" is the median over 300 s bins of the
#                 per-bin skewness, and pooling matches per regime REVERSES it (+123 %). The
#                 primary W14 basis is the MEDIAN of the PER-FRAME statistics (mean alongside),
#                 and the W10 bin-median basis is reported for comparability rather than
#                 silently substituted.
#
#          WHY PARTIAL CORRELATION. Regime (overcast/broken) and texture are collinear by
#          construction, so a plain r(skew, texture) cannot separate them. The pre-registered
#          design is the partial correlation controlling regime plus the within-regime
#          correlations; the shape change is matcher-texture coupling only if it moves with
#          texture INSIDE a regime.
# INPUTS: experiments/w4/matches_roma_20250523.npz, the raw JPEGs, the versioned affine/roll/
#         crop, the DOL-2 log (regime sort only, G1).
# OUTPUTS: experiments/w14/w14_texture.json, docs/report/w14_texture.png.
# KEYWORDS: texture_frequency, FFT, matcher_bias, skewness, span, partial_correlation,
#           within_regime, contrast_confound, supervisor Vector 1
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys

import cv2
import numpy as np
from scipy.stats import pearsonr, spearmanr, skew as _skew

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "experiments", "w12"))
from clouds.config import load_config                                          # noqa: E402
from clouds.geometry.imaging import center_crop, rotation_about                # noqa: E402
from clouds.sources import ceilometer as C                                     # noqa: E402

DUMP = os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz")
CEILOMETER = "/home/iustimov/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt"
IMAGES = "/home/iustimov/clouds_data/images"
OUT_JSON = os.path.join(HERE, "w14_texture.json")
FIG = os.path.join(REPO, "docs", "report", "w14_texture.png")

HF_THRESH = 0.1          # cycles/px, fixed in the pre-registration (Nyquist = 0.5)
LOWBAND = 0.01           # exclude DC/near-DC from the normaliser
REGIME_LOW_MAX, REGIME_HIGH_MIN, REF_TOL_S = 2750.0, 3500.0, 120.0
BIN_S = 300.0
STAMP = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


# PURPOSE: Convert an image filename stamp (UTC) to the MSK clock.
# INPUTS: stamp (str).
# OUTPUTS: datetime or None.
# KEYWORDS: time_base, utc, msk
def parse_msk(s):
    m = STAMP.search(str(s))
    if not m:
        return None
    return dt.datetime(int(m.group(1)[:4]), int(m.group(1)[5:7]), int(m.group(1)[8:10]),
                       int(m.group(2)), int(m.group(3)), int(m.group(4))) + dt.timedelta(hours=3)


# PURPOSE: Normalised and absolute high-frequency power of one grayscale crop.
# INPUTS: gray (HxW uint8).
# OUTPUTS: dict with hf_frac (primary, contrast-normalised), hf_abs (secondary).
# KEYWORDS: fft, power_spectrum, high_frequency, texture
def texture_stats(gray):
    g = gray.astype(np.float64)
    P = np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2
    h, w = g.shape
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]   # cycles/px
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    rad = np.hypot(fy, fx)
    hf = float(P[rad > HF_THRESH].sum())
    band = float(P[rad > LOWBAND].sum())
    return {"hf_abs": hf, "hf_frac": hf / band if band > 0 else float("nan")}


# PURPOSE: Partial correlation of x and y controlling a binary/continuous z.
# INPUTS: x, y, z (1-D equal length).
# OUTPUTS: partial Pearson r, or NaN when a variance is zero.
# KEYWORDS: partial_correlation, control, regime
def partial_r(x, y, z):
    A = np.column_stack([z, np.ones(len(x))])
    cx, *_ = np.linalg.lstsq(A, x, rcond=None)
    cy, *_ = np.linalg.lstsq(A, y, rcond=None)
    rx, ry = x - A @ cx, y - A @ cy
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    cfg = load_config(os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml"))
    M = np.array(cfg.calibration_record.matrix_2x3)
    roll = float(cfg.camera.roll_correction_deg or 0.0)
    crop = cfg.camera.target_size[0]; orig = cfg.camera.original_size
    cxy = (orig[0] / 2.0, orig[1] / 2.0)
    print(f"config affine={cfg.calibration_record.id} roll={roll} crop={crop}")

    d = np.load(DUMP, allow_pickle=True)
    uv, kp2, stamps = list(d["uv"]), list(d["kp2"]), list(d["stamps"])
    series = [(x.time, x.h1) for x in C.parse_ceilometer_log(CEILOMETER) if x.h1 is not None]
    ts = np.array([t.timestamp() for t, _ in series])

    rows = []
    for i in range(len(stamps)):
        t = parse_msk(stamps[i])
        if t is None:
            continue
        j = int(np.argmin(np.abs(ts - t.timestamp())))
        if abs(ts[j] - t.timestamp()) > REF_TOL_S:
            continue
        nm = str(stamps[i]) + "devID1.jpg"
        i1 = cv2.imread(os.path.join(IMAGES, nm))
        if i1 is None:
            continue
        g1 = cv2.cvtColor(center_crop(cv2.warpAffine(i1, M, dsize=orig), crop, crop),
                          cv2.COLOR_BGR2GRAY)
        a = np.asarray(uv[i], float); b = np.asarray(kp2[i], float)
        if len(a) < 100:
            continue
        du = a[:, 0] - b[:, 0]
        ok = np.isfinite(du)
        if ok.sum() < 100:
            continue
        du = du[ok]
        tex = texture_stats(g1)
        rows.append({"t": t, "ref": float(series[j][1]), "idx": i, **tex,
                     "skew": float(_skew(du)),
                     "span": float(np.percentile(du, 99) - np.percentile(du, 1)),
                     "median": float(np.median(du)), "n": int(ok.sum())})
    print(f"frames with texture + disparity: {len(rows)}")

    ref = np.array([r["ref"] for r in rows])
    low = ref < REGIME_LOW_MAX; high = ref > REGIME_HIGH_MIN
    skewf = np.array([r["skew"] for r in rows])
    spanf = np.array([r["span"] for r in rows])
    hff = np.array([r["hf_frac"] for r in rows])
    hfa = np.array([r["hf_abs"] for r in rows])
    regime = np.where(low, 0.0, np.where(high, 1.0, np.nan))

    def block(y, x, label):
        out = {"pooled_pearson_r": float(pearsonr(x, y).statistic),
               "pooled_pearson_p": float(pearsonr(x, y).pvalue),
               "pooled_spearman_r": float(spearmanr(x, y).statistic)}
        m = np.isfinite(regime)
        out["partial_r_controlling_regime"] = partial_r(y[m], x[m], regime[m])
        for nm, mask in (("low", low), ("high", high)):
            if mask.sum() > 5:
                r = pearsonr(x[mask], y[mask])
                out[f"{nm}_r"] = float(r.statistic); out[f"{nm}_p"] = float(r.pvalue)
                out[f"{nm}_n"] = int(mask.sum())
            else:
                out[f"{nm}_r"] = float("nan"); out[f"{nm}_p"] = float("nan")
        print(f"\n{label}: pooled r {out['pooled_pearson_r']:+.3f} "
              f"(p {out['pooled_pearson_p']:.3g})  partial|regime {out['partial_r_controlling_regime']:+.3f}")
        print(f"   within low  r {out['low_r']:+.3f} (p {out['low_p']:.3g}, n {out['low_n']})")
        print(f"   within high r {out['high_r']:+.3f} (p {out['high_p']:.3g}, n {out['high_n']})")
        return out

    b_skew = block(skewf, hff, "skew vs hf_frac")
    b_span = block(spanf, hff, "span vs hf_frac")
    b_skew_abs = block(skewf, hfa, "skew vs hf_abs (secondary)")

    # regime shape, per-frame median basis (primary) and mean (secondary)
    shape = {}
    for nm, mask in (("low", low), ("high", high)):
        shape[nm] = {"skew_median": float(np.median(skewf[mask])),
                     "skew_mean": float(np.mean(skewf[mask])),
                     "span_median": float(np.median(spanf[mask])),
                     "hf_frac_median": float(np.median(hff[mask])),
                     "n": int(mask.sum())}
    print(f"\nper-frame shape basis: low skew median {shape['low']['skew_median']:.3f}, "
          f"high {shape['high']['skew_median']:.3f}")
    print(f"  hf_frac median: low {shape['low']['hf_frac_median']:.4f}, "
          f"high {shape['high']['hf_frac_median']:.4f}")

    # W10 bin-median basis for comparability: pool the RAW matches per 300 s bin, take the
    # per-bin skewness, then the median over bins — the object the paper's "84 %" describes.
    # The bin's regime label MUST be W10's `ref_bin` — the median of the ceilometer SAMPLES in
    # the bin — not the median of the per-frame nearest references; the two disagree near the
    # threshold and do not reproduce the published 2.583 -> 0.421 (verified: w10_signal.py
    # reproduces exactly, this block did not until this fix).
    _uv = list(d["uv"]); _kp2 = list(d["kp2"])
    sample_ts = np.array([t.timestamp() for t, _ in series])
    sample_h = np.array([h for _, h in series], float)

    def w10_ref_bin(t0, t1, min_n=3):
        vals = sample_h[(sample_ts >= t0) & (sample_ts < t1)]
        return float(np.median(vals)) if len(vals) >= min_n else None

    per_bin = {"low": [], "high": []}
    tmp = {}
    for i, r in enumerate(rows):
        tmp.setdefault(int(r["t"].timestamp() // BIN_S), []).append(i)
    for k, idx in sorted(tmp.items()):
        dus = []
        for i in idx:
            a = np.asarray(_uv[rows[i]["idx"]], float)
            b = np.asarray(_kp2[rows[i]["idx"]], float)
            du = a[:, 0] - b[:, 0]
            dus.append(du[np.isfinite(du)])
        if not dus:
            continue
        v = np.concatenate(dus)
        if len(v) < 100:
            continue
        t0 = float(k * BIN_S)
        rr = w10_ref_bin(t0, t0 + BIN_S)
        if rr is None:
            continue
        if rr < REGIME_LOW_MAX:
            per_bin["low"].append(float(_skew(v)))
        elif rr > REGIME_HIGH_MIN:
            per_bin["high"].append(float(_skew(v)))
    w10 = {k: {"median_skew": float(np.median(v)), "n_bins": len(v)}
           for k, v in per_bin.items() if v}
    print(f"W10 bin-median basis: low {w10.get('low',{}).get('median_skew',float('nan')):.3f} "
          f"-> high {w10.get('high',{}).get('median_skew',float('nan')):.3f}")

    # --- pre-committed reading rule -----------------------------------------------------
    within_both = (b_skew["low_p"] < 0.05 and b_skew["high_p"] < 0.05)
    if within_both and b_skew["partial_r_controlling_regime"] >= 0.3:
        verdict = ("MATCHER-TEXTURE COUPLING — the shape moves with normalised texture inside "
                   "both regimes and the partial correlation survives the regime control")
    elif b_skew["low_p"] > 0.1 and b_skew["high_p"] > 0.1:
        verdict = ("PHYSICAL / BETWEEN-REGIME — the shape does not move with normalised texture "
                   "inside either regime, while the regime medians differ")
    else:
        verdict = ("INCONCLUSIVE — the within-regime relations are mixed (one regime "
                   "significant, the other not)")
    print(f"\nVERDICT: {verdict}")

    out = {
        "git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip(),
        "hf_thresh_cyc_per_px": HF_THRESH, "n_frames": len(rows),
        "shape_per_frame_basis": shape, "shape_w10_bin_basis": w10,
        "skew_vs_hf_frac": b_skew, "span_vs_hf_frac": b_span,
        "skew_vs_hf_abs_secondary": b_skew_abs, "verdict": verdict,
        "note": ("hf_frac is the primary texture metric because absolute HF power is a contrast "
                 "proxy (addendum A2); the W10 bin-median basis is reported for comparability "
                 "because the per-frame and pooled bases disagree in sign (addendum A3)"),
    }
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    # --- figure -------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    ax[0].scatter(hff[low], skewf[low], s=8, color="#1f6feb", label="low")
    ax[0].scatter(hff[high], skewf[high], s=8, color="#c1440e", label="high")
    ax[0].set_xlabel("normalised high-frequency fraction"); ax[0].set_ylabel("per-frame skewness")
    ax[0].set_title(f"skew vs texture\nwithin low r {b_skew['low_r']:+.2f}, high r {b_skew['high_r']:+.2f}", fontsize=9)
    ax[0].legend(fontsize=8)
    ax[1].hist([skewf[low], skewf[high]], bins=25, color=["#1f6feb", "#c1440e"],
               label=["low", "high"])
    ax[1].set_xlabel("per-frame skewness"); ax[1].set_ylabel("frames")
    ax[1].set_title("Per-frame shape basis", fontsize=9); ax[1].legend(fontsize=8)
    ax[2].bar([0, 1], [w10.get("low", {}).get("median_skew", np.nan),
                       w10.get("high", {}).get("median_skew", np.nan)],
              color=["#1f6feb", "#c1440e"])
    ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["low", "high"])
    ax[2].set_ylabel("median per-bin skewness")
    ax[2].set_title("W10 bin-median basis (the paper's number)", fontsize=9)
    fig.suptitle("W14-1 — is the shape change matcher-texture coupling?  2025-05-23", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
