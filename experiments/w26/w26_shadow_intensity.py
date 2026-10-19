# PURPOSE: Test the SHADOW-SCREEN hypothesis — that the high regime's matches are shadow-modulated
#          haze on a lower screen rather than sunlit cloud tops — through its sharp, falsifiable
#          consequence.
#
#          THE PREDICTION. A shadow's parallax is set by the SCREEN it falls on, not by the object
#          casting it. So if the high regime's matches are shadows on a ~2.08 km screen while
#          sunlit cloud tops sit at ~3.9 km, then stratifying matches by image intensity must give
#          a BIMODAL disparity distribution: dark (shadowed) matches at du ~ 14 px, bright
#          (sunlit) matches at du ~ 7.6 px. In the low regime, diffuse overcast light gives no
#          such separation.
#
#          INTENSITY IS A STRATIFIER ONLY, never a height estimate (G1-style discipline).
#
#          CROPS ARE REBUILT EXACTLY AS dump_matches.py BUILDS THEM, so the intensity is sampled in
#          the same frame as uv: camera 1 warped by the configured affine, centre-cropped, gray.
# INPUTS: experiments/w4/matches_roma_20250523.npz, configs/paper_dlcp2026_roll.yaml, the JPEGs.
# OUTPUTS: experiments/w26/w26_shadow_intensity.json, docs/report/w26_shadow_intensity.png.
# KEYWORDS: shadow_screen, haze, intensity_stratification, bimodality, sunlit, cloud_top,
#           parallax_of_shadow, falsifiable_prediction
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from clouds.config import load_config                                          # noqa: E402
from clouds.geometry.imaging import center_crop                                # noqa: E402

DUMP = os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz")
IMAGES = "/home/iustimov/clouds_data/images"
OUT_JSON = os.path.join(HERE, "w26_shadow_intensity.json")
FIG = os.path.join(REPO, "docs", "report", "w26_shadow_intensity.png")

REGIME_LOW_MAX, REGIME_HIGH_MIN = 2750.0, 3500.0
NAME = re.compile(r"^img-(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})devID(\d)\.jpg$")
DU_CLOUD_TOP, DU_SCREEN = 7.6, 14.0
DELTA_SUPPORT, DELTA_LOW_MAX = 3.0, 1.5
ST = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


def main():
    cfg = load_config(os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml"))
    M = np.array(cfg.calibration_record.matrix_2x3)
    crop = cfg.camera.target_size[0]
    orig = cfg.camera.original_size

    d = np.load(DUMP, allow_pickle=True)
    stamps = [str(s) for s in d["stamps"]]
    uv = list(d["uv"])

    # regime labels from the W15 cache (same frame basis order)
    z = np.load(os.path.join(REPO, "experiments", "w15", "w15_geometry_cache.npz"), allow_pickle=True)
    ref = z["ref"]

    rows = []
    for i, s in enumerate(stamps):
        m = ST.search(s)
        if not m:
            continue
        nm = f"img-{m.group(1)}T{m.group(2)}-{m.group(3)}-{m.group(4)}devID1.jpg"
        p = os.path.join(IMAGES, nm)
        img = cv2.imread(p)
        if img is None:
            continue
        w1 = cv2.warpAffine(img, M, dsize=orig)
        g1 = cv2.cvtColor(center_crop(w1, crop, crop), cv2.COLOR_BGR2GRAY).astype(np.float32)
        a = np.asarray(uv[i], float).reshape(-1, 2)
        if a.shape[0] < 100:
            continue
        xi = np.clip(np.round(a[:, 0]).astype(int), 0, crop - 1)
        yi = np.clip(np.round(a[:, 1]).astype(int), 0, crop - 1)
        I = g1[yi, xi]
        # local 9x9 std as a texture/contrast control
        box = cv2.boxFilter(g1, -1, (9, 9), normalize=True)
        sq = cv2.boxFilter(g1 * g1, -1, (9, 9), normalize=True)
        lst = np.sqrt(np.maximum(sq - box * box, 0.0))
        L = lst[yi, xi]
        du = a[:, 0] - np.asarray(d["kp2"][i], float).reshape(-1, 2)[:, 0]
        ok = np.isfinite(du) & np.isfinite(I) & np.isfinite(L)
        if ok.sum() < 100:
            continue
        rows.append({"ref": float(ref[i]) if i < len(ref) else np.nan,
                     "du": du[ok], "I": I[ok], "L": L[ok]})
    print(f"frames with intensity: {len(rows)}")

    out = {"by_regime": {}}
    quart = {}
    for name, sel in (("low", np.array([r["ref"] < REGIME_LOW_MAX for r in rows])),
                      ("high", np.array([r["ref"] > REGIME_HIGH_MIN for r in rows]))):
        q_du = [[] for _ in range(4)]
        corrs = []
        dark_du_all = []
        for fi in np.where(sel)[0]:
            r = rows[fi]
            I = r["I"]; du = r["du"]
            qs = np.quantile(I, [0.25, 0.5, 0.75])
            bins = np.digitize(I, qs)
            for k in range(4):
                v = du[bins == k]
                if v.size >= 25:
                    q_du[k].append(float(np.median(v)))
            if du.size > 30 and np.std(I) > 0:
                corrs.append(float(np.corrcoef(du, I)[0, 1]))
            d0 = du[bins == 0]
            if d0.size >= 25:
                dark_du_all.append(d0)
        med = [float(np.nanmedian(v)) if len(v) >= 20 else float("nan") for v in q_du]
        quart[name] = med
        out["by_regime"][name] = {
            "quartile_median_du": {"Q1_dark": med[0], "Q2": med[1], "Q3": med[2], "Q4_bright": med[3]},
            "n_frames": int(sel.sum()),
            "delta_dark_minus_bright": float(med[0] - med[3]) if np.isfinite(med[0]) and np.isfinite(med[3]) else float("nan"),
            "r_du_intensity": float(np.nanmedian(corrs)) if corrs else float("nan")}
        print(f"{name:>4}: Q1 dark {med[0]:.2f}  Q2 {med[1]:.2f}  Q3 {med[2]:.2f}  Q4 bright {med[3]:.2f} px"
              f"  |  d(dark-bright) {med[0]-med[3]:+.2f} px  r(du,I) {np.nanmedian(corrs) if corrs else float('nan'):+.3f}")

    dh = out["by_regime"]["high"]["delta_dark_minus_bright"]
    dl = out["by_regime"]["low"]["delta_dark_minus_bright"]
    if np.isfinite(dh) and dh >= DELTA_SUPPORT and np.isfinite(dl) and abs(dl) < DELTA_LOW_MAX:
        verdict = (f"SHADOW HYPOTHESIS SUPPORTED — dark matches sit {dh:+.2f} px higher in du than "
                   f"bright in the high regime, and only {dl:+.2f} px apart in the low regime")
    elif not np.isfinite(dh) or abs(dh) < DELTA_LOW_MAX or dh <= 0:
        verdict = (f"SHADOW HYPOTHESIS FALSIFIED — dark-minus-bright is {dh:+.2f} px in the high "
                   f"regime (needed >= +{DELTA_SUPPORT} px); brightness does not separate the parallax")
    else:
        verdict = f"MIXED — high regime {dh:+.2f} px, low regime {dl:+.2f} px"
    print(f"\npredicted if shadows: dark at {DU_SCREEN} px, bright at {DU_CLOUD_TOP} px")
    print(f"VERDICT: {verdict}")

    # bimodality of the dark quartile in the high regime (reported, not scored)
    print("\nsecondary — dark-quartile du profile in the high regime (reported, not scored):")
    selh = np.where(np.array([r["ref"] > REGIME_HIGH_MIN for r in rows]))[0]
    dark = []
    for fi in selh:
        r = rows[fi]
        b = np.digitize(r["I"], np.quantile(r["I"], [0.25, 0.5, 0.75]))
        v = r["du"][b == 0]
        if v.size >= 25:
            dark.append(v)
    if dark:
        allv = np.concatenate(dark)
        hist, edges = np.histogram(allv, bins=np.arange(4, 26, 1))
        print("  du histogram (px, pooled dark quartile):",
              " ".join(f"{int(e)}:{h}" for e, h in zip(edges[:-1], hist) if h > 0))

    out.update({"git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                      capture_output=True, text=True).stdout.strip(),
                "prediction": {"dark_du_px": DU_SCREEN, "bright_du_px": DU_CLOUD_TOP},
                "thresholds": {"delta_support": DELTA_SUPPORT, "delta_low_max": DELTA_LOW_MAX},
                "verdict": verdict})
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    xs = np.arange(4)
    for name, col in (("low", "#1f6feb"), ("high", "#c1440e")):
        axes[0].plot(xs, quart[name], "o-", color=col, label=f"{name} regime")
    axes[0].axhline(DU_CLOUD_TOP, color="k", ls=":", lw=1)
    axes[0].axhline(DU_SCREEN, color="k", ls="--", lw=1)
    axes[0].text(0.05, DU_CLOUD_TOP + 0.3, "3.9 km cloud top (7.6 px)", fontsize=7)
    axes[0].text(0.05, DU_SCREEN + 0.3, "2.08 km screen (14 px)", fontsize=7)
    axes[0].set_xticks(xs); axes[0].set_xticklabels(["Q1\ndark", "Q2", "Q3", "Q4\nbright"], fontsize=8)
    axes[0].set_xlabel("within-frame intensity quartile"); axes[0].set_ylabel("median du (px)")
    axes[0].set_title("Intensity-stratified disparity", fontsize=9); axes[0].legend(fontsize=8)
    if dark:
        axes[1].hist(allv, bins=np.arange(4, 26, 1), color="#c1440e", alpha=0.8)
        axes[1].axvline(DU_CLOUD_TOP, color="k", ls=":", lw=1)
        axes[1].axvline(DU_SCREEN, color="k", ls="--", lw=1)
        axes[1].set_xlabel("du (px)"); axes[1].set_ylabel("matches")
        axes[1].set_title("Dark-quartile du, high regime", fontsize=9)
    fig.suptitle("W26 — are the high-regime matches shadows on a lower screen?", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
