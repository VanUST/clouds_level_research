# PURPOSE: Test whether the disparity estimate is biased by cloud COVERAGE at a FIXED, known
#          cloud height — the surviving explanation for the near-rigid +1.6 px bulk displacement
#          W21 measured between regimes.
#
#          WHY A FIXED HEIGHT MATTERS. With H held constant, the ground-truth disparity inside the
#          mask is unchanged across the sweep, so any change in the recovered du is matcher error
#          by construction. This is a bias measurement, not a mechanism imitation, and it re-aims
#          the withdrawn W16 volumetric renderer at the right variable: coverage, not slant path.
#
#          LIMIT, DECLARED IN ADVANCE. The renderer's cloud texture is procedural, so a bias that
#          depends on real texture statistics could be invisible here. A positive is strong
#          evidence; a null is weak.
#
#          The renderer must pass its own validate() gate before anything is measured.
# INPUTS: experiments/w7/w7_renderer.py, w7_synthetic.cloud_texture, RoMa, CUDA.
# OUTPUTS: experiments/w22/w22_coverage_bias.json, docs/report/w22_coverage_bias.png.
# KEYWORDS: coverage_bias, matcher_bias, fixed_height, renderer, broken_cloud, overcast,
#           bulk_inversion, w21_followup, ground_truth
from __future__ import annotations

import json
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "experiments", "w7"))
sys.path.insert(0, os.path.join(REPO, "src"))

import w7_renderer as R                                                         # noqa: E402
from w7_synthetic import cloud_texture                                          # noqa: E402

OUT_JSON = os.path.join(HERE, "w22_coverage_bias.json")
FIG = os.path.join(REPO, "docs", "report", "w22_coverage_bias.png")

HEIGHTS = (2400.0, 2000.0, 3500.0)
COVERAGE = (1.0, 0.75, 0.5, 0.25, 0.10)
PATCH_GRID = 20
TEX_EXTENT_M = 4000.0
BIAS_FLAT, BIAS_STRONG = 0.25, 0.5


# PURPOSE: A blobby binary coverage mask of a given area fraction.
# INPUTS: shape (h, w); frac (0..1]; seed.
# OUTPUTS: boolean array; all-True when frac >= 1.
# KEYWORDS: coverage_mask, blobby, broken_cloud
def coverage_mask(shape, frac, seed=0):
    if frac >= 1.0:
        return np.ones(shape, bool)
    rng = np.random.default_rng(seed)
    small = rng.random((PATCH_GRID, PATCH_GRID)).astype(np.float32)
    big = cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    big = (big - big.min()) / max(float(np.ptp(big)), 1e-9)
    return big >= float(np.quantile(big, 1.0 - frac))


def main():
    from clouds.matching.matchers import create_matcher

    if not R.validate():
        print("RENDERER GATE FAILED — nothing measured")
        json.dump({"renderer_gate": False}, open(OUT_JSON, "w"), indent=1)
        return
    print("renderer gate: PASS")

    matcher = create_matcher("roma", {"grid_stride": 8, "certainty_threshold": 0.0}, "cuda")
    tex = cloud_texture(1024, 90.0, seed=3)
    y0 = (R.ORIG - R.CROP) // 2

    res = {}
    for H in HEIGHTS:
        g1w, g2 = R.render_pair(H, tex, tex_extent_m=TEX_EXTENT_M, roll_deg=0.0)
        c1 = g1w[y0:y0 + R.CROP, y0:y0 + R.CROP]
        c2 = g2[y0:y0 + R.CROP, y0:y0 + R.CROP]
        gt, _ = R.gt_disparity(H, roll_deg=0.0)
        gt = gt[y0:y0 + R.CROP, y0:y0 + R.CROP]
        m1, m2 = float(c1.mean()), float(c2.mean())
        du_med = float(np.median(gt))
        W = R.CROP
        res[f"H{int(H)}"] = {}
        for c in COVERAGE:
            # The mask is defined in the COMMON (camera-2) frame. A world point at x in that
            # frame sits at x + du in the warped camera-1 image, so the camera-1 mask is the
            # camera-2 mask shifted by +du. Applying an IDENTICAL mask to both views breaks
            # correspondence: cloud pixels in view 1 then fall on background in view 2, and a
            # constant background is perfectly matchable at zero disparity — which hijacks the
            # estimate toward du = 0. That is why the shift is applied here.
            M2 = coverage_mask(c1.shape, c)
            shift = int(round(du_med))
            M1 = np.zeros_like(M2)
            if shift > 0:
                M1[:, shift:] = M2[:, :W - shift]
            elif shift < 0:
                M1[:, :W + shift] = M2[:, -shift:]
            else:
                M1 = M2.copy()
            i1 = np.where(M1, c1, m1).astype(np.float32)
            i2 = np.where(M2, c2, m2).astype(np.float32)
            # the matcher consumes uint8 images, as W8 fed it
            i1 = (np.clip(i1, 0, 1) * 255).astype(np.uint8)
            i2 = (np.clip(i2, 0, 1) * 255).astype(np.uint8)
            k0, k1 = matcher(i1, i2)
            k0 = np.asarray(k0, float).reshape(-1, 2)
            k1 = np.asarray(k1, float).reshape(-1, 2)
            if k0.shape[0] < 50:
                res[f"H{int(H)}"][f"c{c:g}"] = {"n_matched": int(k0.shape[0])}
                continue
            # pipeline convention: du = uv (cam1) - kp2 (cam2) = k0 - k1
            du = k0[:, 0] - k1[:, 0]
            x0 = np.clip(np.round(k0[:, 0]).astype(int), 0, W - 1)
            y0i = np.clip(np.round(k0[:, 1]).astype(int), 0, W - 1)
            x1 = np.clip(np.round(k1[:, 0]).astype(int), 0, W - 1)
            y1 = np.clip(np.round(k1[:, 1]).astype(int), 0, W - 1)
            # cloud in BOTH views, so a boundary match onto background is excluded
            inside = M1[y0i, x0] & M2[y1, x1]
            gt_at = gt[y0i, x0]
            ok = inside & np.isfinite(du) & np.isfinite(gt_at)
            if ok.sum() < 50:
                res[f"H{int(H)}"][f"c{c:g}"] = {"n_matched": int(k0.shape[0]), "n_inside": int(ok.sum())}
                continue
            bias = float(np.median(du[ok]) - np.median(gt_at[ok]))
            rec = {"n_matched": int(k0.shape[0]), "n_inside": int(ok.sum()),
                   "coverage_realised": float(inside.mean()),
                   "du_median": float(np.median(du[ok])), "gt_median": float(np.median(gt_at[ok])),
                   "bias": bias, "iqr": float(np.percentile(du[ok], 75) - np.percentile(du[ok], 25))}
            res[f"H{int(H)}"][f"c{c:g}"] = rec
            print(f"  H={H:6.0f} c={c:4.2f}  n={rec['n_inside']:6d}  du {rec['du_median']:6.3f} "
                  f"(gt {rec['gt_median']:6.3f})  bias {bias:+6.3f} px  IQR {rec['iqr']:5.3f}")

    # --- verdict on the primary height ------------------------------------------------
    prim = res[f"H{int(HEIGHTS[0])}"]
    b_full = prim.get("c1", {}).get("bias", float("nan"))
    b_lo = prim.get("c0.25", {}).get("bias", float("nan"))
    delta = abs(b_lo - b_full) if np.isfinite(b_full) and np.isfinite(b_lo) else float("nan")
    biases = [prim.get(f"c{c:g}", {}).get("bias", float("nan")) for c in COVERAGE]
    if np.isfinite(delta) and delta >= BIAS_STRONG:
        verdict = f"COVERAGE-DEPENDENT BIAS: {delta:.3f} px between c=1.0 and c=0.25 at fixed H"
    elif np.all([abs(b - b_full) < BIAS_FLAT for b in biases if np.isfinite(b)]):
        verdict = f"NO COVERAGE BIAS: every c within {BIAS_FLAT} px of c=1.0"
    else:
        verdict = "MIXED"
    print(f"\nprimary height H={HEIGHTS[0]:.0f}: |bias(c=0.25) - bias(c=1.0)| = {delta:.3f} px")
    print(f"observed regime shift to explain: +1.785 px")
    print(f"VERDICT: {verdict}")

    out = {"git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
           "renderer_gate": True, "heights_m": list(HEIGHTS), "coverage": list(COVERAGE),
           "patch_grid": PATCH_GRID, "tex_extent_m": TEX_EXTENT_M,
           "thresholds": {"flat": BIAS_FLAT, "strong": BIAS_STRONG},
           "observed_regime_shift_px": 1.785,
           "delta_primary": float(delta), "verdict": verdict, "results": res}
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for H in HEIGHTS:
        b = [res[f"H{int(H)}"].get(f"c{c:g}", {}).get("bias", np.nan) for c in COVERAGE]
        axes[0].plot(COVERAGE, b, "o-", label=f"H={H:.0f} m")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].invert_xaxis()
    axes[0].set_xlabel("cloud coverage fraction c"); axes[0].set_ylabel("disparity bias (px)")
    axes[0].set_title("Bias at fixed known height", fontsize=9); axes[0].legend(fontsize=8)
    for H in HEIGHTS:
        d = [res[f"H{int(H)}"].get(f"c{c:g}", {}).get("du_median", np.nan) for c in COVERAGE]
        g = [res[f"H{int(H)}"].get(f"c{c:g}", {}).get("gt_median", np.nan) for c in COVERAGE]
        axes[1].plot(COVERAGE, d, "o-", label=f"recovered H={H:.0f}")
        axes[1].plot(COVERAGE, g, "s--", alpha=0.5, label=f"truth H={H:.0f}")
    axes[1].invert_xaxis()
    axes[1].set_xlabel("cloud coverage fraction c"); axes[1].set_ylabel("median du (px)")
    axes[1].set_title("Recovered vs ground-truth disparity", fontsize=9); axes[1].legend(fontsize=7)
    fig.suptitle("W22 — is the disparity estimate biased by cloud coverage?", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
