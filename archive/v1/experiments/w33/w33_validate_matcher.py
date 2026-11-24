#!/usr/bin/env python
# PURPOSE: Validate the analytic synthetic-calibration transform end to end: re-rectify
#          camera 1 with the modified affine, re-run RoMa on 140 frames, and compare the
#          static slope and the level with the transform applied to the stored matches.
#
#          The main W33 analysis applies A to the stored correspondences, which assumes the
#          matcher would find the same physical points after a real re-rectification. This
#          script tests that assumption on a subset: it prepares each pair exactly as the
#          dump does (roll on camera 2, affine on camera 1, 640 centre crop), but uses
#          M' = A_full @ M, then matches. The baseline is the same procedure with M.
# INPUTS: experiments/w33/w33_result.json (for k*), the image archive, the DOL-2 log,
#         configs/paper_dlcp2026_roll.yaml.
# OUTPUTS: w33_validate_matcher.json and a provenance run directory.
# KEYWORDS: W33, validation, re-rectification, RoMa, synthetic calibration, static field
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)

from clouds.config import load_config                                        # noqa: E402
from clouds.geometry.imaging import center_crop, rotation_about              # noqa: E402
from clouds.matching.matchers import create_matcher                          # noqa: E402
from clouds.provenance import start_run                                      # noqa: E402
from w33_synthetic_calibration import (DEFAULT_LOG, fit_static, load_dump,   # noqa: E402
                                       load_reference, nearest_reference,
                                       neff, p_at_neff, parse_stamp)

IMAGES = "/home/iustimov/clouds_data/images"
DUMP = os.path.join(REPO, "experiments", "w28", "matches_roma_full_20250523.npz")
RESULT = os.path.join(HERE, "w33_result.json")
OUT = os.path.join(HERE, "w33_validate_matcher.json")
STRIDE = 20          # every 20th frame: ~140 frames over the 8 h
K_DEFAULT = -0.0083


# PURPOSE: Prepare one pair exactly as the W4 dump does, with a chosen camera-1 affine.
# INPUTS: name1 (devID1 filename), M (2x3 affine), cfg.
# OUTPUTS: (gray1, gray2) 640x640 uint8, or None when either image is unreadable.
# KEYWORDS: preparation, rectification, crop, roll
def prepare(name1, M, cfg):
    base = name1.replace("devID1.jpg", "")
    p1 = os.path.join(IMAGES, name1)
    p2 = os.path.join(IMAGES, base + "devID2.jpg")
    if not (os.path.isfile(p1) and os.path.isfile(p2)):
        return None
    i1 = cv2.imread(p1)
    i2 = cv2.imread(p2)
    if i1 is None or i2 is None:
        return None
    orig = cfg.camera.original_size
    cxy = (orig[0] / 2.0, orig[1] / 2.0)
    roll = float(cfg.camera.roll_correction_deg or 0.0)
    if roll:
        i2 = cv2.warpAffine(i2, rotation_about(cxy, roll), dsize=orig)
    w1 = cv2.warpAffine(i1, M, dsize=orig)
    crop = cfg.camera.target_size[0]
    g1 = cv2.cvtColor(center_crop(w1, crop, crop), cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(center_crop(i2, crop, crop), cv2.COLOR_BGR2GRAY)
    return g1, g2


# PURPOSE: Build the full-frame affine for a horizontal scale about x = 960 and compose it
#          with the shipped camera-1 rectification.
# INPUTS: k (float), M (2x3).
# OUTPUTS: (2x3) modified matrix.
# KEYWORDS: affine, scale, compose, calibration
def modified_affine(k, M):
    A = np.array([[1.0 + k, 0.0, -k * 960.0],
                  [0.0, 1.0, 0.0],
                  [0.0, 0.0, 1.0]], float)
    M3 = np.vstack([M, [0.0, 0.0, 1.0]])
    return (A @ M3)[:2]


def main():
    with open(RESULT) as fh:
        res = json.load(fh)
    k = float(res.get("k_star", K_DEFAULT))
    cfg = load_config(os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml"))
    M = np.array(cfg.calibration_record.matrix_2x3, float)
    Mp = modified_affine(k, M)
    run = start_run(HERE, "w33-validate-matcher", "w33_validate_matcher.py",
                    sys.argv, REPO, cfg)
    run.add_input("match_dump", DUMP)
    run.add_input("ceilometer", DEFAULT_LOG)
    run.record("purpose", k=k, stride=STRIDE)

    stamps, _uv, _kp2 = load_dump(DUMP)
    names = [str(s) + "devID1.jpg" for s in stamps[::STRIDE]]
    rows, ts = load_reference(DEFAULT_LOG)
    matcher = create_matcher("roma", {"grid_stride": 8, "certainty_threshold": 0.0},
                             "cuda")
    base_uv, corr_uv, base_kp2, corr_kp2, used = [], [], [], [], []
    for j, nm in enumerate(names):
        pb = prepare(nm, M, cfg)
        if pb is None:
            continue
        pc = prepare(nm, Mp, cfg)
        if pc is None:
            continue
        ab, bb = matcher(*pb)
        ac, bc = matcher(*pc)
        ab = np.asarray(ab, float); bb = np.asarray(bb, float)
        ac = np.asarray(ac, float); bc = np.asarray(bc, float)
        if len(ab) < 100 or len(ac) < 100:
            continue
        base_uv.append(ab); base_kp2.append(bb)
        corr_uv.append(ac); corr_kp2.append(bc)
        used.append(nm)
        if (j + 1) % 20 == 0:
            print(f"  {j+1}/{len(names)} frames, last {nm}")
    print(f"matched {len(used)} frames")
    if len(used) < 20:
        raise SystemExit("too few usable frames for validation")

    # per-frame medians and reference
    def frame_series(uvs, kp2s):
        med, mu, ref = [], [], []
        for i, nm in enumerate(used):
            du = uvs[i][:, 0] - kp2s[i][:, 0]
            m = np.isfinite(du)
            med.append(float(np.median(du[m])))
            mu.append(float(np.median(uvs[i][m, 0])))
            t = parse_stamp(nm.replace("devID1.jpg", ""))
            ref.append(nearest_reference(t, rows, ts))
        return np.array(med), np.array(mu), np.array(ref)

    mb, mub, ref = frame_series(base_uv, base_kp2)
    mc, muc, _ = frame_series(corr_uv, corr_kp2)
    ok = np.isfinite(ref) & np.isfinite(mb) & np.isfinite(mc)
    rho_b, p_b = spearmanr(mb[ok], ref[ok])
    rho_c, p_c = spearmanr(mc[ok], ref[ok])
    n_ref = neff(ref[ok])
    # static slope on the subset: pool the frame-demeaned matches, 20 px cells
    st_b = fit_static(base_uv, base_kp2, range(len(used)), subsample=2000, min_cell=200)
    st_c = fit_static(corr_uv, corr_kp2, range(len(used)), subsample=2000, min_cell=200)
    delta = mc - mb
    out = {
        "k": float(k),
        "n_frames": int(len(used)),
        "stride": STRIDE,
        "static_slope_baseline_px_per_px": float(st_b["du_u"]),
        "static_span_baseline_px": float(st_b["du_span_u_px"]),
        "static_slope_corrected_px_per_px": float(st_c["du_u"]),
        "static_span_corrected_px": float(st_c["du_span_u_px"]),
        "static_slope_ratio_corrected_over_baseline": float(st_c["du_u"]
                                                            / st_b["du_u"]),
        "level_rho_baseline": float(rho_b),
        "level_p_baseline": float(p_b),
        "level_rho_corrected": float(rho_c),
        "level_p_corrected": float(p_c),
        "level_rho_delta": float(rho_c - rho_b),
        "level_p_neff_baseline": p_at_neff(rho_b, n_ref),
        "level_p_neff_corrected": p_at_neff(rho_c, n_ref),
        "n_eff_ref": float(n_ref),
        "delta_median_du_mean_px": float(np.mean(delta[ok])),
        "delta_median_du_std_px": float(np.std(delta[ok])),
        "delta_median_du_rho_ref": float(spearmanr(delta[ok], ref[ok])[0]),
        "median_du_baseline_px": float(np.median(mb[ok])),
        "median_du_corrected_px": float(np.median(mc[ok])),
        "median_du_shift_px": float(np.median(mc[ok]) - np.median(mb[ok])),
        "median_u_baseline_px": float(np.median(mub[ok])),
        "median_u_corrected_px": float(np.median(muc[ok])),
        "validation": {},
    }
    # the pre-registered criteria from PREREGISTRATION §7
    out["validation"] = {
        "slope_below_0p0015": bool(abs(st_c["du_u"]) < 0.0015),
        "level_rho_within_0p10": bool(abs(rho_c - rho_b) < 0.10),
        "pass": bool(abs(st_c["du_u"]) < 0.0015 and abs(rho_c - rho_b) < 0.10),
    }
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    run.record("results", validation=out["validation"],
               slope_corrected=out["static_slope_corrected_px_per_px"],
               rho_delta=out["level_rho_delta"])
    run.close("ok")
    print(json.dumps({k: v for k, v in out.items() if k != "validation"}, indent=1))
    print(f"validation: {out['validation']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
