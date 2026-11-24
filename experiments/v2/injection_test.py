# PURPOSE: Separate a technical error from a statistical artefact. (1) Inject a known
#          disparity: build camera 1's image from a real camera 2 frame by sampling it at
#          the model's projection of a plane at H0, then push the pair through the SAME
#          data path the dumps use (affine warp, 640 crop, LoFTR, inverse mapping, radial
#          mask) and see whether H0 comes back. (2) Recompute the between-day correlation on
#          a cleaned reference (instrument-valid slots, first-layer track). (3) Measure the
#          near-zero-disparity fraction per day, to see whether the mixture drives the daily
#          statistic.
# INPUTS: real frames in ~/.cache/cbh/multiday/2025-05-15, the frozen calibration, the series.
# OUTPUTS: experiments/v2/injection_test.json (deterministic), tables on stdout.
# KEYWORDS: injection, data_path, sign, mixture, cleaned_reference
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "injection_test.json"
FRAMES = Path.home() / ".cache" / "cbh" / "multiday" / "2025-05-15"
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
H0_LIST = (1000.0, 1500.0, 3000.0)
NEAR_ZERO_PX = 2.0


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 5:
        return float("nan"), int(len(a))
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return (float((ra * rb).sum() / den) if den else float("nan")), int(len(a))


def synth_pair(img2, params, H0):
    """Camera 1's image sampled from camera 2 at the model's projection of the plane H0."""
    import cv2
    from cbh.geometry.model import camera1_to_warped, project_camera2, world_point
    h, w = img2.shape[:2]
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    q = np.stack([uu.ravel(), vv.ravel()], axis=1)
    wr = camera1_to_warped(q, params)
    P = world_point(wr[:, 0], wr[:, 1], H0, params)
    p2 = project_camera2(P, params)
    mx = p2[:, 0].reshape(h, w).astype(np.float32)
    my = p2[:, 1].reshape(h, w).astype(np.float32)
    return cv2.remap(img2, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load
    from cbh.geometry.model import du_model
    from cbh.geometry.fit import fit_height
    from cbh.data.matches import match_frame
    from cbh.matching.matchers import create_matcher
    from cbh.reference.layers import physical_gate, track_day
    from cbh.sources.ceilometer import parse_ceilometer_log

    from cbh.config.calibration import load_calibration
    params = load(CALIB)                    # camera parameters for the model
    calib = load_calibration(CALIB, "2025-05-22_affine_old")   # the record the data path takes
    pairs = sorted(p.name for p in FRAMES.glob("*devID1.jpg"))
    p1_real = FRAMES / pairs[2]
    p2_real = FRAMES / pairs[2].replace("devID1", "devID2")
    img2 = cv2.imread(str(p2_real), cv2.IMREAD_GRAYSCALE)
    matcher = create_matcher("kornia_loftr", {}, "cuda")
    report = {"frame_used": p2_real.name, "injection": {}, "cleaned_reference": {}, "mixture": {}}

    for H0 in H0_LIST:
        img1 = synth_pair(img2, params, H0)
        img1_path = FRAMES / f"_synth_{int(H0)}_devID1.jpg"
        cv2.imwrite(str(img1_path), img1)
        rec = match_frame(matcher, img1_path, p2_real, calib, 300.0, stamp=f"synth_{int(H0)}")
        du = np.asarray(rec["du"], float)
        if len(du) < 50:
            report["injection"][str(int(H0))] = {"matches": int(len(du)), "error": "too few matches"}
            continue
        u1 = np.asarray(rec["u1"], float); v1 = np.asarray(rec["v1"], float)
        model_du = du_model(u1, v1, H0, params)
        fit = fit_height(u1, v1, du, np.ones(len(du)), params)
        report["injection"][str(int(H0))] = {
            "matches": int(len(du)),
            "du_median_after_path": round(float(np.median(du)), 3),
            "du_median_model": round(float(np.median(model_du)), 3),
            "sign_matches": bool(np.sign(np.median(du)) == np.sign(np.median(model_du))),
            "du_median_abs_error_px": round(abs(float(np.median(du) - np.median(model_du))), 3),
            "H_from_data_path_m": None if fit.get("status") != "ok" else round(fit["H_m"], 1),
            "H_error_m": None if fit.get("status") != "ok" else round(fit["H_m"] - H0, 1),
            "H_error_pct": None if fit.get("status") != "ok" else round(100.0 * (fit["H_m"] - H0) / H0, 2),
            "fit_status": fit.get("status"), "rms_px": fit.get("rms_px")}
        img1_path.unlink(missing_ok=True)

    # cleaned reference: instrument-valid slots on the first-layer track, day medians
    series = json.loads(SERIES.read_text())
    by_day = {}
    for day in sorted({f["day"] for f in series["frames"]}):
        d = [f for f in series["frames"] if f["day"] == day
             and isinstance(f.get("du_med_px"), (int, float)) and f.get("track") is not None]
        if len(d) < 5:
            continue
        try:
            samples = sorted(parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")),
                             key=lambda s: s.time)
        except FileNotFoundError:
            continue
        slots, _ = track_day(samples, physical_gate())
        h_valid = np.array([np.nan if s["h1"] is None else s["h1"] for s in slots], float)
        valid_frac = float(np.isfinite(h_valid).mean())
        by_day[day] = {"frames": len(d),
                       "du_median": float(np.median([f["du_med_px"] for f in d])),
                       "href_median": float(np.median([f["h_ref"] for f in d if f.get("h_ref") is not None])),
                       "valid_slot_fraction": round(valid_frac, 3),
                       "near_zero_fraction": round(float(np.mean([abs(f["du_med_px"]) < NEAR_ZERO_PX for f in d])), 3)}
    days = sorted(by_day)
    rho, n = spearman([by_day[d]["du_median"] for d in days],
                      [by_day[d]["href_median"] for d in days])
    rho_mix, _ = spearman([by_day[d]["near_zero_fraction"] for d in days],
                          [by_day[d]["du_median"] for d in days])
    report["cleaned_reference"] = {"days": len(days), "rho": round(rho, 3), "n": n,
                                   "previous_rho": 0.932,
                                   "per_day": {d: {k: round(v, 3) if isinstance(v, float) else v
                                                   for k, v in by_day[d].items()} for d in days}}
    report["mixture"] = {"near_zero_px": NEAR_ZERO_PX,
                         "rho_near_zero_fraction_vs_du_median": round(rho_mix, 3),
                         "median_near_zero_fraction": round(float(np.median([by_day[d]["near_zero_fraction"] for d in days])), 3)}
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    for H0, v in report["injection"].items():
        print(f"H0={H0:>5} m: du after path {v.get('du_median_after_path')} px, model "
              f"{v.get('du_median_model')} px, sign {v.get('sign_matches')}, "
              f"H recovered {v.get('H_from_data_path_m')} m (err {v.get('H_error_m')} m, "
              f"{v.get('H_error_pct')} %), status {v.get('fit_status')}")
    print("cleaned reference rho", report["cleaned_reference"]["rho"], "(was 0.932), days", len(days))
    print("mixture:", report["mixture"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
