# PURPOSE: Isolate the calibration drift from the sun's own motion. The matrix maps camera 1 onto camera 2 for
#          the SAME instant, so the sun's motion cancels in the residual q2 - M(q1); what does not cancel is
#          the affine approximation error, which grows away from the centre. This script therefore collects
#          many sun pairs per day, fits the residual field with a smooth affine model, and reports both the
#          constant part (the drift at the reference point) and the residual scatter (the lens nonlinearity).
#          The drift is then applied to the day medians to see whether the sign of the reference relation flips.
# INPUTS: frame cache (both cameras, 8 days), the frozen calibration, the cleaned series.
# OUTPUTS: experiments/v2/sun_drift.json (deterministic), tables on stdout.
# KEYWORDS: sun_disc, drift, affine_residual, sign, calibration
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FRAMES = Path.home() / ".cache" / "cbh" / "multiday"
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
OUT = REPO / "experiments" / "v2" / "sun_drift.json"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
CLOUDY = REPO / "experiments" / "v2" / "cloudy_series.json"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
F_PX, B_M = 654.0, 45.0
MSK_S = 3 * 3600.0


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 5:
        return None
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return round(float((ra * rb).sum() / den), 3) if den else None


def sun_centre(img, min_area=60, max_area=60000):
    import cv2
    if img is None:
        return None
    if float(np.percentile(img, 99.9)) < 235:
        return None
    mask = (img >= 245).astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    k = int(np.argmax(areas)) + 1
    a = int(areas[k - 1])
    if a < min_area or a > max_area:
        return None
    wgt, hgt = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
    if wgt > 400 or hgt > 400:
        return None
    return float(cents[k][0]), float(cents[k][1]), a


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load

    params = load(CALIB)
    M = params.matrix()
    report = {"declared": {"sun_threshold": 245, "min_area": 60, "max_area": 60000,
                           "model": "residual q2 - M(q1) fitted by an affine in q1 per day; the constant "
                                    "term is the drift at the reference point (image centre)"},
              "days": {}}
    for day in sorted(p.name for p in FRAMES.glob("*") if p.is_dir()):
        f1 = sorted((FRAMES / day).glob("*devID1.jpg"))
        f2 = sorted((FRAMES / day).glob("*devID2.jpg"))
        n = min(len(f1), len(f2))
        pts = []
        for i in range(n):
            a = cv2.imread(str(f1[i]), cv2.IMREAD_GRAYSCALE)
            b = cv2.imread(str(f2[i]), cv2.IMREAD_GRAYSCALE)
            s1 = sun_centre(a); s2 = sun_centre(b)
            if s1 is None or s2 is None:
                continue
            pts.append((s1[0], s1[1], s2[0], s2[1], s1[2], s2[2]))
        if len(pts) < 5:
            report["days"][day] = {"pairs": len(pts)}
            continue
        P = np.array(pts, float)
        q1 = P[:, :2]
        resid = np.stack([P[:, 2] - (M[0, 0] * q1[:, 0] + M[0, 1] * q1[:, 1] + M[0, 2]),
                          P[:, 3] - (M[1, 0] * q1[:, 0] + M[1, 1] * q1[:, 1] + M[1, 2])], axis=1)
        # affine fit of the residual field, then its value at the reference point (the camera centre)
        X = np.column_stack([np.ones(len(q1)), q1[:, 0] - params.c1[0], q1[:, 1] - params.c1[1]])
        sol, *_ = np.linalg.lstsq(X, resid, rcond=None)      # 3 x 2
        b_day = sol[0]                                        # residual at the centre
        fitted = X @ sol
        scatter = float(np.median(np.hypot(*(resid - fitted).T)))
        spread = float(np.median(np.hypot(*(resid - resid.mean(axis=0)).T)))
        # bootstrap the drift at the centre to see whether the day-to-day spread is above the noise
        rng = np.random.default_rng(20261124)
        boots = []
        for _ in range(200):
            k = rng.integers(0, len(q1), len(q1))
            Xb = X[k]; rb = resid[k]
            solb, *_ = np.linalg.lstsq(Xb, rb, rcond=None)
            boots.append(float(np.hypot(*solb[0])))
        boots = np.array(boots)
        report["days"][day] = {"pairs": int(len(P)),
                               "drift_bootstrap_p05_px": round(float(np.percentile(boots, 5)), 1),
                               "drift_bootstrap_p95_px": round(float(np.percentile(boots, 95)), 1),
                               "drift_at_centre_px": [round(float(b_day[0]), 1), round(float(b_day[1]), 1)],
                               "drift_at_centre_magnitude_px": round(float(np.hypot(*b_day)), 1),
                               "residual_scatter_after_fit_px": round(scatter, 1),
                               "residual_spread_before_fit_px": round(spread, 1),
                               "sun_path_px": round(float(np.hypot(*(q1.max(axis=0) - q1.min(axis=0)))), 0)}
    mags = {d: v["drift_at_centre_magnitude_px"] for d, v in report["days"].items()
            if "drift_at_centre_magnitude_px" in v}
    if mags:
        vals = np.array(list(mags.values()), float)
        report["drift_summary"] = {"days": int(len(vals)), "median_px": round(float(np.median(vals)), 1),
                                   "min_px": round(float(vals.min()), 1), "max_px": round(float(vals.max()), 1),
                                   "spread_px": round(float(vals.max() - vals.min()), 1)}

    # height error for a shift, at the heights that matter
    report["height_error_m"] = {str(int(h)): {str(int(s)): round(abs(-h * h / (F_PX * B_M)) * s, 0)
                                              for s in (1, 5, 10, 30)}
                                for h in (1000.0, 1500.0, 2500.0)}
    # does the per-day drift change the sign of the reference relation?
    series = json.loads(SERIES.read_text())
    cloudy = json.loads(CLOUDY.read_text())
    by_day = {}
    for day in cloudy["counts"]:
        rows = [f for f in series["frames"]
                if f["day"] == day and isinstance(f.get("H_m"), (int, float)) and 300.0 <= f["H_m"] <= 10000.0
                and f.get("h_ref") is not None and isinstance(f.get("du_med_px"), (int, float))]
        if len(rows) >= 5:
            by_day[day] = {"du": float(np.median([f["du_med_px"] for f in rows])),
                           "href": float(np.median([f["h_ref"] for f in rows]))}
    if len(by_day) >= 5:
        ds = sorted(by_day)
        before = spearman([by_day[d]["du"] for d in ds], [by_day[d]["href"] for d in ds])
        shifted = [by_day[d]["du"] - report["days"].get(d, {}).get("drift_at_centre_px", [0.0, 0.0])[0]
                   for d in ds]
        after = spearman(shifted, [by_day[d]["href"] for d in ds])
        report["sign_with_drift"] = {"days": len(ds), "rho_before": before, "rho_after": after,
                                     "days_with_drift": [d for d in ds if "drift_at_centre_px" in report["days"].get(d, {})]}
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    for d, v in report["days"].items():
        print(d, v)
    print("drift summary:", report.get("drift_summary"))
    print("height error:", json.dumps(report["height_error_m"]))
    print("sign:", report.get("sign_with_drift"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
