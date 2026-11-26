# PURPOSE: Is the 2025-05-22 calibration matrix suitable for these sessions, and can its drift explain the
#          inversion, the radial term and the sector spread? Three things are measured. (1) The matrix's own
#          residual against the exact fisheye mapping over the mask, which is the disparity field it invents
#          even for a plane at infinity, with its radial profile and azimuth structure. (2) The sun disc in
#          both cameras per day, which gives a per-day translation offset of the matrix. (3) The height error
#          that offset produces, and whether applying it changes the sign of the reference relation.
# INPUTS: frame cache (8 days, both cameras), the frozen calibration, the cleaned series.
# OUTPUTS: experiments/v2/calibration_matrix.json (deterministic), tables on stdout.
# KEYWORDS: calibration_matrix, infinity_field, sun_disc, drift, height_error
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FRAMES = Path.home() / ".cache" / "cbh" / "multiday"
OUT = REPO / "experiments" / "v2" / "calibration_matrix.json"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
CLOUDY = REPO / "experiments" / "v2" / "cloudy_series.json"
F_PX = 654.0
B_M = 45.0
R_MAX = 300.0
N_SEC = 8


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


def sun_centre(img):
    """Centroid of the brightest large blob, or None. The sun is the only saturated object in the sky."""
    if img is None:
        return None
    import cv2
    thr = float(np.percentile(img, 99.7))
    if thr < 200:
        return None
    mask = (img >= max(thr, 240)).astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    k = int(np.argmax(areas)) + 1
    if areas[k - 1] < 30:
        return None
    return float(cents[k][0]), float(cents[k][1])


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load
    from cbh.geometry.fit import fit_height

    params = load(CALIB)
    c1, c2 = params.c1, params.c2
    M = params.matrix()
    report = {"declared": {"f_px": F_PX, "baseline_m": B_M, "r_max_px": R_MAX, "sectors": N_SEC},
              "sources": {"matrix": "archive/v1/configs/calib/2025-05-22_affine_old.json, rotation 89.919 deg, translation (1972.74, 3.67)",
                          "applies_to_sessions": ["2025-05-22", "2025-05-23"],
                          "calibrated_on_verified": False,
                          "documented_drift": "up to 30 px, about 900 m of height error (calibration-status.md section 12)"}}

    # (1) the matrix versus the exact fisheye mapping over the mask
    h, w = 1920, 1920
    yy, xx = np.mgrid[0:h:8, 0:w:8]
    q1 = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(float)
    r = np.hypot(q1[:, 0] - c1[0], q1[:, 1] - c1[1])
    keep = r <= R_MAX
    q1 = q1[keep]
    # a very distant plane: direction from camera 1 through its pixel
    from cbh.geometry.model import world_point, project_camera2, camera1_to_warped
    q1w = camera1_to_warped(q1, params)
    P = world_point(q1w[:, 0], q1w[:, 1], 1e7, params)
    q2 = project_camera2(P, params)
    mq1 = np.stack([M[0, 0] * q1[:, 0] + M[0, 1] * q1[:, 1] + M[0, 2],
                    M[1, 0] * q1[:, 0] + M[1, 1] * q1[:, 1] + M[1, 2]], axis=1)
    du_inf = mq1[:, 0] - q2[:, 0]
    dv_inf = mq1[:, 1] - q2[:, 1]
    rr = np.hypot(q1w[:, 0] - c2[0], q1w[:, 1] - c2[1])
    phi = (np.degrees(np.arctan2(q1w[:, 1] - c2[1], q1w[:, 0] - c2[0])) + 360.0) % 360.0
    rings = {}
    for lo, hi in ((0, 100), (100, 200), (200, 300)):
        m = (rr >= lo) & (rr < hi)
        if m.any():
            rings[f"{lo}-{hi}"] = {"du_median_px": round(float(np.median(du_inf[m])), 2),
                                   "dv_median_px": round(float(np.median(dv_inf[m])), 2)}
    sect = {}
    for k in range(N_SEC):
        lo, hi = k * 360.0 / N_SEC, (k + 1) * 360.0 / N_SEC
        m = (phi >= lo) & (phi < hi)
        if m.any():
            sect[str(k)] = round(float(np.median(du_inf[m])), 2)
    # what height would that field correspond to, fitted with the pipeline's own model
    fit = fit_height(q1w[:, 0], q1w[:, 1], q2[:, 0] - mq1[:, 0], np.ones(len(q1)), params, min_matches=100)
    report["infinity_field"] = {"pixels": int(len(q1)),
                                "du_median_px": round(float(np.median(du_inf)), 2),
                                "du_spread_px": round(float(np.percentile(du_inf, 95) - np.percentile(du_inf, 5)), 2),
                                "rings": rings, "sectors": sect,
                                "equivalent_height_m": None if fit.get("status") != "ok" else round(fit["H_m"], 0),
                                "rms_px": None if fit.get("status") != "ok" else round(fit["rms_px"], 3)}

    # (2) the sun disc per day in both cameras
    days = sorted(p.name for p in FRAMES.glob("*") if p.is_dir())
    sun = {}
    for day in days:
        f1 = sorted((FRAMES / day).glob("*devID1.jpg"))
        f2 = sorted((FRAMES / day).glob("*devID2.jpg"))
        if not f1 or not f2:
            continue
        pts = []
        for i in range(0, min(len(f1), len(f2)), max(1, min(len(f1), len(f2)) // 6)):
            a = cv2.imread(str(f1[i]), cv2.IMREAD_GRAYSCALE)
            b = cv2.imread(str(f2[i]), cv2.IMREAD_GRAYSCALE)
            s1 = sun_centre(a); s2 = sun_centre(b)
            if s1 and s2:
                pts.append((s1, s2))
        if not pts:
            sun[day] = {"sun_found": 0}
            continue
        # the matrix maps camera 1 to camera 2's frame; the residual tells the offset of that day
        d = []
        for (x1, y1), (x2, y2) in pts:
            mx = M[0, 0] * x1 + M[0, 1] * y1 + M[0, 2]
            my = M[1, 0] * x1 + M[1, 1] * y1 + M[1, 2]
            d.append((x2 - mx, y2 - my))
        d = np.array(d, float)
        sun[day] = {"sun_found": len(pts),
                    "offset_px": [round(float(np.median(d[:, 0])), 1), round(float(np.median(d[:, 1])), 1)],
                    "offset_magnitude_px": round(float(np.hypot(np.median(d[:, 0]), np.median(d[:, 1]))), 1),
                    "spread_px": round(float(np.std(np.hypot(d[:, 0], d[:, 1]))), 1)}
    report["sun_offset"] = sun
    offs = {d: v["offset_magnitude_px"] for d, v in sun.items() if v.get("offset_magnitude_px") is not None}
    if offs:
        vals = np.array(list(offs.values()), float)
        report["sun_offset_summary"] = {"days": int(len(vals)),
                                        "median_px": round(float(np.median(vals)), 1),
                                        "max_px": round(float(vals.max()), 1),
                                        "min_px": round(float(vals.min()), 1),
                                        "spread_px": round(float(vals.max() - vals.min()), 1)}

    # (3) what a shift of N pixels does to the height, and whether it changes the sign
    dH_du = {h_: round(-h_ * h_ / (F_PX * B_M), 1) for h_ in (1000.0, 1500.0, 2500.0)}
    report["height_sensitivity_m_per_px"] = dH_du
    for shift in (1.0, 5.0, 10.0, 30.0):
        report.setdefault("height_error_for_shift_m", {})[str(int(shift))] = {
            str(int(h_)): round(shift * abs(dH_du[h_]), 0) for h_ in dH_du}
    # sign of the reference relation with the per-day sun offset removed from the day medians
    series = json.loads(SERIES.read_text())
    cloudy = json.loads(CLOUDY.read_text())
    by_day = {}
    for day in cloudy["counts"]:
        rows = [f for f in series["frames"]
                if f["day"] == day and isinstance(f.get("H_m"), (int, float))
                and 300.0 <= f["H_m"] <= 10000.0 and f.get("h_ref") is not None
                and isinstance(f.get("du_med_px"), (int, float))]
        if len(rows) < 5:
            continue
        du = np.array([f["du_med_px"] for f in rows])
        href = float(np.median([f["h_ref"] for f in rows]))
        by_day[day] = {"du_median": float(np.median(du)), "href": href}
    if len(by_day) >= 5:
        days_sorted = sorted(by_day)
        before = spearman([by_day[d]["du_median"] for d in days_sorted],
                          [by_day[d]["href"] for d in days_sorted])
        shifted = []
        for d in days_sorted:
            s = sun.get(d, {}).get("offset_px")
            corr = 0.0 if (s is None or d == "2025-05-22") else s[0]
            shifted.append(by_day[d]["du_median"] - corr)
        after = spearman(shifted, [by_day[d]["href"] for d in days_sorted])
        report["sign_with_sun_offset"] = {"days": len(days_sorted),
                                          "rho_before": before, "rho_after": after}
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print("infinity field:", json.dumps(report["infinity_field"], indent=1)[:900])
    print("sun:", json.dumps(sun, indent=1)[:900])
    print("summary:", report.get("sun_offset_summary"))
    print("sensitivity m/px:", dH_du, "errors:", report.get("height_error_for_shift_m"))
    print("sign:", report.get("sign_with_sun_offset"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
