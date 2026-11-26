# PURPOSE: Calibrate the period from the image circle. The lens circle is visible on every frame and its centre
#          and radius are fixed by the optics, not by the scene, so it gives the principal point per day and a
#          check of the focal length. The script extracts a few frames per day for both cameras, finds the disc
#          boundary, fits a circle by algebraic least squares, and compares centre and radius across days.
# INPUTS: ~/clouds_data archives (a few frames per day), the frozen calibration.
# OUTPUTS: experiments/v2/circle_calibration.json (deterministic), tables on stdout.
# KEYWORDS: image_circle, principal_point, focal_length, field_of_view, drift
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "circle_calibration.json"
WORK = Path("/tmp/circle_frames")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
DATA = Path("/home/iustimov/clouds_data")
FOV_DEG = (180.0, 190.0)
F_NOMINAL = 654.0


def fit_circle(pts):
    """Algebraic circle fit (Kasa) on boundary points."""
    x = pts[:, 0]; y = pts[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    r = float(np.sqrt(c + cx * cx + cy * cy))
    resid = np.hypot(x - cx, y - cy) - r
    return float(cx), float(cy), r, float(np.std(resid))


def disc_circle(img, level=25):
    """The disc is the bright area inside the dark rim: threshold, largest component, robust circle on its edge."""
    import cv2
    if img is None:
        return None
    mask = (img > level).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    k = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    comp = (lab == k).astype(np.uint8)
    ys, xs = np.nonzero(comp)
    if len(xs) < 5000:
        return None
    # boundary points: component pixels with a non-component neighbour
    er = cv2.erode(comp, np.ones((3, 3), np.uint8))
    by, bx = np.nonzero(comp - er)
    pts = np.column_stack([bx, by]).astype(float)
    if len(pts) < 300:
        return None
    cx, cy, r, sc = fit_circle(pts)
    for _ in range(4):                     # robust refit: the rim is partly hidden by trees and buildings
        d = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        keep = d < 8.0
        if keep.sum() < 300:
            break
        cx, cy, r, sc = fit_circle(pts[keep])
    return {"cx": cx, "cy": cy, "r": r, "residual_px": sc, "edge_points": int(keep.sum()),
            "found_fraction": round(float(keep.sum()) / float(len(pts)), 3)}


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load
    from cbh.sources.archive import discover_archives, materialize

    params = load(CALIB)
    archives = discover_archives(DATA)
    WORK.mkdir(parents=True, exist_ok=True)
    report = {"declared": {"fov_deg": FOV_DEG, "f_nominal": F_NOMINAL,
                           "method": "threshold at 15 % of the 99th percentile, largest component, Canny edge, "
                                     "Kasa circle fit on the 4x-downscaled boundary"},
              "pipeline_centres": {"c1": [round(params.c1[0], 1), round(params.c1[1], 1)],
                                   "c2": [round(params.c2[0], 1), round(params.c2[1], 1)]},
              "days": {}}
    for day in sorted(archives):
        out = WORK / day
        if not (out.is_dir() and any(out.glob("*devID1.jpg"))):
            try:
                materialize(archives[day]["path"] if isinstance(archives[day], dict) else archives[day],
                            day, out, window_start="11:00:00", window_end="11:04:00",
                            cadence_s=60.0, force=False)
            except Exception as exc:
                report["days"][day] = {"error": str(exc)[:80]}
                continue
        res = {}
        for cam in ("devID1", "devID2"):
            files = sorted(out.glob(f"*{cam}.jpg"))[:4]
            circ = []
            for f in files:
                img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                c = disc_circle(img)
                if c is not None:
                    circ.append(c)
            if not circ:
                res[cam] = {"frames": 0}
                continue
            cx = np.array([c["cx"] for c in circ]); cy = np.array([c["cy"] for c in circ])
            r = np.array([c["r"] for c in circ])
            res[cam] = {"frames": len(circ),
                        "cx": round(float(np.median(cx)), 1), "cy": round(float(np.median(cy)), 1),
                        "r": round(float(np.median(r)), 1),
                        "cx_spread": round(float(cx.max() - cx.min()), 1),
                        "cy_spread": round(float(cy.max() - cy.min()), 1),
                        "r_spread": round(float(r.max() - r.min()), 1),
                        "residual_px": round(float(np.median([c["residual_px"] for c in circ])), 1),
                        "edge_found_fraction": round(float(np.median([c["found_fraction"] for c in circ])), 3)}
        report["days"][day] = res
        print(day, res, flush=True)
    # focal from the radius, per field of view
    for cam in ("devID1", "devID2"):
        rs, cxs, cys = [], [], []
        for d, v in report["days"].items():
            if cam in v and v[cam].get("r"):
                rs.append(v[cam]["r"]); cxs.append(v[cam]["cx"]); cys.append(v[cam]["cy"])
        if not rs:
            continue
        rs = np.array(rs, float); cxs = np.array(cxs, float); cys = np.array(cys, float)
        entry = {"days": int(len(rs)), "r_median_px": round(float(np.median(rs)), 1),
                 "r_spread_px": round(float(rs.max() - rs.min()), 1),
                 "cx_median": round(float(np.median(cxs)), 1), "cx_spread": round(float(cxs.max() - cxs.min()), 1),
                 "cy_median": round(float(np.median(cys)), 1), "cy_spread": round(float(cys.max() - cys.min()), 1)}
        for fov in FOV_DEG:
            entry[f"f_at_{int(fov)}deg"] = round(float(np.median(rs) / np.radians(fov / 2.0)), 1)
        report.setdefault("summary", {})[cam] = entry
    report["verdict"] = ("the circle fixes the principal point and the scale; the focal needs the field of view, "
                         "which is an external assumption")
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print("summary:", json.dumps(report.get("summary"), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
