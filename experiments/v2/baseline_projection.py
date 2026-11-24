# PURPOSE: Explain the 1.7-2x overshoot of the temporal method with geometry instead of fitting. Measure the
#          2D frame shift between consecutive frames of camera 1, get the baseline direction from the
#          calibration (by projecting the baseline's world direction), take the effective baseline as the
#          projection of 45 m on the motion direction, and convert pixels/s to radians/s with the LOCAL
#          fisheye scale dr/dtheta at the observed radius instead of a constant 654 px/rad.
# INPUTS: /tmp/temporal_frames (10 s pairs, two days), the calibration, the previous temporal results.
# OUTPUTS: experiments/v2/baseline_projection.json (deterministic), tables on stdout.
# KEYWORDS: baseline_projection, local_scale, fisheye, temporal_baseline, geometry
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "baseline_projection.json"
WORK = Path("/tmp/temporal_frames")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
TB = REPO / "experiments" / "v2" / "temporal_baseline.json"
BASELINE_M = 45.0
DAYS = ("2025-05-15", "2025-05-31")


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load
    from cbh.geometry.model import project_camera2, world_point

    params = load(CALIB)
    c1, c2 = params.c1, params.c2
    tb = json.loads(TB.read_text())
    report = {"declared": {"baseline_m": BASELINE_M}, "days": {}}

    # baseline direction in camera-2's image: project two points far along the baseline direction
    # (camera 2 sits at -B along the world y axis, so the direction is +y)
    far = 50000.0
    p_a = project_camera2(np.array([[0.0, 0.0, far], [0.0, 0.0, far - 1.0]]), params)
    report["baseline_direction_camera2_deg"] = round(float(np.degrees(np.arctan2(
        p_a[0, 1] - c2[1], p_a[0, 0] - c2[0])) % 360.0), 2)

    for day in DAYS:
        d = WORK / day
        files = sorted(d.glob("*devID1.jpg"))
        if len(files) < 30:
            report["days"][day] = {"error": "no frames"}
            continue
        prev = None
        dxy = []
        for f in files:
            img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            crop = img[int(c1[1]) - 256:int(c1[1]) + 256, int(c1[0]) - 256:int(c1[0]) + 256]
            if crop.shape != (512, 512):
                continue
            if prev is not None:
                win = cv2.createHanningWindow((512, 512), cv2.CV_32F)
                (dx, dy), resp = cv2.phaseCorrelate(np.float32(prev), np.float32(crop), win)
                dxy.append([dx, dy])
            prev = crop.copy()
        dxy = np.array(dxy, float)
        if len(dxy) < 10:
            report["days"][day] = {"error": "too few pairs"}
            continue
        med = np.median(dxy, axis=0)
        speed_px_s = float(np.hypot(med[0], med[1])) / 10.0
        motion_deg = float(np.degrees(np.arctan2(med[1], med[0])) % 360.0)
        base_deg = report["baseline_direction_camera2_deg"]
        diff = abs(((motion_deg - base_deg + 180.0) % 360.0) - 180.0)
        cos_a = abs(math.cos(math.radians(diff)))
        base_eff = BASELINE_M * cos_a
        # local scale: radius of the observed shift measured from the camera centre
        radius_px = float(np.hypot(c1[0] - c1[0], c1[1] - c1[1]))  # centre crop, so radius ~0
        # instead derive dr/dtheta numerically from the model along the motion direction
        theta_axis = np.radians(np.linspace(0.0, 20.0, 401))
        dirx, diry = np.cos(np.radians(motion_deg)), np.sin(np.radians(motion_deg))
        r_of_theta = []
        for th in theta_axis:
            P = np.array([[math.sin(th) * dirx, math.sin(th) * diry, math.cos(th)]])
            # project a direction (point at infinity) through camera 2's model
            q = project_camera2(P * 1e6, params)
            r_of_theta.append(float(np.hypot(q[0, 0] - c2[0], q[0, 1] - c2[1])))
        r_of_theta = np.array(r_of_theta)
        # dr/dtheta at small angles (the measurement lives near the centre)
        dr_dtheta = float(np.gradient(r_of_theta, theta_axis)[np.searchsorted(theta_axis, 0.02)])
        omega_local = (speed_px_s / dr_dtheta) if dr_dtheta else None
        dt_s = tb["days"][day]["best_lag_s"]
        H_eff = base_eff / (omega_local * dt_s) if omega_local else None
        H_naive = tb["days"][day]["H_from_temporal_m"]
        report["days"][day] = {
            "shift_px_s": [round(float(med[0]) / 10.0, 3), round(float(med[1]) / 10.0, 3)],
            "speed_px_s": round(speed_px_s, 3),
            "motion_deg": round(motion_deg, 1),
            "baseline_deg": base_deg,
            "angle_between_deg": round(diff, 1),
            "cos_angle": round(cos_a, 3),
            "baseline_effective_m": round(base_eff, 1),
            "baseline_implied_by_height_m": round(abs(BASELINE_M * (tb["days"][day]["h_ref_median_m"] /
                                                                   H_naive)), 1) if H_naive else None,
            "dr_dtheta_px_per_rad": round(dr_dtheta, 1),
            "omega_local_rad_s": round(omega_local, 6) if omega_local else None,
            "lag_s": dt_s,
            "H_geometry_m": round(H_eff, 0) if H_eff else None,
            "H_naive_m": H_naive,
            "h_ref_median_m": tb["days"][day]["h_ref_median_m"],
            "ratio_geometry": round(H_eff / tb["days"][day]["h_ref_median_m"], 2) if H_eff and tb["days"][day]["h_ref_median_m"] else None}
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps(report, indent=1)[:2600])
    return 0


if __name__ == "__main__":
    sys.exit(main())
