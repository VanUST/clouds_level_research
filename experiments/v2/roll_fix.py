
# PURPOSE: Two inconsistencies found by the closed-formula check, fixed and measured. (1) The
#          model rotated camera 2's sensor by exactly 90 deg while the calibration affine says
#          89.919; the rotation now comes from the affine. (2) concept_gates' h_stereo came from
#          the closed formula B/tan((|du|-1.36)/f); it is now the pipeline's own fit on the same
#          matches. This script recomputes the metrics that depend on the roll, on the same v2
#          frames the recorded numbers came from: per-day heights, the ring spread (the 1 132 m
#          number), the sector spread, and the field error of the first-order formula.
# INPUTS: the v2 LoFTR dumps (8 multiday days, the differential_focal selection), the calibration
#         registry, experiments/v2/concept_gates.json for the h_stereo before/after record.
# OUTPUTS: experiments/v2/roll_fix.json (deterministic), tables on stdout.
# KEYWORDS: roll, affine, sensor_frame, closed_formula, h_stereo, radial_spread, sector_spread
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "v2"))

import closed_formula as cf  # noqa: E402 - the sibling script, after the sys.path line above

OUT = REPO / "experiments" / "v2" / "roll_fix.json"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
GATES = REPO / "experiments" / "v2" / "concept_gates.json"
SECTORS = 8


def du_before(u, v, H, params):
    """The model as it stood before the fix, without a second copy of the projection: rotating
    the world point by -(angle_old - angle_new) about camera 2's centre makes the current
    project_camera2 (angle = affine) reproduce the old one (angle = pi/2)."""
    from cbh.geometry.model import project_camera2, world_point
    M = params.matrix()
    ang_new = math.atan2(M[1, 0], M[0, 0]) + math.radians(params.roll_deg)
    delta = ang_new - math.pi / 2.0
    O2 = np.array([0.0, -params.b_m, 0.0])
    R = np.array([[math.cos(delta), -math.sin(delta), 0.0],
                  [math.sin(delta), math.cos(delta), 0.0], [0.0, 0.0, 1.0]])
    P = world_point(u, v, H, params)
    Pold = (P - O2) @ R.T + O2
    return np.asarray(u, float) - project_camera2(Pold, params)[:, 0]


def ring_and_sector(u, v, du, params, predict):
    """Ring and sector heights of one frame, through one forward model."""
    c2 = params.c2
    r = np.hypot(u - c2[0], v - c2[1])
    phi = (np.degrees(np.arctan2(v - c2[1], u - c2[0])) + 360.0) % 360.0
    rings, sectors = [], []
    for lo, hi in cf.RINGS:
        m = (r >= lo) & (r < hi)
        if m.sum() >= 50:
            h = cf.fit_from(u[m], v[m], du[m], params, None, predict=lambda a, b, H: predict(a, b, H))
            rings.append(float(h))
    for k in range(SECTORS):
        lo, hi = k * 360.0 / SECTORS, (k + 1) * 360.0 / SECTORS
        m = (phi >= lo) & (phi < hi)
        if m.sum() >= 50:
            h = cf.fit_from(u[m], v[m], du[m], params, None, predict=lambda a, b, H: predict(a, b, H))
            sectors.append(float(h))
    return rings, sectors


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.params import load
    from cbh.geometry.fit import fit_height
    from cbh.geometry.model import du_model

    params = load(CALIB)
    M = params.matrix()
    ang_new = math.atan2(M[1, 0], M[0, 0])
    ang_old = math.pi / 2.0
    report = {"declared": {
        "angle_before_deg": round(math.degrees(ang_old), 6),
        "angle_after_deg": round(math.degrees(ang_new), 6),
        "delta_deg": round(math.degrees(ang_new - ang_old), 6),
        "delta_px_at_mask_edge": round(cf.R_MASK * abs(ang_new - ang_old), 3),
        "delta_px_at_crop_corner": round(cf.R_CORNER * abs(ang_new - ang_old), 3),
        "roll_source": "atan2(affine[1,0], affine[0,0]) of archive/v1/configs/calib/"
                       "2025-05-22_affine_old.json (matrix_2x3), plus roll_deg",
        "calib_rotation_deg_recorded": 89.919,
        "calib_rotation_deg_from_matrix": round(math.degrees(ang_new), 4),
    }}

    # ---- 1) the field: what the round rotation cost, and what the first-order formula now does
    field = []
    for radius in (100.0, 300.0, 452.0):
        theta, phi, phi_b, u, v = cf.grid(radius, params)
        for H in (cf.H_M,):
            new = cf.du_exact(theta, phi, params, H)
            old = du_before(u, v, H, params)
            fo = cf.du_first_order(theta, phi_b, params, H)
            field.append({"r_px": radius, "H_m": H,
                          "du_old_median_px": round(float(np.median(old)), 3),
                          "du_new_median_px": round(float(np.median(new)), 3),
                          "max_abs_old_minus_new_px": round(float(np.max(np.abs(old - new))), 3),
                          "first_order_max_abs_px": round(float(np.max(np.abs(fo - new))), 3),
                          "first_order_max_rel": round(float(np.max(np.abs(fo - new)
                                                                     / np.maximum(np.abs(new), 1e-9))), 4),
                          "closed_ring_bias_pct": round(100.0 * (1.0 / float(np.median(new
                              / (params.f_px * params.b_m / H))) - 1.0), 1)})
    report["field"] = field

    # ---- 2) the frames: heights and spreads before/after
    days = sorted({p.name.split("_")[0] for p in cf.V2.glob("*_kornia_loftr.npz")
                   if (cf.FRAMES / p.name.split("_")[0]).is_dir()})
    frames_by_day = cf.select_frames(days)
    per_day, frames = {}, []
    spread = {"ring_old": [], "ring_new": [], "sector_old": [], "sector_new": []}
    for day, fl in frames_by_day.items():
        hs_old, hs_new, deltas, used = [], [], [], 0
        for (i, u1, v1, du) in fl:
            fit = fit_height(u1, v1, du, np.ones(len(du)), params, min_matches=50)
            if fit.get("status") != "ok" or not (300.0 <= fit["H_m"] <= 10000.0):
                continue
            used += 1
            h_new = float(fit["H_m"])
            h_old = cf.fit_from(u1, v1, du, params, None,
                                predict=lambda a, b, H: du_before(a, b, H, params))
            hs_old.append(h_old)
            hs_new.append(h_new)
            deltas.append(h_new - h_old)
            ro, so = ring_and_sector(u1, v1, du, params, lambda a, b, H: du_before(a, b, H, params))
            rn, sn = ring_and_sector(u1, v1, du, params, lambda a, b, H: du_model(a, b, H, params))
            if len(ro) > 1:
                spread["ring_old"].append(max(ro) - min(ro))
            if len(rn) > 1:
                spread["ring_new"].append(max(rn) - min(rn))
            if len(so) > 1:
                spread["sector_old"].append(max(so) - min(so))
            if len(sn) > 1:
                spread["sector_new"].append(max(sn) - min(sn))
            frames.append({"day": day, "i": i, "n": int(len(du)),
                           "H_old": round(h_old, 1), "H_new": round(h_new, 1),
                           "dH": round(h_new - h_old, 1),
                           "rings_old": [round(x, 1) for x in ro], "rings_new": [round(x, 1) for x in rn]})
        if hs_new:
            per_day[day] = {"frames": used,
                            "H_old_median_m": round(float(np.median(hs_old)), 1),
                            "H_new_median_m": round(float(np.median(hs_new)), 1),
                            "dH_median_m": round(float(np.median(deltas)), 1),
                            "dH_median_pct": round(100.0 * float(np.median(np.array(hs_new)
                                                                          / np.array(hs_old) - 1.0)), 2),
                            "dH_min_m": round(float(np.min(deltas)), 1),
                            "dH_max_m": round(float(np.max(deltas)), 1)}
    all_old = np.array([f["H_old"] for f in frames])
    all_new = np.array([f["H_new"] for f in frames])
    all_d = all_new - all_old
    report["frames"] = {"days": days, "used": len(frames), "per_day": per_day,
                        "max_abs_dH_m": round(float(np.max(np.abs(all_d))), 1),
                        "median_abs_dH_m": round(float(np.median(np.abs(all_d))), 1),
                        "median_H_old_m": round(float(np.median(all_old)), 1),
                        "median_H_new_m": round(float(np.median(all_new)), 1),
                        "median_ratio_new_over_old": round(float(np.median(all_new / all_old)), 4),
                        "between_day_spread_m": round(float(np.max([v["H_new_median_m"] for v in per_day.values()])
                                                           - np.min([v["H_new_median_m"] for v in per_day.values()])), 0),
                        "table": frames}
    report["spreads"] = {
        "ring_m_old": round(float(np.median(spread["ring_old"])), 1) if spread["ring_old"] else None,
        "ring_m_new": round(float(np.median(spread["ring_new"])), 1) if spread["ring_new"] else None,
        "ring_frames": len(spread["ring_new"]),
        "sector_m_old": round(float(np.median(spread["sector_old"])), 1) if spread["sector_old"] else None,
        "sector_m_new": round(float(np.median(spread["sector_new"])), 1) if spread["sector_new"] else None,
        "sector_frames": len(spread["sector_new"]),
        "ring_delta_m": (round(float(np.median(spread["ring_new"])) - float(np.median(spread["ring_old"])), 1)
                         if spread["ring_old"] and spread["ring_new"] else None),
        "sector_delta_m": (round(float(np.median(spread["sector_new"])) - float(np.median(spread["sector_old"])), 1)
                           if spread["sector_old"] and spread["sector_new"] else None),
    }

    # ---- 3) h_stereo: the record concept_gates.json now carries
    if GATES.is_file():
        g = json.loads(GATES.read_text())
        report["h_stereo"] = g.get("h_stereo")
        report["gates"] = {t: {m: {k: v.get(k) for k in ("slope_m_per_log_match", "slope_se", "ci95",
                                                         "residual_median_m", "rho_real",
                                                         "ratio_real_to_p95", "verdict", "n")}
                               for m, v in g["tests"][t].items()} for t in ("A_M11", "B_M12")}
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")

    d = report["declared"]
    print(f"roll: {d['angle_before_deg']:.4f} -> {d['angle_after_deg']:.4f} deg "
          f"(delta {d['delta_deg']:+.4f} deg = {d['delta_px_at_mask_edge']:.2f} px at r=300, "
          f"{d['delta_px_at_crop_corner']:.2f} px at r=452)")
    print("field (H = 3000 m):")
    for f in field:
        print(f"  r={f['r_px']:5.0f} du_old={f['du_old_median_px']:7.3f} du_new={f['du_new_median_px']:7.3f} "
              f"max|old-new|={f['max_abs_old_minus_new_px']:6.3f} px  first-order now "
              f"{f['first_order_max_abs_px']:.3f} px ({100 * f['first_order_max_rel']:.2f} %)  "
              f"closed bias {f['closed_ring_bias_pct']:+.1f} %")
    print("frames:", {k: report["frames"][k] for k in ("used", "median_H_old_m", "median_H_new_m",
                                                      "median_abs_dH_m", "max_abs_dH_m",
                                                      "median_ratio_new_over_old")})
    for day, v in per_day.items():
        print(f"  {day}  frames {v['frames']:3d}  H {v['H_old_median_m']:8.1f} -> {v['H_new_median_m']:8.1f} m "
              f"({v['dH_median_m']:+7.1f} m, {v['dH_median_pct']:+.2f} %)")
    print("spreads:", report["spreads"])
    if report.get("h_stereo"):
        print("h_stereo:", report["h_stereo"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
