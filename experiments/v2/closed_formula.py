
# PURPOSE: Decide whether the closed-form height H = f B / du, which holds for a point camera at
#          the zenith, may stand in for the full fisheye projection over the v2 mask. Three parts:
#          (1) the exact disparity of a plane at height H for the equiangular rig, checked against
#          the pipeline's own cv2.fisheye model, and the first-order form in B/H next to it;
#          (2) a census of every place in src/ and experiments/ that turns a disparity into a
#          height: the full projection or the closed formula;
#          (3) the same frames through both: the ring heights, their radial spread and the frame
#          height, exact fit against the closed formula.
# INPUTS: the v2 LoFTR dumps (8 multiday days), the frame cache for the cloud flag (the same
#         selection rule as differential_focal.py), archive/v1/configs/calib.
# OUTPUTS: experiments/v2/closed_formula.json (deterministic), tables on stdout.
# KEYWORDS: closed_formula, fisheye, disparity, radial_profile, approximation, height
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
FRAMES = Path.home() / ".cache" / "cbh" / "multiday"
OUT = REPO / "experiments" / "v2" / "closed_formula.json"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"

H_M = 3000.0                 # the height the brief quotes the spread at
H_REF = 1500.0               # the height model-formalism.md section 2 computes sensitivities at
R_MASK = 300.0               # the v2 mask radius in dump pixels
R_CORNER = 452.0             # the old crop corner, r = 452 px (calibration-algorithms.md section 4.3)
RINGS = ((0.0, 100.0), (100.0, 200.0), (200.0, 300.0))
MAX_FRAMES = 20              # per day, as differential_focal.py
N_AZ = 72                    # azimuths per ring in the analytic grid
ZENITH_OFFSET = 1.36         # px, the du offset of the closed formula (concept_gates.py line 32)
PATCH = 2                    # the cloud flag: 5x5 texture patch, as differential_focal.py
SIGMA_MIN = 1.5
CLOUD_SHARE = 0.30


def theta_d(theta, a):
    """Equiangular projection with one cubic term: r_d / f = theta (1 + a theta^2)."""
    return theta * (1.0 + a * theta * theta)


def theta_of_r(r, f, a):
    """Invert the distortion: the ray angle theta of a pixel at radius r."""
    td = np.asarray(r, float) / f
    th = td.copy()
    for _ in range(60):
        th = th - (th * (1.0 + a * th * th) - td) / (1.0 + 3.0 * a * th * th)
    return th


def du_exact(theta, phi, params, H):
    """Exact disparity of the plane at height H, in dump pixels: the two rays, no expansion in B/H.

    theta, phi are the camera-1 ray: theta from its optical axis, phi the azimuth from the world
    x axis.  The world point is P = H (tan theta cos phi, tan theta sin phi, 1); camera 2 sits at
    (0, -B, 0) with its sensor mounted at pi/2, so its frame is (-y_w, x_w, z_w).  Camera 1's
    pixel is carried into the dump frame by the calibration affine, a rotation by R_aff; the
    small difference between R_aff and pi/2 is kept, not rounded away.
    """
    f, a, B = params.f_px, params.k[0], params.b_m
    theta = np.asarray(theta, float)
    phi = np.asarray(phi, float)
    t = np.tan(theta)
    Px, Py, Pz = H * t * np.cos(phi), H * t * np.sin(phi), np.full_like(theta, H)
    R = math.atan2(params.matrix()[1, 0], params.matrix()[0, 0])
    ang = R + math.radians(params.roll_deg)          # the affine's own rotation, not a rounded pi/2
    dx = math.cos(ang) * Px - math.sin(ang) * (Py + B)
    dy = math.sin(ang) * Px + math.cos(ang) * (Py + B)
    dz = Pz
    rho = np.hypot(dx, dy)
    th2 = np.arctan2(rho, dz)
    u2 = f * theta_d(th2, a) * dx / np.maximum(rho, 1e-12)
    u1 = f * theta_d(theta, a) * np.cos(phi + R)
    return u1 - u2


def du_first_order(theta, phi_b, params, H):
    """The same disparity to first order in B/H, phi_b measured from the baseline in the image.

    du = f (B/H) [ (1 + 3 a theta^2) cos^2(theta) cos^2(phi_b)
                   + (1 + a theta^2) (theta / tan(theta)) sin^2(phi_b) ]
    The first bracket is the radial pixel scale f along the baseline, the second the tangential
    scale f theta across it; at phi_b = 0 (along the baseline) the cos^2(theta) of the brief
    stands alone.
    """
    f, a, B = params.f_px, params.k[0], params.b_m
    theta = np.asarray(theta, float)
    phi_b = np.asarray(phi_b, float)
    tan_ratio = np.where(theta > 1e-9, theta / np.maximum(np.tan(theta), 1e-12), 1.0)
    return f * (B / H) * ((1.0 + 3.0 * a * theta * theta) * np.cos(theta) ** 2 * np.cos(phi_b) ** 2
                          + (1.0 + a * theta * theta) * tan_ratio * np.sin(phi_b) ** 2)


def grid(radius, params, n_az=N_AZ):
    """A ring of dump pixels: (theta, phi_world) and the (u, v) the model wants."""
    R = math.atan2(params.matrix()[1, 0], params.matrix()[0, 0])
    phi_b = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False)   # from the baseline (+u)
    theta = np.full(n_az, float(theta_of_r(radius, params.f_px, params.k[0])))
    phi = phi_b - R                                                   # back to the world azimuth
    u = params.c2[0] + radius * np.cos(phi_b)
    v = params.c2[1] + radius * np.sin(phi_b)
    return theta, phi, phi_b, u, v


def check_exact(params):
    """The closed form against the pipeline's own forward model, px."""
    from cbh.geometry.model import du_model
    worst_abs, worst_rel, n = 0.0, 0.0, 0
    for H in (800.0, 1500.0, 3000.0, 6000.0):
        for radius in (0.0, 25.0, 50.0, 100.0, 200.0, 300.0, 400.0, 452.0):
            theta, phi, phi_b, u, v = grid(radius, params)
            num = du_model(u, v, H, params)
            ex = du_exact(theta, phi, params, H)
            worst_abs = max(worst_abs, float(np.max(np.abs(num - ex))))
            worst_rel = max(worst_rel, float(np.max(np.abs(num - ex) / np.maximum(np.abs(ex), 1e-9))))
            n += len(num)
    return {"points": n, "max_abs_px": worst_abs, "max_rel": worst_rel}


def analytic_field(params):
    """The ring table: what the closed formula would report at each radius, H fixed."""
    rows = []
    for H, tag in ((H_M, "H_3000"), (H_REF, "H_1500")):
        rows.append({"H_m": H, "rings": []})
        for radius in (0.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 452.0):
            theta, phi, phi_b, u, v = grid(radius, params)
            ex = du_exact(theta, phi, params, H)
            fo = du_first_order(theta, phi_b, params, H)
            zenith = params.f_px * params.b_m / H                    # f B / H, the closed formula
            frac = ex / zenith
            med = float(np.median(frac))
            rows[-1]["rings"].append({
                "r_px": radius,
                "theta_undistorted_deg": round(math.degrees(radius / params.f_px), 2),
                "theta_model_deg": round(float(math.degrees(theta_of_r(radius, params.f_px, params.k[0]))), 2),
                "du_frac_median": round(med, 4),
                "du_frac_min": round(float(frac.min()), 4),
                "du_frac_max": round(float(frac.max()), 4),
                "closed_H_bias_pct": round(100.0 * (1.0 / med - 1.0), 1),
                "closed_H_bias_m": round(H * (1.0 / med - 1.0), 0),
                "closed_H_bias_pct_min": round(100.0 * (1.0 / float(frac.max()) - 1.0), 1),
                "closed_H_bias_pct_max": round(100.0 * (1.0 / float(frac.min()) - 1.0), 1),
                "first_order_max_abs_px": round(float(np.max(np.abs(fo - ex))), 3),
                "first_order_max_rel": round(float(np.max(np.abs(fo - ex) / np.maximum(np.abs(ex), 1e-9))), 4),
            })
    return rows


def census():
    """Every site that turns a disparity into a height, and which projection it uses."""
    closed, full, scanned = [], [], 0
    roots = [REPO / "src", REPO / "experiments"]
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            if path.resolve() == Path(__file__).resolve():
                continue                      # the scanner's own copy of the formula is not a site
            text = path.read_text(encoding="utf-8")
            scanned += 1
            rel = str(path.relative_to(REPO))
            lines = text.splitlines()
            has_closed = False
            for i, line in enumerate(lines, 1):
                if ("math.tan(" in line or "np.tan(" in line) and ("B_M" in line or "b_m" in line):
                    closed.append({"file": rel, "line": i, "code": line.strip()})
                    has_closed = True
            calls = [i for i, line in enumerate(lines, 1)
                     if "fit_height(" in line or "du_model(" in line]
            if calls and not has_closed:
                full.append({"file": rel, "first_call_line": calls[0], "calls": len(calls)})
    return {"files_scanned": scanned, "closed_formula_sites": closed,
            "full_projection_files": full}


def select_frames(days):
    """The frame selection of differential_focal.py, verbatim: 20 frames per day."""
    import cv2
    out = {}
    for day in days:
        fdir = FRAMES / day
        if not fdir.is_dir():
            continue
        imgs = sorted(fdir.glob("*devID2.jpg"))
        cache = {}
        d = np.load(V2 / f"{day}_kornia_loftr.npz", allow_pickle=True)
        sel = []
        for i in range(min(len(d["stamps"]), MAX_FRAMES * 2)):
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            if len(du) < 200:
                continue
            u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
            v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
            img = None
            if imgs:
                p = imgs[i % len(imgs)]
                if p not in cache:
                    cache[p] = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                img = cache[p]
            if img is not None:
                u2 = np.atleast_1d(np.asarray(d["u2"][i], float))
                v2 = np.atleast_1d(np.asarray(d["v2"][i], float))
                hh, ww = img.shape
                ui = np.clip(np.round(u2).astype(int), PATCH, ww - PATCH - 1)
                vi = np.clip(np.round(v2).astype(int), PATCH, hh - PATCH - 1)
                sig = np.array([img[y - PATCH:y + PATCH + 1, x - PATCH:x + PATCH + 1].std()
                                for y, x in zip(vi[:400], ui[:400])])
                if float((sig >= SIGMA_MIN).mean()) < CLOUD_SHARE:
                    continue
            sel.append((i, u1, v1, du))
            if len(sel) >= MAX_FRAMES:
                break
        if sel:
            out[day] = sel
    return out


def closed_h(du, params):
    """The code's closed formula, concept_gates.py:96-97 and reference_tracker.py:127-128."""
    return params.b_m / math.tan(max(abs(float(np.median(du))) - ZENITH_OFFSET, 0.2) / params.f_px)


def closed_h_pure(du, params):
    """The brief's formula without the du offset: H = f B / du."""
    m = max(abs(float(np.median(du))), 1e-6)
    return params.f_px * params.b_m / m


def _huber(r, scale, k=1.345):
    """fit.py's weight function, k = 1.345."""
    a = np.abs(r) / max(scale, 1e-9)
    return np.where(a <= k, 1.0, k / np.maximum(a, 1e-9))


def fit_from(u, v, du, params, start, iterations=25, h_bounds=(300.0, 20000.0), predict=None):
    """fit_height's IRLS loop verbatim (fit.py lines 30-48), except the first-layer guess is given.

    It answers one question: does the closed-form start decide the height?  Same Huber weights,
    same linearisation in H, same stopping rule.
    """
    from cbh.geometry.model import du_model
    predict = predict or (lambda uu, vv, hh: du_model(uu, vv, hh, params))
    if start is None:                       # the pipeline's own first-layer guess
        start = params.f_px * params.b_m / max(float(np.median(du)), 1e-6)
    H = float(np.clip(start, *h_bounds))
    for _ in range(iterations):
        r = du - predict(u, v, H)
        scale = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-6
        w = _huber(r, scale)
        eps = max(1.0, H * 0.01)
        dH = (predict(u, v, H + eps) - predict(u, v, H - eps)) / (2 * eps)
        num = float(np.sum(w * dH * r))
        den = float(np.sum(w * dH * dH))
        if den <= 0:
            break
        step = num / den
        H = float(np.clip(H + step, *h_bounds))
        if abs(step) < 0.5:
            break
    return H


def compare_frames(params, frames_by_day):
    from cbh.geometry.fit import fit_height
    rows, spreads = [], {"exact": [], "closed_code": [], "closed_pure": []}
    start_delta, poles = [], 0
    heights = {"exact": [], "closed_code": [], "closed_pure": [], "start": []}
    ring_h = {"exact": [[], [], []], "closed_code": [[], [], []]}
    ring_r = [[], [], []]
    monotone = {"exact": 0, "closed_code": 0, "n": 0}
    for day, frames in frames_by_day.items():
        for (i, u1, v1, du) in frames:
            fit = fit_height(u1, v1, du, np.ones(len(du)), params, min_matches=50)
            if fit.get("status") != "ok" or not (300.0 <= fit["H_m"] <= 10000.0):
                continue
            lo = fit_from(u1, v1, du, params, 300.0)
            hi = fit_from(u1, v1, du, params, 20000.0)
            start = params.f_px * params.b_m / max(float(np.median(du)), 1e-6)
            start_delta += [abs(lo - fit["H_m"]), abs(hi - fit["H_m"])]
            if abs(float(np.median(du))) <= ZENITH_OFFSET:
                poles += 1
            heights["exact"].append(fit["H_m"])
            heights["closed_code"].append(closed_h(du, params))
            heights["closed_pure"].append(closed_h_pure(du, params))
            heights["start"].append(start)
            r = np.hypot(u1 - params.c2[0], v1 - params.c2[1])
            ve, vc = [], []
            vp = []
            for k, (lo, hi) in enumerate(RINGS):
                m = (r >= lo) & (r < hi)
                if m.sum() < 50:
                    continue
                fr = fit_height(u1[m], v1[m], du[m], np.ones(int(m.sum())), params, min_matches=50)
                if fr.get("status") == "ok":
                    ve.append(fr["H_m"])
                    ring_h["exact"][k].append(fr["H_m"])
                    ring_r[k].append(float(np.median(r[m])))
                vc.append(closed_h(du[m], params))
                ring_h["closed_code"][k].append(vc[-1])
                vp.append(closed_h_pure(du[m], params))
                if abs(float(np.median(du[m]))) <= ZENITH_OFFSET:
                    poles += 1
            if len(ve) > 1:
                spreads["exact"].append(max(ve) - min(ve))
                monotone["n"] += 1
                if ve == sorted(ve) or ve == sorted(ve, reverse=True):
                    monotone["exact"] += 1
            if len(vc) > 1:
                spreads["closed_code"].append(max(vc) - min(vc))
                if vc == sorted(vc) or vc == sorted(vc, reverse=True):
                    monotone["closed_code"] += 1
            if len(vp) > 1:
                spreads["closed_pure"].append(max(vp) - min(vp))
            rows.append({"day": day, "i": i, "n": int(len(du)),
                         "H_exact": round(fit["H_m"], 1), "H_from_300": round(lo, 1),
                         "H_from_20000": round(hi, 1),
                         "H_closed_code": round(heights["closed_code"][-1], 1),
                         "H_closed_pure": round(heights["closed_pure"][-1], 1),
                         "H_start": round(start, 1), "r_median_px": round(float(np.median(r)), 1),
                         "rings_exact": [round(x, 1) for x in ve],
                         "rings_closed": [round(x, 1) for x in vc]})
    return rows, spreads, heights, ring_h, ring_r, monotone, start_delta, poles


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.params import load

    params = load(CALIB)
    report = {"declared": {"f_px": params.f_px, "k1": params.k[0], "b_m": params.b_m,
                           "c1": list(params.c1), "c2": list(params.c2),
                           "H_ref_m": H_REF, "H_m": H_M, "r_mask_px": R_MASK,
                           "r_corner_px": R_CORNER,
                           "zenith_offset_px": ZENITH_OFFSET},
              "exact_vs_cv2": check_exact(params),
              "field": analytic_field(params),
              "census": census()}

    # ---- the frames ----
    days = sorted({p.name.split("_")[0] for p in V2.glob("*_kornia_loftr.npz")
                   if (FRAMES / p.name.split("_")[0]).is_dir()})
    frames_by_day = select_frames(days)
    rows, spreads, heights, ring_h, ring_r, monotone, start_delta, poles = compare_frames(params, frames_by_day)

    def med(x):
        return round(float(np.median(x)), 1) if len(x) else None

    report["frames"] = {"days": days, "per_day": {d: len(v) for d, v in frames_by_day.items()},
                        "used": len(rows), "table": rows[:60]}
    report["heights"] = {
        "median_exact_m": med(heights["exact"]), "median_closed_code_m": med(heights["closed_code"]),
        "median_closed_pure_m": med(heights["closed_pure"]), "median_start_m": med(heights["start"]),
        "ratio_exact_over_closed_code": None if not heights["closed_code"] else
        round(float(np.median(np.array(heights["exact"]) / np.array(heights["closed_code"]))), 3),
        "ratio_exact_over_closed_code_p10_p90": None if not heights["closed_code"] else
        [round(float(x), 3) for x in np.percentile(np.array(heights["exact"]) / np.array(heights["closed_code"]), [10, 90])],
        "init_offset_median_m": med(np.array(heights["exact"]) - np.array(heights["start"])) if heights["exact"] else None,
        "init_to_fit_offset_p10_p90": None if not heights["exact"] else
        [round(float(x), 1) for x in np.percentile(np.array(heights["start"]) - np.array(heights["exact"]), [10, 90])],
        "start_300_vs_fit_median_abs_m": None if not start_delta else round(float(np.median(start_delta)), 1),
        "start_300_vs_fit_max_abs_m": None if not start_delta else round(float(np.max(start_delta)), 1),
        "start_300_vs_fit_p90_abs_m": None if not start_delta else round(float(np.percentile(start_delta, 90)), 1),
        "closed_pole_cases": poles,
    }
    report["rings"] = {
        "median_r_px": [med(x) if x else None for x in ring_r],
        "median_H_exact_m": [med(x) if x else None for x in ring_h["exact"]],
        "median_H_closed_code_m": [med(x) if x else None for x in ring_h["closed_code"]],
        "closed_excess_over_exact_m": [
            None if not (a and b) else round(med(b) - med(a), 1)
            for a, b in zip(ring_h["exact"], ring_h["closed_code"])],
        "max_closed_code_m": None if not ring_h["closed_code"] else
        round(float(np.max([max(x) for x in ring_h["closed_code"] if x])), 0),
    }
    s_exact, s_code = med(spreads["exact"]), med(spreads["closed_code"])
    # the approximation's own radial slope, from the field alone: the bias at each ring's median
    # radius multiplied by that ring's median height
    field3000 = report["field"][0]["rings"]
    def frac_at(r):
        rs = [row["r_px"] for row in field3000]
        fs = [row["du_frac_median"] for row in field3000]
        return float(np.interp(r, rs, fs))
    if report["rings"]["median_r_px"][0] is not None:
        bias = [None if (h is None or r is None) else round(h * (1.0 / frac_at(r) - 1.0), 0)
                for h, r in zip(report["rings"]["median_H_exact_m"], report["rings"]["median_r_px"])]
        report["rings"]["closed_bias_at_median_height_m"] = bias
        report["rings"]["closed_fake_slope_m"] = (None if None in bias
                                                  else round(bias[-1] - bias[0], 0))
        if s_exact and report["rings"]["closed_fake_slope_m"] is not None:
            report["rings"]["closed_fake_slope_over_observed"] = round(
                report["rings"]["closed_fake_slope_m"] / s_exact, 3)
    report["radial_spread"] = {
        "exact_m": s_exact, "closed_code_m": s_code, "closed_pure_m": med(spreads["closed_pure"]),
        "n_frames": len(spreads["exact"]),
        "frames_used": len(rows),
        "monotone_share_exact": None if not monotone["n"] else round(monotone["exact"] / monotone["n"], 3),
        "monotone_share_closed_code": None if not monotone["n"] else round(monotone["closed_code"] / monotone["n"], 3),
        "median_frame_height_m": med(heights["exact"]),
    }
    if s_exact and s_code:
        report["attribution"] = {
            "observed_spread_m": s_exact,
            "approximation_not_in_the_path_m": 0.0,
            "approximation_share_of_observed": 0.0,
            "closed_formula_spread_if_used_m": s_code,
            "approximation_excess_m": round(s_code - s_exact, 1),
            "approximation_excess_over_observed": round((s_code - s_exact) / s_exact, 3),
            "left_unexplained_m": s_exact,
            "why": "the spread that produced 1 132 m is computed by differential_focal.py through fit_height, "
                   "the full cv2.fisheye model; the closed formula is not applied per ring anywhere",
        }
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")

    print("exact vs cv2.fisheye:", report["exact_vs_cv2"])
    for block in report["field"]:
        print(f"--- H = {block['H_m']:.0f} m")
        print("  r_px  th_undeg  th_model_deg  du/fB/H med [min,max]   closed H bias % (ring)  [min,max]  first-order max")
        for r in block["rings"]:
            print(f"  {r['r_px']:5.0f}  {r['theta_undistorted_deg']:7.2f}  {r['theta_model_deg']:11.2f}"
                  f"  {r['du_frac_median']:.3f} [{r['du_frac_min']:.3f},{r['du_frac_max']:.3f}]"
                  f"  {r['closed_H_bias_pct']:+8.1f}  [{r['closed_H_bias_pct_min']:+8.1f},{r['closed_H_bias_pct_max']:+8.1f}]"
                  f"  {r['first_order_max_abs_px']:.3f} px ({100 * r['first_order_max_rel']:.2f} %)")
    print("--- census: closed formula sites")
    for s in report["census"]["closed_formula_sites"]:
        print(f"  {s['file']}:{s['line']}: {s['code'][:100]}")
    print(f"--- census: full projection in {len(report['census']['full_projection_files'])} files")
    print("--- heights (m):", report["heights"])
    print("--- rings:", report["rings"])
    print("--- radial spread:", report["radial_spread"])
    print("--- attribution:", report.get("attribution"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
