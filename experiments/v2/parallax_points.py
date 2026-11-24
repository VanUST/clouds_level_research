# PURPOSE: Ask whether cloud parallax exists at all in the matches, per match and not per frame
#          median. On the frames of the long low runs (reference ~1100 m, expected disparity
#          26.5 px) the frame median du was -0.33 px, which can hide a minority of cloud
#          matches under a majority of static background. This script histograms du over
#          individual matches, counts how many sit near 0 and near the expected value, fits the
#          height on the expected-value group alone, and separates the groups by radius,
#          vertical position, match confidence and (where frames exist) brightness/contrast.
# INPUTS: ~/.cache/cbh/v2/dumps (23 days), the low runs from the tracker.
# OUTPUTS: experiments/v2/parallax_points.json (deterministic), tables on stdout.
# KEYWORDS: per_match, parallax, modes, separation_features, confidence
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "parallax_points.json"
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
HOLD_S = 4 * 3600.0
LOW_MIN, LOW_MAX = 400.0, 2000.0
NEAR_PX = 2.0
DAYS = ("2025-05-19", "2025-06-06")


def bins(du, edges):
    h, _ = np.histogram(du, bins=edges)
    return h.tolist()


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.params import load
    from cbh.geometry.fit import fit_height
    from cbh.geometry.model import du_model
    from cbh.reference.layers import physical_gate, track_day
    from cbh.sources.ceilometer import parse_ceilometer_log

    params = load(CALIB)
    report = {"days": {}, "near_px": NEAR_PX}
    for day in DAYS:
        samples = sorted(parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")),
                         key=lambda s: s.time)
        slots, _ = track_day(samples, physical_gate())
        times = np.array([s["t"] for s in slots], float)
        h = np.array([np.nan if s["h1"] is None else s["h1"] for s in slots], float)
        low = np.isfinite(h) & (h >= LOW_MIN) & (h <= LOW_MAX)
        runs, start = [], None
        for t, m in zip(times, low):
            if m and start is None:
                start = t
            elif not m and start is not None:
                runs.append((start, t)); start = None
        if start is not None:
            runs.append((start, times[-1]))
        runs = [(a, b) for a, b in runs if b - a >= HOLD_S]
        if not runs:
            report["days"][day] = {"error": "no long low run"}
            continue
        href = float(np.nanmedian(h[(times >= runs[0][0]) & (times <= runs[0][1])]))

        d = np.load(V2 / f"{day}_kornia_loftr.npz", allow_pickle=True)
        du_all, u_all, v_all, conf_all, frames = [], [], [], [], 0
        for i, stamp in enumerate(d["stamps"]):
            import datetime as _dt
            t = _dt.datetime.strptime(str(stamp), "img-%Y-%m-%dT%H-%M-%S").timestamp() + 3 * 3600.0
            if not any(a <= t <= b for a, b in runs):
                continue
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            conf = np.atleast_1d(np.asarray(d["conf"][i], float)) if "conf" in d else np.ones(len(du))
            u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
            v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
            if len(du) < 10:
                continue
            du_all.append(du); u_all.append(u1); v_all.append(v1)
            conf_all.append(conf if len(conf) == len(du) else np.ones(len(du)))
            frames += 1
        if not du_all:
            report["days"][day] = {"error": "no frames in the runs"}
            continue
        du = np.concatenate(du_all); u1 = np.concatenate(u_all)
        v1 = np.concatenate(v_all); conf = np.concatenate(conf_all)
        exp_du = float(du_model(np.array([params.c2[0]]), np.array([params.c2[1]]), href, params)[0])
        r = np.hypot(u1 - params.c2[0], v1 - params.c2[1])
        near0 = np.abs(du) < NEAR_PX
        near_exp = np.abs(du - exp_du) < NEAR_PX
        edges = [exp_du - 30, exp_du - 10, exp_du - 5, exp_du - 2, exp_du + 2, exp_du + 5,
                 exp_du + 10, exp_du + 30, exp_du + 60]
        fit_exp = None
        if near_exp.sum() >= 50:
            fit_exp = fit_height(u1[near_exp], v1[near_exp], du[near_exp], conf[near_exp], params)
        report["days"][day] = {
            "runs": [[round(a), round(b)] for a, b in runs],
            "frames": frames, "matches": int(len(du)),
            "h_ref_m": round(href, 0), "expected_du_px": round(exp_du, 2),
            "du_median_px": round(float(np.median(du)), 2),
            "near_zero_count": int(near0.sum()),
            "near_expected_count": int(near_exp.sum()),
            "near_zero_share": round(float(near0.mean()), 3),
            "near_expected_share": round(float(near_exp.mean()), 3),
            "du_histogram_around_expected": {"edges": [round(e, 1) for e in edges],
                                             "counts": bins(du, edges)},
            "du_quantiles_px": [round(float(q), 2) for q in np.percentile(du, [1, 5, 25, 50, 75, 95, 99])],
            "fit_on_expected_mode": None if not fit_exp else
                {k: (round(v, 3) if isinstance(v, float) else v) for k, v in fit_exp.items()
                 if k in ("status", "H_m", "H_sigma_m", "n", "inliers", "rms_px")},
            "separators": {
                "radius_median_px": {"near_zero": round(float(np.median(r[near0])), 1) if near0.any() else None,
                                     "near_expected": round(float(np.median(r[near_exp])), 1) if near_exp.any() else None},
                "vertical_median_px": {"near_zero": round(float(np.median(v1[near0])), 1) if near0.any() else None,
                                       "near_expected": round(float(np.median(v1[near_exp])), 1) if near_exp.any() else None},
                "conf_median": {"near_zero": round(float(np.median(conf[near0])), 4) if near0.any() else None,
                                "near_expected": round(float(np.median(conf[near_exp])), 4) if near_exp.any() else None,
                                "all": round(float(np.median(conf)), 4)},
                "share_of_high_conf_matches_in_expected": round(float(
                    np.mean(near_exp[conf > np.median(conf)])), 4) if (conf > np.median(conf)).any() else None,
            }}
    # brightness/contrast at the match points, where frames for that day exist
    try:
        import cv2
        from cbh.geometry.model import warped_to_camera1
        for day in DAYS:
            fdir = Path.home() / ".cache" / "cbh" / "multiday" / day
            if not fdir.is_dir() or "matches" not in report["days"].get(day, {}):
                continue
            imgs = sorted(fdir.glob("*devID1.jpg"))
            if not imgs:
                continue
            img = cv2.imread(str(imgs[len(imgs) // 2]), cv2.IMREAD_GRAYSCALE)
            d = np.load(V2 / f"{day}_kornia_loftr.npz", allow_pickle=True)
            runs = report["days"][day]["runs"]
            du_l, u_l, v_l = [], [], []
            for i, stamp in enumerate(d["stamps"]):
                import datetime as _dt
                t = _dt.datetime.strptime(str(stamp), "img-%Y-%m-%dT%H-%M-%S").timestamp() + 3 * 3600.0
                if not any(a <= t <= b for a, b in runs):
                    continue
                du_l.append(np.asarray(d["du"][i], float))
                u_l.append(np.asarray(d["u1"][i], float))
                v_l.append(np.asarray(d["v1"][i], float))
            if not du_l:
                continue
            du = np.concatenate(du_l); u1 = np.concatenate(u_l); v1 = np.concatenate(v_l)
            q = warped_to_camera1(u1, v1, params)
            h, w = img.shape[:2]
            ui = np.clip(np.round(q[:, 0]).astype(int), 3, w - 4)
            vi = np.clip(np.round(q[:, 1]).astype(int), 3, h - 4)
            bright = img[vi, ui].astype(float)
            patch_std = np.array([img[max(0, y - 2):y + 3, max(0, x - 2):x + 3].std()
                                  for y, x in zip(vi[:20000], ui[:20000])])
            exp_du = report["days"][day]["expected_du_px"]
            near0 = np.abs(du[:20000]) < NEAR_PX
            near_e = np.abs(du[:20000] - exp_du) < NEAR_PX
            rng = np.random.default_rng(7)
            rand_std = np.array([img[max(0, y - 2):y + 3, max(0, x - 2):x + 3].std()
                                 for y, x in zip(rng.integers(3, h - 4, 2000), rng.integers(3, w - 4, 2000))])
            report["days"][day]["brightness_contrast"] = {
                "frame": imgs[len(imgs) // 2].name, "sampled": int(len(patch_std)),
                "mean_gray_near_zero": round(float(bright[:20000][near0].mean()), 1) if near0.any() else None,
                "mean_gray_near_expected": round(float(bright[:20000][near_e].mean()), 1) if near_e.any() else None,
                "patch_std_near_zero": round(float(patch_std[near0].mean()), 2) if near0.any() else None,
                "patch_std_near_expected": round(float(patch_std[near_e].mean()), 2) if near_e.any() else None,
                "patch_std_random_same_frame": round(float(rand_std.mean()), 2)}
    except Exception as exc:  # brightness is a bonus measurement, name a failure rather than hide it
        report["brightness_error"] = str(exc)
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    for day, v in report["days"].items():
        print(day, "frames", v.get("frames"), "matches", v.get("matches"),
              "href", v.get("h_ref_m"), "exp_du", v.get("expected_du_px"),
              "near0", v.get("near_zero_count"), f"({v.get('near_zero_share')})",
              "near_exp", v.get("near_expected_count"), f"({v.get('near_expected_share')})")
        print("   hist", v.get("du_histogram_around_expected"))
        print("   fit", v.get("fit_on_expected_mode"))
        print("   sep", v.get("separators"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
