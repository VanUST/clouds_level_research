
# PURPOSE: Measure what the refusal rule of fit_height accepts. The rule used to test only the
#          inlier count and the RELATIVE uncertainty, sigma < 0.5 H, so a frame whose optimum lies
#          outside the height range came back "ok" with H sitting exactly on the bound (20 000 m,
#          or 300 m): at 20 000 m the test is trivially satisfied, the clip hides the real optimum,
#          and the frame enters the statistics as valid. This script replays the old rule and the
#          product's rule on the SAME fit of every cached frame and names how many frames change
#          status, per day, and whether any frame at a normal height is lost.
# INPUTS: ~/.cache/cbh/v2/dumps (cached dumps, READ ONLY -- no matcher is run), the frozen
#         calibration, experiments/v2/sign_convention.json (the recorded 43-frame reversed-sign
#         sample: 38 ok, all at the upper bound).
# OUTPUTS: experiments/v2/fit_refusal.json (deterministic), tables on stdout.
# KEYWORDS: fit, refusal, bound, status, sigma, height_range
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "fit_refusal.json"
SIGN = REPO / "experiments" / "v2" / "sign_convention.json"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
DUMPS = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
MATCHER = "kornia_loftr"
MIN_MATCHES = 50
SAMPLE_DAYS = ("2025-05-18", "2025-05-24")   # sign_convention.py FIT_DAYS
SAMPLE_STRIDE = 15                           # sign_convention.py FIT_STRIDE
SAMPLE_MIN_MATCHES = 300                     # sign_convention.py keeps frames with n >= 300


def r(x, nd=1):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(v) else round(v, nd)


def old_rule(fit, min_matches=MIN_MATCHES):
    """The rule as it stood before the fix: inliers, finite sigma, sigma < 0.5 H. No bound test."""
    if fit.get("n", 0) < min_matches:
        return "refused"
    sigma, H = fit.get("H_sigma_m"), fit.get("H_m")
    if sigma is None or H is None:
        return "refused"
    ok = (fit.get("inliers", 0) >= min(MIN_MATCHES, min_matches) and np.isfinite(sigma)
          and sigma < 0.5 * H)
    return "ok" if ok else "refused"


def frame_rows(npz_path, params, fit_height):
    """One row per frame of one day: the fit's numbers, the product status, the replayed old rule."""
    with np.load(npz_path, allow_pickle=True) as d:
        stamps = [str(s) for s in d["stamps"]]
        rows = []
        for i in range(len(stamps)):
            du = np.asarray(d["du"][i], float)
            conf = np.asarray(d["conf"][i], float)
            if len(du) < MIN_MATCHES:
                rows.append({"stamp": stamps[i], "n": int(len(du)), "product_status": "refused",
                             "old_status": "refused", "H_m": None, "H_sigma_m": None,
                             "rms_px": None, "at_bound": None, "bound": None, "too_few": True})
                continue
            u1 = np.asarray(d["u1"][i], float)
            v1 = np.asarray(d["v1"][i], float)
            fit = fit_height(u1, v1, du, conf, params, min_matches=MIN_MATCHES)
            rows.append({"stamp": stamps[i], "n": int(len(du)),
                         "product_status": fit["status"], "old_status": old_rule(fit),
                         "H_m": r(fit.get("H_m"), 1), "H_sigma_m": r(fit.get("H_sigma_m"), 1),
                         "rms_px": r(fit.get("rms_px"), 2),
                         "at_bound": bool(fit.get("at_bound", False)),
                         "bound": fit.get("bound"), "too_few": False})
    return rows


def summarise(rows, key):
    ok = [row for row in rows if row[key] == "ok" and row["H_m"] is not None]
    H = np.array([row["H_m"] for row in ok], float)
    sig = np.array([row["H_sigma_m"] for row in ok if row["H_sigma_m"] is not None], float)
    rms = np.array([row["rms_px"] for row in ok if row["rms_px"] is not None], float)
    return {"frames": len(rows), "ok": len(ok), "refused": len(rows) - len(ok),
            "H_median_m": r(np.median(H)) if H.size else None,
            "H_iqr_m": r(np.percentile(H, 75) - np.percentile(H, 25)) if H.size else None,
            "sigma_median_m": r(np.median(sig)) if sig.size else None,
            "rms_median_px": r(np.median(rms), 2) if rms.size else None}


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.params import load
    from cbh.geometry.fit import fit_height, BOUND_TOL

    params = load(CALIB)
    days = sorted(p.name.split("_")[0] for p in DUMPS.glob("*_%s.npz" % MATCHER))
    report = {"declared": {
        "rule_before": "ok iff inliers >= min(50, min_matches) AND sigma finite AND sigma < 0.5 H",
        "rule_after": ("the same, AND H not within BOUND_TOL of either range bound: "
                       "H > 300 + tol and H < 20000 - tol"),
        "bound_tol": BOUND_TOL,
        "bound_tol_m": {"upper": BOUND_TOL * 20000.0, "lower": BOUND_TOL * 300.0},
        "h_bounds_m": [300.0, 20000.0], "min_matches": MIN_MATCHES, "matcher": MATCHER,
        "data": "cached dumps, one fit per frame per day, no matcher run"},
        "days": {}}

    all_rows = []
    per_day = {}
    for day in days:
        rows = frame_rows(DUMPS / ("%s_%s.npz" % (day, MATCHER)), params, fit_height)
        all_rows.extend(rows)
        changed = [row for row in rows
                   if row["old_status"] == "ok" and row["product_status"] != "ok"]
        gained = [row for row in rows
                  if row["old_status"] != "ok" and row["product_status"] == "ok"]
        at_bound_old_ok = [row for row in rows if row["old_status"] == "ok" and row["at_bound"]]
        normal_lost = [row for row in changed if not row["at_bound"]]
        per_day[day] = {
            "before": summarise(rows, "old_status"), "after": summarise(rows, "product_status"),
            "changed_to_refused": len(changed), "changed_to_ok": len(gained),
            "at_bound_ok_before": len(at_bound_old_ok),
            "upper": sum(1 for row in at_bound_old_ok if row["bound"] == "upper"),
            "lower": sum(1 for row in at_bound_old_ok if row["bound"] == "lower"),
            "lost_at_normal_height": len(normal_lost),
            "frames_too_few": sum(1 for row in rows if row["too_few"])}
    report["days"] = per_day

    total_changed = sum(d["changed_to_refused"] for d in per_day.values())
    total_gained = sum(d["changed_to_ok"] for d in per_day.values())
    total_lost_normal = sum(d["lost_at_normal_height"] for d in per_day.values())
    before = summarise(all_rows, "old_status")
    after = summarise(all_rows, "product_status")
    bound_ok = [row for row in all_rows if row["old_status"] == "ok" and row["at_bound"]]
    interior = [row for row in all_rows if row["H_m"] is not None and not row["at_bound"]]
    report["totals"] = {
        "days": len(days), "before": before, "after": after,
        "changed_to_refused": total_changed, "changed_to_ok": total_gained,
        "lost_at_normal_height": total_lost_normal,
        "share_of_accepted_lost": (r(total_changed / before["ok"], 4) if before["ok"] else None),
        "share_of_all_frames_lost": (r(total_changed / before["frames"], 4) if before["frames"] else None),
        "accepted_at_bound_before": len(bound_ok),
        "upper": sum(1 for row in bound_ok if row["bound"] == "upper"),
        "lower": sum(1 for row in bound_ok if row["bound"] == "lower"),
        "H_of_accepted_at_bound": sorted({row["H_m"] for row in bound_ok}),
        "interior_frames": len(interior),
        "H_span_interior_m": [r(min(row["H_m"] for row in interior), 1),
                              r(max(row["H_m"] for row in interior), 1)] if interior else None,
        "nearest_accepted_to_upper_bound_m": (r(max(row["H_m"] for row in interior), 1)
                                             if interior else None),
        "nearest_accepted_to_lower_bound_m": (r(min(row["H_m"] for row in interior), 1)
                                             if interior else None),
        "near_bounds": {
            "band_upper_m": [20000.0 - BOUND_TOL * 20000.0, 20000.0],
            "band_lower_m": [300.0, 300.0 + BOUND_TOL * 300.0],
            "in_upper_band": sum(1 for row in all_rows if row["H_m"] is not None
                                 and row["H_m"] >= 20000.0 - BOUND_TOL * 20000.0),
            "in_lower_band": sum(1 for row in all_rows if row["H_m"] is not None
                                 and row["H_m"] <= 300.0 + BOUND_TOL * 300.0),
            "count_in_300_500": sum(1 for row in all_rows if row["H_m"] is not None
                                    and 300.0 < row["H_m"] < 500.0),
            "count_in_19000_19800": sum(1 for row in all_rows if row["H_m"] is not None
                                        and 19000.0 < row["H_m"] < 20000.0 - BOUND_TOL * 20000.0)}}

    # ---- the recorded reversed-sign sample: 43 frames, 38 of them "ok" at 20 000 m
    sample_rows = []
    for day in SAMPLE_DAYS:
        with np.load(DUMPS / ("%s_%s.npz" % (day, MATCHER)), allow_pickle=True) as d:
            stamps = [str(s) for s in d["stamps"]]
            for i in range(0, len(stamps), SAMPLE_STRIDE):
                du = np.asarray(d["du"][i], float)
                if len(du) < SAMPLE_MIN_MATCHES:
                    continue
                u1 = np.asarray(d["u1"][i], float); v1 = np.asarray(d["v1"][i], float)
                conf = np.asarray(d["conf"][i], float)
                fit = fit_height(u1, v1, -du, conf, params)      # R1: subtraction flipped only
                sample_rows.append({"day": day, "stamp": stamps[i], "n": int(len(du)),
                                    "product_status": fit["status"], "old_status": old_rule(fit),
                                    "H_m": r(fit.get("H_m"), 1), "at_bound": bool(fit.get("at_bound", False)),
                                    "bound": fit.get("bound"), "rms_px": r(fit.get("rms_px"), 2)})
    recorded = json.loads(SIGN.read_text()).get("fit_reversed", {}).get("summary", {}).get("R1", {})
    report["reversed_sign_sample"] = {
        "selection": "sign_convention.py FIT_DAYS %s, stride %d, n >= %d"
                     % (list(SAMPLE_DAYS), SAMPLE_STRIDE, SAMPLE_MIN_MATCHES),
        "frames": len(sample_rows),
        "before": {"ok": sum(1 for row in sample_rows if row["old_status"] == "ok"),
                   "at_upper_bound": sum(1 for row in sample_rows if row["at_bound"]),
                   "H_values": sorted({row["H_m"] for row in sample_rows})},
        "after": {"ok": sum(1 for row in sample_rows if row["product_status"] == "ok"),
                  "refused": sum(1 for row in sample_rows if row["product_status"] != "ok"),
                  "H_values": sorted({row["H_m"] for row in sample_rows})},
        "recorded_in_sign_convention_json": recorded,
        "rows": sample_rows}

    # ---- both bounds MUST refuse: push a real frame past each bound by scaling du
    probe = []
    for day in SAMPLE_DAYS:
        with np.load(DUMPS / ("%s_%s.npz" % (day, MATCHER)), allow_pickle=True) as d:
            for i in (0, 40):
                du = np.asarray(d["du"][i], float)
                if len(du) < SAMPLE_MIN_MATCHES:
                    continue
                u1 = np.asarray(d["u1"][i], float); v1 = np.asarray(d["v1"][i], float)
                conf = np.asarray(d["conf"][i], float)
                for label, factor in (("to_lower_bound", 40.0), ("to_upper_bound", 0.01)):
                    fit = fit_height(u1, v1, du * factor, conf, params)
                    probe.append({"day": day, "frame": i, "probe": label, "du_scale": factor,
                                  "product_status": fit["status"], "old_status": old_rule(fit),
                                  "H_m": r(fit.get("H_m"), 1), "at_bound": bool(fit.get("at_bound", False)),
                                  "bound": fit.get("bound"), "reason": fit.get("reason")})
    report["bound_probe"] = {
        "why": "a real frame with du scaled so the optimum lies outside the range: the refusal must "
               "fire on BOTH bounds, not only on the large-uncertainty path",
        "probes": probe,
        "before_ok": sum(1 for row in probe if row["old_status"] == "ok"),
        "after_ok": sum(1 for row in probe if row["product_status"] == "ok"),
        "after_refused": sum(1 for row in probe if row["product_status"] != "ok")}

    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")

    print("rule before:", report["declared"]["rule_before"])
    print("rule after :", report["declared"]["rule_after"])
    print("bounds %s m, tolerance %s m, frames %d over %d days"
          % (report["declared"]["h_bounds_m"], report["declared"]["bound_tol_m"],
             before["frames"], len(days)))
    print("%-12s %6s %5s %5s %6s %6s %6s  %8s %8s" %
          ("day", "frames", "ok_b", "ok_a", "->ref", "->ok", "boundb", "H_b", "H_a"))
    for day, d in per_day.items():
        print("%-12s %6d %5d %5d %6d %6d %6d  %8s %8s"
              % (day, d["before"]["frames"], d["before"]["ok"], d["after"]["ok"],
                 d["changed_to_refused"], d["changed_to_ok"], d["at_bound_ok_before"],
                 d["before"]["H_median_m"], d["after"]["H_median_m"]))
    print("TOTAL changed to refused %d (upper %d, lower %d), gained %d, lost at normal height %d"
          % (total_changed, report["totals"]["upper"], report["totals"]["lower"], total_gained,
             total_lost_normal))
    print("before", before)
    print("after ", after)
    print("reversed-sign sample: before", report["reversed_sign_sample"]["before"],
          "after", report["reversed_sign_sample"]["after"],
          "| recorded", report["reversed_sign_sample"]["recorded_in_sign_convention_json"])
    print("bound probe: before ok %d/%d, after ok %d, refused %d"
          % (report["bound_probe"]["before_ok"], len(probe), report["bound_probe"]["after_ok"],
             report["bound_probe"]["after_refused"]))
    for row in probe:
        print("   %s frame %d %-16s H=%s status=%s bound=%s"
              % (row["day"], row["frame"], row["probe"], row["H_m"], row["product_status"], row["bound"]))
    print("written", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
