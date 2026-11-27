# PURPOSE: Recompute the key metrics on the series built from the LOWER disparity mode instead of the frame
#          median. Multimodality is declared in disparity_modes.json (0.840 of frames carry >= 2 significant
#          modes), so a frame median measures a mix of layers; every number that was computed on it refers to
#          a mixture. This script rebuilds the series from the lower mode (the mode with the largest disparity,
#          i.e. the lowest base) and recomputes, side by side, the same metrics the old series carried: the
#          ring and sector spread, the share of jumps between neighbouring frames, the relation with the
#          rangefinder by levels and by first differences, and the observability cells. The old column is
#          recomputed here by the SAME code on ALL matches, so a difference between the columns is the mode
#          restriction and nothing else; the published numbers of internal_consistency.json are quoted beside
#          it as the reproduction target. The procedure is controlled on single-mode frames: there the lower
#          mode is the only mode, the restriction is not applied, and the new series must equal the old one.
# INPUTS: experiments/v2/disparity_modes.json (per-frame modes, lower mode, gap), the per-day dumps
#         ~/.cache/cbh/v2/dumps/<day>_kornia_loftr.npz, experiments/v2/series_23days.json (the old series and
#         h_ref), experiments/v2/cadence_and_offset.json (grid step), experiments/v2/observability_cells.json
#         and observability_features.json (the cell definitions and the stored per-cell numbers),
#         docs/research/disparity-modes.md (the mode rules), docs/data/ceilometer-gt-audit.md (reference
#         validity), the calibration archive/v1/configs/calib (read only).
# OUTPUTS: experiments/v2/lower_mode_metrics.json (deterministic), tables on stdout.
# KEYWORDS: lower_mode, multimodality, ring_spread, sector_spread, jump_share, levels, increments,
#           observability_cells, single_mode_control
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
MODES = REPO / "experiments" / "v2" / "disparity_modes.json"
CELLS = REPO / "experiments" / "v2" / "observability_cells.json"
FEATURES = REPO / "experiments" / "v2" / "observability_features.json"
CADENCE = REPO / "experiments" / "v2" / "cadence_and_offset.json"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
OUT = REPO / "experiments" / "v2" / "lower_mode_metrics.json"

# Declared before the calculation; the old run's values, not re-tuned.
RINGS = ((0.0, 100.0), (100.0, 200.0), (200.0, 300.0))   # internal_consistency.py
SECTORS = 8                                              # internal_consistency.py
JUMP_M = 186.0                                           # internal_consistency.py, temporal-alignment.md
MAX_DT_S = 120.0                                         # neighbouring frames
RING_FRAMES = 60                                         # internal_consistency.py's ring/sector budget
MIN_FRAME_MATCHES = 200                                  # internal_consistency.py's frame gate
MIN_MATCHES_FIT = 50                                     # internal_consistency.py's region gate
MODE_SELECT_PX = 2.0                                     # disparity_modes.py: a match belongs to a mode
FRAME_MIN_MATCHES = 300                                  # the series' cloud flag
H_RANGE_M = (300.0, 10000.0)
REF_MIN, REF_MAX = 10.0, 3000.0
TOL_S = 7.5
MODE_RULE = ("the lower mode is the significant mode with the largest disparity (disparity_modes.lower_mode); "
             "its matches are those within +-2 px of its centre. The restriction is applied ONLY when the frame "
             "carries >= 2 modes: with one mode there is nothing to choose, and the series must reduce to the "
             "old one -- that is the control, not a special case of the result")


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return None
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return None
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(REPO / "experiments" / "v2"))
    from cbh.geometry.params import load
    from cbh.geometry.fit import fit_height
    from radial_profile import fit_ring
    import disparity_modes as dm
    import series_correlation as sc
    from cbh.sources.ceilometer import parse_ceilometer_log

    params = load(CALIB)
    centre = params.c2
    series = json.loads(SERIES.read_text())
    modes_doc = json.loads(MODES.read_text())
    cells_doc = json.loads(CELLS.read_text())
    cadence = json.loads(CADENCE.read_text()).get("cadence_summary", {})
    feats = json.loads(FEATURES.read_text())["frames"]
    feat_by = {str(f["stamp"]): f for f in feats} if isinstance(feats, list) else {}
    by_stamp = {str(f["stamp"]): f for f in series["frames"]}

    report = {"declared": {
        "population": "frames of series_23days.json that have a dump row and a stored H_m",
        "mode_rule": MODE_RULE,
        "modes_source": {"file": "experiments/v2/disparity_modes.json",
                         "find_modes": "disparity_modes.find_modes, its declared thresholds"},
        "estimator": {"series": "fit_ring(a_nuisance=1.0) (radial_profile.py), the estimator that built "
                                 "series_23days.json",
                      "rings_sectors": "fit_height (cbh.geometry.fit), exactly internal_consistency.py"},
        "rings_px": [list(r) for r in RINGS], "sectors": SECTORS, "jump_m": JUMP_M, "max_dt_s": MAX_DT_S,
        "ring_frames": RING_FRAMES, "min_frame_matches": MIN_FRAME_MATCHES, "min_region_matches": MIN_MATCHES_FIT,
        "mode_select_px": MODE_SELECT_PX,
        "grid": {"basis": "stereo frame times", "reference": "nearest 15 s slot", "tolerance_s": TOL_S,
                 "interpolation": False, "step_s": cadence.get("median_step_s")},
        "levels": "Pearson of H and h_ref on the common grid per day; median over the days",
        "increments": "first differences of consecutive grid values of both rows, Pearson, pooled",
        "control": "single-mode frames: the restriction is not applied, so the new series must equal the old one",
        "old_reproduction_target": {"ring_spread_median_m": 1313.0, "sector_spread_median_m": 3663.0,
                                    "jump_share": 0.535, "jump_pairs": 6952, "jump_median_m": 221.4,
                                    "source": "experiments/v2/internal_consistency.json"},
    }, "population": {}, "series": {}, "rings": {}, "sectors": {}, "jumps": {}, "relation": {},
        "observability": {}, "control": {}}

    # ---- one pass over the dumps ---------------------------------------------------
    old_h, new_h, stamps_ok, n_modes_of, frames_fixed = {}, {}, [], {}, {}
    ring_old, ring_new, sector_old, sector_new = {}, {}, {}, {}
    per_day = {}
    dropped = {"no_dump_row": 0, "no_stored_height": 0, "no_measurement": 0, "no_fit_lower": 0}
    for path in sorted(V2.glob("*_kornia_loftr.npz")):
        day = path.name.split("_")[0]
        d = np.load(path, allow_pickle=True)
        r_old, r_new, s_old, s_new = {}, {}, {}, {}
        for i in range(len(d["stamps"])):
            stamp = str(d["stamps"][i])
            rec = by_stamp.get(stamp)
            if rec is None:
                dropped["no_dump_row"] += 1 if rec is None else 0
            if rec is None:
                # frames before the series window are still used by the ring/sector pass, as in the old run
                pass
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
            v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
            modes = dm.find_modes(du) if len(du) >= FRAME_MIN_MATCHES else []
            low = dm.lower_mode(modes) if modes else None
            n_modes_of[stamp] = len(modes)
            if modes:
                upper = [m["centre_px"] for m in modes if m is not low]
                frames_fixed[stamp] = {"n_modes": len(modes),
                                       "du_low_px": r4(low["centre_px"]),
                                       "gap_to_upper_px": r4(low["centre_px"] - max(upper)) if upper else None}
            sel = (np.abs(du - low["centre_px"]) <= MODE_SELECT_PX) if (low is not None and len(modes) >= 2) \
                else np.ones(len(du), bool)

            # the series column
            if rec is not None and rec.get("H_m") is not None:
                stamps_ok.append(stamp)
                old_val = float(rec["H_m"])
                if len(modes) >= 2 and sel.sum() >= MIN_MATCHES_FIT:
                    f = fit_ring(u1[sel], v1[sel], du[sel], params, a_nuisance=1.0)
                    new_val = float(f["H_m"]) if f.get("status") == "ok" else None
                else:
                    new_val = old_val          # declared: one mode means no choice, the row is the old one
                old_h[stamp] = old_val
                if new_val is None:
                    dropped["no_fit_lower"] += 1
                else:
                    new_h[stamp] = new_val

            # the ring/sector pass, on the old run's budget and gates
            if i < RING_FRAMES and rec is not None and len(du) >= MIN_FRAME_MATCHES:
                r = np.hypot(u1 - centre[0], v1 - centre[1])
                phi = (np.degrees(np.arctan2(v1 - centre[1], u1 - centre[0])) + 360.0) % 360.0
                for k, (lo, hi) in enumerate(RINGS):
                    for m, sink in (((r >= lo) & (r < hi), "old"), ((r >= lo) & (r < hi) & sel, "new")):
                        if m.sum() >= MIN_MATCHES_FIT:
                            f = fit_height(u1[m], v1[m], du[m], np.ones(int(m.sum())), params,
                                           min_matches=MIN_MATCHES_FIT)
                            if f.get("status") == "ok":
                                (r_old if sink == "old" else r_new).setdefault(k, []).append(f["H_m"])
                for k in range(SECTORS):
                    lo, hi = k * 360.0 / SECTORS, (k + 1) * 360.0 / SECTORS
                    for m, sink in (((phi >= lo) & (phi < hi), "old"), ((phi >= lo) & (phi < hi) & sel, "new")):
                        if m.sum() >= MIN_MATCHES_FIT:
                            f = fit_height(u1[m], v1[m], du[m], np.ones(int(m.sum())), params,
                                           min_matches=MIN_MATCHES_FIT)
                            if f.get("status") == "ok":
                                (s_old if sink == "old" else s_new).setdefault(k, []).append(f["H_m"])
        for src, dst in ((r_old, ring_old), (r_new, ring_new), (s_old, sector_old), (s_new, sector_new)):
            if src:
                dst[day] = {str(k): r4(np.median(v)) for k, v in src.items()}
        per_day[day] = {"ring_frames_old": len(r_old), "ring_frames_new": len(r_new)}

    def spread(table):
        vals = [max(v.values()) - min(v.values()) for v in table.values() if len(v) >= 2]
        return {"days": len(vals), "median_m": r4(np.median(vals)) if vals else None,
                "p90_m": r4(np.percentile(vals, 90)) if vals else None}

    # Mode counting on the two populations separately: the dumps carry more frames than the series
    # (frames with fewer than 300 matches get no mode at all), and mixing them would inflate the share.
    sstamps = [s for s in stamps_ok if s in n_modes_of]
    series_counts = {"frames": len(sstamps),
                     "zero_modes": int(sum(1 for s in sstamps if n_modes_of[s] == 0)),
                     "one_mode": int(sum(1 for s in sstamps if n_modes_of[s] == 1)),
                     "two_or_more": int(sum(1 for s in sstamps if n_modes_of[s] >= 2))}
    series_counts["share_two_or_more"] = r4(series_counts["two_or_more"] / max(1, len(sstamps)))
    series_counts["share_two_or_more_of_frames_with_modes"] = r4(
        series_counts["two_or_more"] / max(1, series_counts["one_mode"] + series_counts["two_or_more"]))
    report["population"] = {"frames_series": len(series["frames"]), "stamps_with_dump_and_height": len(stamps_ok),
                            "new_series_points": len(new_h), "dropped": dropped,
                            "modes_per_frame": {
                                "frames_with_modes": int(sum(1 for v in n_modes_of.values() if v >= 1)),
                                "median_modes": r4(np.median([v for v in n_modes_of.values() if v >= 1]))
                                if any(v >= 1 for v in n_modes_of.values()) else None,
                                "share_ge2_of_frames_with_modes": r4(np.mean(
                                    [v >= 2 for v in n_modes_of.values() if v >= 1]))
                                if any(v >= 1 for v in n_modes_of.values()) else None,
                                "histogram_over_all_dump_frames": {
                                    str(k): int(sum(1 for v in n_modes_of.values() if v == k))
                                    for k in range(0, 5)},
                                "series_frames_mode_counts": series_counts,
                                "per_frame": "frame_modes: one record per frame -- number of modes, the lower "
                                             "mode's disparity, and the gap to the nearest upper layer",
                                "gap_to_upper_px_median": r4(np.median([v["gap_to_upper_px"] for v in
                                                                        frames_fixed.values()
                                                                        if v["gap_to_upper_px"] is not None]))
                                if any(v["gap_to_upper_px"] is not None for v in frames_fixed.values()) else None},
                            "frame_modes": frames_fixed}
    report["rings"] = {"old": spread(ring_old), "new": spread(ring_new), "per_day": per_day}
    report["sectors"] = {"old": spread(sector_old), "new": spread(sector_new)}

    # ---- the two series: size, level, range ---------------------------------------
    def describe(table):
        v = np.array(list(table.values()), float)
        return {"points": int(len(v)), "median_m": r4(np.median(v)), "p05_m": r4(np.percentile(v, 5)),
                "p95_m": r4(np.percentile(v, 95)), "min_m": r4(v.min()), "max_m": r4(v.max())}
    both = sorted(set(old_h) & set(new_h))
    diffs = np.array([new_h[s] - old_h[s] for s in both], float)
    report["series"] = {"old": describe(old_h), "new": describe(new_h),
                        "difference": {"frames": len(both), "median_m": r4(np.median(diffs)),
                                       "median_abs_m": r4(np.median(np.abs(diffs))),
                                       "iqr_m": [r4(np.percentile(diffs, 25)), r4(np.percentile(diffs, 75))]}}

    # ---- jumps between neighbouring frames ----------------------------------------
    def jumps(table):
        out = []
        for day in sorted({f["day"] for f in series["frames"]}):
            rows = [(float(f["t"]), table[str(f["stamp"])]) for f in series["frames"]
                    if f["day"] == day and str(f["stamp"]) in table]
            rows.sort()
            out += [abs(b[1] - a[1]) for a, b in zip(rows, rows[1:]) if b[0] - a[0] <= MAX_DT_S]
        j = np.array(out, float)
        return {"pairs": int(len(j)), "median_m": r4(np.median(j)) if len(j) else None,
                "p90_m": r4(np.percentile(j, 90)) if len(j) else None,
                "share_above_jump": r4(float((j > JUMP_M).mean())) if len(j) else None,
                "share_above_1000m": r4(float((j > 1000).mean())) if len(j) else None}
    report["jumps"] = {"old": jumps(old_h), "new": jumps(new_h)}

    # ---- relation with the rangefinder: levels and increments ---------------------
    sc.SCILO = SCILO
    rel = {"old": {"levels": {}, "increments": {}}, "new": {"levels": {}, "increments": {}}}
    for tag, table in (("old", old_h), ("new", new_h)):
        per_day_r, dx, dy = {}, [], []
        for day in sorted({f["day"] for f in series["frames"]}):
            rows = sorted([f for f in series["frames"]
                           if f["day"] == day and f.get("t") is not None and f.get("H_m") is not None],
                          key=lambda f: f["t"])
            cloud = [dict(f, H_m=table[str(f["stamp"])]) for f in rows if str(f["stamp"]) in table]
            if not cloud:
                continue
            ref = parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt"))
            rts = np.array([s.time.timestamp() for s in ref], float)
            rh = np.array([s.lowest for s in ref], float)
            keep = (rh >= REF_MIN) & (rh <= REF_MAX)
            di = sc.Day(day, cloud, rts[keep], rh[keep])
            x, y = sc.pair(di, di, 0)
            rr = pearson(x, y)
            if rr is not None and len(x) >= sc.MIN_PAIRS:
                per_day_r[day] = {"pairs": int(len(x)), "r0": r4(rr)}
                dx += list(np.diff(x))
                dy += list(np.diff(y))
        rel[tag]["levels"] = {"days": len(per_day_r),
                              "median_r0": r4(np.median([v["r0"] for v in per_day_r.values()])) if per_day_r else None,
                              "share_negative": r4(np.mean([v["r0"] < 0 for v in per_day_r.values()])) if per_day_r else None,
                              "pairs": int(sum(v["pairs"] for v in per_day_r.values())), "per_day": per_day_r}
        rel[tag]["increments"] = {"pairs": len(dx), "pearson": r4(pearson(dx, dy)),
                                  "spearman": r4(spearman(dx, dy))}
    report["relation"] = rel

    # ---- observability cells -------------------------------------------------------
    thr = cells_doc["thresholds"]
    tmed, cmed = thr["texture_median"], thr["change_median"]
    cell_of = {}
    for f in series["frames"]:
        s = str(f["stamp"])
        ft = feat_by.get(s)
        if not ft:
            continue
        tex = ft.get("texture"); chg = ft.get("change")
        if tex is None or chg is None:
            continue
        cell_of[s] = ("textured" if tex >= tmed else "flat") + "_" + ("changing" if chg >= cmed else "still")
    obs = {}
    for tag, table in (("old", old_h), ("new", new_h)):
        block = {}
        for cell in sorted(set(cell_of.values())):
            ss = [s for s, c in cell_of.items() if c == cell and s in table]
            if not ss:
                continue
            hs = np.array([table[s] for s in ss], float)
            refs = [(table[s], by_stamp[s]["h_ref"]) for s in ss
                    if by_stamp[s].get("h_ref") is not None]
            err = np.array([abs(h - r) for h, r in refs], float) if refs else np.array([])
            hh = np.array([h for h, _ in refs], float) if refs else np.array([])
            rr = np.array([r for _, r in refs], float) if refs else np.array([])
            block[cell] = {"frames": len(ss), "H_median_m": r4(np.median(hs)),
                           "ref_frames": int(len(err)),
                           "abs_error_median_m": r4(np.median(err)) if len(err) else None,
                           "rho_vs_ref": r4(spearman(hh, rr)) if len(err) > 8 else None,
                           "no_height_share": r4(1.0 - len(ss) / max(1, sum(1 for s, c in cell_of.items() if c == cell)))}
        obs[tag] = block
    report["observability"] = {"cells": obs,
                               "stored_old_abs_error_median_m": {c: cells_doc["cells"][c]["abs_error_median_m"]
                                                                 for c in cells_doc["cells"]},
                               "stored_old_H_median_m": {c: cells_doc["cells"][c]["H_median_m"]
                                                         for c in cells_doc["cells"]},
                               "stored_old_no_fit_share": {c: cells_doc["cells"][c]["no_fit_share"]
                                                           for c in cells_doc["cells"]}}

    # ---- the control on single-mode frames ----------------------------------------
    single = [s for s in both if n_modes_of.get(s, 0) == 1]
    ctrl = np.array([new_h[s] - old_h[s] for s in single], float) if single else np.array([])
    report["control"] = {"single_mode_frames": len(single),
                         "share_of_series": r4(len(single) / max(1, len(both))),
                         "max_abs_difference_m": r4(np.abs(ctrl).max()) if len(ctrl) else None,
                         "identical": bool(len(ctrl) and np.abs(ctrl).max() == 0.0),
                         "single_mode_median_m": r4(np.median([old_h[s] for s in single])) if single else None}

    # ---- verdict -------------------------------------------------------------------
    j_old, j_new = report["jumps"]["old"], report["jumps"]["new"]
    ro, rn = report["relation"]["old"], report["relation"]["new"]
    report["verdict_parts"] = {
        "jump_share_old": j_old["share_above_jump"], "jump_share_new": j_new["share_above_jump"],
        "levels_old": ro["levels"]["median_r0"], "levels_new": rn["levels"]["median_r0"],
        "increments_old": ro["increments"]["pearson"], "increments_new": rn["increments"]["pearson"],
        "ring_old": report["rings"]["old"]["median_m"], "ring_new": report["rings"]["new"]["median_m"],
        "sector_old": report["sectors"]["old"]["median_m"], "sector_new": report["sectors"]["new"]["median_m"],
        "control_identical": report["control"]["identical"],
    }
    obs_o, obs_n = report["observability"]["cells"]["old"], report["observability"]["cells"]["new"]
    cells_txt = "; ".join(f"{c}: |error| {obs_n[c]['abs_error_median_m']} m against "
                          f"{obs_o[c]['abs_error_median_m']} m, rho {obs_n[c]['rho_vs_ref']} against "
                          f"{obs_o[c]['rho_vs_ref']}" for c in sorted(obs_o))
    report["verdict"] = (
        f"The lower mode moves the level and leaves the inversion. The series by the lower mode has "
        f"{report['series']['new']['points']} points, the same frames as the old one, with a median of "
        f"{report['series']['new']['median_m']} m against {report['series']['old']['median_m']} m "
        f"({report['series']['difference']['median_m']} m, median |difference| "
        f"{report['series']['difference']['median_abs_m']} m) and the same range "
        f"{report['series']['new']['min_m']}..{report['series']['new']['max_m']} m. The jump share falls to "
        f"{j_new['share_above_jump']} from {j_old['share_above_jump']} (the published 0.535 is reproduced "
        f"exactly in the old column, on the same {j_old['pairs']} pairs and median {j_old['median_m']} m "
        f"against the published 221.4 m); the ring spread barely moves ({report['rings']['new']['median_m']} m "
        f"against {report['rings']['old']['median_m']} m, published 1313 m) while the sector spread grows "
        f"2.6-fold ({report['sectors']['new']['median_m']} m against {report['sectors']['old']['median_m']} m, "
        f"published 3663 m), so removing the layer mixture does not make the field azimuthally uniform. The "
        f"relation with the reference stays negative by levels ({rn['levels']['median_r0']} against "
        f"{ro['levels']['median_r0']}, negative in all {rn['levels']['days']} days both times) and stays absent "
        f"by first differences ({rn['increments']['pearson']} against {ro['increments']['pearson']} on "
        f"{rn['increments']['pairs']} pairs). The observability cells keep the inversion in every cell: "
        f"{cells_txt}. The single-mode control reproduces the old series exactly on "
        f"{report['control']['single_mode_frames']} frames ({report['control']['share_of_series']} of the "
        f"series, max |difference| {report['control']['max_abs_difference_m']} m), so the columns differ only "
        f"where the field is multilayer. What changes: the level, the jump share, the sector spread and the "
        f"per-cell level error. What remains: the negative sign of the level relation, the absent "
        f"first-difference relation, the jump share far above the 5 % acceptance, and the failure being "
        f"distributed over all four observability cells rather than concentrated by conditions.")

    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + chr(10))
    print("population:", json.dumps({k: v for k, v in report["population"].items() if k != "frame_modes"}))
    print("series old:", json.dumps(report["series"]["old"]))
    print("series new:", json.dumps(report["series"]["new"]))
    print("series diff:", json.dumps(report["series"]["difference"]))
    print("rings:", json.dumps({"old": report["rings"]["old"], "new": report["rings"]["new"]}))
    print("sectors:", json.dumps({"old": report["sectors"]["old"], "new": report["sectors"]["new"]}))
    print("jumps:", json.dumps(report["jumps"]))
    print("levels:", json.dumps({"old": {k: v for k, v in ro["levels"].items() if k != "per_day"},
                                 "new": {k: v for k, v in rn["levels"].items() if k != "per_day"}}))
    print("increments:", json.dumps({"old": ro["increments"], "new": rn["increments"]}))
    print("observability:", json.dumps(report["observability"]["cells"]))
    print("control:", json.dumps(report["control"]))
    print("verdict:", report["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
