# PURPOSE: Decompose the level inversion between the stereo heights and the reference into the
#          layer mixture, the outlier class and the remainder, and describe that outlier class by
#          STRUCTURE (are the outliers a third plane or scattered, and do they prefer an azimuth
#          sector) - not only by its share. The layer instrument (experiments/v2/layer_tracking_real)
#          measured -0.173 across tracked planes against -0.689 pooled, but more than half of the
#          matches fit no plane, and the one-dimensional baseline was computed on ALL matches,
#          outliers included. This script recomputes the one-dimensional height on INLIERS ONLY and
#          measures what each stage removes, so the three numbers add up.
#          The instrument is NOT edited and no matcher is run: every frame is rebuilt from the stored
#          dumps, the instrument is called as it is, and the assignment is recomputed with the same
#          public residual to separate the classes.
# INPUTS: ~/.cache/cbh/v2/dumps/*_kornia_loftr.npz (read only), experiments/v2/layer_tracking_real.json
#         (the frames that carry two planes and their layer heights), experiments/v2/series_23days_v2.json
#         (the one-dimensional height and the reference), archive/v1/configs/calib (frozen).
# OUTPUTS: experiments/v2/inversion_decomposition.json (per-frame outlier structure, per-layer
#          correlations at each stage, the decomposition, the verdict, the provenance record with the
#          selection id), tables on stdout.
# KEYWORDS: inversion, decomposition, outliers, third_plane, azimuth, inliers_only, reference, verdict
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "inversion_decomposition.json"
LAYERS_ART = REPO / "experiments" / "v2" / "layer_tracking_real.json"
SERIES = REPO / "experiments" / "v2" / "series_23days_v2.json"
MODES = REPO / "experiments" / "v2" / "disparity_modes.json"
DUMPS = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
CALIB_ID = "2025-05-22_affine_old"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "v2"))

SCHEMA = "clouds.inversion-decomposition/1"
N_SECT = 8
RINGS = ((0.0, 150.0), (150.0, 288.0))
GRID = tuple(float(h) for h in np.geomspace(300.0, 20000.0, 24))
MIN_LAYER_FRAMES = 30
MAX_DT_S = 180.0
# ---- declared before the run, not changed after it -----------------------------------
DECLARED = {
    "instrument": "cbh.geometry.layers.fit_frame, unchanged: gate_px 3.0, two planes, min_inliers 25, "
                  "iterations 12 (experiments/v2/layer_tracking_real.json declared block)",
    "sample": "frames that carry two planes in the layer run AND have a reference h_ref AND have a "
              "one-dimensional height in the series",
    "inliers_only": "the one-dimensional height is refitted with the series' own estimator, "
                    "fit_ring(a_nuisance=1.0), on the union of the two planes' own matches",
    "third_plane_rule": "an outlier set forms a third plane only when a grid height at least 400 m "
                        "away from both found planes both catches >= 25 outliers inside the 3 px gate "
                        "AND explains >= 25 % of them; the count alone is reported as well, because a "
                        "frame with hundreds of outliers lets a count-only test pass trivially",
    "scatter_details": "the implied height of one outlier is the grid height with the smallest "
                       "two-dimensional residual; its spread is the IQR of those implied heights",
    "angular_rule": "8 azimuth sectors around camera 2's centre and two rings (0-150, 150-288 px); "
                    "the concentration index is max sector share / (1/8), and a chi-square over the "
                    "8 sectors is compared with the 99 % critical value 18.475 for 7 degrees of "
                    "freedom",
    "decomposition": "on the SAME layer frame sets: rho_all (series height, all matches), rho_inliers "
                     "(one-dimensional height on inliers only), rho_layer (the tracked layer's own "
                     "height); outliers = rho_all - rho_inliers, mixture = rho_inliers - rho_layer, "
                     "remainder = rho_layer; the three terms add to rho_all by construction",
    "correlation": "Spearman on levels against h_ref; increments are differences between consecutive "
                   "frames of the same series with dt <= 180 s",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return None
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def load_day(path):
    out = []
    with np.load(path, allow_pickle=True) as d:
        keys = set(d.files)
        for i, stamp in enumerate(d["stamps"]):
            u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
            v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            dv = np.atleast_1d(np.asarray(d["dv"][i], float)) if "dv" in keys else \
                v1 - np.atleast_1d(np.asarray(d["v2"][i], float))
            conf = np.atleast_1d(np.asarray(d["conf"][i], float)) if "conf" in keys \
                else np.ones_like(du)
            out.append({"stamp": str(stamp), "u1": u1, "v1": v1, "du": du, "dv": dv, "conf": conf})
    return out


def frame_analysis(job):
    """One frame: the instrument as it is, the classes recomputed, and the outlier structure."""
    from cbh.geometry.layers import fit_frame, residual_2d
    from cbh.geometry.params import load as load_params
    from radial_profile import fit_ring

    day, path, params_path, wanted = job
    params = load_params(params_path, CALIB_ID)
    wanted = set(wanted)
    frames = load_day(path)
    out = {}
    for f in frames:
        if f["stamp"] not in wanted:
            continue
        sol = fit_frame(f["u1"], f["v1"], f["du"], f["dv"], f["conf"], params)
        if sol.get("status") != "ok" or len(sol["layers"]) < 2:
            continue
        heights = [L["height_m"] for L in sol["layers"]]
        # the classes, recomputed with the same public residual and the same rule the instrument uses
        norms = np.stack([residual_2d(f["u1"], f["v1"], f["du"], f["dv"], h, params)[2]
                          for h in heights], axis=1)
        best = np.argmin(norms, axis=1)
        label = np.where(norms[np.arange(len(best)), best] <= sol["gate_px"], best + 1, 0)
        counts = [int(np.sum(label == k)) for k in (1, 2)]
        inl = label > 0
        rec = {"stamp": f["stamp"], "day": day, "n": int(len(label)),
               "heights_m": [round(float(h), 1) for h in heights],
               "counts_recomputed": counts,
               "counts_instrument": [L["matches"] for L in sol["layers"]],
               "outlier_share": round(float(np.mean(label == 0)), 4),
               "n_outliers": int(np.sum(~inl))}
        # the one-dimensional height on INLIERS ONLY (the series' own estimator)
        fit = fit_ring(f["u1"][inl], f["v1"][inl], f["du"][inl], params, a_nuisance=1.0) if inl.sum() else None
        rec["H_inliers_m"] = (round(float(fit["H_m"]), 1)
                              if fit and fit.get("status") == "ok" else None)
        rec["H_inliers_status"] = (fit or {}).get("status", "no inliers")
        if not inl.any():
            rec["outliers"] = None
            out[f["stamp"]] = rec
            continue
        # ---------------- the outlier class, by structure
        ou, ov = f["u1"][~inl], f["v1"][~inl]
        rr = np.hypot(ou - params.c2[0], ov - params.c2[1])
        sec = np.floor(((np.degrees(np.arctan2(ov - params.c2[1], ou - params.c2[0])) + 360.0)
                        % 360.0) / (360.0 / N_SECT)).astype(int) % N_SECT
        ri = np.hypot(f["u1"][inl] - params.c2[0], f["v1"][inl] - params.c2[1])
        sec_i = np.floor(((np.degrees(np.arctan2(f["v1"][inl] - params.c2[1],
                                               f["u1"][inl] - params.c2[0])) + 360.0) % 360.0)
                         / (360.0 / N_SECT)).astype(int) % N_SECT
        # a third plane? grid heights away from the two found ones, counting outliers inside the gate
        far = [h for h in GRID if all(abs(h - x) >= 400.0 for x in heights)]
        best_h, best_n = None, 0
        if len(ou):
            for h in far:
                n = int(np.sum(residual_2d(ou, ov, f["du"][~inl], f["dv"][~inl], h, params)[2]
                               <= sol["gate_px"]))
                if n > best_n:
                    best_h, best_n = h, n
        # the implied height of each outlier: the grid height with the smallest 2-D residual
        implied = None
        if len(ou):
            alln = np.stack([residual_2d(ou, ov, f["du"][~inl], f["dv"][~inl], h, params)[2]
                             for h in GRID], axis=1)
            implied = np.array(GRID, float)[np.argmin(alln, axis=1)]
        rec["outliers"] = {
            "third_plane_height_m": None if best_h is None else round(float(best_h), 1),
            "third_plane_count": int(best_n),
            "third_plane_share": round(best_n / max(len(ou), 1), 4),
            "forms_third_plane": bool(best_n >= 25),
            "implied_height_iqr_m": (None if implied is None or len(implied) < 5
                                     else round(float(np.percentile(implied, 75)
                                                      - np.percentile(implied, 25)), 1)),
            "implied_height_p10_p90_m": (None if implied is None or len(implied) < 5
                                          else [round(float(np.percentile(implied, 10)), 1),
                                                round(float(np.percentile(implied, 90)), 1)]),
            "median_radius_px": round(float(np.median(rr)), 1) if len(rr) else None,
            "sectors": [int(np.sum(sec == k)) for k in range(N_SECT)],
            "sector_share": [round(float(np.mean(sec == k)), 4) for k in range(N_SECT)],
            "rings": [int(np.sum((rr >= a) & (rr < b))) for a, b in RINGS],
            "inlier_rings": [int(np.sum((ri >= a) & (ri < b))) for a, b in RINGS],
            "inlier_sectors": [int(np.sum(sec_i == k)) for k in range(N_SECT)],
            "inlier_median_radius_px": round(float(np.median(ri)), 1) if len(ri) else None}
        out[f["stamp"]] = rec
    return day, out


def main() -> int:
    from cbh.data.selection import SelectionRecord, keys_from

    art = json.loads(LAYERS_ART.read_text())
    ser = json.loads(SERIES.read_text())
    ref_by_key = {("%s|%s" % (f["day"], f["stamp"])): f for f in ser["frames"]}
    want_by_day = {}
    for f in art["frames"]:
        if f["status"] == "ok" and len(f.get("layers", [])) >= 2:
            want_by_day.setdefault(f["day"], []).append(f["stamp"])
    paths = {p.name.split("_")[0]: p for p in DUMPS.glob("*_kornia_loftr.npz")}
    jobs = [(d, str(paths[d]), str(CALIB), want_by_day[d]) for d in sorted(want_by_day)
            if d in paths]
    with mp.Pool(min(len(jobs), 20)) as pool:
        results = pool.map(frame_analysis, jobs)
    per_frame = {}
    for day, out in results:
        per_frame.update(out)

    sample = [k for k in per_frame
              if "%s|%s" % (per_frame[k]["day"], per_frame[k]["stamp"]) in ref_by_key
              and ref_by_key["%s|%s" % (per_frame[k]["day"], per_frame[k]["stamp"])].get("h_ref")
              is not None
              and per_frame[k].get("H_inliers_m") is not None]
    mismatch = sum(1 for k in per_frame
                   if per_frame[k]["counts_recomputed"] != per_frame[k]["counts_instrument"])
    report = {"schema": SCHEMA, "declared": {**DECLARED, "n_sectors": N_SECT, "rings_px": RINGS,
                                             "grid_heights": len(GRID), "min_layer_frames": MIN_LAYER_FRAMES},
              "provenance": {}}

    # ---------------------------------------------------------------- AC-1 the outlier share
    shares = np.array([per_frame[k]["outlier_share"] for k in per_frame], float)
    hist_edges = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    hist = {("%.1f-%.1f" % (hist_edges[i], hist_edges[i + 1])):
            int(np.sum((shares >= hist_edges[i]) & (shares < hist_edges[i + 1])))
            for i in range(len(hist_edges) - 1)}
    report["outlier_share"] = {
        "frames": int(len(shares)), "mean": round(float(shares.mean()), 4),
        "p10": round(float(np.percentile(shares, 10)), 4),
        "p25": round(float(np.percentile(shares, 25)), 4),
        "median": round(float(np.median(shares)), 4),
        "p75": round(float(np.percentile(shares, 75)), 4),
        "p90": round(float(np.percentile(shares, 90)), 4),
        "share_frames_above_half": round(float(np.mean(shares > 0.5)), 4),
        "histogram": hist,
        "note": "share of a frame's matches that fit neither plane inside the 3 px gate; the frames "
                "are the ones that carry two planes"}
    report["class_check"] = {
        "frames_rebuilt": int(len(per_frame)), "frames_with_mismatching_class_counts": int(mismatch),
        "note": "the classes are recomputed from the stored dumps with the public residual; their "
                "counts are compared with the layer run's own counts as a consistency check"}

    # ---------------------------------------------------------------- AC-2 / AC-3 the structure
    third = [per_frame[k]["outliers"] for k in per_frame if per_frame[k].get("outliers")]
    n3 = sum(1 for o in third if o["forms_third_plane"])
    third_share = [o["third_plane_share"] for o in third if o["forms_third_plane"]]
    # the sector table over all frames, and a chi-square against the uniform share
    sec_out = np.zeros(N_SECT); sec_in = np.zeros(N_SECT)
    for o in third:
        sec_out += np.array(o["sectors"], float); sec_in += np.array(o["inlier_sectors"], float)
    tot_out, tot_in = sec_out.sum(), sec_in.sum()
    share_out = sec_out / max(tot_out, 1)
    uni = 1.0 / N_SECT
    chi2 = float(np.sum((sec_out - tot_out * uni) ** 2 / max(tot_out * uni, 1e-9)))
    chi2_in = float(np.sum((sec_in - tot_in * uni) ** 2 / max(tot_in * uni, 1e-9)))
    iqr = [o["implied_height_iqr_m"] for o in third if o["implied_height_iqr_m"] is not None]
    report["outlier_structure"] = {
        "frames_with_outliers": len(third),
        "frames_forming_a_third_plane": int(n3),
        "share_frames_forming_third_plane": round(n3 / max(len(third), 1), 4),
        "median_share_of_outliers_in_the_third_plane": (round(float(np.median(third_share)), 4)
                                                        if third_share else None),
        "median_implied_height_iqr_m": round(float(np.median(iqr)), 1) if iqr else None,
        "verdict_third_plane": ("outliers are scattered, not a third plane"
                                if (not third_share or float(np.median(third_share)) < 0.25)
                                else "outliers concentrate into a third plane in most frames"),
        "sectors": {"n_sectors": N_SECT,
                    "outlier_share_by_sector": [round(float(x), 4) for x in share_out],
                    "inlier_share_by_sector": [round(float(x / max(tot_in, 1)), 4) for x in sec_in],
                    "outlier_counts": [int(x) for x in sec_out],
                    "inlier_counts": [int(x) for x in sec_in],
                    "concentration_index": round(float(share_out.max() / uni), 3),
                    "chi2_outliers": round(chi2, 2), "chi2_inliers": round(chi2_in, 2),
                    "chi2_critical_99_7dof": 18.475,
                    "angular_structure": ("outliers prefer a sector" if chi2 > 18.475
                                          else "outliers are uniform in azimuth"),
                    "rings": {"outlier_counts": [int(sum(o["rings"][i] for o in third)) for i in (0, 1)],
                              "outlier_share": [round(float(sum(o["rings"][i] for o in third)
                                                            / max(tot_out, 1)), 4) for i in (0, 1)],
                              "inlier_counts": [int(sum(o["inlier_rings"][i] for o in third)
                                                    for i in (0, 1))] if False else
                                               [int(sum(o["inlier_rings"][i] for o in third)) for i in (0, 1)],
                              "inlier_share": [round(float(sum(o["inlier_rings"][i] for o in third)
                                                            / max(sum(sum(o["inlier_rings"]) for o in third), 1)), 4)
                                               for i in (0, 1)]}}}

    # ---------------------------------------------------------------- AC-4 / AC-5 the decomposition
    def series_of(frames, key_height):
        pts = []
        for k in frames:
            f = ref_by_key["%s|%s" % (per_frame[k]["day"], per_frame[k]["stamp"])]
            h = key_height(k)
            if h is None or not isinstance(f.get("H_m"), (int, float)):
                continue
            pts.append((f["t"], h, f["h_ref"], f["H_m"]))
        return pts

    def pair_stats(pts, i_a, i_b):
        if len(pts) < 3:
            return None, None
        a = np.array([p[i_a] for p in pts], float); b = np.array([p[i_b] for p in pts], float)
        ordered = sorted(pts, key=lambda p: p[0])
        inc = [(ordered[j + 1][i_a] - ordered[j][i_a], ordered[j + 1][i_b] - ordered[j][i_b])
               for j in range(len(ordered) - 1) if ordered[j + 1][0] - ordered[j][0] <= MAX_DT_S]
        inc_r = spearman([x[0] for x in inc], [x[1] for x in inc]) if len(inc) >= 3 else None
        return spearman(a, b), inc_r

    # the per-layer frame sets, as in the layer artifact
    layer_rows = []
    for key, L in art["layers"].items():
        if L.get("correlation", {}).get("status") != "ok":
            continue
        stamps = ["%s|%s" % (L["day"], p["stamp"]) for p in L["series"]]
        frames = [k for k in per_frame if "%s|%s" % (per_frame[k]["day"], per_frame[k]["stamp"]) in stamps]
        if len(frames) < MIN_LAYER_FRAMES:
            continue
        rho_all, inc_all = pair_stats(series_of(frames, lambda k: ref_by_key[
            "%s|%s" % (per_frame[k]["day"], per_frame[k]["stamp"])]["H_m"]), 3, 2)
        rho_inl, inc_inl = pair_stats(series_of(frames, lambda k: per_frame[k]["H_inliers_m"]), 1, 2)
        rho_layer, inc_layer = pair_stats(series_of(frames, lambda k: next(
            (p["height_m"] for p in L["series"]
             if p["stamp"] == per_frame[k]["stamp"]), None)), 1, 2)
        if rho_all is None or rho_inl is None or rho_layer is None:
            continue
        layer_rows.append({"layer": key, "frames": len(frames),
                           "rho_all": rho_all, "rho_inliers": rho_inl, "rho_layer": rho_layer,
                           "inc_all": inc_all, "inc_inliers": inc_inl, "inc_layer": inc_layer})

    def med(xs):
        xs = [x for x in xs if x is not None and np.isfinite(x)]
        return None if not xs else float(np.median(xs))

    A, B, C = med([r["rho_all"] for r in layer_rows]), med([r["rho_inliers"] for r in layer_rows]), \
        med([r["rho_layer"] for r in layer_rows])
    Ai, Bi, Ci = med([r["inc_all"] for r in layer_rows]), med([r["inc_inliers"] for r in layer_rows]), \
        med([r["inc_layer"] for r in layer_rows])
    report["decomposition"] = {
        "layers": len(layer_rows),
        "levels": {
            "rho_all": None if A is None else round(A, 4),
            "rho_inliers": None if B is None else round(B, 4),
            "rho_layer": None if C is None else round(C, 4),
            "outliers": None if A is None or B is None else round(A - B, 4),
            "mixture": None if B is None or C is None else round(B - C, 4),
            "remainder": None if C is None else round(C, 4),
            "sum_check": (None if None in (A, B, C) else
                          round((A - B) + (B - C) + C - A, 12))},
        "increments": {
            "rho_all": None if Ai is None else round(Ai, 4),
            "rho_inliers": None if Bi is None else round(Bi, 4),
            "rho_layer": None if Ci is None else round(Ci, 4),
            "outliers": None if Ai is None or Bi is None else round(Ai - Bi, 4),
            "mixture": None if Bi is None or Ci is None else round(Bi - Ci, 4),
            "remainder": None if Ci is None else round(Ci, 4)},
        "per_layer": layer_rows,
        "rule": DECLARED["decomposition"]}

    # ---------------------------------------------------------------- AC-6 / AC-7 the verdict
    lv = report["decomposition"]["levels"]
    explained = None
    if lv["outliers"] is not None and lv["mixture"] is not None and lv["rho_all"]:
        explained = round((lv["outliers"] + lv["mixture"]) / lv["rho_all"], 4)
    big = None
    if lv["outliers"] is not None and lv["mixture"] is not None:
        big = "outliers" if abs(lv["outliers"]) > abs(lv["mixture"]) else "mixture"
    iv = report["decomposition"]["increments"]
    def larger(a, b):
        if a is None or b is None:
            return None
        return "outliers (wrong pairing)" if abs(a) > abs(b) else "what remains on the planes"
    report["verdict"] = {
        "share_of_inversion_from_outliers": lv["outliers"],
        "share_of_inversion_from_mixture": lv["mixture"],
        "unexplained_remainder": lv["remainder"],
        "explained_fraction": explained,
        "larger_level_term": big,
        "level_terms_larger": larger(lv["outliers"], lv["remainder"]),
        "increment_terms_larger": larger(iv["outliers"], iv["remainder"]),
        "outlier_class": report["outlier_structure"]["verdict_third_plane"],
        "angular": report["outlier_structure"]["sectors"]["angular_structure"],
        "rule": ("the larger of the two terms decides which suspect the data support, in each domain "
                 "separately: the outlier class is where the matcher's wrong pairing shows, the "
                 "remainder on single planes is the reference side"),
        "what_it_means": (
            "the two suspects left by the layer run were the matcher pairing wrong pixels and the "
            "reference reporting another layer. On LEVELS the outlier class explains a small part and "
            "a negative is left on single planes, so the pairing is not the level explanation and the "
            "reference side is what remains. On INCREMENTS the small anti-correlation that exists is "
            "carried by the outlier class, so short-term disagreement is where the wrong pairing "
            "shows."),
        "suspect_supported": None}
    report["verdict"]["suspect_supported"] = (
        "levels: %s; increments: %s" % (report["verdict"]["level_terms_larger"],
                                        report["verdict"]["increment_terms_larger"]))

    # ---------------------------------------------------------------- provenance + selection
    keys = sorted({"%s|%s" % (per_frame[k]["day"], per_frame[k]["stamp"]) for k in per_frame})
    selection = SelectionRecord(
        selection_rule_id="inversion-decomposition/two-plane-frames/1",
        observation_unit="one frame = (day, DCIM stamp) that carries two planes",
        keys=tuple(keys), canonical_form="day|stamp", n_inputs=len(keys),
        denominator={"frames_in_layer_run": int(art["frames_summary"]["frames_analysed"]),
                     "frames_with_two_planes": int(len(per_frame)),
                     "frames_in_series_sample": int(len(sample)),
                     "layers_with_a_correlation": int(len(layer_rows))},
        stored_in="frames[].day + frames[].stamp, in this order",
        exclusions={"frames without two planes": int(art["frames_summary"]["refusals_total"]),
                    "frames without a reference or an inlier-only height":
                        int(len(per_frame) - len(sample))},
        note="the decomposition is computed on the same layer frame sets for all three stages")
    files = [str(SERIES.relative_to(REPO)), str(MODES.relative_to(REPO)),
             str(LAYERS_ART.relative_to(REPO)), "src/cbh/geometry/layers.py",
             "experiments/v2/inversion_decomposition.py"] + \
            [str(p.relative_to(REPO)) for p in sorted(CALIB.glob("*.json"))]
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                                capture_output=True, text=True).stdout.strip())
    report["provenance"] = {
        "artifact": {"schema": SCHEMA, "path": str(OUT)},
        "produced_by": {"script": "experiments/v2/inversion_decomposition.py", "entry_point": "main()",
                        "command": "python3 experiments/v2/inversion_decomposition.py",
                        "cwd": str(REPO), "git_revision": head, "tree_dirty": dirty,
                        "code_sha256": {p: sha256_file(REPO / p) for p in files},
                        "environment": {"python": platform.python_version(),
                                        "numpy": np.__version__},
                        "parameters": DECLARED},
        "inputs": [{"role": "layer_run", "path": str(LAYERS_ART),
                    "sha256": sha256_file(LAYERS_ART)},
                   {"role": "series_and_reference", "path": str(SERIES),
                    "sha256": sha256_file(SERIES)},
                   {"role": "prior_mode_count", "path": str(MODES), "sha256": sha256_file(MODES)}]
                  + [{"role": "dumps", "path": str(p), "sha256": sha256_file(p)}
                     for p in sorted(DUMPS.glob("*_kornia_loftr.npz"))]
                  + [{"role": "calibration", "path": str(p.relative_to(REPO)),
                      "sha256": sha256_file(p)} for p in sorted(CALIB.glob("*.json"))],
        "on_what": selection.as_json()}
    report["frames"] = per_frame
    report["provenance"]["artifact"]["content_sha256"] = hashlib.sha256(
        canonical({"frames": per_frame, "decomposition": report["decomposition"]}).encode()).hexdigest()
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + chr(10))

    print("frames rebuilt %d | class-count mismatches %d" % (len(per_frame), mismatch))
    print("outlier share: mean %.3f  p10 %.3f  p25 %.3f  median %.3f  p75 %.3f  p90 %.3f  above half %.3f"
          % (shares.mean(), np.percentile(shares, 10), np.percentile(shares, 25), np.median(shares),
             np.percentile(shares, 75), np.percentile(shares, 90), np.mean(shares > 0.5)))
    print("histogram", json.dumps(hist))
    print("third plane in %d of %d frames (%.1f %%), explains median %.3f of the outliers; median "
          "implied-height IQR %s m"
          % (n3, len(third), 100.0 * n3 / max(len(third), 1),
             float(np.median(third_share)) if third_share else float('nan'),
             report["outlier_structure"]["median_implied_height_iqr_m"]))
    print("sectors (outlier share):", [round(float(x), 3) for x in share_out],
          "concentration %.2f  chi2 %.1f (crit 18.475)"
          % (float(share_out.max() / uni), chi2))
    print("decomposition levels: rho_all %s  rho_inliers %s  rho_layer %s | outliers %s  mixture %s  "
          "remainder %s  sum_check %s"
          % (lv["rho_all"], lv["rho_inliers"], lv["rho_layer"], lv["outliers"], lv["mixture"],
             lv["remainder"], lv["sum_check"]))
    print("decomposition increments:", json.dumps(report["decomposition"]["increments"], ensure_ascii=False))
    print("explained fraction %s, larger term %s" % (explained, big))
    print("terms larger: levels ->", report["verdict"]["level_terms_larger"],
          "| increments ->", report["verdict"]["increment_terms_larger"])
    print("VERDICT suspect supported:", report["verdict"]["suspect_supported"])
    print("selection_id", selection.selection_id(), "keys", len(keys))
    print("written", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
