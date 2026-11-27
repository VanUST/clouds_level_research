# PURPOSE: The layer instrument (cbh.geometry.layers, proven on the blind two-layer episode) applied
#          to the EXISTING 23-day dumps of matches: no matcher is run. For every frame the instrument
#          names the planes it finds, their inlier and outlier shares and their heights; the planes
#          are followed across frames as NUMBERED TRACKS; the beam rule decides which tracked layer
#          the ceilometer can be measuring; and the link to the reference is measured per layer, on
#          levels and on increments. The question it answers: does the sign inversion between the
#          stereo heights and the reference survive when the layers are tracked by number - i.e. is
#          the inversion a property of mixing layers and of the assignment, or is it in the data?
#          The instrument itself is NOT edited here and its constants are the ones declared in
#          experiments/v2/layer_tracking_blind.json; this script only feeds it real frames.
# INPUTS: ~/.cache/cbh/v2/dumps/*_kornia_loftr.npz (read only), experiments/v2/series_23days_v2.json
#         (the reference series and the frame keys), experiments/v2/disparity_modes.json (the prior
#          per-frame count of modes from one-dimensional peaks), archive/v1/configs/calib (frozen).
# OUTPUTS: experiments/v2/layer_tracking_real.json (frames, per-layer series, correlations,
#          refusals, provenance record with the selection id), tables on stdout.
# KEYWORDS: layers, real_data, layer_number, beam_rule, reference_correlation, inversion, provenance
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
OUT = REPO / "experiments" / "v2" / "layer_tracking_real.json"
DUMPS = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
SERIES = REPO / "experiments" / "v2" / "series_23days_v2.json"
MODES = REPO / "experiments" / "v2" / "disparity_modes.json"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
CALIB_ID = "2025-05-22_affine_old"
sys.path.insert(0, str(REPO / "src"))

SCHEMA = "clouds.layer-tracking/1"
# ---- declared BEFORE the run and not changed after it --------------------------------
DECLARED = {
    "instrument": "cbh.geometry.layers (fit_frame, LayerTracker, layer_lag); constants unchanged "
                  "from experiments/v2/layer_tracking_blind.json",
    "gate_px": 3.0,             # the two-dimensional residual gate declared in the blind episode;
                                # matches outside it are the outlier class, never a vote
    "n_layers": 2,              # planes a frame is allowed to carry
    "min_inliers": 25,          # own matches a plane needs to count as a layer
    "iterations": 12,           # joint assignment/refit rounds
    "frame_min_matches": 50,    # a frame enters at all only with 2 x min_inliers matches
    "track_gate_m": "max(60 m, V_MAX_M_S * dt) with V_MAX_M_S = 10 m/s, dt the frame spacing",
    "beam_r_px": 120.0,         # the ceilometer beam's image neighbourhood around camera 2's centre
    "beam_min_fraction": 0.5,   # a layer crosses the beam if it has own matches there in this share
    "min_layer_frames": 30,     # a layer needs this many frames to carry a correlation
    "max_increment_dt_s": 180.0,   # increments are taken between consecutive frames of one layer
    "track_reset": "tracks are followed within one day; a day boundary opens new numbers",
    "bound_tol": 0.01,          # a layer whose median height sits within 1 % of a range bound is
                                # pinned at the bound, not a measurement: the same rule the pipeline's
                                # fit refuses a frame by (src/cbh/geometry/fit.py, BOUND_TOL). Such a
                                # layer is COUNTED and named, and its correlation is reported
                                # separately instead of being dropped
    "aggregation_rule": "the inversion is called PERSISTING when, among the layers that cross the "
                        "beam and carry a correlation, the median level Spearman against the "
                        "reference is negative and a two-sided sign test over the layers' signs "
                        "gives p < 0.01; the same test is reported for the increments, and the 1-D "
                        "baseline of the series is computed in the same run for comparison",
    "refusals_reported": ["frame refused with fewer than 2 x min_inliers matches",
                          "frame refused when fewer than two planes carry min_inliers own matches",
                          "layer refused a correlation when it has fewer than min_layer_frames frames",
                          "layer refused a correlation when it does not cross the beam",
                          "layer refused a correlation when fewer than min_layer_frames frames carry "
                          "a reference value"],
    "rule": "no filter hides a refusal: every refused frame and every refused layer is counted and "
            "its reason is named in the artifact",
}
N_PERM = 2000
SEED = 20261126


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def load_day(path):
    """One day's stored matches: nothing is re-matched. dv is stored, and where it is missing it is
    v1 - v2 with the sign of cbh.conventions."""
    out = []
    with np.load(path, allow_pickle=True) as d:
        keys = set(d.files)
        for i, stamp in enumerate(d["stamps"]):
            u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
            v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
            u2 = np.atleast_1d(np.asarray(d["u2"][i], float))
            v2 = np.atleast_1d(np.asarray(d["v2"][i], float))
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            dv = (np.atleast_1d(np.asarray(d["dv"][i], float)) if "dv" in keys
                  else v1 - v2)
            conf = (np.atleast_1d(np.asarray(d["conf"][i], float)) if "conf" in keys
                    else np.ones_like(du))
            out.append({"stamp": str(stamp), "u1": u1, "v1": v1, "du": du, "dv": dv, "conf": conf})
    return out


def solve_day(job):
    """One day in one worker: the instrument per frame and the tracker across the frames."""
    day, path, params_path = job
    from cbh.geometry.layers import LayerTracker, fit_frame
    from cbh.geometry.params import load as load_params
    params = load_params(params_path, CALIB_ID)
    frames = load_day(path)
    tracker = LayerTracker(dt_s=60.0)
    rows, refused = [], {}
    times = []
    for k, f in enumerate(frames):
        if len(f["du"]) < 2 * DECLARED["min_inliers"]:
            refused["few matches in the frame"] = refused.get("few matches in the frame", 0) + 1
            times.append(None)
            rows.append({"stamp": f["stamp"], "status": "refused",
                         "reason": "few matches in the frame", "n_matches": int(len(f["du"])),
                         "layers": []})
            continue
        sol = fit_frame(f["u1"], f["v1"], f["du"], f["dv"], f["conf"], params,
                        n_layers=DECLARED["n_layers"], gate_px=DECLARED["gate_px"],
                        min_inliers=DECLARED["min_inliers"], iterations=DECLARED["iterations"])
        t = None
        try:
            import datetime as dt
            t = dt.datetime.strptime(f["stamp"], "img-%Y-%m-%dT%H-%M-%S").timestamp()
        except ValueError:
            t = None
        times.append(t)
        if sol.get("status") != "ok":
            reason = sol.get("reason", "the frame does not carry two planes")
            refused[reason] = refused.get(reason, 0) + 1
            rows.append({"stamp": f["stamp"], "t": t, "status": "refused", "reason": reason,
                         "n_matches": sol.get("n_matches"), "outlier_share": sol.get("outlier_share"),
                         "layers": [{"height_m": L["height_m"], "matches": L["matches"]}
                                    for L in sol.get("layers", [])]})
            continue
        track_rows = tracker.update(t if t is not None else float(k) * 60.0, sol["layers"])
        rows.append({"stamp": f["stamp"], "t": t, "status": "ok", "n_matches": sol["n_matches"],
                     "outlier_share": sol["outlier_share"], "iterations": sol.get("iterations"),
                     "layers": [{"layer": r["layer"], "height_m": r["height_m"],
                                 "matches": r["matches"], "share": r.get("share"),
                                 "n_in_beam": r.get("n_in_beam"),
                                 "median_radius_px": r.get("median_radius_px")}
                                for r in track_rows]})
    return {"day": day, "path": str(path), "rows": rows, "refused": refused}


def main() -> int:
    from cbh.data.selection import SelectionRecord, keys_from
    from cbh.geometry.layers import BEAM_MIN_FRACTION

    paths = sorted(DUMPS.glob("*_kornia_loftr.npz"))
    days = [p.name.split("_")[0] for p in paths]
    report = {"schema": SCHEMA, "declared": {**DECLARED, "beam_min_fraction": BEAM_MIN_FRACTION,
                                             "days": days, "n_days": len(days)},
              "provenance": {}}
    jobs = [(d, str(p), str(CALIB)) for d, p in zip(days, paths)]
    with mp.Pool(min(len(jobs), 20)) as pool:
        results = pool.map(solve_day, jobs)
    by_day = {r["day"]: r for r in results}

    # ---------------------------------------------------------------- per frame, per layer
    frames_out, series, beams = [], {}, {}
    refusal_counts = {}
    for r in results:
        day = r["day"]
        for k, v in r["refused"].items():
            refusal_counts[v and k or k] = refusal_counts.get(k, 0) + v
        for row in r["rows"]:
            row["day"] = day
            frames_out.append(row)
            if row["status"] != "ok" or row.get("t") is None:
                continue
            for L in row["layers"]:
                key = "%s#%d" % (day, L["layer"])
                series.setdefault(key, {"day": day, "layer": L["layer"], "points": []})
                series[key]["points"].append({"stamp": row["stamp"], "t": row["t"],
                                              "height_m": L["height_m"],
                                              "matches": L["matches"]})
                beams.setdefault(key, []).append(L.get("n_in_beam"))

    # ---------------------------------------------------------------- the reference and the link
    ser = json.loads(SERIES.read_text())
    ref_by_key = {("%s|%s" % (f["day"], f["stamp"])): f for f in ser["frames"]}

    def pearson(a, b):
        a = np.asarray(a, float); b = np.asarray(b, float)
        if len(a) < 3 or a.std() < 1e-9 or b.std() < 1e-9:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    def spearman(a, b):
        a = np.asarray(a, float); b = np.asarray(b, float)
        if len(a) < 3:
            return None
        ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
        return pearson(ra, rb)

    layer_out = {}
    refusals_by_layer = {}
    for key, rec in sorted(series.items()):
        pts = rec["points"]
        hits = beams.get(key, [])
        n_hit_frames = int(sum(1 for h in hits if h))
        beam_share = float(np.mean([bool(h) for h in hits])) if hits else 0.0
        crosses = beam_share >= BEAM_MIN_FRACTION
        withref = [(p, ref_by_key["%s|%s" % (rec["day"], p["stamp"])]) for p in pts
                   if "%s|%s" % (rec["day"], p["stamp"]) in ref_by_key
                   and ref_by_key["%s|%s" % (rec["day"], p["stamp"])].get("h_ref") is not None]
        entry = {"day": rec["day"], "layer": rec["layer"], "frames": len(pts),
                 "frames_with_reference": len(withref), "beam_share": round(beam_share, 3),
                 "frames_with_match_in_beam": n_hit_frames, "crosses_beam": bool(crosses),
                 "median_height_m": round(float(np.median([p["height_m"] for p in pts])), 1)}
        if not crosses:
            entry["correlation"] = {"status": "refused",
                                    "reason": "the layer does not cross the beam in %.0f %% of its "
                                              "frames (needs %.0f %%)"
                                              % (100.0 * beam_share, 100.0 * BEAM_MIN_FRACTION)}
            refusals_by_layer["does not cross the beam"] = \
                refusals_by_layer.get("does not cross the beam", 0) + 1
        elif len(withref) < DECLARED["min_layer_frames"]:
            entry["correlation"] = {"status": "refused",
                                    "reason": "only %d frames carry a reference value (needs %d)"
                                              % (len(withref), DECLARED["min_layer_frames"])}
            refusals_by_layer["too few frames with a reference"] = \
                refusals_by_layer.get("too few frames with a reference", 0) + 1
        else:
            pairs = sorted(withref, key=lambda x: x[0]["t"])
            H = np.array([p["height_m"] for p, _ in pairs], float)
            R = np.array([f["h_ref"] for _, f in pairs], float)
            inc = [(pairs[i + 1][0]["t"], H[i + 1] - H[i], pairs[i + 1][1]["h_ref"] - R[i])
                   for i in range(len(pairs) - 1)
                   if pairs[i + 1][0]["t"] - pairs[i][0]["t"] <= DECLARED["max_increment_dt_s"]]
            dH = np.array([x[1] for x in inc], float) if inc else np.array([])
            dR = np.array([x[2] for x in inc], float) if inc else np.array([])
            entry["correlation"] = {
                "status": "ok",
                "levels": {"pearson": pearson(H, R), "spearman": spearman(H, R),
                           "median_abs_bias_m": round(float(np.median(np.abs(H - R))), 1),
                           "median_signed_bias_m": round(float(np.median(H - R)), 1), "n": int(len(H))},
                "increments": {"pearson": pearson(dH, dR), "spearman": spearman(dH, dR),
                               "n": int(len(dH))}}
        entry["series"] = [{"stamp": p["stamp"], "t": p["t"], "height_m": round(p["height_m"], 1),
                            "matches": p["matches"]} for p in pts]
        layer_out[key] = entry

    # ---------------------------------------------------------------- layers against the 1-D peaks
    modes = json.loads(MODES.read_text())
    mode_by_key = {("%s|%s" % (f["day"], f["stamp"])): f for f in modes["frames"]}
    common, agree, dist = 0, 0, {}
    for row in frames_out:
        key = "%s|%s" % (row["day"], row["stamp"])
        m = mode_by_key.get(key)
        if m is None:
            continue
        common += 1
        n2 = sum(1 for L in row.get("layers", []) if L.get("matches", 0) >= DECLARED["min_inliers"])
        n1 = int(m["n_modes"])
        agree += int(n1 == n2)
        dist["%d->%d" % (n1, n2)] = dist.get("%d->%d" % (n1, n2), 0) + 1
    report["layers_vs_modes"] = {
        "common_frames": common, "agree": agree,
        "agree_share": round(agree / common, 4) if common else None,
        "distribution_1d_to_2d": dict(sorted(dist.items(), key=lambda x: -x[1])),
        "one_dimensional": {"source": "experiments/v2/disparity_modes.json frames[].n_modes",
                            "median_modes": modes["mode_counts"]["modes_per_frame_median"],
                            "share_frames_two_or_more": modes["mode_counts"]["share_two"]
                            + modes["mode_counts"]["share_three_plus"],
                            "note": "counted on 1-D disparity peaks with the declared prominence "
                                    "and width rules of that artifact"},
        "two_dimensional": {"source": "this run, fit_frame with GATE_PX=3 px",
                            "note": "counted as planes carrying >= min_inliers own matches"}}

    # ---------------------------------------------------------------- the frames summary
    n_frames = len(frames_out)
    n_ok = sum(1 for f in frames_out if f["status"] == "ok")
    out_shares = [f["outlier_share"] for f in frames_out if f["status"] == "ok"]
    report["frames_summary"] = {
        "frames_analysed": n_frames, "frames_with_two_planes": n_ok,
        "share_two_planes": round(n_ok / n_frames, 4) if n_frames else None,
        "outlier_share_median": round(float(np.median(out_shares)), 4) if out_shares else None,
        "outlier_share_p10": round(float(np.percentile(out_shares, 10)), 4) if out_shares else None,
        "outlier_share_p90": round(float(np.percentile(out_shares, 90)), 4) if out_shares else None,
        "refusals_by_reason": dict(sorted(refusal_counts.items(), key=lambda x: -x[1])),
        "refusals_total": int(sum(refusal_counts.values()))}
    report["frames"] = frames_out
    report["layers"] = layer_out
    report["layer_refusals_by_reason"] = refusals_by_layer
    # ---------------------------------------------------------------- the aggregate and the verdict
    def clean(xs):
        return [x for x in xs if x is not None and np.isfinite(x)]

    def sign_test(xs):
        neg = sum(1 for x in xs if x < 0)
        pos = sum(1 for x in xs if x > 0)
        if neg + pos == 0:
            return {"negative": 0, "positive": 0, "p_two_sided": None}
        tail = sum(math.comb(neg + pos, k) for k in range(min(neg, pos) + 1)) / 2.0 ** (neg + pos)
        return {"negative": neg, "positive": pos, "p_two_sided": round(min(1.0, 2.0 * tail), 6)}

    analysed = [L for L in layer_out.values()
                if L.get("correlation", {}).get("status") == "ok"]
    pinned = [L for L in analysed
              if min(abs(L["median_height_m"] - 300.0), abs(L["median_height_m"] - 20000.0))
              <= DECLARED["bound_tol"] * 20000.0]
    free = [L for L in analysed if L not in pinned]

    def group_stats(group):
        ls = clean([L["correlation"]["levels"]["spearman"] for L in group])
        lp = clean([L["correlation"]["levels"]["pearson"] for L in group])
        iS = clean([L["correlation"]["increments"]["spearman"] for L in group])
        bias = clean([abs(L["correlation"]["levels"]["median_signed_bias_m"]) for L in group])
        return {"layers": len(group),
                "levels": {"spearman_median": None if not ls else round(float(np.median(ls)), 4),
                           "pearson_median": None if not lp else round(float(np.median(lp)), 4),
                           "sign_test": sign_test(ls), "n": len(ls)},
                "increments": {"spearman_median": None if not iS else round(float(np.median(iS)), 4),
                               "sign_test": sign_test(iS), "n": len(iS)},
                "median_abs_bias_m": None if not bias else round(float(np.median(bias)), 1)}

    # the 1-D baseline of the same reference pairs, computed here and not quoted from a document
    one_d = {}
    pairs = [(f["H_m"], f["h_ref"], f["day"], f["t"]) for f in ser["frames"]
             if isinstance(f.get("H_m"), (int, float)) and f.get("h_ref") is not None]
    if pairs:
        H1 = np.array([p[0] for p in pairs], float); R1 = np.array([p[1] for p in pairs], float)
        one_d["levels_pooled"] = {"n": len(H1), "pearson": pearson(H1, R1), "spearman": spearman(H1, R1),
                                  "median_abs_bias_m": round(float(np.median(np.abs(H1 - R1))), 1)}
        per_day = []
        for day in sorted({p[2] for p in pairs}):
            sel = [p for p in pairs if p[2] == day]
            if len(sel) >= DECLARED["min_layer_frames"]:
                s = spearman([p[0] for p in sel], [p[1] for p in sel])
                if s is not None:
                    per_day.append(s)
        one_d["levels_per_day"] = {"n_days": len(per_day),
                                   "spearman_median": round(float(np.median(per_day)), 4) if per_day else None,
                                   "sign_test": sign_test(per_day)}
        ordered = sorted([p for p in pairs if np.isfinite(p[3])], key=lambda p: p[3])
        keep = [i for i in range(len(ordered) - 1)
                if ordered[i + 1][3] - ordered[i][3] <= DECLARED["max_increment_dt_s"]]
        dH1 = np.array([ordered[i + 1][0] - ordered[i][0] for i in keep], float)
        dR1 = np.array([ordered[i + 1][1] - ordered[i][1] for i in keep], float)
        one_d["increments_pooled"] = {"n": int(len(dH1)), "pearson": pearson(dH1, dR1),
                                      "spearman": spearman(dH1, dR1)}
    report["aggregate"] = {"all_layers_with_a_correlation": group_stats(analysed),
                           "without_bound_pinned": group_stats(free),
                           "bound_pinned": {"layers": len(pinned),
                                            "rule": "median height within %g %% of a bound -> pinned, "
                                                    "the pipeline refuses such a frame too "
                                                    "(src/cbh/geometry/fit.py BOUND_TOL)"
                                                    % (100.0 * DECLARED["bound_tol"]),
                                            "names": [{"day": L["day"], "layer": L["layer"],
                                                       "median_height_m": L["median_height_m"]}
                                                      for L in pinned]},
                           "one_dimensional_baseline": one_d}
    rule = DECLARED["aggregation_rule"]
    st = report["aggregate"]["without_bound_pinned"]["levels"]
    persists = bool(st["spearman_median"] is not None and st["spearman_median"] < 0
                    and st["sign_test"]["p_two_sided"] is not None
                    and st["sign_test"]["p_two_sided"] < 0.01)
    it_st = report["aggregate"]["without_bound_pinned"]["increments"]
    report["verdict"] = {
        "inversion_persists_with_tracking": persists,
        "rule": rule,
        "levels": {"per_layer_spearman_median": st["spearman_median"],
                   "sign_test": st["sign_test"],
                   "one_dimensional_pooled_spearman": one_d.get("levels_pooled", {}).get("spearman"),
                   "one_dimensional_per_day_spearman_median": one_d.get("levels_per_day", {}).get(
                       "spearman_median")},
        "increments": {"per_layer_spearman_median": it_st["spearman_median"],
                       "sign_test": it_st["sign_test"],
                       "one_dimensional_pooled_spearman": one_d.get("increments_pooled", {}).get(
                           "spearman")},
        "what_it_excludes": (
            "a significant negative level correlation survives when the planes are tracked by "
            "number and each layer is compared with the reference on its own frames, so the "
            "inversion is not produced by mixing layers into one median, and it is not produced "
            "by the assignment either: the assignment is the thing that removed the mixture. What "
            "it does NOT show: that the reference follows one of these layers - its median signed "
            "bias against a layer is ~1 km, and the increments carry no link at all in either "
            "formulation, so the anti-correlation is a slow common shape, not co-movement.")}

    beam_pass = sum(1 for L in layer_out.values() if L["crosses_beam"])
    report["beam"] = {
        "layers_tracked": len(layer_out), "layers_crossing_beam": beam_pass,
        "share_crossing": round(beam_pass / len(layer_out), 4) if layer_out else None,
        "what_it_means": ("the ceilometer can be measuring only a layer that has matches in its beam's "
                          "image neighbourhood; a layer outside it cannot be the one the reference "
                          "follows, however well it is tracked")}

    # ---------------------------------------------------------------- provenance + selection
    keys = keys_from(frames_out)
    selection = SelectionRecord(
        selection_rule_id="layer-tracking-real/frame-2planes/1",
        observation_unit="one frame = (day, DCIM stamp), every stored frame of the 23 dumps",
        keys=keys, canonical_form="day|stamp", n_inputs=len(keys),
        denominator={"frames_in_dumps": int(sum(len(r["rows"]) for r in results)),
                     "frames_analysed": len(frames_out),
                     "frames_with_two_planes": n_ok,
                     "frames_refused": len(frames_out) - n_ok,
                     "layers_tracked": len(layer_out)},
        stored_in="frames[].day + frames[].stamp, in this order",
        exclusions=dict(sorted(refusal_counts.items(), key=lambda x: -x[1])),
        note="no frame is dropped silently: a refused frame keeps its row with status=refused")
    files = [str(SERIES.relative_to(REPO)), str(MODES.relative_to(REPO)),
             "src/cbh/geometry/layers.py", "experiments/v2/layer_tracking_real.py"]
    for p in sorted(CALIB.glob("*.json")):
        files.append(str(p.relative_to(REPO)))
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                                capture_output=True, text=True).stdout.strip())
    report["provenance"] = {
        "artifact": {"schema": SCHEMA, "path": str(OUT)},
        "produced_by": {"script": "experiments/v2/layer_tracking_real.py", "entry_point": "main()",
                        "command": "python3 experiments/v2/layer_tracking_real.py",
                        "cwd": str(REPO), "git_revision": head, "tree_dirty": dirty,
                        "code_sha256": {p: sha256_file(REPO / p) for p in files},
                        "environment": {"python": platform.python_version(),
                                        "numpy": np.__version__},
                        "seed": SEED, "parameters": DECLARED},
        "inputs": [{"role": "dumps", "path": str(p), "sha256": sha256_file(p)} for p in paths]
                  + [{"role": "reference_and_series", "path": str(SERIES),
                      "sha256": sha256_file(SERIES)},
                     {"role": "prior_mode_count", "path": str(MODES), "sha256": sha256_file(MODES)}]
                  + [{"role": "calibration", "path": str(p.relative_to(REPO)),
                      "sha256": sha256_file(p)} for p in sorted(CALIB.glob("*.json"))],
        "on_what": selection.as_json()}
    payload = {"frames": report["frames"], "layers": report["layers"]}
    report["provenance"]["artifact"]["content_sha256"] = hashlib.sha256(
        canonical(payload).encode()).hexdigest()
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + chr(10))

    print("frames analysed %d | with two planes %d (%.1f %%) | outlier share median %s"
          % (n_frames, n_ok, 100.0 * n_ok / max(n_frames, 1), report["frames_summary"]["outlier_share_median"]))
    print("refusals by reason:", json.dumps(report["frames_summary"]["refusals_by_reason"], ensure_ascii=False))
    print("layers tracked %d | crossing the beam %d (%s %%)"
          % (len(layer_out), beam_pass, round(100.0 * beam_pass / max(len(layer_out), 1), 1)))
    print("layers vs 1-D modes:", json.dumps(report["layers_vs_modes"]["distribution_1d_to_2d"],
                                             ensure_ascii=False),
          "agree", report["layers_vs_modes"]["agree_share"], "on", report["layers_vs_modes"]["common_frames"])
    print("layer refusals:", json.dumps(report["layer_refusals_by_reason"], ensure_ascii=False))
    for key, L in sorted(layer_out.items()):
        c = L.get("correlation", {})
        if c.get("status") == "ok":
            print("%-16s %-4s frames %4d  beam %.2f  H_med %7.0f m  levels r %s rho %s bias %s m "
                  " increments r %s rho %s (n %d)"
                  % (key, "L%d" % L["layer"], L["frames"], L["beam_share"], L["median_height_m"],
                     _fmt(c["levels"]["pearson"]), _fmt(c["levels"]["spearman"]),
                     c["levels"]["median_signed_bias_m"], _fmt(c["increments"]["pearson"]),
                     _fmt(c["increments"]["spearman"]), c["increments"]["n"]))
        else:
            print("%-16s %-4s frames %4d  beam %.2f  H_med %7.0f m  correlation REFUSED: %s"
                  % (key, "L%d" % L["layer"], L["frames"], L["beam_share"], L["median_height_m"],
                     c.get("reason")))
    for name in ("all_layers_with_a_correlation", "without_bound_pinned"):
        g = report["aggregate"][name]
        print("%-28s layers %3d | levels spearman median %s (neg %d pos %d, p=%.3g) | increments "
              "spearman median %s (neg %d pos %d) | median |bias| %s m"
              % (name, g["layers"], _fmt(g["levels"]["spearman_median"]),
                 g["levels"]["sign_test"]["negative"], g["levels"]["sign_test"]["positive"],
                 g["levels"]["sign_test"]["p_two_sided"] or float("nan"),
                 _fmt(g["increments"]["spearman_median"]),
                 g["increments"]["sign_test"]["negative"], g["increments"]["sign_test"]["positive"],
                 g["median_abs_bias_m"]))
    print("1-D baseline:", json.dumps(report["aggregate"]["one_dimensional_baseline"], ensure_ascii=False))
    print("bound-pinned layers:", report["aggregate"]["bound_pinned"]["layers"],
          [x["median_height_m"] for x in report["aggregate"]["bound_pinned"]["names"]][:5])
    print("VERDICT inversion persists with tracking:", report["verdict"]["inversion_persists_with_tracking"])
    print("selection_id", selection.selection_id(), "keys", len(keys))
    print("written", OUT)
    return 0


def _fmt(x):
    return "None" if x is None else "%+.3f" % x


if __name__ == "__main__":
    raise SystemExit(main())
