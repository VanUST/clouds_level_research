# PURPOSE: Test the level link between the stereoscopy series and the reference AGAINST A NULL built by
#          pairing each day with ANOTHER day's reference, at the same times of day, on the same frames
#          and by the same rule. The decomposition left 30 % of the inversion on single tracked planes
#          with clean correspondences, i.e. on the reference's side, but the link was never tested
#          against a null: for the lag criterion the same kind of null once showed a foreign day
#          STRONGER than the own pair (docs/research/argument-map.md, the lag branch). This script
#          names the own pair's place in that null distribution, repeats it for increments and for
#          single tracked planes, and adds a second test - shifting the reference WITHIN the day - to
#          separate a slow diurnal shape shared by the two series from an instrument-to-instrument
#          relation. No matcher is run, the instrument and its thresholds are untouched.
# INPUTS: experiments/v2/series_23days_v2.json (the pooled series and the reference),
#         experiments/v2/layer_tracking_real.json (the per-layer series), the dump list (for the
#         provenance record), archive/v1/configs/calib (frozen).
# OUTPUTS: experiments/v2/reference_null_test.json (own pair, foreign-day null with its percentiles,
#          the within-day shift test, the verdict, the provenance record with the selection id).
# KEYWORDS: reference, null, foreign_day, permutation, levels, increments, within_day_shift, verdict
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "reference_null_test.json"
SERIES = REPO / "experiments" / "v2" / "series_23days_v2.json"
LAYERS_ART = REPO / "experiments" / "v2" / "layer_tracking_real.json"
DECOMP = REPO / "experiments" / "v2" / "inversion_decomposition.json"
DUMPS = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
sys.path.insert(0, str(REPO / "src"))

SCHEMA = "clouds.reference-null/1"
# ---- declared BEFORE the run and not changed after it --------------------------------
DECLARED = {
    "null": "a foreign day for day D is another day of the same series (a derangement, no day paired "
            "with itself), and the reference value of a frame is that foreign day's series read at "
            "the SAME time of day by linear interpolation on the day's own frame times; a time "
            "outside the foreign day's coverage is dropped, not extrapolated (numpy.interp clamps "
            "outside the range, so the bounds are checked before the call)",
    "same_rule": "the own pair and every foreign pair use the same frames, the same interpolation and "
                 "the same statistic; nothing is recomputed per arm",
    "clock": "a layer's own t is on the raw camera clock, while the series stores t + 3 h (MSK); the "
             "reference is therefore read at the SERIES frame's time of the same stamp, so own, "
             "foreign and shifted arms share one clock",
    "n_perm": 200,
    "seed": 20261127,
    "decision": "the own pair is DISTINGUISHABLE from the null when its Spearman lies below p5 or "
                "above p95 of the 200 foreign-day values of the same statistic; the position is "
                "reported as the share of null values at or below the own one",
    "statistics": ["pooled series, levels", "pooled series, increments",
                   "median over days, levels", "median over days, increments",
                   "median over single tracked planes, levels", "median over single tracked planes, "
                   "increments"],
    "min_pairs": 3,
    "min_day_frames": 30,
    "min_layer_frames": 30,
    "max_increment_dt_s": 180.0,
    "layer_set": "the layers of experiments/v2/layer_tracking_real.json whose correlation status is "
                 "ok (they cross the beam and carry >= 30 frames with a reference)",
    "within_day_shift": "the reference is read at t + delta for delta = +-1..+-10 frame steps (60 s "
                        "each, so +-1..+-10 min) inside the SAME day; pairs outside the day are "
                        "dropped; the own pair is at delta = 0 and must lie outside [p5, p95] of the "
                        "shifted values to be called distinguishable from a shared diurnal shape",
    "refusals": "every dropped pair, every day and every layer left out is counted and reported",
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
    if len(a) < DECLARED["min_pairs"] or a.std() < 1e-12 or b.std() < 1e-12:
        return None
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def day_of_day_time(t):
    return float(t) % 86400.0


def median_of(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return None if not xs else float(np.median(xs))


def main() -> int:
    from cbh.data.selection import SelectionRecord

    ser = json.loads(SERIES.read_text())
    use = [f for f in ser["frames"]
           if isinstance(f.get("H_m"), (int, float)) and f.get("h_ref") is not None
           and isinstance(f.get("t"), (int, float))]
    use.sort(key=lambda f: f["t"])
    days = sorted({f["day"] for f in use})
    by_day = {d: [f for f in use if f["day"] == d] for d in days}
    art = json.loads(LAYERS_ART.read_text())
    layers = [L for L in art["layers"].values()
              if L.get("correlation", {}).get("status") == "ok"
              and len(L.get("series", [])) >= DECLARED["min_layer_frames"]]
    series_by_key = {("%s|%s" % (f["day"], f["stamp"])): f for f in ser["frames"]}
    layer_frames = {}
    layer_points_dropped = 0
    for L in layers:
        pts = []
        for p in L["series"]:
            f = series_by_key.get("%s|%s" % (L["day"], p["stamp"]))
            if f is None or not isinstance(f.get("t"), (int, float)):
                layer_points_dropped += 1
                continue
            pts.append((p["stamp"], f["t"], p["height_m"]))
        layer_frames["%s#%d" % (L["day"], L["layer"])] = {"day": L["day"], "pts": pts}

    day_ref = {d: (np.array([day_of_day_time(f["t"]) for f in by_day[d]]),
                   np.array([f["h_ref"] for f in by_day[d]], float)) for d in days}

    def ref_for(frame, day, shift_s=0.0, foreign=None):
        src = day if foreign is None else foreign
        tod, val = day_ref[src]
        x = day_of_day_time(frame["t"]) + shift_s
        if x < tod[0] or x > tod[-1]:
            return np.nan
        return float(np.interp(x, tod, val))

    def stats_of(ref_value):
        """All statistics from ONE reference lookup ref_value(t, day) -> value or nan. The same
        lookup feeds both the pooled frames and the single tracked planes; the own pair, the
        foreign-day null and the within-day shift differ ONLY in that lookup."""
        out = {}
        out["pooled_levels"] = spearman([f["H_m"] for f in use],
                                        [ref_value(f["t"], f["day"]) for f in use])
        ds, dr = [], []
        for d in days:
            rows = by_day[d]
            for i in range(len(rows) - 1):
                if rows[i + 1]["t"] - rows[i]["t"] > DECLARED["max_increment_dt_s"]:
                    continue
                a, b = ref_value(rows[i]["t"], rows[i]["day"]), ref_value(rows[i + 1]["t"],
                                                                          rows[i + 1]["day"])
                if not (np.isfinite(a) and np.isfinite(b)):
                    continue
                ds.append(rows[i + 1]["H_m"] - rows[i]["H_m"])
                dr.append(b - a)
        out["pooled_increments"] = spearman(ds, dr)
        out["pooled_increment_pairs"] = len(ds)
        per_day, per_day_inc = [], []
        for d in days:
            rows = by_day[d]
            if len(rows) < DECLARED["min_day_frames"]:
                continue
            vals = [ref_value(f["t"], f["day"]) for f in rows]
            per_day.append(spearman([f["H_m"] for f in rows], vals))
            a, b = [], []
            for i in range(len(rows) - 1):
                if rows[i + 1]["t"] - rows[i]["t"] > DECLARED["max_increment_dt_s"]:
                    continue
                x, y = vals[i], vals[i + 1]
                if not (np.isfinite(x) and np.isfinite(y)):
                    continue
                a.append(rows[i + 1]["H_m"] - rows[i]["H_m"]); b.append(y - x)
            per_day_inc.append(spearman(a, b))
        out["day_median_levels"] = median_of(per_day)
        out["day_median_increments"] = median_of(per_day_inc)
        out["days_used"] = sum(1 for x in per_day if x is not None)
        out["days_negative"] = sum(1 for x in per_day if x is not None and x < 0)
        out["days_positive"] = sum(1 for x in per_day if x is not None and x > 0)
        per_layer, per_layer_inc = [], []
        for key, L in layer_frames.items():
            pts = L["pts"]
            if len(pts) < DECLARED["min_layer_frames"]:
                continue
            vals = [ref_value(t, L["day"]) for _s, t, _h in pts]
            per_layer.append(spearman([h for _s, _t, h in pts], vals))
            a, b = [], []
            for i in range(len(pts) - 1):
                if pts[i + 1][1] - pts[i][1] > DECLARED["max_increment_dt_s"]:
                    continue
                x, y = vals[i], vals[i + 1]
                if not (np.isfinite(x) and np.isfinite(y)):
                    continue
                a.append(pts[i + 1][2] - pts[i][2]); b.append(y - x)
            per_layer_inc.append(spearman(a, b))
        out["layer_median_levels"] = median_of(per_layer)
        out["layer_median_increments"] = median_of(per_layer_inc)
        out["layers_used"] = sum(1 for x in per_layer if x is not None)
        out["layers_negative"] = sum(1 for x in per_layer if x is not None and x < 0)
        out["layers_positive"] = sum(1 for x in per_layer if x is not None and x > 0)
        return out

    own = stats_of(lambda t, d: ref_for({"t": t}, d))

    keys = ["pooled_levels", "pooled_increments", "day_median_levels", "day_median_increments",
            "layer_median_levels", "layer_median_increments"]
    rng = np.random.default_rng(DECLARED["seed"])
    null = {k: [] for k in keys}
    dropped = []
    for _ in range(DECLARED["n_perm"]):
        perm = rng.permutation(len(days))
        for i in range(len(days)):
            if perm[i] == i:
                j = (i + 1) % len(days)
                perm[i], perm[j] = perm[j], perm[i]
        foreign = {days[i]: days[int(perm[i])] for i in range(len(days))}
        got = stats_of(lambda t, d, foreign=foreign: ref_for({"t": t}, d, foreign=foreign[d]))
        n_missing = 0
        for k in keys:
            if got[k] is not None:
                null[k].append(got[k])
            else:
                n_missing += 1
        dropped.append(n_missing)

    def summarise(own_v, arr):
        arr = np.array([x for x in arr if x is not None and np.isfinite(x)], float)
        if not len(arr) or own_v is None:
            return {"own": None if own_v is None else round(own_v, 4), "null_n": int(len(arr))}
        p5, p50, p95 = (float(np.percentile(arr, 5)), float(np.median(arr)),
                        float(np.percentile(arr, 95)))
        pos = float(np.mean(arr <= own_v))
        return {"own": round(own_v, 4), "null_n": int(len(arr)), "null_median": round(p50, 4),
                "null_p5": round(p5, 4), "null_p95": round(p95, 4),
                "own_position": round(pos, 4),
                "distinguishable": bool(own_v < p5 or own_v > p95),
                "null_at_or_below_own_share": round(pos, 4)}

    report = {"schema": SCHEMA,
              "declared": {**DECLARED, "days": len(days), "frames": len(use), "layers": len(layers)},
              "own": {k: (None if own[k] is None else round(own[k], 4)) for k in keys},
              "own_details": {k: own[k] for k in ("days_used", "days_negative", "days_positive",
                                                  "layers_used", "layers_negative",
                                                  "layers_positive", "pooled_increment_pairs")},
              "foreign_day_null": {k: summarise(own[k], null[k]) for k in keys},
              "layer_points_dropped_no_series_record": int(layer_points_dropped),
              "null_refusals": {"permutations": DECLARED["n_perm"],
                                "permutations_missing_a_statistic": int(sum(1 for x in dropped if x)),
                                "statistics_dropped_total": int(sum(dropped))},
              "provenance": {}}

    shifts = [k for k in range(-10, 11) if k != 0]
    shifted = {k: {} for k in keys}
    for delta in shifts:
        got = stats_of(lambda t, d, delta=delta: ref_for({"t": t}, d, shift_s=delta * 60.0))
        for k in keys:
            shifted[k][delta] = got[k]
    shift_out = {}
    for k in keys:
        arr = np.array([v for v in shifted[k].values() if v is not None and np.isfinite(v)], float)
        if not len(arr) or own[k] is None:
            shift_out[k] = {"own": None if own[k] is None else round(own[k], 4), "shifts_n": 0}
            continue
        p5, p50, p95 = (float(np.percentile(arr, 5)), float(np.median(arr)),
                        float(np.percentile(arr, 95)))
        pos = float(np.mean(arr <= own[k]))
        shift_out[k] = {"own": round(own[k], 4), "shifts_n": int(len(arr)),
                        "shifted_median": round(p50, 4), "shifted_p5": round(p5, 4),
                        "shifted_p95": round(p95, 4), "own_position": round(pos, 4),
                        "distinguishable_from_a_shared_shape": bool(own[k] < p5 or own[k] > p95)}
    report["within_day_shift"] = {"shifts_minutes": shifts, "by_statistic": shift_out,
                                  "rule": DECLARED["within_day_shift"]}

    f = report["foreign_day_null"]
    any_level_dist = any(f[k].get("distinguishable") for k in keys if k.endswith("levels"))
    lay = f["layer_median_levels"]
    report["verdict"] = {
        "pooled_levels": f["pooled_levels"], "day_median_levels": f["day_median_levels"],
        "layer_median_levels": lay,
        "increments": {k: f[k] for k in keys if k.endswith("increments")},
        "within_day_shift": {k: shift_out[k] for k in keys},
        "distinguishable_on_levels": bool(any_level_dist),
        "layer_levels_distinguishable": bool(lay.get("distinguishable")),
        "text": ("own levels: pooled %s against a foreign-day null of %s [p5 %s, p95 %s]; median over "
                 "days %s (null %s); median over single planes %s (null %s). %s"
                 % (f["pooled_levels"]["own"], f["pooled_levels"]["null_median"],
                    f["pooled_levels"]["null_p5"], f["pooled_levels"]["null_p95"],
                    f["day_median_levels"]["own"], f["day_median_levels"]["null_median"],
                    lay["own"], lay["null_median"],
                    "the own pair is distinguishable from the foreign-day null on at least one level "
                    "statistic" if any_level_dist else
                    "the own pair is NOT distinguishable from the foreign-day null on levels: a "
                    "foreign day produces as strong an anti-correlation as the own day")),
        "what_it_means": ("if a foreign day reproduces the own pair's anti-correlation, the negative "
                          "level link is not a relation between the two instruments but a property "
                          "shared by any two series of this campaign - a slow diurnal shape; the "
                          "within-day shift says the same from the other side: shifting the reference "
                          "inside the day leaves the correlation where it was")}

    keys_sel = sorted({"%s|%s" % (f2["day"], f2["stamp"]) for f2 in use})
    selection = SelectionRecord(
        selection_rule_id="reference-null/own-pair-vs-foreign-day/1",
        observation_unit="one frame = (day, DCIM stamp) with a height and a reference value",
        keys=tuple(keys_sel), canonical_form="day|stamp", n_inputs=len(keys_sel),
        denominator={"frames_in_series": int(len(ser["frames"])),
                     "frames_with_height_and_reference": int(len(use)), "days": len(days),
                     "layers_used": int(report["own_details"]["layers_used"]),
                     "permutations": DECLARED["n_perm"], "shift_offsets": len(shifts)},
        stored_in="frames[].day + frames[].stamp, in this order",
        exclusions={"frames without a height or a reference": int(len(ser["frames"]) - len(use)),
                    "layers without a beam-crossing correlation": int(len(art["layers"]) - len(layers)),
                    "statistics dropped in the null": int(sum(dropped))},
        note="the own pair and every foreign pair use the same frames, interpolation and statistic")
    files = [str(SERIES.relative_to(REPO)), str(LAYERS_ART.relative_to(REPO)),
             str(DECOMP.relative_to(REPO)), "src/cbh/reference/layers.py",
             "experiments/v2/reference_null_test.py"] + \
            [str(p.relative_to(REPO)) for p in sorted(CALIB.glob("*.json"))]
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                                capture_output=True, text=True).stdout.strip())
    report["provenance"] = {
        "artifact": {"schema": SCHEMA, "path": str(OUT)},
        "produced_by": {"script": "experiments/v2/reference_null_test.py", "entry_point": "main()",
                        "command": "python3 experiments/v2/reference_null_test.py",
                        "cwd": str(REPO), "git_revision": head, "tree_dirty": dirty,
                        "code_sha256": {p: sha256_file(REPO / p) for p in files},
                        "environment": {"python": platform.python_version(),
                                        "numpy": np.__version__},
                        "seed": DECLARED["seed"], "parameters": DECLARED},
        "inputs": [{"role": "series_and_reference", "path": str(SERIES), "sha256": sha256_file(SERIES)},
                   {"role": "layer_run", "path": str(LAYERS_ART), "sha256": sha256_file(LAYERS_ART)},
                   {"role": "decomposition", "path": str(DECOMP), "sha256": sha256_file(DECOMP)}]
                  + [{"role": "dumps", "path": str(p), "sha256": sha256_file(p)}
                     for p in sorted(DUMPS.glob("*_kornia_loftr.npz"))]
                  + [{"role": "calibration", "path": str(p.relative_to(REPO)),
                      "sha256": sha256_file(p)} for p in sorted(CALIB.glob("*.json"))],
        "on_what": selection.as_json()}
    report["provenance"]["artifact"]["content_sha256"] = hashlib.sha256(
        canonical({"own": report["own"], "foreign_day_null": report["foreign_day_null"],
                   "within_day_shift": report["within_day_shift"]}).encode()).hexdigest()
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + chr(10))

    print("declared: %d permutations, seed %d, decision outside [p5, p95] of the null"
          % (DECLARED["n_perm"], DECLARED["seed"]))
    print("frames %d | days %d | layers %d" % (len(use), len(days), len(layers)))
    for k in keys:
        o = own[k]
        n = report["foreign_day_null"][k]
        print("%-26s own %8s  null median %8s  p5 %8s  p95 %8s  position %5s  distinguishable %s"
              % (k, "None" if o is None else "%+.3f" % o,
                 "None" if n.get("null_median") is None else "%+.3f" % n["null_median"],
                 "None" if n.get("null_p5") is None else "%+.3f" % n["null_p5"],
                 "None" if n.get("null_p95") is None else "%+.3f" % n["null_p95"],
                 n.get("own_position"), n.get("distinguishable")))
    print("refusals:", json.dumps(report["null_refusals"], ensure_ascii=False))
    for k in keys:
        s = shift_out[k]
        if s.get("shifts_n"):
            print("shift %-22s own %+s  shifted median %+s  [p5 %+s, p95 %+s]  distinguishable %s"
                  % (k, s["own"], s["shifted_median"], s["shifted_p5"], s["shifted_p95"],
                     s["distinguishable_from_a_shared_shape"]))
    print("VERDICT distinguishable on levels:", report["verdict"]["distinguishable_on_levels"],
          "| single planes:", report["verdict"]["layer_levels_distinguishable"])
    print("selection_id", selection.selection_id(), "keys", len(keys_sel))
    print("written", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
