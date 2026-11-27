# PURPOSE: Decide whether the time-locked link between the single tracked planes and the reference
#          belongs to the REFERENCE TRACKER or to the INSTRUMENT. The construction that carries the
#          -0.158 is the one the pipeline uses (experiments/v2/series_23days_v2.json: h_ref built from
#          track_day with the 150 m physical gate). This script builds SEVERAL reference constructions
#          from the same raw DOL-2 returns and the same frames, and repeats the same two tests for
#          each: the level Spearman over single tracked planes, and the within-day shift of the
#          reference inside the same day. If the link survives only the current construction it is the
#          tracker's; if it survives several it is the instrument's.
#          What the raw returns contain: H1, H2 (up to two layers), L (backscatter) and Q (quality).
#          In the campaign logs L is 9999 (empty) on every line, so the strength proxy is Q, which is
#          stated in the declared block instead of a backscatter that does not exist.
# INPUTS: ~/clouds_data/.../scilometer/Zve_Sci_*.txt (read only), experiments/v2/series_23days_v2.json,
#         experiments/v2/layer_tracking_real.json, archive/v1/configs/calib (frozen).
# OUTPUTS: experiments/v2/reference_construction_test.json, tables on stdout.
# KEYWORDS: reference, constructions, tracker, first_return, lowest_return, highest_return, quality,
#           within_day_shift, verdict
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "reference_construction_test.json"
SERIES = REPO / "experiments" / "v2" / "series_23days_v2.json"
LAYERS_ART = REPO / "experiments" / "v2" / "layer_tracking_real.json"
NULLTEST = REPO / "experiments" / "v2" / "reference_null_test.json"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
sys.path.insert(0, str(REPO / "src"))

SCHEMA = "clouds.reference-constructions/1"
MIN_LAYER_FRAMES = 30
MIN_PAIRS = 3
MAX_DT_S = 180.0
SHIFTS = [k for k in range(-10, 11) if k != 0]
# ---- declared BEFORE the run and not changed after it --------------------------------
DECLARED = {
    "question": "does the -0.158 level link over single tracked planes belong to the reference "
                "tracker (cbh.reference.layers.track_day, 150 m physical gate) or to the instrument",
    "constructions": {
        "track": "the pipeline's own construction: track_day(samples, physical_gate()) with the "
                 "150 m gate; the QUANTITY it returns is the raw H1 of the slot (track_h is the same "
                 "number after assignment), so this arm reproduces h_ref of the series artifact",
        "first": "raw H1 of every parsed slot, no tracker, no gate",
        "lowest": "min(H1, H2) of every parsed slot (the instrument's own 'lowest layer'), no tracker",
        "highest": "H2 of every slot where it exists, no tracker - the second, higher return",
        "strong_q": "the lowest return of the slots whose quality Q is at or above that day's 90th "
                    "percentile of Q: the closest available strength proxy, because the backscatter "
                    "field L is 9999 (empty) on every line of these logs",
    },
    "statistic": "median over the tracked planes of the per-layer Spearman between the plane's "
                 "height series and the reference (levels); the layer set is the one of "
                 "experiments/v2/layer_tracking_real.json with a beam-crossing correlation and "
                 ">= 30 frames; the frames are identical in every arm",
    "same_inputs": "every construction reads the same raw files and the same frames; only the rule "
                   "that turns returns into a height differs",
    "clock": "the reference is read at the SERIES frame's time of the same stamp (the series stores "
             "t + 3 h, the layer series the raw camera clock)",
    "within_day_shift": "the reference is read at t + delta for delta = +-1..+-10 frame steps (60 s) "
                        "inside the SAME day; the own pair is called distinguishable when it lies "
                        "outside [p5, p95] of the 20 shifted values",
    "verdict_rule": "the link is the TRACKER's when it is distinguishable from the shift for the "
                    "current construction only; it is the INSTRUMENT's when it is distinguishable for "
                    "the constructions that have no tracker (first, lowest, highest, strong_q) as well",
    "refusals": "every day without a log, every layer without enough frames and every dropped pair is "
                "counted and reported",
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
    if len(a) < MIN_PAIRS or a.std() < 1e-12 or b.std() < 1e-12:
        return None
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


def median_of(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return None if not xs else float(np.median(xs))


def build_references(day_samples):
    """Every construction of one day, as (time of day, value) arrays on the DAY's own clock."""
    from cbh.reference.layers import physical_gate, track_day

    samples = day_samples
    slots, _events = track_day(samples, physical_gate())
    out = {}
    base = (np.array([s["t"] for s in slots], float) % 86400.0,
            np.array([np.nan if s["h1"] is None else s["h1"] for s in slots], float))
    out["track"] = base
    out["track_h"] = (np.array([s["t"] for s in slots], float) % 86400.0,
                      np.array([np.nan if s.get("track_h") is None else s["track_h"]
                                for s in slots], float))
    t = np.array([s.time.timestamp() for s in samples], float) % 86400.0
    out["first"] = (t, np.array([np.nan if s.h1 is None else s.h1 for s in samples], float))
    out["lowest"] = (t, np.array([np.nan if s.lowest is None else s.lowest for s in samples], float))
    out["highest"] = (t, np.array([np.nan if s.h2 is None else s.h2 for s in samples], float))
    q = np.array([np.nan if s.quality is None else s.quality for s in samples], float)
    thr = float(np.nanpercentile(q, 90)) if np.isfinite(q).any() else np.inf
    strong = np.array([np.nan if (s.quality is None or s.quality < thr or s.lowest is None)
                       else s.lowest for s in samples], float)
    out["strong_q"] = (t, strong)
    out["_q_threshold"] = thr
    for k in list(out):
        if k.startswith("_"):
            continue
        tod, val = out[k]
        order = np.argsort(tod)
        out[k] = (tod[order], val[order])
    return out


def main() -> int:
    from cbh.data.selection import SelectionRecord
    from cbh.sources.ceilometer import parse_ceilometer_log

    ser = json.loads(SERIES.read_text())
    art = json.loads(LAYERS_ART.read_text())
    series_by_key = {("%s|%s" % (f["day"], f["stamp"])): f for f in ser["frames"]}
    use = [f for f in ser["frames"]
           if isinstance(f.get("H_m"), (int, float)) and f.get("h_ref") is not None
           and isinstance(f.get("t"), (int, float))]
    days = sorted({f["day"] for f in use})
    layers = [L for L in art["layers"].values()
              if L.get("correlation", {}).get("status") == "ok"
              and len(L.get("series", [])) >= MIN_LAYER_FRAMES]
    layer_pts = {}
    dropped_pts = 0
    for L in layers:
        pts = []
        for p in L["series"]:
            f = series_by_key.get("%s|%s" % (L["day"], p["stamp"]))
            if f is None or not isinstance(f.get("t"), (int, float)):
                dropped_pts += 1
                continue
            pts.append((f["t"], p["height_m"]))
        layer_pts["%s#%d" % (L["day"], L["layer"])] = {"day": L["day"], "pts": pts}

    refs = {}
    missing_days = []
    q_thr = {}
    for d in days:
        p = SCILO / ("Zve_Sci_" + d.replace("-", "")[2:] + ".txt")
        if not p.is_file():
            missing_days.append(d)
            continue
        samples = parse_ceilometer_log(p)
        refs[d] = build_references(samples)
        q_thr[d] = refs[d]["_q_threshold"]
    names = ["track", "track_h", "first", "lowest", "highest", "strong_q"]

    def ref_value(day, t, name, shift_s=0.0):
        if day not in refs:
            return np.nan
        tod, val = refs[day][name]
        x = (float(t) % 86400.0) + shift_s
        if len(tod) < 2 or x < tod[0] or x > tod[-1]:
            return np.nan
        return float(np.interp(x, tod, val))

    def layer_stats(name, shift_s=0.0):
        vals, per_layer = [], []
        for key, L in layer_pts.items():
            if len(L["pts"]) < MIN_LAYER_FRAMES:
                continue
            r = [ref_value(L["day"], t, name, shift_s) for t, _h in L["pts"]]
            per_layer.append(spearman([h for _t, h in L["pts"]], r))
            vals.extend([x for x in r if np.isfinite(x)])
        return {"median_spearman": median_of(per_layer),
                "layers_used": sum(1 for x in per_layer if x is not None),
                "layers_negative": sum(1 for x in per_layer if x is not None and x < 0),
                "layers_positive": sum(1 for x in per_layer if x is not None and x > 0)}

    # anchor: the 'track' arm must reproduce the series' own h_ref
    own_pairs = []
    for f in use:
        v = ref_value(f["day"], f["t"], "track")
        if np.isfinite(v):
            own_pairs.append((f["h_ref"], v))
    anchor = (spearman([a for a, _ in own_pairs], [b for _, b in own_pairs]) if own_pairs else None)

    report = {"schema": SCHEMA,
              "declared": {**DECLARED, "days": len(days), "layers": len(layers),
                           "frames": len(use), "shift_offsets": len(SHIFTS),
                           "q_threshold_by_day": {d: q_thr[d] for d in sorted(q_thr)}},
              "anchor": {"track_arm_vs_series_h_ref_spearman": None if anchor is None else round(anchor, 4),
                         "pairs": len(own_pairs),
                         "note": "the 'track' arm must reproduce h_ref; anything below 1.0 means the "
                                 "reconstruction is not the pipeline's own"},
              "constructions": {}, "refusals": {}, "provenance": {}}

    for name in names:
        own = layer_stats(name)
        shifts = {}
        for delta in SHIFTS:
            s = layer_stats(name, shift_s=delta * 60.0)
            shifts[delta] = s["median_spearman"]
        arr = np.array([v for v in shifts.values() if v is not None and np.isfinite(v)], float)
        entry = {"median_spearman": None if own["median_spearman"] is None else round(own["median_spearman"], 4),
                 "layers_used": own["layers_used"], "layers_negative": own["layers_negative"],
                 "layers_positive": own["layers_positive"]}
        if len(arr) and own["median_spearman"] is not None:
            p5, p50, p95 = (float(np.percentile(arr, 5)), float(np.median(arr)),
                            float(np.percentile(arr, 95)))
            pos = float(np.mean(arr <= own["median_spearman"]))
            entry["shift"] = {"shifts_n": int(len(arr)), "shifted_median": round(p50, 4),
                              "shifted_p5": round(p5, 4), "shifted_p95": round(p95, 4),
                              "own_position": round(pos, 4),
                              "distinguishable": bool(own["median_spearman"] < p5
                                                       or own["median_spearman"] > p95)}
        else:
            entry["shift"] = {"shifts_n": 0, "distinguishable": None}
        report["constructions"][name] = entry

    report["refusals"] = {"days_without_a_log": missing_days,
                          "days_without_a_log_count": len(missing_days),
                          "layer_points_dropped_no_series_record": int(dropped_pts),
                          "layers_in_artifact": len(art["layers"]),
                          "layers_used": len(layers),
                          "layers_refused_no_beam_correlation": int(len(art["layers"]) - len(layers))}

    dist = {k: bool(v.get("shift", {}).get("distinguishable")) for k, v in report["constructions"].items()}
    trackless = ["first", "lowest", "highest", "strong_q"]
    instrument = [k for k in trackless if dist.get(k)]
    verdict = {
        "distinguishable_by_construction": dist,
        "constructions_without_a_tracker_that_keep_the_link": instrument,
        "belongs_to": ("the instrument (a tracker-free construction keeps the time-locked link)"
                       if instrument else
                       "the reference tracker (only the tracked construction keeps the link)"),
        "numbers": {k: {"spearman": report["constructions"][k]["median_spearman"],
                        "shift_p5": report["constructions"][k].get("shift", {}).get("shifted_p5"),
                        "shift_p95": report["constructions"][k].get("shift", {}).get("shifted_p95"),
                        "distinguishable": dist.get(k),
                        "layers": report["constructions"][k]["layers_used"]}
                    for k in names}}
    report["verdict"] = verdict

    keys_sel = sorted({"%s|%s" % (f["day"], f["stamp"]) for f in use})
    selection = SelectionRecord(
        selection_rule_id="reference-constructions/one-link-vs-six-constructions/1",
        observation_unit="one frame = (day, DCIM stamp) with a height and a reference value",
        keys=tuple(keys_sel), canonical_form="day|stamp", n_inputs=len(keys_sel),
        denominator={"frames_in_series": int(len(ser["frames"])),
                     "frames_with_a_reference": int(len(use)), "days": len(days),
                     "layers_used": int(report["constructions"]["track"]["layers_used"]),
                     "constructions": len(names), "shift_offsets": len(SHIFTS)},
        stored_in="frames[].day + frames[].stamp, in this order",
        exclusions={"frames without a reference": int(len(ser["frames"]) - len(use)),
                    "layers without a beam-crossing correlation":
                        int(len(art["layers"]) - len(layers)),
                    "days without a raw log": len(missing_days)},
        note="every construction uses the same frames and the same layer set; only the rule that "
             "turns raw returns into a height differs")
    files = [str(SERIES.relative_to(REPO)), str(LAYERS_ART.relative_to(REPO)),
             str(NULLTEST.relative_to(REPO)), "src/cbh/reference/layers.py",
             "src/cbh/sources/ceilometer.py", "experiments/v2/reference_construction_test.py"] + \
            [str(p.relative_to(REPO)) for p in sorted(CALIB.glob("*.json"))]
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                                capture_output=True, text=True).stdout.strip())
    report["provenance"] = {
        "artifact": {"schema": SCHEMA, "path": str(OUT)},
        "produced_by": {"script": "experiments/v2/reference_construction_test.py", "entry_point": "main()",
                        "command": "python3 experiments/v2/reference_construction_test.py",
                        "cwd": str(REPO), "git_revision": head, "tree_dirty": dirty,
                        "code_sha256": {p: sha256_file(REPO / p) for p in files},
                        "environment": {"python": platform.python_version(), "numpy": np.__version__},
                        "parameters": DECLARED},
        "inputs": [{"role": "raw_returns", "day": Path(p).name, "path": str(p), "sha256": sha256_file(p)}
                   for p in sorted(SCILO.glob("Zve_Sci_*.txt"))]
                  + [{"role": "series_and_reference", "path": str(SERIES), "sha256": sha256_file(SERIES)},
                     {"role": "layer_run", "path": str(LAYERS_ART), "sha256": sha256_file(LAYERS_ART)},
                     {"role": "null_test", "path": str(NULLTEST), "sha256": sha256_file(NULLTEST)}]
                  + [{"role": "calibration", "path": str(p.relative_to(REPO)), "sha256": sha256_file(p)}
                     for p in sorted(CALIB.glob("*.json"))],
        "on_what": selection.as_json()}
    report["provenance"]["artifact"]["content_sha256"] = hashlib.sha256(
        canonical({"constructions": report["constructions"],
                   "verdict": {"distinguishable": dist, "belongs_to": verdict["belongs_to"]}}).encode()
    ).hexdigest()
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + chr(10))

    print("anchor: track arm vs series h_ref  Spearman %s on %d pairs"
          % (None if anchor is None else round(anchor, 4), len(own_pairs)))
    print("frames %d | days %d | layers %d | shifts %d"
          % (len(use), len(days), len(layers), len(SHIFTS)))
    for name in names:
        e = report["constructions"][name]
        s = e["shift"]
        print("%-9s Spearman %8s  layers %3d (neg %3d)  shifted median %8s [p5 %8s, p95 %8s]  "
              "distinguishable %s"
              % (name, e["median_spearman"], e["layers_used"], e["layers_negative"],
                 s.get("shifted_median"), s.get("shifted_p5"), s.get("shifted_p95"),
                 s.get("distinguishable")))
    print("refusals:", json.dumps(report["refusals"], ensure_ascii=False))
    print("VERDICT belongs to:", verdict["belongs_to"])
    print("constructions keeping the link without a tracker:", verdict[
        "constructions_without_a_tracker_that_keep_the_link"])
    print("selection_id", selection.selection_id(), "keys", len(keys_sel))
    print("written", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
