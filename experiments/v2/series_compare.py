
# PURPOSE: Compare the rebuilt series (series_23days_v2.json, current model) with the historical one
#          (series_23days.json, older model) frame by frame. The comparison is keyed on (day, stamp),
#          not on counts: the contract in docs/research/code-organisation.md §1 says two samples are
#          compared only by equal keys. Names the number of differing frames, the distribution of the
#          difference, the flag transitions, the totals (median, spread, refusal share) and examples
#          with their addresses.
# INPUTS: experiments/v2/series_23days.json (historical, no provenance record),
#         experiments/v2/series_23days_v2.json (rebuilt, provenance record inside).
# OUTPUTS: experiments/v2/series_23days_v2_vs_old.json, tables on stdout.
# KEYWORDS: series, frame_by_frame, comparison, provenance, selection_id
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
OLD = REPO / "experiments" / "v2" / "series_23days.json"
NEW = REPO / "experiments" / "v2" / "series_23days_v2.json"
OUT = REPO / "experiments" / "v2" / "series_23days_v2_vs_old.json"
NAMED = [("2025-05-24", "img-2025-05-24T08-05-04"), ("2025-05-15", "img-2025-05-15T08-59-01")]
THRESHOLDS = (0.05, 1.0, 10.0, 100.0, 1000.0)


def key(f):
    return "%s|%s" % (f["day"], f["stamp"])


def index(series):
    return {key(f): f for f in series["frames"]}


def q(a, p):
    return None if not len(a) else round(float(np.percentile(a, p)), 2)


def totals(series):
    frames = series["frames"]
    fitted = [f for f in frames if isinstance(f.get("H_m"), (int, float))]
    ok = [f for f in frames if f.get("flag") == "ok"]
    H = np.array([f["H_m"] for f in fitted], float)
    Ho = np.array([f["H_m"] for f in ok], float)
    rms = np.array([f["rms_px"] for f in fitted if isinstance(f.get("rms_px"), (int, float))
                    and np.isfinite(f["rms_px"])], float)
    a = np.array([f["a_px"] for f in fitted if isinstance(f.get("a_px"), (int, float))
                  and np.isfinite(f["a_px"])], float)
    return {"frames": len(frames), "fitted": len(fitted), "flag_ok": len(ok),
            "flag_tilted": sum(1 for f in frames if f.get("flag") == "tilted"),
            "refused": sum(1 for f in frames if f.get("flag") == "refused"),
            "refused_share": round(sum(1 for f in frames if f.get("flag") == "refused") / max(len(frames), 1), 4),
            "H_median_all_fitted_m": round(float(np.median(H)), 1) if H.size else None,
            "H_iqr_all_fitted_m": round(float(np.percentile(H, 75) - np.percentile(H, 25)), 1) if H.size else None,
            "H_median_ok_m": round(float(np.median(Ho)), 1) if Ho.size else None,
            "H_iqr_ok_m": round(float(np.percentile(Ho, 75) - np.percentile(Ho, 25)), 1) if Ho.size else None,
            "H_at_upper_bound": int(np.sum(H >= 19999.0)) if H.size else 0,
            "rms_median_px": round(float(np.median(rms)), 3) if rms.size else None,
            "a_median_px": round(float(np.median(a)), 3) if a.size else None}


def main() -> int:
    import sys
    old_path = Path(sys.argv[1]) if len(sys.argv) > 2 else OLD
    new_path = Path(sys.argv[2]) if len(sys.argv) > 2 else NEW
    old = json.loads(old_path.read_text())
    new = json.loads(new_path.read_text())
    oi, ni = index(old), index(new)
    keys_old, keys_new = set(oi), set(ni)
    both = sorted(keys_old & keys_new)
    # each artifact's own sample, derived by the one record module from the keys it actually
    # stores: the historical series has no provenance block, so its record is an adapter's product,
    # and the two ids must agree when the two analyses claim the same frames in the same order
    from cbh.data.selection import SelectionRecord
    order_old = [key(f) for f in old["frames"]]
    order_new = [key(f) for f in new["frames"]]

    def sample(order, series):
        return SelectionRecord(selection_rule_id="(not recorded in the historical artifact)",
                               observation_unit="one frame = (day, DCIM stamp)", keys=tuple(order),
                               canonical_form="day|stamp", n_inputs=len(order),
                               denominator={"frames": len(series["frames"]), "keys": len(order)},
                               stored_in="frames[].day + frames[].stamp, in this order")

    sample_old, sample_new = sample(order_old, old), sample(order_new, new)

    dH, rows = [], []
    presence = {"both_fitted": 0, "old_only_fitted": 0, "new_only_fitted": 0, "neither": 0}
    flag_trans = {}
    for k in both:
        a, b = oi[k], ni[k]
        ha, hb = a.get("H_m"), b.get("H_m")
        if isinstance(ha, (int, float)) and isinstance(hb, (int, float)):
            presence["both_fitted"] += 1
            d = float(hb) - float(ha)
            dH.append(d)
            rows.append((abs(d), k, ha, hb, a.get("flag"), b.get("flag")))
        elif isinstance(ha, (int, float)):
            presence["old_only_fitted"] += 1
        elif isinstance(hb, (int, float)):
            presence["new_only_fitted"] += 1
        else:
            presence["neither"] += 1
        flag_trans[(a.get("flag"), b.get("flag"))] = flag_trans.get((a.get("flag"), b.get("flag")), 0) + 1

    dH = np.array(dH, float)
    dist = {"n_pairs": int(dH.size),
            "identical_to_0.05_m": int(np.sum(np.abs(dH) < 0.05)),
            "differing_frames": int(np.sum(np.abs(dH) >= 0.05)),
            "share_differing": round(float(np.mean(np.abs(dH) >= 0.05)), 4),
            "abs_p50_m": q(np.abs(dH), 50), "abs_p90_m": q(np.abs(dH), 90),
            "abs_p99_m": q(np.abs(dH), 99), "abs_max_m": round(float(np.max(np.abs(dH))), 1) if dH.size else None,
            "signed_p05_m": q(dH, 5), "signed_p50_m": q(dH, 50), "signed_p95_m": q(dH, 95),
            "share_positive": round(float(np.mean(dH > 0)), 4)}
    for t in THRESHOLDS:
        dist["abs_above_%g_m" % t] = int(np.sum(np.abs(dH) >= t))

    # which fields move with the model and which are model-independent: a result built only on
    # n / du_med_px / h_ref / track cannot change when only the estimator changes
    fields = {}
    for name in ("n", "du_med_px", "h_ref", "track", "sigma_m", "rms_px", "a_px"):
        same = diff = miss = 0
        for k in both:
            a, b = oi[k].get(name), ni[k].get(name)
            if a is None or b is None:
                miss += 1
            elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if abs(float(a) - float(b)) < 5e-4:
                    same += 1
                else:
                    diff += 1
            else:
                same += int(a == b)
                diff += int(a != b)
        fields[name] = {"same": same, "differ": diff, "missing_either": miss}

    worst = sorted(rows, reverse=True)[:8]
    named = []
    for day, stamp in NAMED:
        k = "%s|%s" % (day, stamp)
        a, b = oi.get(k, {}), ni.get(k, {})
        named.append({"key": k, "old_H_m": a.get("H_m"), "new_H_m": b.get("H_m"),
                      "old_flag": a.get("flag"), "new_flag": b.get("flag"),
                      "delta_m": (round(float(b["H_m"]) - float(a["H_m"]), 1)
                                  if isinstance(a.get("H_m"), (int, float))
                                  and isinstance(b.get("H_m"), (int, float)) else None)})
    flag_changed = sorted([r for r in rows if r[4] != r[5]], reverse=True)[:8]

    report = {
        "declared": {"comparison_key": "(day, stamp)", "difference": "H_m(new) - H_m(old)",
                     "differing_threshold_m": 0.05,
                     "old": {"path": str(OLD.relative_to(REPO)), "has_provenance": "provenance" in old},
                     "new": {"path": str(NEW.relative_to(REPO)),
                             "has_provenance": "provenance" in new,
                             "selection_id": new.get("provenance", {}).get("on_what", {}).get("selection_id"),
                             "selection_rule_id": new.get("provenance", {}).get("on_what", {}).get("selection_rule_id")}},
        "keys": {"old": len(keys_old), "new": len(keys_new), "common": len(both),
                 "only_old": len(keys_old - keys_new), "only_new": len(keys_new - keys_old),
                 "only_old_examples": sorted(keys_old - keys_new)[:5],
                 "only_new_examples": sorted(keys_new - keys_old)[:5]},
        "samples": {"old": {"keys": len(sample_old.keys),
                            "selection_id": sample_old.selection_id(),
                            "key_list_sha256": sample_old.key_list_sha256()},
                    "new": {"keys": len(sample_new.keys),
                            "selection_id": sample_new.selection_id(),
                            "key_list_sha256": sample_new.key_list_sha256()},
                    "same_keys_in_same_order": sample_old.keys == sample_new.keys,
                    "same_selection_id": sample_old.selection_id() == sample_new.selection_id()},
        "presence": presence,
        "fields": fields,
        "distribution": dist,
        "flags": {"transitions": {"%s->%s" % kk: v for kk, v in sorted(flag_trans.items())},
                  "changed_frames": sum(v for kk, v in flag_trans.items() if kk[0] != kk[1])},
        "worst_changes": [{"key": r[1], "old_H_m": r[2], "new_H_m": r[3], "delta_m": round(r[3] - r[2], 1),
                           "old_flag": r[4], "new_flag": r[5]} for r in worst],
        "named_cases": named,
        "flag_changed_examples": [{"key": r[1], "old_H_m": r[2], "new_H_m": r[3],
                                   "old_flag": r[4], "new_flag": r[5]} for r in flag_changed],
        "totals": {"old": totals(old), "new": totals(new)},
        "per_day": {}}
    for day in sorted({f["day"] for f in old["frames"]} | {f["day"] for f in new["frames"]}):
        old_rows = [f for f in old["frames"] if f["day"] == day]
        new_rows = [f for f in new["frames"] if f["day"] == day]
        pairs = [(oi[key(f)], ni[key(f)]) for f in old_rows if key(f) in ni
                 and isinstance(f.get("H_m"), (int, float))
                 and isinstance(ni[key(f)].get("H_m"), (int, float))]
        dd = np.array([b["H_m"] - a["H_m"] for a, b in pairs], float)
        report["per_day"][day] = {
            "frames_old": len(old_rows), "frames_new": len(new_rows),
            "pair_differing": int(np.sum(np.abs(dd) >= 0.05)) if dd.size else 0,
            "pair_abs_p50_m": q(np.abs(dd), 50), "pair_abs_max_m": round(float(np.max(np.abs(dd))), 1) if dd.size else None,
            "old_ok": sum(1 for f in old_rows if f.get("flag") == "ok"),
            "new_ok": sum(1 for f in new_rows if f.get("flag") == "ok"),
            "old_at_bound": sum(1 for f in old_rows if isinstance(f.get("H_m"), (int, float)) and f["H_m"] >= 19999.0),
            "new_at_bound": sum(1 for f in new_rows if isinstance(f.get("H_m"), (int, float)) and f["H_m"] >= 19999.0),
            "old_H_median_m": round(float(np.median([f["H_m"] for f in old_rows if isinstance(f.get("H_m"), (int, float))])), 1)
            if any(isinstance(f.get("H_m"), (int, float)) for f in old_rows) else None,
            "new_H_median_m": round(float(np.median([f["H_m"] for f in new_rows if isinstance(f.get("H_m"), (int, float))])), 1)
            if any(isinstance(f.get("H_m"), (int, float)) for f in new_rows) else None}
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")

    print("keys old %d new %d common %d only_old %d only_new %d"
          % (len(keys_old), len(keys_new), len(both), len(keys_old - keys_new), len(keys_new - keys_old)))
    print("samples old %s new %s same_keys %s same_id %s"
          % (sample_old.selection_id(), sample_new.selection_id(),
             sample_old.keys == sample_new.keys,
             sample_old.selection_id() == sample_new.selection_id()))
    print("presence", presence)
    print("fields", json.dumps(fields, ensure_ascii=False))
    print("distribution", json.dumps(dist, ensure_ascii=False))
    print("flags", report["flags"]["transitions"], "changed", report["flags"]["changed_frames"])
    print("totals old", json.dumps(report["totals"]["old"], ensure_ascii=False))
    print("totals new", json.dumps(report["totals"]["new"], ensure_ascii=False))
    for n in named:
        print("named", n)
    for r in report["worst_changes"][:5]:
        print("worst", r)
    print("written", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
