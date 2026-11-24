
# PURPOSE: Recompute the paper's decisive inversion (R-72) on the reference series the
#          owner adopted. R-72's median level correlation (+0.663, p_eff 0.00187,
#          n_eff 28.5) was measured against the raw H1 series; the 45 s hysteresis rule
#          changes 1.53 % of slots and removes 47 % of the >500 m jumps, so the same
#          analysis is re-run on the same 8 h dump, window, binning and estimators with
#          only the reference series swapped. Both series are reported side by side, the
#          regime labels are compared, and the dynamics statistics are recomputed.
# INPUTS: experiments/w28/matches_roma_full_20250523.npz (2,799 frames); the DOL-2 log;
#         experiments/w28/w28_detection_floor.py (the analysis, imported so the binning
#         and estimators are literally the same code).
# OUTPUTS: experiments/gt/hysteresis_reanalysis.json; a summary on stdout.
# KEYWORDS: R-72, inversion, hysteresis, reference_series, n_eff, regime, reanalysis
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(os.path.dirname(HERE)), "archive", "v1")
OUT_JSON = os.path.join(HERE, "hysteresis_reanalysis.json")
LOG = "/home/iustimov/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt"
CEILO_DIR = "/home/iustimov/clouds_data/Звенигород/scilometer"
HYST_JUMP_M, HYST_SLOTS = 500.0, 3
REGIME_LOW_M, REGIME_HIGH_M = 2750.0, 3500.0
sys.path.insert(0, os.path.join(REPO, "experiments", "w28"))
sys.path.insert(0, os.path.join(REPO, "experiments", "w1"))
sys.path.insert(0, os.path.join(REPO, "src"))
import w28_detection_floor as W                                          # noqa: E402
from clouds.sources import ceilometer as C                               # noqa: E402
import audit_ceilometer as A                                             # noqa: E402
NO_DETECTION = 9999


# PURPOSE: Build the adopted 45 s hysteresis series exactly as the audit implements it:
#          iterate ALL slots (9999 included), reset the candidate/streak at a no-detection
#          slot, accept a >500 m change only after it persists 3 slots.
# INPUTS: records from audit_ceilometer.parse_file (dicts with ts/h1/...).
# OUTPUTS: list of (utc_timestamp, base_height) with None dropped, in W.series_h1 format.
# KEYWORDS: hysteresis, reference_series, adoption, gap_reset
def hysteresis_base(records):
    base, candidate, streak = [], None, 0
    for rec in records:
        if rec["h1"] == NO_DETECTION:
            base.append(None); candidate, streak = None, 0; continue
        if candidate is None or abs(rec["h1"] - candidate) <= HYST_JUMP_M:
            candidate, streak = rec["h1"], 0
        else:
            streak += 1
            if streak >= HYST_SLOTS:
                candidate, streak = rec["h1"], 0
        base.append(candidate)
    return base


# PURPOSE: Build the rule once over the concatenated 141-day series, exactly as the audit
#          did (the audit's layer_stats runs over all_records, so the candidate carries
#          across day boundaries - the only difference from a per-day application).
# INPUTS: the ceilometer directory.
# OUTPUTS: (records, base) with base[i] the hysteresis value of slot i (None at 9999).
# KEYWORDS: equivalence, concatenation, audit
def audited_series():
    records = []
    for name in sorted(f for f in os.listdir(CEILO_DIR)
                       if f.startswith("Zve_Sci_25") and f.endswith(".txt")):
        _d, day_records, _t, _u, _e = A.parse_file(os.path.join(CEILO_DIR, name))
        records += day_records
    return records, hysteresis_base(records)


# PURPOSE: Prove the re-implementation is the audited rule by reproducing the audit's
#          published series-wide counts (7,475 changed slots; jumps 5,144 -> 2,747) and by
#          comparing raw/base pairs on sampled slots.
# INPUTS: none (reads the ceilometer directory).
# OUTPUTS: dict with reproduced counts, the audit's published values and examples.
# KEYWORDS: equivalence, audit, unit_check
def prove_equivalence(records, base):
    changed = jumps_raw = jumps_hys = slots = 0
    examples = []
    for rec, b in zip(records, base):
        if rec["h1"] == NO_DETECTION:
            continue
        slots += 1
        if b is not None and b != rec["h1"]:
            changed += 1
            if len(examples) < 5:
                examples.append({"raw": rec["h1"], "hysteresis": b})
    for prev, cur, bprev, bcur in zip(records, records[1:], base, base[1:]):
        if (cur["ts"] - prev["ts"]).total_seconds() != 15.0:
            continue
        if prev["h1"] != NO_DETECTION and cur["h1"] != NO_DETECTION \
                and abs(cur["h1"] - prev["h1"]) > HYST_JUMP_M:
            jumps_raw += 1
        if bprev is not None and bcur is not None and abs(bcur - bprev) > HYST_JUMP_M:
            jumps_hys += 1
    return {"slots": slots, "changed_slots": changed, "changed_frac": round(changed / slots, 4),
            "jumps_raw": jumps_raw, "jumps_hysteresis": jumps_hys,
            "audit_published": {"changed_slots": 7475, "jumps_raw": 5144, "jumps_hysteresis": 2747},
            "matches_audit": bool(changed == 7475 and jumps_raw == 5144 and jumps_hys == 2747),
            "example_slots": examples}


# PURPOSE: Label each dump frame low/high from a reference series at the frame stamp.
# INPUTS: stamps; series [(ts, height)]; tolerance seconds.
# OUTPUTS: list of labels ("low"/"high"/None).
# KEYWORDS: regime, labels, stratification
def regime_labels(stamps, series, tolerance_s=60.0):
    times = np.array([t for t, _ in series], float)
    values = np.array([v for _, v in series], float)
    labels = []
    for stamp in stamps:
        t = W.parse_stamp(stamp)
        if t is None:
            labels.append(None); continue
        ts = t.timestamp()
        pos = int(np.searchsorted(times, ts))
        best, best_dt = None, None
        for cand in (pos - 1, pos):
            if 0 <= cand < len(times):
                delta = abs(times[cand] - ts)
                if best_dt is None or delta < best_dt:
                    best, best_dt = cand, delta
        if best is None or best_dt is None or best_dt > tolerance_s:
            labels.append(None); continue
        h = values[best]
        labels.append("high" if h >= REGIME_HIGH_M else ("low" if h <= REGIME_LOW_M else None))
    return labels


# PURPOSE: Entry point.
# INPUTS: none.
# OUTPUTS: JSON written; both series side by side on stdout.
# KEYWORDS: main, reanalysis, verdict
def main():
    stamps, uv, kp2 = W.read_dump(W.FULL)
    print(f"dump: {len(stamps)} frames, {stamps[0]} .. {stamps[-1]}")
    samples = C.parse_ceilometer_log(LOG)
    records_all, base_all = audited_series()
    raw = [(s.time.timestamp() - W.OFFSET_S, s.h1) for s in samples if s.h1 is not None]
    hys = [(rec["ts"].timestamp() - W.OFFSET_S, b)
           for rec, b in zip(records_all, base_all)
           if b is not None and rec["ts"].date().isoformat() == "2025-05-23"]
    ts_raw = np.array([t for t, _ in raw])
    ts_hys = np.array([t for t, _ in hys])
    print(f"reference slots: raw={len(raw)} hysteresis={len(hys)}")
    report = {"dump": os.path.basename(W.FULL), "frames": len(stamps),
              "rule": {"threshold_m": HYST_JUMP_M, "persistence_slots": HYST_SLOTS,
                       "application": "concatenated 141-day series, as the audit did; the "
                                      "candidate carries across day boundaries"},
              "equivalence": prove_equivalence(records_all, base_all),
              "series": {}}
    results = {}
    for label, series, ts in (("raw H1", raw, ts_raw),
                              ("hysteresis 500 m / 3 slots", hys, ts_hys)):
        res, rows, ref, tt = W.run_arm(label, stamps, uv, kp2, series, series, ts, ts)
        n_rho = W.critical_rho(res["n_eff_ref"])
        res["critical_abs_rho_p05"] = float(n_rho)
        hits = {nm: s for nm, s in res["statistics"].items()
                if abs(s["level_rho"]) > n_rho
                and s.get("level_p_neff", s["level_p"]) < res["alpha_bonferroni"]}
        inversion = {nm: s for nm, s in hits.items()
                     if nm in W.LOCATION and s["level_rho"] > 0}
        res["hits"] = {nm: {"level_rho": s["level_rho"], "level_p_neff": s["level_p_neff"]}
                       for nm, s in hits.items()}
        res["inversions"] = sorted(inversion)
        results[label] = res
        report["series"][label] = res
    names = sorted(set(results["raw H1"]["statistics"]) | set(results["hysteresis 500 m / 3 slots"]["statistics"]))
    rows_out = []
    for nm in names:
        a = results["raw H1"]["statistics"].get(nm, {})
        b = results["hysteresis 500 m / 3 slots"]["statistics"].get(nm, {})
        rows_out.append({"statistic": nm,
                         "level_rho_raw": a.get("level_rho"), "level_rho_hys": b.get("level_rho"),
                         "delta_rho": (b.get("level_rho", np.nan) - a.get("level_rho", np.nan))
                         if (a.get("level_rho") is not None and b.get("level_rho") is not None) else None,
                         "level_p_raw": a.get("level_p"), "level_p_hys": b.get("level_p"),
                         "p_eff_raw": a.get("level_p_neff"), "p_eff_hys": b.get("level_p_neff"),
                         "n_eff_raw": a.get("n_eff"), "n_eff_hys": b.get("n_eff"),
                         "dyn_rho_raw": a.get("dynamics_rho"), "dyn_rho_hys": b.get("dynamics_rho"),
                         "dyn_p_raw": a.get("dynamics_p"), "dyn_p_hys": b.get("dynamics_p"),
                         "dyn_p_eff_raw": a.get("dynamics_p_neff"), "dyn_p_eff_hys": b.get("dynamics_p_neff")})
    report["side_by_side"] = rows_out
    lab_raw = regime_labels(stamps, raw)
    lab_hys = regime_labels(stamps, hys)
    changed = [(stamps[i], lab_raw[i], lab_hys[i]) for i in range(len(stamps))
               if lab_raw[i] is not None and lab_hys[i] is not None and lab_raw[i] != lab_hys[i]]
    report["regimes"] = {
        "raw": {"low": lab_raw.count("low"), "high": lab_raw.count("high"),
                "unlabelled": lab_raw.count(None)},
        "hysteresis": {"low": lab_hys.count("low"), "high": lab_hys.count("high"),
                       "unlabelled": lab_hys.count(None)},
        "frames_changed": len(changed),
        "changed_examples": [{"stamp": s, "raw": a, "hysteresis": b} for s, a, b in changed[:5]],
    }
    a = results["raw H1"]; b = results["hysteresis 500 m / 3 slots"]
    med_raw = a["statistics"].get("median", {})
    med_hys = b["statistics"].get("median", {})
    survived = ("median" in b["inversions"] and
                abs(med_hys.get("level_rho", 0)) > b["critical_abs_rho_p05"] and
                med_hys.get("level_p_neff", 1) < b["alpha_bonferroni"])
    report["verdict"] = {
        "median_level_rho_raw": med_raw.get("level_rho"),
        "median_level_rho_hysteresis": med_hys.get("level_rho"),
        "delta_median_rho": (med_hys.get("level_rho", np.nan) - med_raw.get("level_rho", np.nan))
        if (med_raw and med_hys) else None,
        "median_p_eff_raw": med_raw.get("level_p_neff"),
        "median_p_eff_hysteresis": med_hys.get("level_p_neff"),
        "n_eff_ref_raw": a["n_eff_ref"], "n_eff_ref_hysteresis": b["n_eff_ref"],
        "critical_abs_rho_raw": a["critical_abs_rho_p05"],
        "critical_abs_rho_hysteresis": b["critical_abs_rho_p05"],
        "inversions_raw": a["inversions"], "inversions_hysteresis": b["inversions"],
        "decisive_survives": bool(survived),
        "classification": ("decisive inversion survives" if survived
                           else "decisive inversion does not survive the adopted series"),
    }
    with open(OUT_JSON, "w") as handle:
        json.dump(report, handle, indent=1, sort_keys=True, default=str)
        handle.write("\n")

    eq = report["equivalence"]
    print(f"equivalence: changed={eq['changed_slots']}/{eq['slots']} "
          f"({eq['changed_frac']}), jumps {eq['jumps_raw']} -> {eq['jumps_hysteresis']}, "
          f"matches audit: {eq['matches_audit']}")
    for label in ("raw H1", "hysteresis 500 m / 3 slots"):
        r = results[label]
        print(f"\n[{label}] bins={r['n_bins']} n_eff_ref={r['n_eff_ref']:.2f} "
              f"|rho|crit={r['critical_abs_rho_p05']:.3f} bonf={r['alpha_bonferroni']:.5f}")
        print(f"{'statistic':>14} {'level':>8} {'p':>8} {'p_eff':>8} {'n_eff':>6} {'dyn':>8} {'dyn_p':>8}")
        for nm, s in r["statistics"].items():
            print(f"{nm:>14} {s['level_rho']:>+8.3f} {s['level_p']:>8.4f} "
                  f"{s.get('level_p_neff', float('nan')):>8.4f} {s['n_eff']:>6.1f} "
                  f"{s['dynamics_rho']:>+8.3f} {s['dynamics_p']:>8.4f}")
        print(f"  inversions: {r['inversions']}")
    rg = report["regimes"]
    print(f"\nregimes raw low/high/unlabelled = {rg['raw']['low']}/{rg['raw']['high']}/{rg['raw']['unlabelled']}; "
          f"hysteresis = {rg['hysteresis']['low']}/{rg['hysteresis']['high']}/{rg['hysteresis']['unlabelled']}; "
          f"frames changed = {rg['frames_changed']}")
    print(f"verdict: {report['verdict']['classification']} "
          f"(median rho {report['verdict']['median_level_rho_raw']} -> "
          f"{report['verdict']['median_level_rho_hysteresis']})")
    print(f"json: {os.path.relpath(OUT_JSON, REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
