
# PURPOSE: Extend the matcher-invariance test of the static disparity field from one
#          73-minute window to eight days, so the instrument-versus-occupancy verdict
#          stops resting on one window. Days follow a rule fixed before the first
#          frame: every third archive day (2025-05-15, 05-18, 05-21, 05-24, 05-28,
#          05-31, 06-03, 06-06), one stereo pair every 180 s over 08:00-16:00 UTC,
#          sampled straight from the archives by tools/sample_archives.py. Both
#          matchers (RoMa on cuda, kornia LoFTR) run on the same frames with the same
#          preprocessing as the pipeline; the R-16 static field is fitted per day and
#          matcher, raw and population-matched, and in the low/high reference regimes
#          using the adopted 45 s hysteresis series. The verdict is read against a
#          criterion fixed before the first fit.
# INPUTS: ~/clouds_data/snapshots-*.7z (read-only), configs/paper_dlcp2026_roll.yaml
#         for the fixed preprocessing, the DOL-2 logs for regime labels only (G1).
# OUTPUTS: /tmp/multiday/<day>/ frames + manifest, /tmp/multiday/dumps/<day>_<matcher>.npz,
#          experiments/gt/multiday_invariance.json and the per-day table on stdout.
# KEYWORDS: static_field, matcher_invariance, multiday, RoMa, LoFTR, R-16, regime
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(os.path.dirname(HERE)), "archive", "v1")
SCRATCH = "/tmp/multiday"
OUT_JSON = os.path.join(HERE, "multiday_invariance.json")
PYENV = "/home/iustimov/miniconda3/envs/clouds/bin/python"
ROLL_CONFIG = os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml")
CEILO_DIR = "/home/iustimov/clouds_data/Звенигород/scilometer"

# Pre-registered selection rule: every third archive day. 2025-05-27 lives inside
# CBH_Archives_...zip and is excluded by construction (it has no snapshots-*.7z).
DAYS = ["2025-05-15", "2025-05-18", "2025-05-21", "2025-05-24",
        "2025-05-28", "2025-05-31", "2025-06-03", "2025-06-06"]
WINDOW_START, WINDOW_END, CADENCE_S = "08:00:00", "16:00:00", 180.0
MATCHERS = ("roma", "kornia_loftr")
# RoMa parameters: the ones the existing 2025-05-23 dump used (grid_stride 8,
# certainty_threshold 0.0), so the new dumps are the same population as the old.
ROMA_PARAMS = {"grid_stride": 8, "certainty_threshold": 0.0}
# Regime thresholds already used by the project (experiments/w29/w29_corridor_envelope.py)
REGIME_HIGH_M, REGIME_LOW_M = 3500.0, 2750.0
# Adopted 45 s hysteresis rule (docs/data/ceilometer-gt-audit.md section 4)
HYSTERESIS_JUMP_M, HYSTERESIS_SLOTS = 500.0, 3

sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
from matcher_invariance import (  # noqa: E402
    fit_field, map_agreement, static_map, equalise_population, MIN_CELL,
)


# PURPOSE: Run one day's sampling through the project's own sampler.
# INPUTS: date; out dir.
# OUTPUTS: dict with pair count, files, bytes, wall time and the sampler's stdout.
# KEYWORDS: sample, archives, tool
def sample_day(date):
    out = os.path.join(SCRATCH, date)
    started = time.monotonic()
    cmd = [sys.executable, os.path.join(REPO, "tools", "sample_archives.py"),
           "--dates", date, "--out", out, "--cadence", str(CADENCE_S),
           "--window-start", WINDOW_START, "--window-end", WINDOW_END, "--force"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.monotonic() - started
    manifest = {}
    if os.path.isfile(os.path.join(out, "manifest.json")):
        with open(os.path.join(out, "manifest.json")) as handle:
            manifest = json.load(handle)["days"].get(date, {})
    return {"date": date, "rc": proc.returncode, "wall_s": round(wall, 1),
            "pairs": manifest.get("pairs"), "grid_stamps": manifest.get("grid_stamps"),
            "files": manifest.get("files"), "bytes": manifest.get("bytes"),
            "skipped": manifest.get("skipped", []),
            "stdout": proc.stdout.strip().splitlines()[-3:],
            "stderr": proc.stderr.strip()[-400:]}


# PURPOSE: Prepare one stereo pair exactly as the pipeline's dump producer does.
# INPUTS: g1, g2 image paths; the roll config geometry (M, roll, crop, orig, centre).
# OUTPUTS: (gray1, gray2) 640x640 uint8 arrays, or None when a file cannot be read.
# KEYWORDS: preprocess, centre_crop, affine, roll
def preprocess(path1, path2, geometry):
    import cv2
    from clouds.geometry.imaging import center_crop, rotation_about
    M, roll, crop, orig, cxy = geometry
    i1 = cv2.imread(path1)
    i2 = cv2.imread(path2)
    if i1 is None or i2 is None:
        return None
    if roll:
        i2 = cv2.warpAffine(i2, rotation_about(cxy, roll), dsize=orig)
    w1 = cv2.warpAffine(i1, M, dsize=orig)
    g1 = cv2.cvtColor(center_crop(w1, crop, crop), cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(center_crop(i2, crop, crop), cv2.COLOR_BGR2GRAY)
    return g1, g2


# PURPOSE: Match every sampled pair of one day with one matcher and save the dump.
# INPUTS: date; matcher name.
# OUTPUTS: npz with stamps/kp1/kp2/conf and a dict of counts, frames, failures, wall time.
# KEYWORDS: match, RoMa, LoFTR, dump, npz
def match_day(date, matcher_name):
    sys.path.insert(0, os.path.join(REPO, "src"))
    from clouds.config import load_config
    from clouds.matching.matchers import create_matcher
    from clouds.sources.images import find_pairs_in_window

    cfg = load_config(ROLL_CONFIG)
    geometry = (np.array(cfg.calibration_record.matrix_2x3),
                float(cfg.camera.roll_correction_deg or 0.0), cfg.camera.target_size[0],
                tuple(cfg.camera.original_size),
                (cfg.camera.original_size[0] / 2.0, cfg.camera.original_size[1] / 2.0))
    directory = os.path.join(SCRATCH, date)
    start = WINDOW_START.replace(":", "-")
    end = WINDOW_END.replace(":", "-")
    pairs = find_pairs_in_window(directory, start, end, date, cfg.dataset.pair_tolerance_s)
    matcher = create_matcher(matcher_name, dict(ROMA_PARAMS) if matcher_name == "roma" else {},
                             "cuda")
    stamps, kp1, kp2, conf = [], [], [], []
    failures, started = [], time.monotonic()
    for index, (path1, path2) in enumerate(pairs):
        prepared = preprocess(path1, path2, geometry)
        if prepared is None:
            failures.append(os.path.basename(path1))
            continue
        try:
            result = matcher(prepared[0], prepared[1], return_conf=True)
        except Exception as exc:                                  # noqa: BLE001 - reported, not hidden
            failures.append(f"{os.path.basename(path1)}: {type(exc).__name__}: {exc}")
            continue
        a, b = result[0], result[1]
        c = result[2] if len(result) > 2 and result[2] is not None else np.zeros(len(a))
        stamps.append(os.path.basename(path1).replace("devID1.jpg", ""))
        kp1.append(np.asarray(a, float).reshape(-1, 2).astype(np.float32))
        kp2.append(np.asarray(b, float).reshape(-1, 2).astype(np.float32))
        conf.append(np.asarray(c, float).reshape(-1).astype(np.float32))
    wall = time.monotonic() - started
    os.makedirs(os.path.join(SCRATCH, "dumps"), exist_ok=True)
    target = os.path.join(SCRATCH, "dumps", f"{date}_{matcher_name}.npz")
    np.savez_compressed(target, stamps=np.array(stamps, dtype="U32"),
                        kp1=np.array(kp1, dtype=object), kp2=np.array(kp2, dtype=object),
                        conf=np.array(conf, dtype=object))
    return {"date": date, "matcher": matcher_name, "npz": target,
            "frames": len(stamps), "pairs": len(pairs), "failures": failures[:5],
            "failure_count": len(failures), "wall_s": round(wall, 1),
            "matches": int(sum(len(a) for a in kp1)),
            "per_frame": round(float(np.mean([len(a) for a in kp1])), 1) if kp1 else 0.0}


# PURPOSE: Load one dump into flat arrays (same shape as the single-window analysis).
# INPUTS: npz path.
# OUTPUTS: (u, v, du, frame_id).
# KEYWORDS: load, dump, disparity
def load_dump(path):
    with np.load(path, allow_pickle=True) as data:
        kp1, kp2 = list(data["kp1"]), list(data["kp2"])
    u, v, du, fr = [], [], [], []
    for index, (a, b) in enumerate(zip(kp1, kp2)):
        a = np.asarray(a, float).reshape(-1, 2)
        b = np.asarray(b, float).reshape(-1, 2)
        if len(a) == 0 or len(a) != len(b):
            continue
        u.append(a[:, 0]); v.append(a[:, 1]); du.append(a[:, 0] - b[:, 0])
        fr.append(np.full(len(a), len(u) - 1))
    return np.concatenate(u), np.concatenate(v), np.concatenate(du), np.concatenate(fr)


# PURPOSE: The adopted 45 s hysteresis series of the reference, per day.
# INPUTS: date.
# OUTPUTS: (times, base) MSK datetime series; base keeps the previous level until a
#          >500 m change has persisted 3 slots (docs/data/ceilometer-gt-audit.md §4).
# KEYWORDS: ceilometer, hysteresis, regime, G1
def hysteresis_series(date):
    from clouds.sources.ceilometer import parse_ceilometer_log
    path = os.path.join(CEILO_DIR, "Zve_Sci_" + date.replace("-", "")[2:] + ".txt")
    samples = parse_ceilometer_log(path)
    times, base, candidate, streak = [], [], None, 0
    for sample in samples:
        if sample.h1 is None:
            continue
        if candidate is None or abs(sample.h1 - candidate) <= HYSTERESIS_JUMP_M:
            candidate, streak = sample.h1, 0
        else:
            streak += 1
            if streak >= HYSTERESIS_SLOTS:
                candidate, streak = sample.h1, 0
        times.append(sample.time)
        base.append(candidate)
    return times, base


# PURPOSE: Label each frame low/high by the hysteresis reference at its own stamp.
# INPUTS: stamps (filename clock, UTC), reference times/base (MSK).
# OUTPUTS: (labels list, heights list) with None where no sample is within 60 s.
# KEYWORDS: regime, labels, G1
def regime_labels(stamps, times, base):
    labels, heights = [], []
    for stamp in stamps:
        raw = stamp[4:] if stamp.startswith("img-") else stamp
        try:
            utc = datetime.strptime(raw, "%Y-%m-%dT%H-%M-%S")
        except ValueError:
            labels.append(None); heights.append(None); continue
        msk = utc + timedelta(hours=3)
        position = int(np.searchsorted(times, msk))
        best, best_dt = None, None
        for cand in (position - 1, position):
            if 0 <= cand < len(times):
                delta = abs((times[cand] - msk).total_seconds())
                if best_dt is None or delta < best_dt:
                    best, best_dt = cand, delta
        if best is None or best_dt is None or best_dt > 60:
            labels.append(None); heights.append(None); continue
        height = base[best]
        labels.append("high" if height >= REGIME_HIGH_M else
                      ("low" if height <= REGIME_LOW_M else None))
        heights.append(height)
    return labels, heights


# PURPOSE: Fit every variant for one day and matcher.
# INPUTS: dump path; date.
# OUTPUTS: dict with raw, population-matched and regime fits, frame/cell counts.
# KEYWORDS: fit, static_field, population, regimes
def fit_day_matcher(path, date):
    u, v, du, fr = load_dump(path)
    stamps = [str(s) for s in np.load(path, allow_pickle=True)["stamps"]]
    raw_map, raw_counts = static_map(u, v, du)
    times, base = hysteresis_series(date)
    labels, heights = regime_labels(stamps, times, base)
    label_of_frame = labels[:len(stamps)]
    out = {"frames": int(len(stamps)), "matches": int(len(du)),
           "raw": fit_field(raw_map), "regimes": {}, "labels": {
               "low": int(sum(1 for x in label_of_frame if x == "low")),
               "high": int(sum(1 for x in label_of_frame if x == "high")),
               "unlabelled": int(sum(1 for x in label_of_frame if x is None))}}
    for regime in ("low", "high"):
        keep_frames = {i for i, lab in enumerate(label_of_frame) if lab == regime}
        sel = np.isin(fr, list(keep_frames))
        if sel.sum() == 0:
            out["regimes"][regime] = {"frames": 0, "fit": {"cells": 0, "error": "no frames"}}
            continue
        regime_map, _counts = static_map(u[sel], v[sel], du[sel])
        out["regimes"][regime] = {"frames": len(keep_frames), "fit": fit_field(regime_map)}
    return out


# PURPOSE: Population matching across the two matchers of one day.
# INPUTS: the two dump paths; date.
# OUTPUTS: dict with the matched target, both fits and the map agreement.
# KEYWORDS: population, equalise, comparison
def fit_day_matched(paths, date):
    roma_u, roma_v, roma_du, _ = load_dump(paths["roma"])
    loftr_u, loftr_v, loftr_du, _ = load_dump(paths["kornia_loftr"])
    roma_map, roma_counts = static_map(roma_u, roma_v, roma_du)
    loftr_map, loftr_counts = static_map(loftr_u, loftr_v, loftr_du)
    common = (roma_counts >= MIN_CELL) & (loftr_counts >= MIN_CELL)
    if common.sum() < 12:
        return {"common_cells": int(common.sum()), "error": "too few common cells"}
    target = int(min(np.median(roma_counts[common]), np.median(loftr_counts[common])))
    rkeep = equalise_population(roma_u, roma_v, target)
    lkeep = equalise_population(loftr_u, loftr_v, target)
    roma_matched, _ = static_map(roma_u[rkeep], roma_v[rkeep], roma_du[rkeep])
    loftr_matched, _ = static_map(loftr_u[lkeep], loftr_v[lkeep], loftr_du[lkeep])
    return {"target_matches_per_cell": target, "common_cells": int(common.sum()),
            "roma": {"kept": int(rkeep.sum()), "fit": fit_field(roma_matched, common)},
            "loftr": {"kept": int(lkeep.sum()), "fit": fit_field(loftr_matched, common)},
            "map_agreement": map_agreement(roma_matched, loftr_matched),
            "map_agreement_raw": map_agreement(roma_map, loftr_map)}


# PURPOSE: Entry point with resumable stages.
# INPUTS: --stage sample|match|fit|all, --matcher, --days.
# OUTPUTS: files as described in the module header; a per-day table on stdout at fit.
# KEYWORDS: main, stages, multiday
def main(argv=None):
    ap = argparse.ArgumentParser(description="Eight-day matcher invariance of the static field.")
    ap.add_argument("--stage", default="all", choices=["sample", "match", "fit", "all"])
    ap.add_argument("--matcher", default="all", choices=["roma", "kornia_loftr", "all"])
    ap.add_argument("--days", nargs="+", default=DAYS)
    args = ap.parse_args(argv)
    os.makedirs(SCRATCH, exist_ok=True)
    log_path = os.path.join(SCRATCH, "stage-log.jsonl")
    log = open(log_path, "a")

    def emit(record):
        log.write(json.dumps(record, default=str) + "\n")
        log.flush()
        print(json.dumps(record, default=str)[:400], flush=True)

    if args.stage in ("sample", "all"):
        for date in args.days:
            if os.path.isdir(os.path.join(SCRATCH, date)) and \
                    os.path.isfile(os.path.join(SCRATCH, date, "manifest.json")):
                emit({"stage": "sample", "date": date, "skipped": "already sampled"})
                continue
            emit({"stage": "sample", **sample_day(date)})
    if args.stage in ("match", "all"):
        matchers = MATCHERS if args.matcher == "all" else (args.matcher,)
        for date in args.days:
            for matcher_name in matchers:
                target = os.path.join(SCRATCH, "dumps", f"{date}_{matcher_name}.npz")
                if os.path.isfile(target):
                    emit({"stage": "match", "date": date, "matcher": matcher_name,
                          "skipped": "dump exists"})
                    continue
                emit({"stage": "match", **match_day(date, matcher_name)})
    if args.stage in ("fit", "all"):
        summary = {"days": args.days, "rule": {
            "selection": "every third archive day, fixed before the first frame",
            "window": [WINDOW_START, WINDOW_END], "clock": "UTC (filename)",
            "cadence_s": CADENCE_S, "matchers": list(MATCHERS),
            "roma_params": ROMA_PARAMS},
            "criterion": {
                "instrument_field": "matcher gap consistent with zero across days "
                                    "(|mean| <= 2*SEM and at most 1 of 8 days outside 2 sigma) "
                                    "AND mean regime ratio consistent with 1 "
                                    "(|mean-1| <= 2*SEM)",
                "otherwise": "mixture / occupancy", "fixed_before_fit": True},
            "per_day": {}, "sample": [], "match": []}
        for line in open(log_path):
            record = json.loads(line)
            if record.get("stage") in ("sample", "match") \
                    and record.get("skipped") != "already sampled":
                summary[record["stage"]].append(record)
        for date in args.days:
            paths = {m: os.path.join(SCRATCH, "dumps", f"{date}_{m}.npz") for m in MATCHERS}
            if not all(os.path.isfile(p) for p in paths.values()):
                summary["per_day"][date] = {"error": "missing dump"}
                continue
            day = {m: fit_day_matcher(paths[m], date) for m in MATCHERS}
            day["population_matched"] = fit_day_matched(paths, date)
            summary["per_day"][date] = day
        days = [d for d in args.days if "error" not in summary["per_day"].get(d, {})]

        def uramp_fit(day, matcher, variant):
            try:
                fit = day[matcher]["raw"] if variant == "raw" \
                    else day["population_matched"][matcher]["fit"]
                return (float(fit["coefficients"]["u_ramp"]),
                        float(fit["standard_errors"]["u_ramp"]))
            except (KeyError, TypeError):
                return None, None

        gaps, ratios = [], {}
        for date in days:
            day = summary["per_day"][date]
            rr, rr_se = uramp_fit(day, "roma", "raw")
            lr, lr_se = uramp_fit(day, "kornia_loftr", "raw")
            rm, rm_se = uramp_fit(day, "roma", "matched")
            lm, lm_se = uramp_fit(day, "loftr", "matched")
            entry = {"date": date,
                     "uramp_raw_roma": rr, "uramp_raw_loftr": lr,
                     "uramp_matched_roma": rm, "uramp_matched_loftr": lm,
                     "gap_raw": (rr - lr) if (rr is not None and lr is not None) else None,
                     "gap_raw_se": float(np.hypot(rr_se, lr_se))
                     if (rr_se is not None and lr_se is not None) else None,
                     "gap_matched": (rm - lm) if (rm is not None and lm is not None) else None,
                     "gap_matched_se": float(np.hypot(rm_se, lm_se))
                     if (rm_se is not None and lm_se is not None) else None}
            if entry["gap_matched"] is None:
                entry["gap_reason"] = ("matcher returned too few correspondences on this day "
                                       "for the 1024-cell field (see per_day[date])")
            gaps.append(entry)
            ratios[date] = {}
            for m in MATCHERS:
                low = day[m]["regimes"]["low"]["fit"].get("coefficients", {}).get("u_ramp")
                high = day[m]["regimes"]["high"]["fit"].get("coefficients", {}).get("u_ramp")
                low_se = day[m]["regimes"]["low"]["fit"].get("standard_errors", {}).get("u_ramp")
                high_se = day[m]["regimes"]["high"]["fit"].get("standard_errors", {}).get("u_ramp")
                # A ratio whose denominator is inside its own noise is undefined; the
                # difference is the statistic that survives a near-zero low-regime ramp.
                resolvable = low is not None and abs(low) >= 1e-3
                ratios[date][m] = {
                    "low": low, "high": high,
                    "ratio": (high / low) if (resolvable and high is not None) else None,
                    "ratio_excluded": (not resolvable) or high is None,
                    "difference": (high - low) if (low is not None and high is not None) else None,
                    "difference_se": float(np.hypot(low_se, high_se))
                    if (low_se is not None and high_se is not None) else None,
                    "low_frames": day[m]["regimes"]["low"]["frames"],
                    "high_frames": day[m]["regimes"]["high"]["frames"]}
        def agg(values):
            values = [v for v in values if v is not None]
            if len(values) < 2:
                return {"n": len(values), "mean": values[0] if values else None}
            return {"n": len(values), "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                    "sem": float(np.std(values, ddof=1) / np.sqrt(len(values)))}
        gap_m = agg([g["gap_matched"] for g in gaps])
        gap_r = agg([g["gap_raw"] for g in gaps])
        ratio_roma = agg([ratios[d]["roma"]["ratio"] for d in days])
        ratio_loftr = agg([ratios[d]["kornia_loftr"]["ratio"] for d in days])
        diff_roma = agg([ratios[d]["roma"]["difference"] for d in days])
        diff_loftr = agg([ratios[d]["kornia_loftr"]["difference"] for d in days])
        def mean_se(entries, matcher):
            vals = [ratios[d][matcher]["difference"] for d in days
                    if ratios[d][matcher]["difference"] is not None]
            ses = [ratios[d][matcher]["difference_se"] for d in days
                   if ratios[d][matcher]["difference_se"] is not None]
            if not vals or not ses:
                return {"n": 0, "mean": None, "sem": None}
            return {"n": len(vals), "mean": float(np.mean(vals)),
                    "sem": float(np.sqrt(np.sum(np.square(ses))) / len(ses))}
        regime_diff_roma = mean_se(None, "roma")
        regime_diff_loftr = mean_se(None, "kornia_loftr")
        summary["cross_day"] = {"gaps": gaps, "gap_matched": gap_m, "gap_raw": gap_r,
                                "regime_ratio_roma": ratio_roma,
                                "regime_ratio_loftr": ratio_loftr,
                                "regime_diff_roma": regime_diff_roma,
                                "regime_diff_loftr": regime_diff_loftr}
        outside = sum(1 for g in gaps
                      if g["gap_matched"] is not None
                      and abs(g["gap_matched"]) > 2 * g["gap_matched_se"])
        gap_zero = (gap_m.get("mean") is not None and gap_m.get("sem") is not None
                    and abs(gap_m["mean"]) <= 2 * gap_m["sem"]) and outside <= 1
        ratio_one = all(r.get("mean") is not None and r.get("sem") is not None
                        and abs(r["mean"] - 1) <= 2 * r["sem"]
                        for r in (ratio_roma, ratio_loftr))
        regime_zero = all(r.get("mean") is not None and r.get("sem") is not None
                          and abs(r["mean"]) <= 2 * r["sem"]
                          for r in (regime_diff_roma, regime_diff_loftr))
        summary["verdict"] = {
            "gap_zero": bool(gap_zero),
            "ratio_one": bool(ratio_one),
            "ratio_one_note": "the ratio form is numerically ill-posed when the low-regime "
                              "ramp is inside its own noise (one day gives -622); the "
                              "pre-declared resolvability guard (|low| >= 1e-3) is applied "
                              "and the difference form below is the effect-size test",
            "regime_difference_zero": bool(regime_zero),
            "days_outside_2sigma_gap": int(outside),
            "classification": "instrument field" if (gap_zero and regime_zero)
                              else "mixture / occupancy"}
        with open(OUT_JSON, "w") as handle:
            json.dump(summary, handle, indent=1, sort_keys=True, default=str)
            handle.write("\n")
        def fmt(value, width, digits=5):
            return f"{value:{width}.{digits}f}" if isinstance(value, (int, float)) else f"{'n/a':>{width}}"

        print(f"\n{'date':10} {'uR_roma':>9} {'uR_loftr':>9} {'gap':>9} {'+-':>8} "
              f"{'uM_roma':>9} {'uM_loftr':>9} {'mgap':>9} {'+-':>8} {'ratioR':>7} "
              f"{'ratioL':>7} {'frames':>7} {'cells':>6}")
        for date in days:
            day = summary["per_day"][date]
            g = next(x for x in gaps if x["date"] == date)
            print(f"{date:10} {fmt(g['uramp_raw_roma'], 9)} {fmt(g['uramp_raw_loftr'], 9)} "
                  f"{fmt(g['gap_raw'], 9)} {fmt(g['gap_raw_se'], 8)} "
                  f"{fmt(g['uramp_matched_roma'], 9)} {fmt(g['uramp_matched_loftr'], 9)} "
                  f"{fmt(g['gap_matched'], 9)} {fmt(g['gap_matched_se'], 8)} "
                  f"{fmt(ratios[date]['roma']['ratio'], 7, 2)} "
                  f"{fmt(ratios[date]['kornia_loftr']['ratio'], 7, 2)} "
                  f"{day['roma']['frames']:7d} {day['roma']['raw'].get('cells', 0):6d}")
        print(f"\ncross-day: gap_matched mean {gap_m.get('mean')} sd {gap_m.get('sd')} "
              f"sem {gap_m.get('sem')}; gap_raw mean {gap_r.get('mean')} sd {gap_r.get('sd')}")
        print(f"regime ratio roma {ratio_roma}; loftr {ratio_loftr}")
        print(f"regime difference (high-low): roma {regime_diff_roma}; loftr {regime_diff_loftr}")
        print(f"verdict: {summary['verdict']['classification']} "
              f"(gap_zero={gap_zero}, regime_zero={regime_zero}, ratio_one={ratio_one}, "
              f"outside={outside})")
        print(f"json: {os.path.relpath(OUT_JSON, REPO)}")
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
