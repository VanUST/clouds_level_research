# PURPOSE: Recompute the series and the consistency checks using ONLY frames that carry a cloud and only
#          where the reference has a layer. A cloudless frame is not a height measurement: the fit hits the
#          bound and the frame pollutes continuity, rings and sectors. The cloud flag is decided from the
#          dump alone (at least 300 matches, a fitted height inside 300-10 000 m, i.e. not at the bound);
#          the reference is used only to drop slots where it reports no layer, never to select frames.
# INPUTS: experiments/v2/series_23days.json, LoFTR dumps, the tracked reference.
# OUTPUTS: experiments/v2/cloudy_series.json (deterministic), tables on stdout.
# KEYWORDS: cloudy_frames, filtering, continuity, rings, sectors, split_half, sign
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
OUT = REPO / "experiments" / "v2" / "cloudy_series.json"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
JUMP_M = 186.0
MIN_MATCHES = 300
H_MIN, H_MAX = 300.0, 10000.0     # a fitted height at the 20 km bound is not a cloud measurement
RINGS = ((0.0, 100.0), (100.0, 200.0), (200.0, 300.0))
SECTORS = 8
MAX_FRAMES = 60
SPLIT_SEED = 20261124


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 5:
        return None
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return round(float((ra * rb).sum() / den), 3) if den else None


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.params import load
    from cbh.geometry.fit import fit_height
    from cbh.reference.layers import physical_gate, track_day
    from cbh.sources.ceilometer import parse_ceilometer_log

    params = load(CALIB)
    centre = params.c2
    series = json.loads(SERIES.read_text())
    frames = series["frames"]
    report = {"declared": {"min_matches": MIN_MATCHES, "h_range_m": [H_MIN, H_MAX],
                           "jump_m": JUMP_M, "rings_px": RINGS, "sectors": SECTORS,
                           "cloud_flag": "dump only: n >= 300 and fitted H inside 300-10000 m"},
              "counts": {}, "continuity": {}, "sign": {}, "consistency": {}}

    # the reference layer validity, used only to drop slots with no layer
    ref_ok = {}
    for day in sorted({f["day"] for f in frames}):
        try:
            samples = sorted(parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")),
                             key=lambda s: s.time)
            slots, _ = track_day(samples, physical_gate())
            ref_ok[day] = np.array([np.nan if s["h1"] is None else s["h1"] for s in slots], float)
        except FileNotFoundError:
            ref_ok[day] = np.zeros(0)

    def is_cloud(f):
        return (f.get("n", 0) >= MIN_MATCHES and isinstance(f.get("H_m"), (int, float))
                and H_MIN <= f["H_m"] <= H_MAX)

    before_pairs, after_pairs = [], []
    before_H, after_H = [], []
    counts = {}
    for day in sorted(ref_ok):
        rows = sorted([f for f in frames if f["day"] == day], key=lambda f: f.get("t", 0))
        cloud = [f for f in rows if is_cloud(f)]
        has_layer = np.isfinite(ref_ok[day]).any()
        kept = [f for f in cloud if has_layer and f.get("h_ref") is not None]
        counts[day] = {"frames": len(rows), "cloudy": len(cloud),
                       "cloudy_and_layer": len(kept),
                       "excluded_cloudless": len(rows) - len(cloud)}
        for a, b in zip(rows, rows[1:]):
            if "H_m" in a and "H_m" in b and abs(b.get("t", 0) - a.get("t", 0)) <= 120:
                before_pairs.append(abs(b["H_m"] - a["H_m"]))
        for a, b in zip(kept, kept[1:]):
            if abs(b.get("t", 0) - a.get("t", 0)) <= 120:
                after_pairs.append(abs(b["H_m"] - a["H_m"]))
        before_H += [(f["H_m"], f["h_ref"]) for f in rows if "H_m" in f and f.get("h_ref") is not None]
        after_H += [(f["H_m"], f["h_ref"]) for f in kept]
    bp, ap = np.array(before_pairs, float), np.array(after_pairs, float)
    report["counts"] = counts
    report["continuity"] = {
        "before": {"pairs": int(len(bp)), "median_m": round(float(np.median(bp)), 1),
                   "p90_m": round(float(np.percentile(bp, 90)), 1),
                   "share_above": round(float((bp > JUMP_M).mean()), 3)},
        "after": {"pairs": int(len(ap)), "median_m": round(float(np.median(ap)), 1),
                  "p90_m": round(float(np.percentile(ap, 90)), 1),
                  "share_above": round(float((ap > JUMP_M).mean()), 3) if len(ap) else None}}
    report["sign"] = {
        "before": {"n": len(before_H), "rho": spearman([x[0] for x in before_H], [x[1] for x in before_H])},
        "after": {"n": len(after_H), "rho": spearman([x[0] for x in after_H], [x[1] for x in after_H])}}

    # consistency on the kept frames, from the dumps
    kept_keys = {(f["day"], f["stamp"]) for day, v in counts.items()
                 for f in frames if f["day"] == day and is_cloud(f) and f.get("h_ref") is not None}
    rng = np.random.default_rng(SPLIT_SEED)
    split, ring_spread, sector_spread = [], [], []
    for day in sorted(ref_ok):
        dump = V2 / f"{day}_kornia_loftr.npz"
        if not dump.is_file():
            continue
        d = np.load(dump, allow_pickle=True)
        sel_idx = [i for i, s in enumerate(d["stamps"]) if (day, str(s).replace("img-", "") if str(s).startswith("img-") else str(s)) in kept_keys]
        if not sel_idx:
            sel_idx = [i for i, s in enumerate(d["stamps"]) if (day, str(s)) in kept_keys]
        for i in sel_idx[:MAX_FRAMES]:
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            if len(du) < 200:
                continue
            u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
            v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
            idx = rng.permutation(len(du)); half = len(idx) // 2
            f1 = fit_height(u1[idx[:half]], v1[idx[:half]], du[idx[:half]], np.ones(half), params, min_matches=50)
            f2 = fit_height(u1[idx[half:]], v1[idx[half:]], du[idx[half:]], np.ones(len(idx) - half), params, min_matches=50)
            if f1.get("status") == "ok" and f2.get("status") == "ok":
                split.append(abs(f1["H_m"] - f2["H_m"]))
            r = np.hypot(u1 - centre[0], v1 - centre[1])
            phi = (np.degrees(np.arctan2(v1 - centre[1], u1 - centre[0])) + 360.0) % 360.0
            rv, sv = [], []
            for k, (lo, hi) in enumerate(RINGS):
                m = (r >= lo) & (r < hi)
                if m.sum() >= 50:
                    fit = fit_height(u1[m], v1[m], du[m], np.ones(int(m.sum())), params, min_matches=50)
                    if fit.get("status") == "ok":
                        rv.append(fit["H_m"])
            for k in range(SECTORS):
                lo, hi = k * 360.0 / SECTORS, (k + 1) * 360.0 / SECTORS
                m = (phi >= lo) & (phi < hi)
                if m.sum() >= 50:
                    fit = fit_height(u1[m], v1[m], du[m], np.ones(int(m.sum())), params, min_matches=50)
                    if fit.get("status") == "ok":
                        sv.append(fit["H_m"])
            if len(rv) > 1:
                ring_spread.append(max(rv) - min(rv))
            if len(sv) > 1:
                sector_spread.append(max(sv) - min(sv))
    report["consistency"] = {
        "frames_used": int(len(split)),
        "split_half_median_m": round(float(np.median(split)), 0) if split else None,
        "split_half_share_above": round(float((np.array(split) > JUMP_M).mean()), 3) if split else None,
        "ring_spread_median_m": round(float(np.median(ring_spread)), 0) if ring_spread else None,
        "sector_spread_median_m": round(float(np.median(sector_spread)), 0) if sector_spread else None}
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print("counts:", json.dumps({d: {k: v[k] for k in ("frames", "cloudy", "cloudy_and_layer")} for d, v in counts.items()}, indent=1)[:900])
    print("continuity:", report["continuity"])
    print("sign:", report["sign"])
    print("consistency:", report["consistency"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
