# PURPOSE: Internal consistency of the measurement, with no reference at all. Four checks: (1) two
#          independent halves of a frame's matches must give the same height; (2) neighbouring frames
#          must not jump; (3) the height must not depend on which ring or azimuth sector is used;
#          (4) the two matchers must agree on the same frames. Each check is declared before it is
#          run; the verdict says what the number behind the measurement actually is.
# INPUTS: recorded LoFTR dumps, the frame series, saved RoMa/LoFTR per-day heights.
# OUTPUTS: experiments/v2/internal_consistency.json (deterministic), tables on stdout.
# KEYWORDS: internal_consistency, split_half, temporal, ring, azimuth, matcher_agreement
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
OUT = REPO / "experiments" / "v2" / "internal_consistency.json"
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
COND = REPO / "experiments" / "v2" / "conditional_validity.json"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
MAX_FRAMES = 120
RINGS = ((0.0, 100.0), (100.0, 200.0), (200.0, 300.0))
SECTORS = 8
JUMP_M = 186.0     # the M4 threshold, derived from tan(beta) 0.21 and a 10 m/s wind over 60 s
SPLIT_SEED = 20261124


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.params import load
    from cbh.geometry.fit import fit_height

    params = load(CALIB)
    centre = params.c2
    days = sorted(p.name.split("_")[0] for p in V2.glob("*_kornia_loftr.npz"))
    report = {"declared": {"rings_px": RINGS, "sectors": SECTORS, "jump_m": JUMP_M,
                           "split": "random half by seed 20261124",
                           "frame_budget": MAX_FRAMES},
              "split_half": {}, "rings": {}, "sectors": {}, "matcher_agreement": {}}
    split_dh, ring_spreads, sector_spreads = [], [], []

    for day in days:
        d = np.load(V2 / f"{day}_kornia_loftr.npz", allow_pickle=True)
        rng = np.random.default_rng(SPLIT_SEED)
        dh_day, n_frames = [], 0
        for i in range(min(len(d["stamps"]), MAX_FRAMES)):
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
            v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
            if len(du) < 200:
                continue
            idx = rng.permutation(len(du))
            half = len(idx) // 2
            fits = []
            for part in (idx[:half], idx[half:]):
                f = fit_height(u1[part], v1[part], du[part], np.ones(len(part)), params, min_matches=50)
                fits.append(f.get("H_m") if f.get("status") == "ok" else None)
            if all(x is not None for x in fits):
                dh_day.append(abs(fits[0] - fits[1]))
                n_frames += 1
        split_dh.extend(dh_day)
        report["split_half"][day] = {"frames": n_frames,
                                     "median_abs_dh_m": round(float(np.median(dh_day)), 0) if dh_day else None,
                                     "p90_abs_dh_m": round(float(np.percentile(dh_day, 90)), 0) if dh_day else None}
        # rings and sectors, one pass per frame on the first 60 frames
        r_med, s_med = {}, {}
        for i in range(min(len(d["stamps"]), 60)):
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
            v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
            if len(du) < 200:
                continue
            r = np.hypot(u1 - centre[0], v1 - centre[1])
            phi = (np.degrees(np.arctan2(v1 - centre[1], u1 - centre[0])) + 360.0) % 360.0
            for k, (lo, hi) in enumerate(RINGS):
                m = (r >= lo) & (r < hi)
                if m.sum() >= 50:
                    f = fit_height(u1[m], v1[m], du[m], np.ones(int(m.sum())), params, min_matches=50)
                    if f.get("status") == "ok":
                        r_med.setdefault(k, []).append(f["H_m"])
            for k in range(SECTORS):
                lo, hi = k * 360.0 / SECTORS, (k + 1) * 360.0 / SECTORS
                m = (phi >= lo) & (phi < hi)
                if m.sum() >= 50:
                    f = fit_height(u1[m], v1[m], du[m], np.ones(int(m.sum())), params, min_matches=50)
                    if f.get("status") == "ok":
                        s_med.setdefault(k, []).append(f["H_m"])
        if r_med:
            vals = [float(np.median(v)) for v in r_med.values()]
            ring_spreads.append(max(vals) - min(vals))
            report["rings"][day] = {str(k): round(float(np.median(v)), 0) for k, v in r_med.items()}
        if s_med:
            vals = [float(np.median(v)) for v in s_med.values()]
            sector_spreads.append(max(vals) - min(vals))
            report["sectors"][day] = {str(k): round(float(np.median(v)), 0) for k, v in s_med.items()}

    dh = np.array(split_dh, float)
    report["split_half_summary"] = {"frames": int(len(dh)),
                                    "median_m": round(float(np.median(dh)), 0),
                                    "p90_m": round(float(np.percentile(dh, 90)), 0),
                                    "share_above_jump": round(float((dh > JUMP_M).mean()), 3)}
    # temporal continuity from the stored series
    series = json.loads(SERIES.read_text())
    jumps = []
    for day in {f["day"] for f in series["frames"]}:
        rows = [f for f in series["frames"] if f["day"] == day and "H_m" in f]
        rows.sort(key=lambda f: f["t"])
        jumps += [abs(b["H_m"] - a["H_m"]) for a, b in zip(rows, rows[1:]) if b["t"] - a["t"] <= 120]
    j = np.array(jumps, float)
    report["temporal"] = {"pairs": int(len(j)),
                          "median_m": round(float(np.median(j)), 1),
                          "p90_m": round(float(np.percentile(j, 90)), 1),
                          "share_above_jump": round(float((j > JUMP_M).mean()), 3),
                          "share_above_1000m": round(float((j > 1000).mean()), 3)}
    report["ring_spread"] = {"days": len(ring_spreads),
                             "median_m": round(float(np.median(ring_spreads)), 0) if ring_spreads else None,
                             "p90_m": round(float(np.percentile(ring_spreads, 90)), 0) if ring_spreads else None}
    report["sector_spread"] = {"days": len(sector_spreads),
                               "median_m": round(float(np.median(sector_spreads)), 0) if sector_spreads else None,
                               "p90_m": round(float(np.percentile(sector_spreads, 90)), 0) if sector_spreads else None}
    # matcher agreement from the saved per-day heights on the same frames
    cond = json.loads(COND.read_text())
    pairs = [(d, e["matchers"]["loftr"]["H_mode_m"], e["matchers"]["roma"]["H_mode_m"])
             for d, e in cond["days"].items()
             if e["matchers"].get("loftr", {}).get("H_mode_m") and e["matchers"].get("roma", {}).get("H_mode_m")]
    if pairs:
        diffs = np.array([abs(a - b) for _, a, b in pairs], float)
        report["matcher_agreement"] = {"days": len(pairs),
                                       "day_names": [d for d, _, _ in pairs],
                                       "median_abs_diff_m": round(float(np.median(diffs)), 0),
                                       "max_abs_diff_m": round(float(diffs.max()), 0),
                                       "pairs": [[round(a, 0), round(b, 0)] for _, a, b in pairs]}
    report["verdict"] = ("internally consistent" if report["split_half_summary"]["share_above_jump"] < 0.05
                         and report["temporal"]["share_above_jump"] < 0.05
                         and (report["ring_spread"]["median_m"] or 1e9) < JUMP_M
                         and (report["sector_spread"]["median_m"] or 1e9) < JUMP_M
                         and (report["matcher_agreement"].get("median_abs_diff_m") or 1e9) < JUMP_M
                         else "not internally consistent")
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print("split half:", report["split_half_summary"])
    print("temporal:", report["temporal"])
    print("ring spread:", report["ring_spread"], "sector spread:", report["sector_spread"])
    print("matcher agreement:", report["matcher_agreement"])
    print("verdict:", report["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
