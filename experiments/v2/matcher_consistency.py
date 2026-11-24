# PURPOSE: Recompute the key checks on any matcher's dumps (LoFTR or RoMa) from the same npz format:
#          sign against the tracked reference, split half, ring and sector spread, frame-to-frame
#          jumps, and the detail of the two good days (where the mode matches land, their texture and
#          why the mode moved). One script, one table per matcher, so no conclusion is left unlabelled.
# INPUTS: ~/.cache/cbh/v2/dumps/<day>_<matcher>.npz, the frame cache for texture, the reference.
# OUTPUTS: experiments/v2/matcher_consistency.json (deterministic), tables on stdout.
# KEYWORDS: roma, loftr, consistency, rings, sectors, jumps, good_days
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
FRAMES = Path.home() / ".cache" / "cbh" / "multiday"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
OUT = REPO / "experiments" / "v2" / "matcher_consistency.json"
MSK_S = 3 * 3600.0
JUMP_M = 186.0
RINGS = ((0.0, 100.0), (100.0, 200.0), (200.0, 300.0))
SECTORS = 8
PATCH = 2
SIGMA_MIN = 1.5
GOOD_DAYS = ("2025-05-15", "2025-06-06")


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 4:
        return None
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return round(float((ra * rb).sum() / den), 3) if den else None


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load
    from cbh.geometry.fit import fit_height
    from cbh.reference.layers import physical_gate, track_day
    from cbh.sources.ceilometer import parse_ceilometer_log

    params = load(CALIB)
    centre = params.c2
    report = {"declared": {"jump_m": JUMP_M, "rings_px": RINGS, "sectors": SECTORS}, "matchers": {}}
    for matcher in ("kornia_loftr", "roma"):
        files = sorted(V2.glob(f"*_{matcher}.npz"))
        if not files:
            continue
        entry = {"days": {}, "all_frames": []}
        for path in files:
            day = path.name.split("_")[0]
            try:
                samples = sorted(parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")),
                                 key=lambda s: s.time)
                slots, _ = track_day(samples, physical_gate())
                times = np.array([s["t"] for s in slots], float)
                h = np.array([np.nan if s["h1"] is None else s["h1"] for s in slots], float)
            except FileNotFoundError:
                continue
            d = np.load(path, allow_pickle=True)
            rng = np.random.default_rng(20261124)
            dh_split, ring_vals, sect_vals, rows = [], {}, {}, []
            for i, stamp in enumerate(d["stamps"][:120]):
                du = np.atleast_1d(np.asarray(d["du"][i], float))
                if len(du) < 200:
                    continue
                u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
                v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
                raw = str(stamp).replace("img-", "")
                t = dt.datetime.strptime(raw, "%Y-%m-%dT%H-%M-%S").timestamp() + MSK_S
                href = float(np.interp(t, times, h)) if times[0] <= t <= times[-1] else None
                fit = fit_height(u1, v1, du, np.ones(len(du)), params, min_matches=50)
                H = fit["H_m"] if fit.get("status") == "ok" else None
                idx = rng.permutation(len(du)); half = len(idx) // 2
                f1 = fit_height(u1[idx[:half]], v1[idx[:half]], du[idx[:half]], np.ones(half), params, min_matches=50)
                f2 = fit_height(u1[idx[half:]], v1[idx[half:]], du[idx[half:]], np.ones(len(idx) - half), params, min_matches=50)
                if f1.get("status") == "ok" and f2.get("status") == "ok":
                    dh_split.append(abs(f1["H_m"] - f2["H_m"]))
                if H is not None:
                    rows.append({"t": t, "H": H, "href": href,
                                 "du_med": float(np.median(du)), "n": int(len(du))})
                    r = np.hypot(u1 - centre[0], v1 - centre[1])
                    phi = (np.degrees(np.arctan2(v1 - centre[1], u1 - centre[0])) + 360.0) % 360.0
                    for k, (lo, hi) in enumerate(RINGS):
                        m = (r >= lo) & (r < hi)
                        if m.sum() >= 50:
                            f = fit_height(u1[m], v1[m], du[m], np.ones(int(m.sum())), params, min_matches=50)
                            if f.get("status") == "ok":
                                ring_vals.setdefault(k, []).append(f["H_m"])
                    for k in range(SECTORS):
                        lo, hi = k * 360.0 / SECTORS, (k + 1) * 360.0 / SECTORS
                        m = (phi >= lo) & (phi < hi)
                        if m.sum() >= 50:
                            f = fit_height(u1[m], v1[m], du[m], np.ones(int(m.sum())), params, min_matches=50)
                            if f.get("status") == "ok":
                                sect_vals.setdefault(k, []).append(f["H_m"])
            if not rows:
                continue
            rows.sort(key=lambda x: x["t"])
            jumps = np.array([abs(b["H"] - a["H"]) for a, b in zip(rows, rows[1:]) if b["t"] - a["t"] <= 120], float)
            pairs = [(r["H"], r["href"]) for r in rows if r["href"] is not None]
            du_pairs = [(r["du_med"], r["href"]) for r in rows if r["href"] is not None]
            entry["days"][day] = {
                "frames": len(rows),
                "H_median_m": round(float(np.median([r["H"] for r in rows])), 0),
                "h_ref_median_m": round(float(np.median([r["href"] for r in rows if r["href"] is not None])), 0)
                if any(r["href"] is not None for r in rows) else None,
                "dupairs_rho": spearman([p[0] for p in du_pairs], [p[1] for p in du_pairs]),
                "H_pairs_rho": spearman([p[0] for p in pairs], [p[1] for p in pairs]),
                "split_half_median_m": round(float(np.median(dh_split)), 0) if dh_split else None,
                "split_half_share_above": round(float((np.array(dh_split) > JUMP_M).mean()), 3) if dh_split else None,
                "jump_median_m": round(float(np.median(jumps)), 1) if len(jumps) else None,
                "jump_share_above": round(float((jumps > JUMP_M).mean()), 3) if len(jumps) else None,
                "ring_spread_m": round(float(max(np.median(v) for v in ring_vals.values())
                                              - min(np.median(v) for v in ring_vals.values())), 0) if len(ring_vals) > 1 else None,
                "sector_spread_m": round(float(max(np.median(v) for v in sect_vals.values())
                                               - min(np.median(v) for v in sect_vals.values())), 0) if len(sect_vals) > 1 else None}
            entry["all_frames"] += rows
        if entry["days"]:
            days = list(entry["days"])
            entry["summary"] = {
                "days": len(days),
                "rho_H_vs_ref_days": spearman([entry["days"][d]["H_median_m"] for d in days],
                                              [entry["days"][d]["h_ref_median_m"] if entry["days"][d]["h_ref_median_m"] else np.nan for d in days]),
                "split_half_median_m": round(float(np.nanmedian([entry["days"][d]["split_half_median_m"] for d in days
                                                                 if entry["days"][d]["split_half_median_m"] is not None])), 0),
                "jump_share_median": round(float(np.nanmedian([entry["days"][d]["jump_share_above"] for d in days
                                                               if entry["days"][d]["jump_share_above"] is not None])), 3),
                "ring_spread_median_m": round(float(np.nanmedian([entry["days"][d]["ring_spread_m"] for d in days
                                                                  if entry["days"][d]["ring_spread_m"] is not None])), 0),
                "sector_spread_median_m": round(float(np.nanmedian([entry["days"][d]["sector_spread_m"] for d in days
                                                                    if entry["days"][d]["sector_spread_m"] is not None])), 0)}
        report["matchers"][matcher] = entry
    # detail of the two good days: where the dominant mode's matches sit and how textured they are
    report["good_days"] = {}
    for matcher in ("kornia_loftr", "roma"):
        for day in GOOD_DAYS:
            path = V2 / f"{day}_{matcher}.npz"
            fdir = FRAMES / day
            if not path.is_file() or not fdir.is_dir():
                continue
            imgs = sorted(fdir.glob("*devID2.jpg"))
            d = np.load(path, allow_pickle=True)
            modes, vs, rs, sgs, shares = [], [], [], [], []
            for i, stamp in enumerate(d["stamps"]):
                du = np.atleast_1d(np.asarray(d["du"][i], float))
                if len(du) < 100:
                    continue
                u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
                v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
                edges = np.arange(-40.0, 160.0 + 1.0, 1.0)
                counts, _ = np.histogram(du, bins=edges)
                cents = 0.5 * (edges[:-1] + edges[1:])
                counts = counts.astype(float); counts[np.abs(cents) <= 3.0] = 0.0
                if counts.max() < 10:
                    continue
                sm = np.convolve(counts, np.array([1.0, 2.0, 1.0]) / 4.0, mode="same")
                mode = float(cents[int(np.argmax(sm))])
                sel = np.abs(du - mode) <= 2.0
                modes.append(mode); shares.append(float(sel.mean()))
                vs.append(float(np.median(v1[sel]))); rs.append(float(np.median(np.hypot(u1[sel] - centre[0], v1[sel] - centre[1]))))
                if imgs:
                    import cv2 as _cv2
                    img = _cv2.imread(str(imgs[i % len(imgs)]), _cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        u2 = np.atleast_1d(np.asarray(d["u2"][i], float)); v2 = np.atleast_1d(np.asarray(d["v2"][i], float))
                        hh, ww = img.shape
                        ui = np.clip(np.round(u2[sel]).astype(int), PATCH, ww - PATCH - 1)
                        vi = np.clip(np.round(v2[sel]).astype(int), PATCH, hh - PATCH - 1)
                        sgs.append(float(np.median([img[y - PATCH:y + PATCH + 1, x - PATCH:x + PATCH + 1].std()
                                                    for y, x in zip(vi[:500], ui[:500])])))
            if modes:
                report["good_days"][f"{day}_{matcher}"] = {
                    "frames": len(modes), "mode_du_median_px": round(float(np.median(modes)), 2),
                    "mode_share_median": round(float(np.median(shares)), 3),
                    "mode_v_median_px": round(float(np.median(vs)), 0),
                    "mode_r_median_px": round(float(np.median(rs)), 0),
                    "mode_sigma_median": round(float(np.median(sgs)), 2) if sgs else None}
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print("good days:", json.dumps(report["good_days"], indent=1))
    for m, e in report["matchers"].items():
        print(m, "summary:", e.get("summary"))
        for day, v in e["days"].items():
            print("  ", day, {k: v[k] for k in ("frames", "H_median_m", "H_pairs_rho", "split_half_median_m",
                                                "jump_share_above", "ring_spread_m", "sector_spread_m")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
