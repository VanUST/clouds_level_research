# PURPOSE: Decide whether the azimuthal variation of the height is a property of the scene or of the sample. For
#          every cloudy frame and every azimuth sector the script records the match count, the median disparity
#          and the fitted height, then asks three questions: does the height follow the match count, is the
#          sector profile stable between neighbouring frames, and does the observed sector spread stand out
#          against a null that shuffles the heights across sectors inside each frame.
# INPUTS: LoFTR dumps, the tracked reference is not used at all.
# OUTPUTS: experiments/v2/azimuth_structure.json (deterministic), tables on stdout.
# KEYWORDS: azimuth, sector_spread, sample_composition, null_model, temporal_stability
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
OUT = REPO / "experiments" / "v2" / "azimuth_structure.json"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
SECTORS = 8
MAX_FRAMES = 40
PATCH = 2
SIGMA_MIN = 1.5
N_SURR = 2000


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 4:
        return None
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / den) if den else None


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load
    from cbh.geometry.fit import fit_height

    params = load(CALIB)
    c2 = params.c2
    report = {"declared": {"sectors": SECTORS, "frames_per_day": MAX_FRAMES,
                           "cloud_flag": ">= 30 % of matches on locally textured pixels (sigma >= 1.5)",
                           "null": "heights shuffled across sectors inside each frame, 2000 draws"},
              "days": {}}
    rows_all = []          # (day, frame_index, sector, n, du_med, H)
    profiles = {}          # day -> list of sector profiles (H by sector), in time order
    for day in sorted(p.name.split("_")[0] for p in V2.glob("*_kornia_loftr.npz")):
        fdir = FRAMES / day
        imgs = sorted(fdir.glob("*devID2.jpg")) if fdir.is_dir() else []
        d = np.load(V2 / f"{day}_kornia_loftr.npz", allow_pickle=True)
        prof_day = []
        n_frames = 0
        for i in range(min(len(d["stamps"]), MAX_FRAMES)):
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            if len(du) < 200:
                continue
            u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
            v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
            u2 = np.atleast_1d(np.asarray(d["u2"][i], float))
            v2 = np.atleast_1d(np.asarray(d["v2"][i], float))
            if imgs:
                img = cv2.imread(str(imgs[i % len(imgs)]), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                hh, ww = img.shape
                ui = np.clip(np.round(u2).astype(int), PATCH, ww - PATCH - 1)
                vi = np.clip(np.round(v2).astype(int), PATCH, hh - PATCH - 1)
                sig = np.array([img[y - PATCH:y + PATCH + 1, x - PATCH:x + PATCH + 1].std()
                                for y, x in zip(vi[:400], ui[:400])])
                if float((sig >= SIGMA_MIN).mean()) < 0.30:
                    continue
            phi = (np.degrees(np.arctan2(v1 - c2[1], u1 - c2[0])) + 360.0) % 360.0
            prof = []
            for k in range(SECTORS):
                lo, hi = k * 360.0 / SECTORS, (k + 1) * 360.0 / SECTORS
                m = (phi >= lo) & (phi < hi)
                if m.sum() < 50:
                    prof.append(np.nan)
                    continue
                fit = fit_height(u1[m], v1[m], du[m], np.ones(int(m.sum())), params, min_matches=50)
                H = fit["H_m"] if fit.get("status") == "ok" and 300.0 <= fit["H_m"] <= 10000.0 else np.nan
                prof.append(H)
                if np.isfinite(H):
                    rows_all.append((day, i, k, int(m.sum()), float(np.median(du[m])), float(H)))
            prof = np.array(prof, float)
            if np.isfinite(prof).sum() >= 4:
                prof_day.append(prof)
                n_frames += 1
        if prof_day:
            profiles[day] = prof_day
            report["days"][day] = {"frames": n_frames}
    # (1) does the height follow the match count?
    per_frame_rho, counts, heights = [], [], []
    by_frame = {}
    for (day, i, k, n, dum, H) in rows_all:
        by_frame.setdefault((day, i), []).append((n, H))
        counts.append(n); heights.append(H)
    for key, vals in by_frame.items():
        if len(vals) >= 5:
            rho = spearman([v[0] for v in vals], [v[1] for v in vals])
            if rho is not None:
                per_frame_rho.append(rho)
    report["height_vs_count"] = {
        "frames": len(per_frame_rho),
        "rho_within_frame_median": round(float(np.median(per_frame_rho)), 3) if per_frame_rho else None,
        "rho_within_frame_share_positive": round(float(np.mean(np.array(per_frame_rho) > 0)), 3) if per_frame_rho else None,
        "rho_all_points": None if len(counts) < 10 else round(spearman(counts, heights), 3)}
    # (2) null model: shuffle heights across sectors inside each frame
    spreads, null_spreads = [], []
    rng = np.random.default_rng(20261124)
    for day, prof_day in profiles.items():
        for prof in prof_day:
            v = prof[np.isfinite(prof)]
            if len(v) < 4:
                continue
            spreads.append(float(v.max() - v.min()))
            for _ in range(20):
                sh = rng.permutation(v)
                null_spreads.append(float(sh.max() - sh.min()))
    spreads = np.array(spreads); null_spreads = np.array(null_spreads)
    # the spread of a permuted profile is the same set, so the spread null is degenerate; the statistic
    # that separates a smooth field from a random one is the ADJACENT-SECTOR correlation of the profile.
    smooth_obs, smooth_null = [], []
    for day, prof_day in profiles.items():
        for prof in prof_day:
            v = prof[np.isfinite(prof)]
            if len(v) < 4:
                continue
            z = (v - v.mean()) / (v.std() + 1e-9)
            smooth_obs.append(float(np.corrcoef(z, np.roll(z, 1))[0, 1]))
            for _ in range(20):
                s = rng.permutation(z)
                smooth_null.append(float(np.corrcoef(s, np.roll(s, 1))[0, 1]))
    smooth_obs = np.array(smooth_obs); smooth_null = np.array(smooth_null)
    report["adjacent_sector_correlation"] = {
        "frames": int(len(smooth_obs)),
        "observed_median": round(float(np.median(smooth_obs)), 3),
        "null_median": round(float(np.median(smooth_null)), 3),
        "null_p95": round(float(np.percentile(smooth_null, 95)), 3),
        "share_observed_above_null_p95": round(float((smooth_obs > np.percentile(smooth_null, 95)).mean()), 3)}
    report["sector_spread_null"] = {
        "frames": int(len(spreads)),
        "observed_median_m": round(float(np.median(spreads)), 0),
        "null_median_m": round(float(np.median(null_spreads)), 0),
        "null_p05_m": round(float(np.percentile(null_spreads, 5)), 0),
        "null_p95_m": round(float(np.percentile(null_spreads, 95)), 0),
        "share_observed_above_null_p95": round(float((spreads > np.percentile(null_spreads, 95)).mean()), 3)}
    # (3) temporal stability of the sector profile
    rhos = []
    for day, prof_day in profiles.items():
        for a, b in zip(prof_day, prof_day[1:]):
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() >= 4:
                r = spearman(a[ok], b[ok])
                if r is not None:
                    rhos.append(r)
    report["profile_stability"] = {"pairs": len(rhos),
                                   "rho_median": round(float(np.median(rhos)), 3) if rhos else None,
                                   "share_positive": round(float(np.mean(np.array(rhos) > 0)), 3) if rhos else None}
    # (4) how much of the sector spread follows the match count
    if len(counts) >= 10:
        c = np.array(counts, float); h = np.array(heights, float)
        A = np.column_stack([np.ones_like(c), c])
        sol, *_ = np.linalg.lstsq(A, h, rcond=None)
        pred = A @ sol
        ss = float(((h - h.mean()) ** 2).sum())
        r2 = 1.0 - float(((h - pred) ** 2).sum()) / ss if ss > 0 else None
        report["count_explains"] = {"r2": None if r2 is None else round(r2, 3),
                                    "slope_m_per_match": round(float(sol[1]), 2), "n": int(len(h))}
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print("height vs count:", report["height_vs_count"])
    print("sector null:", report["sector_spread_null"])
    print("profile stability:", report["profile_stability"])
    print("count explains:", report.get("count_explains"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
