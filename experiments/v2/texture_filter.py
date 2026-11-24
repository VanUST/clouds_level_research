# PURPOSE: Test the only remaining repair: a texture filter. The diagnosis is that 98 % of the
#          matches are the matcher's pseudo-correspondences on textureless sky, while the only
#          texture in the frame (trees, a building, a tower) lies outside the 300 px radial mask.
#          A local-contrast filter should therefore drop the pseudo-pairs. The threshold is declared
#          from the measured data (local sigma 0.49 on pseudo-pairs against 3.15 at random points)
#          and checked on several days before it is applied; then the histogram, the peak, the share
#          of matches near the cloud value and the correlation with the reference are recomputed.
# INPUTS: ~/.cache/cbh/v2/dumps (coordinates), the frame cache (8 days), the tracked reference.
# OUTPUTS: experiments/v2/texture_filter.json (deterministic), tables on stdout.
# KEYWORDS: texture, local_sigma, pseudo_matches, filter, inversion, acceptance
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "texture_filter.json"
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
FRAMES = Path.home() / ".cache" / "cbh" / "multiday"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
MSK_S = 3 * 3600.0
PSEUDO_PX, PSEUDO_HALF = 8.5, 2.0
# declared from match_inspection.json: local sigma 0.49 on pseudo-pairs, 3.15 at random points.
# The threshold is three times the pseudo-pair value and well below the random-point value.
TEXTURE_MIN = 1.5
PATCH = 2
MAX_FRAMES = 120


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 5:
        return float("nan"), int(len(a))
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return (float((ra * rb).sum() / den) if den else float("nan")), int(len(a))


def peak_of(du):
    if len(du) < 50:
        return None
    edges = np.arange(-40.0, 160.0 + 1.0, 1.0)
    counts, _ = np.histogram(du, bins=edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    counts = counts.astype(float); counts[np.abs(centres) <= 3.0] = 0.0
    smooth = np.convolve(counts, np.array([1.0, 2.0, 1.0]) / 4.0, mode="same")
    return float(centres[int(np.argmax(smooth))])


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load
    from cbh.geometry.model import du_model
    from cbh.geometry.fit import fit_height
    from cbh.reference.layers import physical_gate, track_day
    from cbh.sources.ceilometer import parse_ceilometer_log

    params = load(CALIB)
    report = {"declared": {"texture_min_local_sigma": TEXTURE_MIN, "patch_px": 2 * PATCH + 1,
                           "source": "match_inspection.json: 0.49 on pseudo-pairs, 3.15 at random points",
                           "rule": "three times the pseudo-pair value, below the random-point value"},
              "days": {}}
    days = sorted(p.name for p in FRAMES.glob("*") if p.is_dir())
    rows = []
    for day in days:
        dump = V2 / f"{day}_kornia_loftr.npz"
        if not dump.is_file():
            continue
        imgs = sorted(FRAMES.joinpath(day).glob("*devID2.jpg"))
        if not imgs:
            continue
        img_times = np.array([dt.datetime.strptime(p.name.split("devID")[0].replace("img-", ""),
                                                   "%Y-%m-%dT%H-%M-%S").timestamp() + MSK_S for p in imgs])
        try:
            samples = sorted(parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")),
                             key=lambda s: s.time)
        except FileNotFoundError:
            continue
        slots, _ = track_day(samples, physical_gate())
        times = np.array([s["t"] for s in slots], float)
        h = np.array([np.nan if s["h1"] is None else s["h1"] for s in slots], float)

        d = np.load(dump, allow_pickle=True)
        day_rows, sig_pseudo, sig_all = [], [], []
        n_frames = min(len(d["stamps"]), MAX_FRAMES)
        cache = {}
        for i in range(n_frames):
            stamp = str(d["stamps"][i])
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            if len(du) < 50:
                continue
            t = dt.datetime.strptime(stamp, "img-%Y-%m-%dT%H-%M-%S").timestamp() + MSK_S
            j = int(np.argmin(np.abs(img_times - t)))
            if abs(img_times[j] - t) > 100:
                continue
            if j not in cache:
                cache[j] = cv2.imread(str(imgs[j]), cv2.IMREAD_GRAYSCALE)
            img = cache[j]
            if img is None:
                continue
            u2 = np.asarray(d["u2"][i], float); v2 = np.asarray(d["v2"][i], float)
            u1 = np.asarray(d["u1"][i], float); v1 = np.asarray(d["v1"][i], float)
            hh, ww = img.shape
            ui = np.clip(np.round(u2).astype(int), PATCH, ww - PATCH - 1)
            vi = np.clip(np.round(v2).astype(int), PATCH, hh - PATCH - 1)
            sig = np.array([img[y - PATCH:y + PATCH + 1, x - PATCH:x + PATCH + 1].std()
                            for y, x in zip(vi, ui)])
            pseudo = np.abs(du - PSEUDO_PX) <= PSEUDO_HALF
            sig_pseudo.append(sig[pseudo]); sig_all.append(sig)
            keep = sig >= TEXTURE_MIN
            href = float(np.interp(t, times, h)) if times[0] <= t <= times[-1] else None
            row = {"day": day, "stamp": stamp, "t": t, "n": int(len(du)),
                   "peak_all": peak_of(du),
                   "peak_filtered": peak_of(du[keep]),
                   "share_filtered": round(float(keep.mean()), 4),
                   "h_ref": None if href is None or not np.isfinite(href) else round(href, 1)}
            if keep.sum() >= 100:
                fit = fit_height(u1[keep], v1[keep], du[keep], np.ones(int(keep.sum())), params,
                                 min_matches=100)
                if fit.get("status") == "ok":
                    row["H_filtered"] = round(fit["H_m"], 0)
                    row["rms_filtered"] = round(fit["rms_px"], 2)
            if href is not None and np.isfinite(href):
                exp = float(du_model(np.array([params.c2[0]]), np.array([params.c2[1]]), href, params)[0])
                row["exp_du"] = round(exp, 2)
                row["share_cloud_all"] = round(float(np.mean(np.abs(du - exp) <= 2.0)), 4)
                if keep.any():
                    row["share_cloud_filtered"] = round(float(np.mean(np.abs(du[keep] - exp) <= 2.0)), 4)
            day_rows.append(row); rows.append(row)
        sp = np.concatenate(sig_pseudo) if sig_pseudo else np.zeros(0)
        sa = np.concatenate(sig_all) if sig_all else np.zeros(0)
        report["days"][day] = {"frames": len(day_rows),
                               "sigma_pseudo_median": round(float(np.median(sp)), 2) if len(sp) else None,
                               "sigma_all_median": round(float(np.median(sa)), 2) if len(sa) else None,
                               "share_kept_median": round(float(np.median([r["share_filtered"] for r in day_rows])), 4) if day_rows else None,
                               "peak_all_median": round(float(np.median([r["peak_all"] for r in day_rows if r["peak_all"] is not None])), 2) if day_rows else None,
                               "peak_filtered_median": round(float(np.median([r["peak_filtered"] for r in day_rows if r.get("peak_filtered") is not None])), 2) if day_rows else None,
                               "H_filtered_median": round(float(np.median([r["H_filtered"] for r in day_rows if "H_filtered" in r])), 0) if any("H_filtered" in r for r in day_rows) else None,
                               "share_cloud_all_median": round(float(np.median([r["share_cloud_all"] for r in day_rows if "share_cloud_all" in r])), 4) if any("share_cloud_all" in r for r in day_rows) else None,
                               "share_cloud_filtered_median": round(float(np.median([r["share_cloud_filtered"] for r in day_rows if "share_cloud_filtered" in r])), 4) if any("share_cloud_filtered" in r for r in day_rows) else None}
    pairs = [r for r in rows if "H_filtered" in r and r.get("h_ref") is not None]
    if pairs:
        H = np.array([r["H_filtered"] for r in pairs], float)
        R = np.array([r["h_ref"] for r in pairs], float)
        rho, n = spearman(H, R)
        by_day = {}
        for r in pairs:
            by_day.setdefault(r["day"], []).append(r)
        rho_d, n_d = spearman([np.median([x["H_filtered"] for x in v]) for v in by_day.values()],
                              [np.median([x["h_ref"] for x in v]) for v in by_day.values()])
        report["comparison"] = {"frames": len(pairs), "rho_frames": round(rho, 3),
                                "rho_day_medians": round(rho_d, 3), "days": n_d,
                                "bias_median_m": round(float(np.median(H - R)), 1),
                                "fraction_within_25pct": round(float(np.mean(np.abs(H - R) <= 0.25 * R)), 3),
                                "median_H_m": round(float(np.median(H)), 0),
                                "median_h_ref_m": round(float(np.median(R)), 0)}
    report["verdict"] = ("texture filter makes the cloud dominant and removes the inversion"
                         if report.get("comparison") and report["comparison"]["rho_frames"] > 0
                         and report["comparison"]["rho_day_medians"] > 0
                         else "texture filter does not remove the inversion")
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    for day, v in report["days"].items():
        print(day, v)
    print("comparison:", report.get("comparison"))
    print("verdict:", report["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
