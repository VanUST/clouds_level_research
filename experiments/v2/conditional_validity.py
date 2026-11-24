# PURPOSE: Test conditional validity: does the method work where the cloud is textured and fail
#          where it is uniform? Two quality criteria are computed from the data alone - the share of
#          matches in the narrow blind mode outside the zero window, and the share of matches on
#          textured pixels - the days are split by their medians (declared before any comparison),
#          and only then is each day's height compared with the reference.
# INPUTS: the frame cache (7 days with both matchers), the tracked reference.
# OUTPUTS: experiments/v2/conditional_validity.json (deterministic), tables on stdout.
# KEYWORDS: conditional_validity, quality_criterion, texture_share, mode_share, roma, loftr
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FRAMES = Path.home() / ".cache" / "cbh" / "multiday"
OUT = REPO / "experiments" / "v2" / "conditional_validity.json"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
MSK_S = 3 * 3600.0
SIGMA_MIN = 1.5
PATCH = 2
DAYS = ("2025-05-15", "2025-05-18", "2025-05-21", "2025-05-24", "2025-05-31", "2025-06-03", "2025-06-06")
# declared before the comparison: a day is "textured" when the share of matches with local
# sigma >= 1.5 is at least the median over the days, and "mode-carrying" when the blind mode
# outside the zero window holds at least the median share of matches.
BG_PX = 3.0
MODE_HALF_PX = 2.0


def blind_mode(du):
    if len(du) < 50:
        return None
    edges = np.arange(-40.0, 160.0 + 1.0, 1.0)
    counts, _ = np.histogram(du, bins=edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    counts = counts.astype(float); counts[np.abs(centres) <= BG_PX] = 0.0
    smooth = np.convolve(counts, np.array([1.0, 2.0, 1.0]) / 4.0, mode="same")
    if smooth.max() < 0.01 * len(du):
        return None
    peak = int(np.argmax(smooth))
    return float(centres[peak])


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load
    from cbh.geometry.fit import fit_height
    from cbh.data.matches import match_frame
    from cbh.matching.matchers import create_matcher
    from cbh.config.calibration import load_calibration
    from cbh.reference.layers import physical_gate, track_day
    from cbh.sources.ceilometer import parse_ceilometer_log

    params = load(CALIB)
    calib = load_calibration(CALIB, "2025-05-22_affine_old")
    mats = {"loftr": create_matcher("kornia_loftr", {}, "cuda"),
            "roma": create_matcher("roma", {}, "cuda")}
    report = {"declared": {"sigma_min": SIGMA_MIN, "mode_half_px": MODE_HALF_PX,
                           "background_px": BG_PX,
                           "split_rule": "median of each criterion over the seven days"},
              "days": {}}
    for day in DAYS:
        fdir = FRAMES / day
        if not fdir.is_dir():
            continue
        imgs = sorted(fdir.glob("*devID1.jpg"))
        if not imgs:
            continue
        cand = []
        for i in (len(imgs) // 2, len(imgs) // 3, 2 * len(imgs) // 3, len(imgs) // 4):
            p1 = imgs[i]; p2 = Path(str(p1).replace("devID1", "devID2"))
            if p2.is_file() and cv2.imread(str(p2), cv2.IMREAD_GRAYSCALE) is not None:
                cand.append((p1, p2))
        if not cand:
            continue
        img2 = cv2.imread(str(cand[0][1]), cv2.IMREAD_GRAYSCALE)
        try:
            samples = sorted(parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")),
                             key=lambda s: s.time)
            slots, _ = track_day(samples, physical_gate())
            times = np.array([s["t"] for s in slots], float)
            h = np.array([np.nan if s["h1"] is None else s["h1"] for s in slots], float)
        except FileNotFoundError:
            continue
        stamp = cand[0][1].name.split("devID")[0].replace("img-", "")
        t = dt.datetime.strptime(stamp, "%Y-%m-%dT%H-%M-%S").timestamp() + MSK_S
        href = float(np.interp(t, times, h)) if len(times) and times[0] <= t <= times[-1] else None
        entry = {"frame": cand[0][1].name,
                 "h_ref": None if href is None or not np.isfinite(href) else round(href, 0),
                 "matchers": {}}
        hh, ww = img2.shape
        for name, m in mats.items():
            rec = None
            for (c1p, c2p) in cand:
                r = match_frame(m, c1p, c2p, calib, 300.0, stamp=stamp)
                if len(np.asarray(r.get("du", []), float)) >= 50:
                    rec = r
                    break
            if rec is None:
                entry["matchers"][name] = {"error": "too few matches"}
                continue
            du = np.asarray(rec["du"], float)
            u1 = np.asarray(rec["u1"], float); v1 = np.asarray(rec["v1"], float)
            u2 = np.asarray(rec["u2"], float); v2 = np.asarray(rec["v2"], float)
            ui = np.clip(np.round(u2).astype(int), PATCH, ww - PATCH - 1)
            vi = np.clip(np.round(v2).astype(int), PATCH, hh - PATCH - 1)
            sig = np.array([img2[y - PATCH:y + PATCH + 1, x - PATCH:x + PATCH + 1].std()
                            for y, x in zip(vi, ui)])
            textured = sig >= SIGMA_MIN
            mode = blind_mode(du)
            in_mode = np.abs(du - mode) <= MODE_HALF_PX if mode is not None else np.zeros(len(du), bool)
            fit = None
            if in_mode.sum() >= 50:
                fit = fit_height(u1[in_mode], v1[in_mode], du[in_mode], np.ones(int(in_mode.sum())),
                                 params, min_matches=50)
            entry["matchers"][name] = {
                "matches": int(len(du)),
                "texture_share": round(float(textured.mean()), 3),
                "mode_du_px": None if mode is None else round(mode, 2),
                "mode_share": round(float(in_mode.mean()), 3),
                "H_mode_m": None if not fit or fit.get("status") != "ok" else round(fit["H_m"], 0),
                "H_mode_sigma_m": None if not fit or fit.get("status") != "ok" else round(fit["H_sigma_m"], 1),
                "error_m": None if not fit or fit.get("status") != "ok" or entry["h_ref"] is None
                else round(fit["H_m"] - entry["h_ref"], 0)}
        report["days"][day] = entry

    # split by the medians of the two criteria, computed over the days, then compare
    report["groups"] = {}
    for name in ("loftr", "roma"):
        rows = [(d, e) for d, e in report["days"].items()
                if e["matchers"].get(name, {}).get("H_mode_m") is not None and e["h_ref"] is not None]
        if len(rows) < 4:
            report.setdefault("groups", {})[name] = {"error": "too few days", "days": len(rows)}
            continue
        tex = np.array([e["matchers"][name]["texture_share"] for _, e in rows], float)
        mod = np.array([e["matchers"][name]["mode_share"] for _, e in rows], float)
        err = np.array([e["matchers"][name]["error_m"] for _, e in rows], float)
        rel = np.array([abs(e["matchers"][name]["error_m"]) / max(e["h_ref"], 1.0) for _, e in rows], float)
        tex_med, mod_med = float(np.median(tex)), float(np.median(mod))
        group = {}
        for label, mask in (("textured_and_modal", (tex >= tex_med) & (mod >= mod_med)),
                            ("rest", ~((tex >= tex_med) & (mod >= mod_med)))):
            if mask.sum() == 0:
                group[label] = {"days": 0}
                continue
            group[label] = {"days": int(mask.sum()),
                            "day_names": [d for (d, _), m in zip(rows, mask) if m],
                            "bias_median_m": round(float(np.median(err[mask])), 0),
                            "iqr_m": round(float(np.percentile(err[mask], 75) - np.percentile(err[mask], 25)), 0),
                            "fraction_within_25pct": round(float(np.mean(rel[mask] <= 0.25)), 3),
                            "abs_error_median_m": round(float(np.median(np.abs(err[mask]))), 0)}
        report["groups"][name] = {"texture_median": round(tex_med, 3), "mode_median": round(mod_med, 3),
                                  "groups": group}
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    for day, e in report["days"].items():
        for name, v in e["matchers"].items():
            print(day, name, {k: v.get(k) for k in ("matches", "texture_share", "mode_du_px", "mode_share",
                                                    "H_mode_m", "error_m")}, "href", e["h_ref"])
    print("groups:", json.dumps(report.get("groups"), indent=1)[:1200])
    return 0


if __name__ == "__main__":
    sys.exit(main())
