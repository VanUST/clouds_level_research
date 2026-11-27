# PURPOSE: Score the pipeline inside observability classes instead of globally. Two image
#          features are declared before the calculation: texture at the matcher scale (gradient
#          energy after a Gaussian blur of sigma = 6 px inside the radial mask) and change over
#          time (|I(t) - I(t-60 s)| over the same blurred pixels). Their sample medians divide
#          the frames into four cells, and every metric (median height, ring and sector spread,
#          fit refusal share, correlation with the reference) is measured inside a cell. The
#          time axis is what separates real cloud structure from a fixed pattern on a soiled
#          window: both are textured, only one moves.
# INPUTS: ~/clouds_data/snapshots-<day>-*.7z (devID1 frames, read-only); the per-frame series
#         experiments/v2/series_23days.json; the LoFTR dumps in ~/.cache/cbh/v2/dumps (match
#         coordinates); the DOL-2 logs in ~/clouds_data/Звенигород/scilometer (layer state);
#         the calibration registry for the camera-1 principal point.
# OUTPUTS: experiments/v2/observability_features.json (per-frame features and gradient
#          histograms), experiments/v2/observability_cells.json (declared thresholds, cell
#          metrics, cross-tab), docs/research/figures/observability_feature_map.png, tables on
#          stdout.
# KEYWORDS: observability, texture, temporal_change, cells, conditional_validity, refusal
from __future__ import annotations

import datetime as dt
import json
import math
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
FEATURES = REPO / "experiments" / "v2" / "observability_features.json"
OUT = REPO / "experiments" / "v2" / "observability_cells.json"
FIGS = REPO / "docs" / "research" / "figures"
DATA = Path.home() / "clouds_data"
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
SCILO = DATA / "Звенигород" / "scilometer"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
WORK = Path("/tmp/obs_cells")

# ---------------------------------------------------------------- declared before the run
# Texture: the gradient energy at the matcher's own scale. The matcher sees 640 px crops, so
# the raw per-pixel gradient is dominated by sensor noise and by single-pixel marks on the
# glass; the blur sets the scale at which structure is measured. sigma = 6 px sits inside the
# 4-8 px band the brief names and is fixed here, before any number is looked at. OpenCV 4.x
# would pick ksize = round(sigma*3*2+1)|1 = 37 for an 8-bit image anyway; the support is passed
# explicitly so the measurement does not depend on that default.
SIGMA_PX = 6.0
KSIZE = 2 * int(round(3.0 * SIGMA_PX)) + 1        # 37 px, the explicit blur support
CROP_HALF_PX = 350                                # 700x700 around the principal point
# Change over time: the same blurred pixels one step earlier. The archive cadence is 10 s, so
# the partner is the frame nearest to t-60 s inside +-12 s; the achieved step is recorded.
STEP_S = 60.0
PAIR_TOL_S = 12.0
# Gradient histograms per frame, so any threshold can be applied afterwards without re-reading
# an image: 64 bins of 0.5 grey level per pixel, the last bin collects everything above 32.
BIN_HI, BIN_N = 32.0, 64
EDGES = np.linspace(0.0, BIN_HI, BIN_N + 1)
SEED = 20261126
SPREAD_SAMPLE = 150          # frames per cell for the ring/sector spread, seeded
REF_TOL_S = 7.5              # half a DOL-2 slot, the rule already used in eval-23days.md
# Verdict thresholds, declared before the cells are measured.
APPLICABLE_REFUSAL = 0.20
APPLICABLE_REL_ERROR = 0.25
APPLICABLE_RHO = 0.5
R_MASK_PX = 300.0            # cbh.data.mask.R_MASK_PX, the v2 working mask
REGIME_S = 3 * 3600.0        # the DOL-2 logs are MSK; the frame stamps are UTC (evaluate_23days.py)


def centre() -> tuple[float, float]:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.data.mask import R_MASK_PX as r
    from cbh.geometry.params import load
    global R_MASK_PX
    R_MASK_PX = float(r)
    return load(CALIB).c1


def stamp_epoch(stamp: str) -> float:
    """UTC epoch of an img-... stamp (the filenames carry UTC)."""
    return dt.datetime.strptime(stamp.replace("img-", ""), "%Y-%m-%dT%H-%M-%S").replace(
        tzinfo=dt.timezone.utc).timestamp()


_MEMBER = re.compile(r"img-(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})devID([12])\.jpg$")


def archive_for(day: str) -> Path:
    hits = sorted(DATA.glob(f"snapshots-{day}-*.7z"))
    if not hits:
        raise FileNotFoundError(f"no archive for {day}")
    return hits[0]


def list_dev1(path: Path) -> dict[float, str]:
    """stamp epoch -> archive member name, camera 1 only."""
    out = subprocess.run(["7z", "l", "-ba", str(path)], capture_output=True, text=True, check=True)
    members = {}
    for line in out.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        name = parts[-1]
        m = _MEMBER.search(name)
        if m and m.group(2) == "1":
            members[stamp_epoch("img-" + m.group(1))] = name
    return members


def nearest(members: dict[float, str], target: float, tol: float):
    if not members:
        return None
    best = min(members, key=lambda t: abs(t - target))
    return (best, members[best]) if abs(best - target) <= tol else None


def frame_features(job):
    """Texture, change and the gradient histogram at the matched points of one frame."""
    import cv2

    day, stamp, img, prev, c1, u, v, dt_s, off_s = job
    g = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return {"day": day, "stamp": stamp, "error": "image unreadable"}
    cx, cy = c1
    x0 = int(round(cx)) - CROP_HALF_PX
    y0 = int(round(cy)) - CROP_HALF_PX
    crop = g[y0:y0 + 2 * CROP_HALF_PX, x0:x0 + 2 * CROP_HALF_PX]
    h, w = crop.shape
    yy, xx = np.mgrid[0:h, 0:w]
    m = (xx + x0 - cx) ** 2 + (yy + y0 - cy) ** 2 <= R_MASK_PX ** 2
    b = cv2.GaussianBlur(crop, (KSIZE, KSIZE), SIGMA_PX)
    gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    out = {"day": day, "stamp": stamp, "image_t": stamp_epoch(stamp),
           "frame_offset_s": float(off_s), "mask_px": int(m.sum()),
           "texture": round(float(mag[m].mean()), 4),
           "texture_hist": np.histogram(np.clip(mag[m], 0.0, BIN_HI - 1e-6), bins=EDGES)[0].tolist(),
           "luma_median": float(np.median(crop[m]))}
    if prev:
        gp = cv2.imread(prev, cv2.IMREAD_GRAYSCALE)
        if gp is not None:
            p = gp[y0:y0 + 2 * CROP_HALF_PX, x0:x0 + 2 * CROP_HALF_PX]
            bp = cv2.GaussianBlur(p, (KSIZE, KSIZE), SIGMA_PX)
            # uint8 subtraction wraps around; the difference is taken in float32
            out["change"] = round(float(np.abs(b.astype(np.float32)
                                               - bp.astype(np.float32))[m].mean()), 4)
            out["change_raw"] = round(float(np.abs(crop.astype(np.int16)
                                                  - p.astype(np.int16))[m].mean()), 4)
            out["dt_s"] = float(dt_s)
    if u is not None and len(u):
        cu = np.rint(np.asarray(u, float) - x0).astype(int)
        cv = np.rint(np.asarray(v, float) - y0).astype(int)
        keep = (cu >= 0) & (cu < w) & (cv >= 0) & (cv < h)
        inside = keep & ((cu + x0 - cx) ** 2 + (cv + y0 - cy) ** 2 <= R_MASK_PX ** 2)
        vals = mag[cv[keep], cu[keep]]
        out["match_hist"] = np.histogram(np.clip(vals, 0.0, BIN_HI - 1e-6), bins=EDGES)[0].tolist()
        out["match_n"] = int(keep.sum())
        out["match_in_mask"] = int(inside.sum())
    return out


def stage_features(days: list[str]) -> int:
    series = json.loads(SERIES.read_text())
    c1 = centre()
    payload = {"declared": {"feature_texture": "mean |grad(G_sigma * L)| inside the radial mask, "
                                              "G_sigma a Gaussian blur, L the grey level 0-255",
                            "sigma_px": SIGMA_PX, "blur_ksize_px": KSIZE,
                            "crop_px": 2 * CROP_HALF_PX, "r_mask_px": R_MASK_PX,
                            "feature_change": "mean |B(t) - B(t-60 s)| over the same mask pixels, "
                                              "B the blurred grey level of the same frame",
                            "step_s": STEP_S, "pair_tolerance_s": PAIR_TOL_S,
                            "gradient_units": "grey level per pixel, L2 norm of the 3x3 Sobel pair",
                            "histogram": {"bins": BIN_N, "high_edge": BIN_HI},
                            "camera": "devID1, the frame the mask is defined in",
                            "split_rule": "each feature is split at its median over the whole "
                                          "sample; the medians are measured once and not tuned"},
               "frames": []}
    for day in days:
        path = archive_for(day)
        members = list_dev1(path)
        rows = [f for f in series["frames"] if f["day"] == day]
        dump = V2 / f"{day}_kornia_loftr.npz"
        coords = {}
        if dump.is_file():
            with np.load(dump, allow_pickle=True) as d:
                for i, s in enumerate(d["stamps"]):
                    coords[str(s)] = (np.atleast_1d(np.asarray(d["u1"][i], float)),
                                      np.atleast_1d(np.asarray(d["v1"][i], float)))
        jobs = []
        for f in rows:
            t = stamp_epoch(f["stamp"])
            hit = nearest(members, t, PAIR_TOL_S)
            if hit is None:
                continue
            partner = nearest(members, t - STEP_S, PAIR_TOL_S)
            u, v = coords.get(f["stamp"], (None, None))
            jobs.append({"day": day, "stamp": f["stamp"], "img": hit[1],
                         "prev": partner[1] if partner else None, "u": u, "v": v,
                         "dt_s": (partner[0] - t) if partner else None,
                         "off_s": hit[0] - t})
        if not jobs:
            print(f"{day}: no image for any frame", flush=True)
            continue
        out = WORK / day
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        names = sorted({j["img"] for j in jobs} | {j["prev"] for j in jobs if j["prev"]})
        subprocess.run(["7z", "e", "-y", f"-o{out}", str(path), *names],
                       capture_output=True, check=True)
        local = {Path(n).name: str(out / Path(n).name) for n in names}
        todo = []
        for j in jobs:
            todo.append((j["day"], j["stamp"], local[Path(j["img"]).name],
                         local[Path(j["prev"]).name] if j["prev"] else None,
                         c1, j["u"], j["v"], j["dt_s"], j["off_s"]))
        with ProcessPoolExecutor(max_workers=8) as pool:
            rows_out = list(pool.map(frame_features, todo, chunksize=8))
        payload["frames"] += rows_out
        bad = sum(1 for r in rows_out if "error" in r)
        withchg = sum(1 for r in rows_out if "change" in r)
        print(f"{day}: frames {len(rows_out)} images {len(names)} change {withchg} errors {bad}",
              flush=True)
        shutil.rmtree(out, ignore_errors=True)
        FEATURES.write_text(json.dumps(payload) + "\n")
    FEATURES.write_text(json.dumps(payload) + "\n")
    print(f"{FEATURES}: {len(payload['frames'])} frames")
    return 0


MSK = dt.timezone(dt.timedelta(hours=3))     # the DOL-2 logs are MSK
RINGS = ((0.0, 100.0), (100.0, 200.0), (200.0, 300.0))
SECTORS = 8
CELLS = ("textured_changing", "textured_still", "flat_changing", "flat_still")


def spearman(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 5:
        return float("nan"), int(len(a))
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return (float((ra * rb).sum() / den) if den else float("nan")), int(len(a))


def read_states(day: str) -> list[tuple[float, int]]:
    """(epoch, layer count) for every DOL-2 slot of the day, the empty slots included."""
    from cbh.sources.ceilometer import NO_DETECTION, _LINE_RE
    path = SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(errors="replace").splitlines():
        m = _LINE_RE.match(line.strip())
        if not m:
            continue
        ts = dt.datetime.strptime(m.group("ts"), "%y%m%d%H%M%S").replace(tzinfo=MSK)
        layers = sum(1 for key in ("h1", "h2") if int(m.group(key)) != NO_DETECTION)
        out.append((ts.timestamp(), layers))
    out.sort()
    return out


def state_at(states, t: float):
    """Nearest DOL-2 slot inside +-REF_TOL_S, with its own layer count."""
    if not states:
        return None
    times = [s[0] for s in states]
    i = min(range(len(times)), key=lambda k: abs(times[k] - t))
    return states[i][1] if abs(times[i] - t) <= REF_TOL_S else None


def hist_share(hist, thr: float) -> float:
    """Share of a frame's histogram above thr, from the stored 0.5-wide bins."""
    total = float(sum(hist))
    if not total:
        return float("nan")
    above = sum(hist[k] for k in range(BIN_N) if EDGES[k] >= thr)
    return above / total


def spread_sample(rows, params, rng, c1):
    """Ring and sector spread from the dumps, on up to SPREAD_SAMPLE frames."""
    from cbh.geometry.fit import fit_height
    by_day = {}
    for r in rows:
        by_day.setdefault(r["day"], []).append(r)
    ring, sector = [], []
    for day in sorted(by_day):
        dump = V2 / f"{day}_kornia_loftr.npz"
        if not dump.is_file():
            continue
        with np.load(dump, allow_pickle=True) as d:
            index = {str(s): i for i, s in enumerate(d["stamps"])}
            for r in by_day[day]:
                i = index.get(r["stamp"])
                if i is None:
                    continue
                du = np.atleast_1d(np.asarray(d["du"][i], float))
                if len(du) < 200:
                    continue
                u = np.atleast_1d(np.asarray(d["u1"][i], float))
                v = np.atleast_1d(np.asarray(d["v1"][i], float))
                rr = np.hypot(u - c1[0], v - c1[1])
                phi = (np.degrees(np.arctan2(v - c1[1], u - c1[0])) + 360.0) % 360.0
                rv, sv = [], []
                for lo, hi in RINGS:
                    k = (rr >= lo) & (rr < hi)
                    if k.sum() >= 50:
                        f = fit_height(u[k], v[k], du[k], np.ones(int(k.sum())), params,
                                       min_matches=50)
                        if f.get("status") == "ok":
                            rv.append(f["H_m"])
                for s in range(SECTORS):
                    k = (phi >= s * 360.0 / SECTORS) & (phi < (s + 1) * 360.0 / SECTORS)
                    if k.sum() >= 50:
                        f = fit_height(u[k], v[k], du[k], np.ones(int(k.sum())), params,
                                       min_matches=50)
                        if f.get("status") == "ok":
                            sv.append(f["H_m"])
                if len(rv) >= 2:
                    ring.append(max(rv) - min(rv))
                if len(sv) >= 2:
                    sector.append(max(sv) - min(sv))
    return {"ring_spread_median_m": round(float(np.median(ring)), 0) if ring else None,
            "sector_spread_median_m": round(float(np.median(sector)), 0) if sector else None,
            "ring_spread_n": len(ring), "sector_spread_n": len(sector)}


def analyse() -> int:
    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(REPO / "experiments" / "v2"))
    from cbh.geometry.params import load

    params = load(CALIB)
    c1 = params.c1
    features = json.loads(FEATURES.read_text())
    series = json.loads(SERIES.read_text())
    feat = {(r["day"], r["stamp"]): r for r in features["frames"] if "error" not in r}
    frames = []
    for f in series["frames"]:
        rec = dict(f)
        rec.update({k: v for k, v in feat.get((f["day"], f["stamp"]), {}).items()
                    if k in ("texture", "change", "change_raw", "dt_s", "frame_offset_s",
                             "match_hist", "texture_hist", "luma_median")})
        frames.append(rec)

    tex = np.array([f.get("texture", np.nan) for f in frames], float)
    chg = np.array([f.get("change", np.nan) for f in frames], float)
    tex_med = float(np.nanmedian(tex))
    chg_med = float(np.nanmedian(chg))
    with_chg = np.isfinite(chg)
    report = {"declared": {
        "texture_split": "median of the texture feature over every frame of the sample",
        "change_split": "median of the change feature over every frame that has a 60 s partner",
        "cells": {name: None for name in CELLS},
        "reference_state": "layer count from the DOL-2 log itself at the frame time (+-%g s); "
                           "the reference is not consulted for the image split" % REF_TOL_S,
        "agreement_mapping": "image says clear = flat_still; reference says clear = no layer",
        "test": "two-sided Mann-Whitney U on the fitted heights, alpha 0.05; refusal compared "
                "as a two-proportion z",
        "spread_sample_per_cell": SPREAD_SAMPLE, "seed": SEED,
        "verdict_rule": {"applicable": "refusal share <= %g, median relative error <= %g, "
                                       "Spearman rho >= %g" % (APPLICABLE_REFUSAL,
                                                               APPLICABLE_REL_ERROR,
                                                               APPLICABLE_RHO)},
        "features_file": str(FEATURES.relative_to(REPO))},
        "thresholds": {"texture_median": round(tex_med, 4), "change_median": round(chg_med, 4),
                       "frames_total": len(frames),
                       "frames_with_texture": int(np.isfinite(tex).sum()),
                       "frames_with_change": int(with_chg.sum())},
        "cells": {}}
    print(f"frames {len(frames)}; with texture {int(np.isfinite(tex).sum())}; with change "
          f"{int(with_chg.sum())}")
    print(f"declared medians: texture {tex_med:.3f} grey/px, change {chg_med:.3f} grey")

    sel_by_cell = {}
    for name in CELLS:
        if name == "textured_changing":
            sel = with_chg & (tex > tex_med) & (chg > chg_med)
        elif name == "textured_still":
            sel = with_chg & (tex > tex_med) & (chg <= chg_med)
        elif name == "flat_changing":
            sel = with_chg & (tex <= tex_med) & (chg > chg_med)
        else:
            sel = with_chg & (tex <= tex_med) & (chg <= chg_med)
        sel_by_cell[name] = sel
        rows = [f for f, k in zip(frames, sel) if k]
        fitted = [f for f in rows if isinstance(f.get("H_m"), (int, float))]
        hs = np.array([f["H_m"] for f in fitted], float)
        ref = [(f["H_m"], f["h_ref"]) for f in fitted if isinstance(f.get("h_ref"), (int, float))]
        err = np.array([h - r for h, r in ref], float)
        rel = np.abs(err) / np.array([r for _, r in ref], float) if ref else np.array([])
        rho, n_rho = spearman([h for h, _ in ref], [r for _, r in ref]) if ref else (float("nan"), 0)
        ns = np.array([f.get("n", 0) for f in rows], float)
        rng = np.random.default_rng(SEED + CELLS.index(name))
        pick = rng.choice(len(rows), size=min(SPREAD_SAMPLE, len(rows)), replace=False)
        spread = spread_sample([rows[i] for i in sorted(pick)], params, rng, c1)
        area_share = [hist_share(f["texture_hist"], tex_med) for f in rows if "texture_hist" in f]
        match_share = [hist_share(f["match_hist"], tex_med) for f in rows
                       if "match_hist" in f and sum(f["match_hist"])]
        report["cells"][name] = {
            "frames": len(rows),
            "share_of_frames": round(len(rows) / max(int(with_chg.sum()), 1), 4),
            "matches": int(ns.sum()), "share_of_matches": None,
            "median_matches": float(np.median(ns)) if len(ns) else None,
            "fitted": len(fitted),
            "no_fit_share": round(1.0 - len(fitted) / len(rows), 4) if rows else None,
            "accepted": sum(1 for f in fitted if f.get("flag") == "ok"),
            "accepted_share": round(sum(1 for f in fitted if f.get("flag") == "ok")
                                    / len(rows), 4) if rows else None,
            "H_median_accepted_m": (round(float(np.median([f["H_m"] for f in fitted
                                                           if f.get("flag") == "ok"])), 0)
                                    if any(f.get("flag") == "ok" for f in fitted) else None),
            "H_median_m": round(float(np.median(hs)), 0) if len(hs) else None,
            "H_iqr_m": round(float(np.percentile(hs, 75) - np.percentile(hs, 25)), 0) if len(hs) else None,
            "H_p05_p95_m": [round(float(np.percentile(hs, 5)), 0),
                            round(float(np.percentile(hs, 95)), 0)] if len(hs) else None,
            "ref_frames": len(ref),
            "bias_median_m": round(float(np.median(err)), 0) if len(err) else None,
            "abs_error_median_m": round(float(np.median(np.abs(err))), 0) if len(err) else None,
            "rel_error_median": round(float(np.median(rel)), 3) if len(rel) else None,
            "rho_vs_ref": round(rho, 3) if np.isfinite(rho) else None, "rho_n": n_rho,
            "textured_area_share_median": round(float(np.median(area_share)), 3) if area_share else None,
            "matches_on_texture_share_median": (round(float(np.median(match_share)), 3)
                                                if match_share else None),
            "texture_median": round(float(np.median(tex[sel])), 3) if sel.any() else None,
            "change_median": round(float(np.median(chg[sel])), 3) if sel.any() else None,
            **spread}
    total_matches = sum(v["matches"] for v in report["cells"].values())
    for name, v in report["cells"].items():
        v["share_of_matches"] = round(v["matches"] / total_matches, 4) if total_matches else None

    rho_tc, n_tc = spearman(tex[with_chg], chg[with_chg])
    report["feature_correlation"] = {"spearman_texture_change": round(rho_tc, 3), "n": n_tc,
                                     "note": "the two axes are not independent; the median cut "
                                             "therefore yields two thin cells"}
    # how the sample fills the plane: is there a void along the diagonals?
    near = with_chg & (np.abs(np.log2(np.maximum(tex, 1e-6) / tex_med)) < 0.1)         & (np.abs(np.log2(np.maximum(chg, 1e-6) / chg_med)) < 0.1)
    lo_t, hi_t = np.nanpercentile(tex[with_chg], [1, 99])
    lo_c, hi_c = np.nanpercentile(chg[with_chg], [1, 99])
    gt = np.clip(((np.log(np.maximum(tex[with_chg], 1e-6)) - math.log(lo_t))
                  / max(math.log(hi_t) - math.log(lo_t), 1e-6) * 12).astype(int), 0, 11)
    gc = np.clip(((np.log(np.maximum(chg[with_chg], 1e-6)) - math.log(lo_c))
                  / max(math.log(hi_c) - math.log(lo_c), 1e-6) * 12).astype(int), 0, 11)
    grid = np.zeros((12, 12), int)
    np.add.at(grid, (gt, gc), 1)
    report["map"] = {"grid": "12x12 in log space between the 1st and 99th percentile",
                     "grid_cells_filled": int((grid > 0).sum()), "grid_cells_total": 144,
                     "grid_median_per_cell": int(np.median(grid[grid > 0])),
                     "texture_range_p1_p99": [round(float(lo_t), 3), round(float(hi_t), 3)],
                     "change_range_p1_p99": [round(float(lo_c), 3), round(float(hi_c), 3)],
                     "frames_near_both_medians": int(near.sum()),
                     "share_near_both_medians": round(float(near.sum() / max(int(with_chg.sum()), 1)), 3),
                     "corner_frames": {name: report["cells"][name]["frames"] for name in CELLS},
                     "note": "a corner with no frames is a region the sample never visits; "
                             "the crosshair band is the population the split cuts through"}
    no_chg = [f for f, k in zip(frames, ~with_chg) if k]
    report["no_change"] = {"frames": len(no_chg),
                           "reason": "no image in the archive, or no frame within +-%g s of "
                                     "t-60 s" % PAIR_TOL_S}

    # ---------------------------------------------------------------- cross-tab with the reference
    states = {day: read_states(day) for day in sorted(series["days"])}
    tab = {name: {"clear": 0, "one": 0, "several": 0, "unknown": 0} for name in CELLS}
    clear_rows = {name: [] for name in CELLS}
    agree = []
    for f in frames:
        key = (f["day"], f["stamp"])
        if key not in feat or not np.isfinite(f.get("change", np.nan)):
            continue
        t = float(f.get("t", stamp_epoch(f["stamp"]) + REGIME_S))
        st = state_at(states.get(f["day"], []), t)
        label = {0: "clear", 1: "one", 2: "several"}.get(st, "unknown")
        name = ("textured" if f["texture"] > tex_med else "flat") + "_" + \
               ("changing" if f["change"] > chg_med else "still")
        tab[name][label] += 1
        if st == 0:
            clear_rows[name].append(f)
        if st is not None:
            agree.append(((name == "flat_still"), (st == 0)))
    report["crosstab"] = tab
    # the method's own answers on frames the reference calls clear: does it stay silent?
    report["clear_subset"] = {}
    for name, rows in clear_rows.items():
        hs = [f["H_m"] for f in rows if isinstance(f.get("H_m"), (int, float))]
        report["clear_subset"][name] = {
            "frames": len(rows),
            "produced_height": len(hs),
            "produced_share": round(len(hs) / len(rows), 3) if rows else None,
            "H_median_m": round(float(np.median(hs)), 0) if hs else None,
            "accepted": sum(1 for f in rows if f.get("flag") == "ok")}
    if agree:
        a = np.array([x for x, _ in agree])
        b = np.array([y for _, y in agree])
        n = len(agree)
        po = float((a == b).mean())
        pa = float(a.mean())
        pb = float(b.mean())
        pe = pa * pb + (1 - pa) * (1 - pb)
        report["agreement"] = {"n": n, "observed": round(po, 3),
                               "kappa": round((po - pe) / (1 - pe), 3) if pe < 1 else None,
                               "image_clear_share": round(pa, 3),
                               "reference_clear_share": round(pb, 3),
                               "both_clear": int((a & b).sum()),
                               "image_clear_reference_not": int((a & ~b).sum()),
                               "reference_clear_image_not": int((~a & b).sum())}

    # ---------------------------------------------------------------- do the cells differ?
    from scipy.stats import mannwhitneyu, norm
    tests = {}
    names = [n for n in CELLS if report["cells"][n]["fitted"] >= 20]
    for i, na in enumerate(names):
        for nb in names[i + 1:]:
            ha = np.array([f["H_m"] for f, k in zip(frames, sel_by_cell[na])
                           if k and isinstance(f.get("H_m"), (int, float))], float)
            hb = np.array([f["H_m"] for f, k in zip(frames, sel_by_cell[nb])
                           if k and isinstance(f.get("H_m"), (int, float))], float)
            u = mannwhitneyu(ha, hb, alternative="two-sided")
            ea = np.array([abs(f["H_m"] - f["h_ref"]) for f, k in zip(frames, sel_by_cell[na])
                           if k and isinstance(f.get("h_ref"), (int, float))
                           and isinstance(f.get("H_m"), (int, float))], float)
            eb = np.array([abs(f["H_m"] - f["h_ref"]) for f, k in zip(frames, sel_by_cell[nb])
                           if k and isinstance(f.get("h_ref"), (int, float))
                           and isinstance(f.get("H_m"), (int, float))], float)
            ue = mannwhitneyu(ea, eb, alternative="two-sided") if len(ea) and len(eb) else None
            pa = report["cells"][na]["no_fit_share"]
            pb = report["cells"][nb]["no_fit_share"]
            n1, n2 = report["cells"][na]["frames"], report["cells"][nb]["frames"]
            pool = (pa * n1 + pb * n2) / (n1 + n2)
            se = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2)) if 0 < pool < 1 else 0.0
            z = (pa - pb) / se if se else float("nan")
            pz = float(2 * norm.sf(abs(z))) if se else float("nan")
            tests[f"{na}|{nb}"] = {
                "H_median_diff_m": round(float(np.median(ha) - np.median(hb)), 0),
                "p_height": float(f"{u.pvalue:.2e}"), "n": [len(ha), len(hb)],
                "abs_error_median_m": [round(float(np.median(ea)), 0) if len(ea) else None,
                                       round(float(np.median(eb)), 0) if len(eb) else None],
                "p_abs_error": float(f"{ue.pvalue:.2e}") if ue is not None else None,
                "no_fit_share_diff": round(pa - pb, 3), "p_no_fit": pz}
    report["tests"] = tests

    # ---------------------------------------------------------------- verdict
    applicable = []
    for name, v in report["cells"].items():
        ok = (v["no_fit_share"] is not None and v["no_fit_share"] <= APPLICABLE_REFUSAL
              and v["rel_error_median"] is not None and v["rel_error_median"] <= APPLICABLE_REL_ERROR
              and v["rho_vs_ref"] is not None and v["rho_vs_ref"] >= APPLICABLE_RHO)
        v["applicable"] = ok
        if ok:
            applicable.append(name)
    share = sum(report["cells"][n]["share_of_frames"] for n in applicable)
    report["verdict"] = {"applicable_cells": applicable,
                         "share_of_frames_applicable": round(share, 3),
                         "rule": report["declared"]["verdict_rule"]["applicable"]}
    # ---------------------------------------------------------------- feature map
    FIGS.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.0, 6.0), gridspec_kw={"width_ratios": [1.25, 1]})
    for name, colour in (("textured_changing", "#1f6feb"), ("textured_still", "#c1440e"),
                         ("flat_changing", "#2f9e44"), ("flat_still", "#8b95a1")):
        v = report["cells"][name]
        sel = sel_by_cell[name]
        ax.scatter(chg[sel], tex[sel], s=6, alpha=0.35, lw=0, color=colour,
                   label=f"{name}  n={v['frames']}  H={v['H_median_m']} m")
    ax.axvline(chg_med, color="#333", ls="--", lw=1.0)
    ax.axhline(tex_med, color="#333", ls="--", lw=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("change over 60 s, mean |B(t)-B(t-60)| inside the mask (grey levels)")
    ax.set_ylabel("texture, mean |grad| after sigma=6 px blur (grey levels/px)")
    ax.set_title("Camera 1 frames of the 23 days, split at the two declared medians")
    ax.legend(fontsize=8, loc="lower left")
    ax.text(chg_med, ax.get_ylim()[1], " median change", va="top", fontsize=8, color="#333")
    ax.text(ax.get_xlim()[0], tex_med, " median texture", va="bottom", fontsize=8, color="#333")

    names = list(CELLS)
    bx.bar(range(len(names)), [report["cells"][n]["rel_error_median"] or 0.0 for n in names],
           color="#1f6feb", alpha=0.85)
    for i, n in enumerate(names):
        v = report["cells"][n]
        bx.text(i, (v["rel_error_median"] or 0.0) + 0.01,
                f"{v['fitted']}/{v['frames']}", ha="center", fontsize=8)
    bx.set_xticks(range(len(names)))
    bx.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
    bx.set_ylabel("median relative error |H - ref| / ref")
    bx.set_title("Inside a cell: median error (label: fitted / frames)")
    bx.axhline(APPLICABLE_REL_ERROR, color="#c1440e", ls=":", lw=1.0)
    fig.tight_layout()
    fig.savefig(FIGS / "observability_feature_map.png", dpi=110)
    plt.close(fig)

    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(f"{OUT}: written")
    return 0


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("features", "analyse", "all"), default="analyse")
    ap.add_argument("--days", default=None, help="comma-separated day list (features stage)")
    args = ap.parse_args()
    if args.stage in ("features", "all"):
        days = (args.days.split(",") if args.days
                else sorted(json.loads(SERIES.read_text())["days"]))
        rc = stage_features(days)
        if rc:
            return rc
    if args.stage in ("analyse", "all"):
        return analyse()
    return 0


if __name__ == "__main__":
    sys.exit(main())

