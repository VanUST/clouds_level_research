#!/usr/bin/env python
# PURPOSE: Package C of W34 — the real advection-fusion pilot. The DOL-2 supplies the
#          absolute cloud height; the image motion supplies the wind; the two are combined
#          into a space-time reference H_adv(x,t) and compared with the stereo disparity
#          field. This is a lidar-anchored product, not a standalone stereo height.
#
#          WHY THE METRIC IS TWO-WAY (Addendum A2). A per-cell temporal mean leaves the
#          global temporal inversion in the correlation: when the lidar is high, the whole
#          disparity field is high, so every cell shares a positive mode. The spatial
#          advection signal is a perturbation on that mode. The metric therefore removes
#          BOTH the cell mean and the 300 s bin mean (two-way fixed effects) and correlates
#          the residuals. The within-bin spatial correlation is reported as a consistency
#          check. Both advection time signs and a 90-degree rotated-wind control are run;
#          the physically correct sign is the one with the upstream-time formula, and the
#          rotated control must be near zero.
#
# INPUTS: experiments/w28/matches_roma_full_20250523.npz, the DOL-2 log,
#         experiments/temporal_alignment/q2_cloud_motion.json, the W34 pre-registration.
# OUTPUTS: w34c_advection.json, W34C_RESULT.md (by hand), docs/report/w34c_advection.png,
#          a provenance run directory.
# KEYWORDS: W34C, advection, DOL-2, image motion, two-way fixed effects, block bootstrap,
#           level inversion, fusion, null result
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))

from clouds.provenance import start_run, file_sha256                     # noqa: E402
from clouds.sources import ceilometer as C                                # noqa: E402

DUMP = os.path.join(REPO, "experiments", "w28", "matches_roma_full_20250523.npz")
LOG = os.path.join("/home/iustimov/clouds_data", "Звенигород", "scilometer",
                   "Zve_Sci_250523.txt")
Q2 = os.path.join(REPO, "experiments", "temporal_alignment", "q2_cloud_motion.json")
CFG = os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml")
OUT = os.path.join(HERE, "w34c_advection.json")
FIG = os.path.join(REPO, "docs", "report", "w34c_advection.png")
ST = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")
OFFSET_S = 3 * 3600.0
F_PX, B_M = 654.0, 45.0
BIN_S = 300.0
CELL = 20.0
GRID = 32
CENTRE = 320.0
MIN_CELL = 20
MAX_PER_FRAME = 4000
BOOT = 200


def parse_stamp(s):
    s = str(s)
    if "T" in s and ":" in s.split("T", 1)[1]:
        return dt.datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")
    m = ST.search(s)
    if not m:
        return None
    return dt.datetime(int(m.group(1)[:4]), int(m.group(1)[5:7]),
                       int(m.group(1)[8:10]), int(m.group(2)), int(m.group(3)),
                       int(m.group(4)))


def load_lidar(path):
    rows = C.parse_ceilometer_log(path)
    rows = sorted((x.time.timestamp() - OFFSET_S, float(x.h1))
                  for x in rows if x.h1 is not None)
    return np.array([t for t, _ in rows]), np.array([h for _, h in rows])


def load_motion(path):
    pairs = json.load(open(path))["pairs"]
    out = []
    for p in pairs:
        t = parse_stamp(p["t"]).timestamp()
        out.append((t, float(p["dx"]), float(p["dy"]), float(p["dt_s"])))
    out.sort()
    return out, np.array([x[0] for x in out])


def nearest_motion(t, motion, ts, tol=10.0):
    j = np.searchsorted(ts, t)
    cand = [x for x in (j - 1, j) if 0 <= x < len(ts)]
    if not cand:
        return None
    jj = min(cand, key=lambda k: abs(ts[k] - t))
    return motion[jj] if abs(ts[jj] - t) <= tol else None


def h1_at(t, lt, lh, tol=20.0):
    j = np.searchsorted(lt, t)
    cand = [x for x in (j - 1, j) if 0 <= x < len(lt)]
    if not cand:
        return float("nan")
    jj = min(cand, key=lambda k: abs(lt[k] - t))
    return float(lh[jj]) if abs(lt[jj] - t) <= tol else float("nan")


def collect(t0, t1, stamps, uv, kp2, motion, mts, lt, lh,
            rotate=False, sign=1.0):
    """Return cell-bin medians for one window and one advection variant.

    The cell-bin median is the median of the per-match du values in a 20 px cell and a
    300 s bin, and the median of the corresponding H_adv values. Matches with no H_adv
    are dropped and counted. The advection time is t0_adv = t - sign*(x-xL).u/|u|^2*dt.
    """
    t0 = float(t0.timestamp()) if hasattr(t0, "timestamp") else float(t0)
    t1 = float(t1.timestamp()) if hasattr(t1, "timestamp") else float(t1)
    cells = {}
    n_match = 0
    n_valid = 0
    for i, s in enumerate(stamps):
        t = parse_stamp(s).timestamp()
        if not (t0 <= t < t1):
            continue
        a = np.asarray(uv[i], float)
        b = np.asarray(kp2[i], float)
        if len(a) < 100:
            continue
        du = a[:, 0] - b[:, 0]
        ok = np.isfinite(du)
        if ok.sum() < 100:
            continue
        a = a[ok]
        du = du[ok]
        n_match += len(du)
        if len(du) > MAX_PER_FRAME:
            rng = np.random.default_rng(i)
            j = rng.choice(len(du), MAX_PER_FRAME, replace=False)
            a = a[j]
            du = du[j]
        mv = nearest_motion(t, motion, mts)
        if mv is None:
            continue
        _, dx, dy, dts = mv
        if rotate:
            dx, dy = -dy, dx
        ux = a[:, 0] - CENTRE
        vy = a[:, 1] - CENTRE
        den = dx * dx + dy * dy
        if den < 1e-6:
            continue
        tt = t - sign * (ux * dx + vy * dy) / den * dts
        hv = np.interp(tt, lt, lh, left=np.nan, right=np.nan)
        good = np.isfinite(hv)
        if good.sum() < 100:
            continue
        a = a[good]
        du = du[good]
        hv = hv[good]
        n_valid += len(du)
        ci = (np.clip((a[:, 1] // CELL).astype(int), 0, GRID - 1) * GRID
              + np.clip((a[:, 0] // CELL).astype(int), 0, GRID - 1))
        bk = int(t // BIN_S)
        for c, h, d in zip(ci, hv, du):
            cells.setdefault((int(c), bk), []).append((float(h), float(d)))
    rows = []
    for (c, bk), v in cells.items():
        if len(v) < MIN_CELL:
            continue
        arr = np.array(v)
        rows.append((c, bk, float(np.median(arr[:, 0])), float(np.median(arr[:, 1])),
                     int(len(v))))
    return rows, n_match, n_valid


def two_way(rows):
    c = np.array([r[0] for r in rows], int)
    bk = np.array([r[1] for r in rows], int)
    h = np.array([r[2] for r in rows], float)
    du = np.array([r[3] for r in rows], float)
    if len(rows) < 30:
        return None

    def resid(val):
        _, ci = np.unique(c, return_inverse=True)
        _, bi = np.unique(bk, return_inverse=True)
        cm = np.bincount(ci, weights=val) / np.maximum(np.bincount(ci), 1)
        bm = np.bincount(bi, weights=val) / np.maximum(np.bincount(bi), 1)
        return val - cm[ci] - bm[bi] + val.mean()

    rh = resid(h)
    rd = resid(du)
    rho = float(spearmanr(rh, rd)[0])
    within = []
    for b in np.unique(bk):
        m = bk == b
        if m.sum() < 20 or np.std(rh[m]) == 0 or np.std(rd[m]) == 0:
            continue
        within.append(float(spearmanr(rh[m], rd[m])[0]))
    return {"n_cellbins": int(len(rows)), "n_cells": int(len(np.unique(c))),
            "n_bins": int(len(np.unique(bk))), "rho": rho,
            "within_bin_rho": float(np.nanmean(within)) if within else float("nan"),
            "n_within": len(within)}


def block_bootstrap(rows, n_boot=BOOT, seed=0):
    if len(rows) < 30:
        return None
    c = np.array([r[0] for r in rows], int)
    bk = np.array([r[1] for r in rows], int)
    h = np.array([r[2] for r in rows], float)
    du = np.array([r[3] for r in rows], float)
    blocks = np.unique(bk // 2)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(blocks, len(blocks), replace=True)
        idx = np.concatenate([np.where(bk // 2 == b)[0] for b in pick])
        cc, bb, hh, dd = c[idx], bk[idx], h[idx], du[idx]
        if len(np.unique(cc)) < 5 or len(np.unique(bb)) < 3:
            continue

        def resid(val):
            _, ci = np.unique(cc, return_inverse=True)
            _, bi = np.unique(bb, return_inverse=True)
            cm = np.bincount(ci, weights=val) / np.maximum(np.bincount(ci), 1)
            bm = np.bincount(bi, weights=val) / np.maximum(np.bincount(bi), 1)
            return val - cm[ci] - bm[bi] + val.mean()

        rh, rd = resid(hh), resid(dd)
        if np.std(rh) == 0 or np.std(rd) == 0:
            continue
        draws.append(float(spearmanr(rh, rd)[0]))
    if not draws:
        return None
    return {"lo": float(np.percentile(draws, 2.5)),
            "hi": float(np.percentile(draws, 97.5)),
            "median": float(np.median(draws)), "n": len(draws)}


def point_baseline(t0, t1, stamps, uv, kp2, lt, lh):
    t0 = float(t0.timestamp()) if hasattr(t0, "timestamp") else float(t0)
    t1 = float(t1.timestamp()) if hasattr(t1, "timestamp") else float(t1)
    bins = {}
    for i, s in enumerate(stamps):
        t = parse_stamp(s).timestamp()
        if not (t0 <= t < t1):
            continue
        a = np.asarray(uv[i], float)
        b = np.asarray(kp2[i], float)
        du = a[:, 0] - b[:, 0]
        du = du[np.isfinite(du)]
        if len(du) < 100:
            continue
        r = h1_at(t, lt, lh)
        if np.isfinite(r):
            bins.setdefault(int(t // BIN_S), []).append((float(np.median(du)), r))
    rows = [(float(np.median([x[0] for x in v])),
             float(np.median([x[1] for x in v])))
            for v in bins.values() if len(v) >= 3]
    if len(rows) < 5:
        return None
    return {"n_bins": len(rows),
            "rho": float(spearmanr([r[0] for r in rows], [r[1] for r in rows])[0])}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump", default=DUMP)
    ap.add_argument("--log", default=LOG)
    ap.add_argument("--q2", default=Q2)
    ap.add_argument("--boot", type=int, default=BOOT)
    args = ap.parse_args()
    run = start_run(HERE, "w34c-advection", "w34c_advection.py", sys.argv, REPO)
    run.add_input("match_dump", args.dump)
    run.add_input("ceilometer", args.log)
    run.add_input("motion", args.q2)

    lt, lh = load_lidar(args.log)
    motion, mts = load_motion(args.q2)
    d = np.load(args.dump, allow_pickle=True)
    stamps = list(d["stamps"])
    uv = list(d["uv"])
    kp2 = list(d["kp2"])
    print(f"dump {len(stamps)} frames, lidar {len(lt)} slots, motion {len(motion)} pairs")

    windows = {
        "09-11": (dt.datetime(2025, 5, 23, 9), dt.datetime(2025, 5, 23, 11)),
        "11-13": (dt.datetime(2025, 5, 23, 11), dt.datetime(2025, 5, 23, 13)),
        "13-14": (dt.datetime(2025, 5, 23, 13), dt.datetime(2025, 5, 23, 14)),
        "09-14": (dt.datetime(2025, 5, 23, 9), dt.datetime(2025, 5, 23, 14)),
    }
    out = {"round": "W34C", "question": ("does advecting the DOL-2 with the image wind "
                                        "produce a space-time reference the stereo follows?"),
           "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
           "preregistration": "experiments/w34/PREREGISTRATION.md (package C + A2)",
           "method": {"metric": "two-way fixed-effects residual (cell + 300 s bin)",
                      "control": "rotated wind (dx,dy)->(-dy,dx)",
                      "bootstrap": f"{args.boot} block draws over contiguous 10-min blocks",
                      "cell_px": CELL, "bin_s": BIN_S, "min_cell": MIN_CELL,
                      "max_matches_per_frame": MAX_PER_FRAME},
           "windows": {}}
    for lab, (t0, t1) in windows.items():
        print(f"\n=== {lab}")
        base = point_baseline(t0, t1, stamps, uv, kp2, lt, lh)
        variants = {}
        for tag, rotate, sign in (("physical", False, 1.0),
                                   ("anti", False, -1.0),
                                   ("rotated", True, 1.0),
                                   ("rotated_anti", True, -1.0)):
            rows, n_match, n_valid = collect(t0, t1, stamps, uv, kp2, motion, mts,
                                             lt, lh, rotate=rotate, sign=sign)
            met = two_way(rows)
            if met is None:
                variants[tag] = {"error": "too few cell-bins", "n_rows": len(rows)}
                continue
            met["ci95"] = block_bootstrap(rows, n_boot=args.boot, seed=0)
            met["n_match"] = int(n_match)
            met["n_valid"] = int(n_valid)
            met["valid_fraction"] = float(n_valid / max(n_match, 1))
            variants[tag] = met
            print(f"  {tag:>14s}: rho {met['rho']:+.3f} "
                  f"CI [{met['ci95']['lo']:+.3f},{met['ci95']['hi']:+.3f}] "
                  f"within {met['within_bin_rho']:+.3f} n {met['n_cellbins']}")
        phys = variants.get("physical", {})
        rot = variants.get("rotated", {})
        gate = {
            "real_rho": phys.get("rho"),
            "real_ci95": phys.get("ci95"),
            "rotated_rho": rot.get("rho"),
            "rotated_ci95": rot.get("ci95"),
            "negative": bool(phys.get("rho") is not None and phys["rho"] < 0),
            "ci_excludes_zero": bool(phys.get("ci95") and phys["ci95"]["hi"] < 0),
            "beats_control_by_0p05": bool(
                phys.get("rho") is not None and rot.get("rho") is not None
                and abs(phys["rho"]) > abs(rot["rho"]) + 0.05),
        }
        gate["pass"] = bool(gate["negative"] and gate["ci_excludes_zero"]
                            and gate["beats_control_by_0p05"])
        gate["verdict"] = ("PASS" if gate["pass"] else
                           "NULL: the physical advection does not produce the negative "
                           "spatial correlation; the positive/rotated-control comparison "
                           "is in the JSON")
        out["windows"][lab] = {"point_baseline": base, "variants": variants,
                               "gate": gate}
        print(f"  point baseline: {base}")
        print(f"  GATE: {gate['verdict']}")

    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labs = list(out["windows"])
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    x = np.arange(len(labs))
    for i, (tag, color, label) in enumerate((("physical", "#1f6feb", "physical wind"),
                                             ("rotated", "#c1440e", "rotated control"))):
        vals, los, his = [], [], []
        for lab in labs:
            v = out["windows"][lab]["variants"].get(tag, {})
            vals.append(v.get("rho", np.nan))
            ci = v.get("ci95") or {}
            los.append(ci.get("lo", np.nan))
            his.append(ci.get("hi", np.nan))
        ax.bar(x + (i - 0.5) * 0.35, vals, 0.35, color=color, label=label,
               yerr=[np.array(vals) - np.array(los), np.array(his) - np.array(vals)],
               capsize=3)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_ylabel("two-way spatial correlation")
    ax.set_title("W34C — advected DOL-2 vs stereo disparity (negative is the predicted sign)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"wrote {FIG}")
    run.record("results", windows={k: v["gate"] for k, v in out["windows"].items()})
    run.close("ok")


if __name__ == "__main__":
    main()
