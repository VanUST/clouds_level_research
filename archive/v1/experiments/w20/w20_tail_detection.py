# PURPOSE: Test whether the extreme right tail of the disparity distribution — the top 1 % of
#          du matches, which R-63 showed drives the surviving skewness collapse — is
#          IDENTIFIABLE from matcher-internal signals alone, without using du.
#
#          WHY DETECTION AND NOT REMOVAL. Removing the top 1 % of du reduces the skewness by
#          construction (W19 measured it: winsorised skew -2.300 -> -2.670), so a "filter kill
#          test" keyed on du is circular. The non-circular question is whether the tail can be
#          found from the matcher's own outputs — the difference between a descriptive finding
#          and a correction that can run in production, where du is not a selector (G13).
#
#          UNITS, CORRECTED BEFORE RUNNING. `triangulate` returns the closest-approach distance
#          in METRES, which scales with range; the tail sits at ~500 m, so its raw residual is
#          small by construction. The residual score is therefore NORMALISED:
#          angular = residual / range, reported in pixels as f * residual / range.
#
#          THRESHOLDS. All fixed in experiments/w20/PREREGISTRATION.md. `conf < 0.05` is NOT
#          used as a boundary: 62 % of matches fall below it (the shipped config's
#          interior-discarding defect), so it cannot select a 1 % tail.
# INPUTS: experiments/w4/matches_roma_20250523.npz, the DOL-2 log (regime labels only, G1).
# OUTPUTS: experiments/w20/w20_tail_detection.json, docs/report/w20_tail_detection.png.
# KEYWORDS: extreme_tail, matcher_mismatch, detection, recall, lift, angular_residual,
#           normalised_residual, count_matched_null, production_deployable
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from clouds.geometry.triangulation import heights_from_matches                 # noqa: E402
from clouds.sources import ceilometer as C                                     # noqa: E402

DUMP = os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz")
LOG = "/home/iustimov/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt"
OUT_JSON = os.path.join(HERE, "w20_tail_detection.json")
FIG = os.path.join(REPO, "docs", "report", "w20_tail_detection.png")

F_PX, B_M, CENTRE, DIST_A = 654.0, 45.0, (320.0, 320.0), -0.30
REGIME_LOW_MAX, REGIME_HIGH_MIN, REF_TOL_S = 2750.0, 3500.0, 120.0
TAIL_PCT = 1.0
BUDGETS = (1.0, 5.0)
N_NULL = 200
MIN_MATCHES = 100
LABELS = ("s_conf", "s_dv", "s_ray", "s_comb")
ST = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


# PURPOSE: Moment skewness of a 1-D sample.
# INPUTS: x (1-D).
# OUTPUTS: float; NaN for degenerate input.
# KEYWORDS: skewness, moments
def skew_of(x):
    if x.size < 3:
        return float("nan")
    s = x.std()
    if s <= 0:
        return float("nan")
    return float((((x - x.mean()) / s) ** 3).mean())


# PURPOSE: The matcher-internal score for one label and one frame. `du` is NEVER used here.
# INPUTS: label (str); r (frame dict with conf, dv, ang_px).
# OUTPUTS: (N,) score; higher = more suspicious.
# KEYWORDS: score, matcher_internal
def score_of(label, r):
    if label == "s_conf":
        return -r["conf"]
    if label == "s_dv":
        return r["dv"]
    if label == "s_ray":
        return np.nan_to_num(r["ang_px"], nan=-1.0)
    if label == "s_comb":
        n = r["du"].size
        parts = []
        for v in (-r["conf"], r["dv"], np.nan_to_num(r["ang_px"], nan=-1.0)):
            parts.append(np.argsort(np.argsort(v)) / max(n - 1, 1))
        return np.mean(parts, axis=0)
    raise ValueError(label)


# PURPOSE: Rank-based selection of the top `pct` by a score, scored against a target mask.
# INPUTS: score, target (bool), pct (float).
# OUTPUTS: (recall, precision, lift); NaNs when the target is empty.
# KEYWORDS: detection, recall, precision, lift
def detect(score, target, pct):
    n = score.size
    k = max(1, int(round(n * pct / 100.0)))
    if target.sum() == 0 or k == 0:
        return float("nan"), float("nan"), float("nan")
    idx = np.argpartition(-score, k - 1)[:k]
    sel = np.zeros(n, bool); sel[idx] = True
    hit = int((sel & target).sum())
    return (float(hit / target.sum()), float(hit / k), float((hit / target.sum()) / (pct / 100.0)))


def main():
    d = np.load(DUMP, allow_pickle=True)
    stamps, uv, kp2, conf = list(d["stamps"]), list(d["uv"]), list(d["kp2"]), list(d["conf"])
    series = [(x.time, x.h1) for x in C.parse_ceilometer_log(LOG) if x.h1 is not None]
    ts = np.array([t.timestamp() for t, _ in series])

    rows = []
    for i in range(len(stamps)):
        m = ST.search(str(stamps[i]))
        if not m:
            continue
        t = dt.datetime(int(m.group(1)[:4]), int(m.group(1)[5:7]), int(m.group(1)[8:10]),
                        int(m.group(2)), int(m.group(3)), int(m.group(4))) + dt.timedelta(hours=3)
        j = int(np.argmin(np.abs(ts - t.timestamp())))
        if abs(ts[j] - t.timestamp()) > REF_TOL_S:
            continue
        a = np.asarray(uv[i], float); b = np.asarray(kp2[i], float); c = np.asarray(conf[i], float)
        if len(a) < MIN_MATCHES or len(b) != len(a):
            continue
        du = a[:, 0] - b[:, 0]
        ok = np.isfinite(du) & np.isfinite(a[:, 1]) & np.isfinite(b[:, 1])
        a, b, du = a[ok], b[ok], du[ok]
        c = c[ok] if len(c) == len(ok) else np.ones(du.size)
        if du.size < MIN_MATCHES:
            continue
        tri = heights_from_matches(a, b, F_PX, B_M, centre=CENTRE, distortion_a=DIST_A)
        with np.errstate(divide="ignore", invalid="ignore"):
            ang_px = F_PX * np.where(tri["ranges"] > 0, tri["residual"] / np.maximum(tri["ranges"], 1e-9), np.nan)
        rows.append({"ref": float(series[j][1]), "du": du, "dv": np.abs(a[:, 1] - b[:, 1]),
                     "conf": c, "ang_px": ang_px})
    print(f"frames prepared: {len(rows)}")
    low = np.array([r["ref"] < REGIME_LOW_MAX for r in rows])
    high = np.array([r["ref"] > REGIME_HIGH_MIN for r in rows])

    # --- 1. separation test -------------------------------------------------------------
    sep = {}
    for name, sel in (("low", low), ("high", high)):
        tv = {k: [] for k in ("conf", "dv", "ang_px")}
        bv = {k: [] for k in ("conf", "dv", "ang_px")}
        for fi in np.where(sel)[0]:
            r = rows[fi]
            t = r["du"] >= np.percentile(r["du"], 100 - TAIL_PCT)
            for k in ("conf", "dv", "ang_px"):
                v = r[k]
                if not np.isfinite(v).any():
                    continue
                vt = v[t & np.isfinite(v)]; vb = v[~t & np.isfinite(v)]
                tv[k].append(float(np.median(vt)) if vt.size else np.nan)
                bv[k].append(float(np.median(vb)) if vb.size else np.nan)
        sep[name] = {k: {"tail": float(np.nanmedian(tv[k])), "body": float(np.nanmedian(bv[k]))}
                     for k in tv}
    print("\nseparation (median, tail vs body):")
    for name in ("low", "high"):
        for k in ("conf", "dv", "ang_px"):
            s = sep[name][k]
            print(f"  {name:>4} {k:>7}: tail {s['tail']:.4f}  body {s['body']:.4f}")

    # --- 2. detection -------------------------------------------------------------------
    det = {}
    for label in LABELS:
        det[label] = {}
        for name, sel in (("low", low), ("high", high)):
            acc = {f"{b:g}%": {"recall": [], "precision": [], "lift": []} for b in BUDGETS}
            for fi in np.where(sel)[0]:
                r = rows[fi]
                target = r["du"] >= np.percentile(r["du"], 100 - TAIL_PCT)
                sc = score_of(label, r)
                m = np.isfinite(sc)
                if m.sum() < MIN_MATCHES:
                    continue
                for b in BUDGETS:
                    rr, pp, ll = detect(sc[m], target[m], b)
                    acc[f"{b:g}%"]["recall"].append(rr)
                    acc[f"{b:g}%"]["precision"].append(pp)
                    acc[f"{b:g}%"]["lift"].append(ll)
            det[label][name] = {k: {m2: float(np.nanmedian(v2)) for m2, v2 in v.items()}
                                for k, v in acc.items()}
    print("\ndetection at the pre-registered criterion (1 % budget, both regimes):")
    verdicts = {}
    for label in LABELS:
        lo, hi = det[label]["low"]["1%"], det[label]["high"]["1%"]
        ok = (lo["recall"] >= 0.5 and hi["recall"] >= 0.5 and lo["lift"] >= 3 and hi["lift"] >= 3)
        verdicts[label] = bool(ok)
        print(f"  {label:>7}: low recall {lo['recall']:.2f}/lift {lo['lift']:.1f} | "
              f"high recall {hi['recall']:.2f}/lift {hi['lift']:.1f} -> {'DETECTABLE' if ok else 'no'}")
    winner = next((l for l in LABELS if verdicts[l]), None)
    verdict = ("MATCHER-DETECTABLE" if winner else
               "NOT MATCHER-DETECTABLE — the tail cannot be identified without du")

    # --- 3. deployable filter (conditional) with a count-matched null -------------------
    filt = {"applied": bool(winner)}
    if winner:
        rng = np.random.default_rng(20261016)
        filt["winner"] = winner
        for name, sel in (("low", low), ("high", high)):
            sk_f, med_f, ks, null_lo, null_hi = [], [], [], [], []
            for fi in np.where(sel)[0]:
                r = rows[fi]; n = r["du"].size
                k = max(1, int(round(n * TAIL_PCT / 100.0)))
                sc = score_of(winner, r)
                m = np.isfinite(sc)
                if m.sum() < MIN_MATCHES:
                    continue
                idx = np.argpartition(-np.where(m, sc, -np.inf), k - 1)[:k]
                keep = np.ones(n, bool); keep[idx] = False
                sk_f.append(skew_of(r["du"][keep])); med_f.append(float(np.median(r["du"][keep])))
                ks.append(k)
                draws = np.array([skew_of(r["du"][rng.permutation(n)[k:]]) for _ in range(N_NULL)])
                null_lo.append(float(np.percentile(draws, 2.5)))
                null_hi.append(float(np.percentile(draws, 97.5)))
            filt[name] = {"median_kept": int(np.median(ks)),
                          "skew_filtered": float(np.nanmedian(sk_f)),
                          "median_du_filtered": float(np.nanmedian(med_f)),
                          "null_band": [float(np.nanmedian(null_lo)), float(np.nanmedian(null_hi))]}
        # control: removal defined BY du (circular; reported, not scored)
        ctrl = {}
        for name, sel in (("low", low), ("high", high)):
            sk = [skew_of(np.clip(rows[fi]["du"], None, np.percentile(rows[fi]["du"], 99)))
                  for fi in np.where(sel)[0]]
            ctrl[name] = {"skew_winsorised_p99": float(np.nanmedian(sk))}
        filt["control_du_defined"] = ctrl

    # unfiltered reference
    unf = {}
    for name, sel in (("low", low), ("high", high)):
        unf[name] = {"skew": float(np.nanmedian([skew_of(rows[fi]["du"]) for fi in np.where(sel)[0]])),
                     "median_du": float(np.nanmedian([np.median(rows[fi]["du"]) for fi in np.where(sel)[0]]))}

    print("\nunfiltered:", {k: (round(v["skew"], 3), round(v["median_du"], 2)) for k, v in unf.items()})
    if winner:
        print("filtered  :", {k: (round(filt[k]["skew_filtered"], 3), round(filt[k]["median_du_filtered"], 2))
                              for k in ("low", "high")})
        print("null bands:", {k: [round(x, 3) for x in filt[k]["null_band"]] for k in ("low", "high")})
        print("control (du-defined winsorised p99):", {k: round(v["skew_winsorised_p99"], 3)
                                                       for k, v in filt["control_du_defined"].items()})

    out = {"git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
           "n_frames": len(rows), "n_low": int(low.sum()), "n_high": int(high.sum()),
           "tail_pct": TAIL_PCT, "budgets_pct": list(BUDGETS),
           "geometry": {"f_px": F_PX, "baseline_m": B_M, "centre": CENTRE, "distortion_a": DIST_A},
           "separation": sep, "detection": det, "winner": winner,
           "criterion": {"recall": 0.5, "lift": 3.0},
           "verdict": verdict, "unfiltered": unf, "deployable_filter": filt}
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    # --- figure -------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(len(LABELS))
    for j, key in enumerate(("recall", "lift")):
        axes[j].bar(x - 0.2, [det[l]["low"]["1%"][key] for l in LABELS], 0.4, color="#1f6feb", label="low")
        axes[j].bar(x + 0.2, [det[l]["high"]["1%"][key] for l in LABELS], 0.4, color="#c1440e", label="high")
        axes[j].set_xticks(x); axes[j].set_xticklabels(LABELS, fontsize=8, rotation=20)
        axes[j].set_title(f"{key} at 1 % budget", fontsize=9); axes[j].legend(fontsize=8)
    axes[0].axhline(0.5, color="k", ls="--", lw=1)
    axes[1].axhline(3.0, color="k", ls="--", lw=1)
    kk = ["conf", "dv", "ang_px"]
    axes[2].bar(np.arange(3) - 0.2, [sep["low"][k]["tail"] for k in kk], 0.4, color="#1f6feb", label="low tail")
    axes[2].bar(np.arange(3) + 0.2, [sep["high"][k]["tail"] for k in kk], 0.4, color="#c1440e", label="high tail")
    axes[2].set_xticks(np.arange(3)); axes[2].set_xticklabels(kk, fontsize=8)
    axes[2].set_title("tail metrics (separation test)", fontsize=9); axes[2].legend(fontsize=8)
    fig.suptitle("W20 — is the extreme tail detectable from matcher-internal signals?", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nVERDICT: {verdict}\nwrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
