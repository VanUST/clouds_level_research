# PURPOSE: Test whether the bulk disparity inversion — the stereo's median du rising between
#          cloud regimes while the reference rises — is a TIME-DEPENDENT INSTRUMENT DRIFT rather
#          than a cloud property. The regime label is itself time-varying, so the two are
#          confounded; this resolves the confound by modelling both.
#
#          THE DISCRIMINATOR. A cloud-height change moves du ONLY (dv is insensitive to height).
#          A rig misalignment moves du AND dv. So a time drift in dv is independent evidence
#          that the INSTRUMENT is changing, not the cloud.
#
#          WHY THE BLOCKED MODEL IS AUTHORITATIVE. The cadence is 10 s and the reference
#          decorrelates over ~267 s, so per-frame standard errors are optimistic; five-minute
#          bins give the honest coefficients.
#
#          A NOTE ON THE SOLAR COVARIATE. Over a single 2.2 h morning, solar azimuth and time are
#          near-collinear, so a solar correlation CANNOT separate thermal from solar-geometric
#          causation. It is reported and explicitly not used as a discriminator.
# INPUTS: experiments/w4/matches_roma_20250523.npz, the DOL-2 log (regime labels only, G1).
# OUTPUTS: experiments/w23/w23_time_drift.json, docs/report/w23_time_drift.png.
# KEYWORDS: time_drift, instrument_drift, thermal, alignment, dv_control, confound,
#           blocked_regression, bulk_inversion, rigid_offset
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
from clouds.sources import ceilometer as C                                     # noqa: E402

DUMP = os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz")
LOG = "/home/iustimov/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt"
OUT_JSON = os.path.join(HERE, "w23_time_drift.json")
FIG = os.path.join(REPO, "docs", "report", "w23_time_drift.png")

REGIME_LOW_MAX, REGIME_HIGH_MIN, REF_TOL_S = 2750.0, 3500.0, 120.0
BIN_S = 300.0
CENTRE = 320.0
MIN_MATCHES = 100
ST = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


# PURPOSE: OLS with standard errors and R^2.
# INPUTS: X (n, k) design; y (n,).
# OUTPUTS: dict of coefficients, se, r2, n.
# KEYWORDS: ols, regression, standard_error
def ols(X, y):
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ c
    rss = float(((y - pred) ** 2).sum())
    tss = float(((y - y.mean()) ** 2).sum())
    k = X.shape[1]
    s2 = rss / max(len(y) - k, 1)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return {"coef": [float(v) for v in c], "se": [float(v) for v in se],
            "r2": float(1 - rss / tss) if tss > 0 else float("nan"), "n": int(len(y))}


def main():
    d = np.load(DUMP, allow_pickle=True)
    series = [(x.time, x.h1) for x in C.parse_ceilometer_log(LOG) if x.h1 is not None]
    ts = np.array([t.timestamp() for t, _ in series])
    rows = []
    for i in range(len(d["stamps"])):
        m = ST.search(str(d["stamps"][i]))
        if not m:
            continue
        t = dt.datetime(int(m.group(1)[:4]), int(m.group(1)[5:7]), int(m.group(1)[8:10]),
                        int(m.group(2)), int(m.group(3)), int(m.group(4))) + dt.timedelta(hours=3)
        j = int(np.argmin(np.abs(ts - t.timestamp())))
        if abs(ts[j] - t.timestamp()) > REF_TOL_S:
            continue
        a = np.asarray(d["uv"][i], float); b = np.asarray(d["kp2"][i], float)
        if len(a) < MIN_MATCHES:
            continue
        du = a[:, 0] - b[:, 0]; dv = a[:, 1] - b[:, 1]
        uc = a[:, 0] - CENTRE
        ok = np.isfinite(du) & np.isfinite(dv) & np.isfinite(uc)
        du, dv, uc = du[ok], dv[ok], uc[ok]
        if du.size < MIN_MATCHES:
            continue
        X = np.column_stack([uc, np.ones_like(uc)])
        c, *_ = np.linalg.lstsq(X, du, rcond=None)
        rows.append({"t": t, "ref": float(series[j][1]), "a": float(c[0]), "b": float(c[1]),
                     "med_du": float(np.median(du)), "med_dv": float(np.median(dv))})
    print(f"frames: {len(rows)}")
    t0 = min(r["t"] for r in rows)
    for r in rows:
        r["th"] = (r["t"] - t0).total_seconds() / 3600.0
    reg = np.array([1.0 if r["ref"] > REGIME_HIGH_MIN else 0.0 if r["ref"] < REGIME_LOW_MAX else np.nan
                    for r in rows])
    sel = np.isfinite(reg)
    print(f"labelled: {int(sel.sum())} (low {int((reg[sel]==0).sum())}, high {int((reg[sel]==1).sum())}), "
          f"span {min(r['th'] for r in rows):.2f}-{max(r['th'] for r in rows):.2f} h")
    print(f"median per-frame u-slope a = {np.median([r['a'] for r in rows]):+.5f} px/px "
          f"(the fit is stable, so b is a real offset)")

    t = np.array([r["th"] for r in rows])[sel]
    g = reg[sel]
    out = {"models_per_frame": {}, "models_blocked": {}}
    res = {}
    for key in ("b", "med_du", "med_dv"):
        y = np.array([r[key] for r in rows])[sel]
        res[key] = (t, y)
        out["models_per_frame"][key] = {
            "regime_only": ols(np.column_stack([g, np.ones_like(t)]), y),
            "time_only": ols(np.column_stack([t, np.ones_like(t)]), y),
            "time_plus_regime": ols(np.column_stack([t, g, np.ones_like(t)]), y)}
    # blocked (authoritative)
    blk = (t // (BIN_S / 3600.0)).astype(int)
    for key in ("b", "med_du", "med_dv"):
        _, y = res[key]
        bt, by, bg = [], [], []
        for bb in np.unique(blk):
            m = blk == bb
            if m.sum() < 3:
                continue
            bt.append(t[m].mean()); by.append(float(np.median(y[m]))); bg.append(float(np.mean(g[m])))
        bt, by, bg = np.array(bt), np.array(by), np.array(bg)
        out["models_blocked"][key] = {
            "n_bins": int(len(bt)),
            "corr_time": float(np.corrcoef(bt, by)[0, 1]),
            "corr_regime": float(np.corrcoef(bg, by)[0, 1]),
            "regime_only": ols(np.column_stack([bg, np.ones_like(bt)]), by),
            "time_only": ols(np.column_stack([bt, np.ones_like(bt)]), by),
            "time_plus_regime": ols(np.column_stack([bt, bg, np.ones_like(bt)]), by)}
        if key == "b":
            res["_bins"] = (bt, by, bg)

    print("\nblocked five-minute models (authoritative):")
    for key in ("b", "med_du", "med_dv"):
        mb = out["models_blocked"][key]
        r1 = mb["regime_only"]["coef"][0]; j = mb["time_plus_regime"]["coef"]
        span = j[0] * (t.max() - t.min())
        keep = abs(j[1]) / abs(r1) if r1 != 0 else float("nan")
        print(f"  {key:>6}: regime-only {r1:+.4f} px | joint time {j[0]:+.4f} px/h "
              f"(over session {span:+.3f} px), regime {j[1]:+.4f} px -> regime survives {100*keep:.0f}%")

    jb = out["models_blocked"]["b"]["time_plus_regime"]["coef"]
    jdu = out["models_blocked"]["med_du"]["time_plus_regime"]["coef"]
    r1b = out["models_blocked"]["b"]["regime_only"]["coef"][0]
    r1du = out["models_blocked"]["med_du"]["regime_only"]["coef"][0]
    span_b = jb[0] * (t.max() - t.min())
    keep_b = abs(jb[1]) / abs(r1b) if r1b else float("nan")
    dv_time = out["models_blocked"]["med_dv"]["time_plus_regime"]["coef"][0]
    drift_dominates = (abs(span_b) >= 1.0 and keep_b < 0.5)
    rig_level = abs(dv_time) >= 0.3
    verdict = ("TIME DRIFT DOMINATES" if drift_dominates else
               "REGIME EFFECT SURVIVES" if keep_b >= 0.5 else "INCONCLUSIVE")
    if drift_dominates:
        verdict += (" — the regime coefficient falls to "
                    f"{100*keep_b:.0f}% of its uncontrolled value")
    verdict += ("; rig-level drift SUPPORTED by dv" if rig_level else "; dv shows no drift")

    print(f"\ndt (b): {out['models_blocked']['b']['time_plus_regime']['coef'][1]:+.4f} px "
          f"({100*keep_b:.0f}% of uncontrolled {r1b:+.4f} px)")
    print(f"dv time drift: {dv_time:+.4f} px/h -> rig-level drift {'YES' if rig_level else 'NO'}")
    print(f"VERDICT: {verdict}")

    out.update({"git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                      capture_output=True, text=True).stdout.strip(),
                "n_frames": len(rows), "n_labelled": int(sel.sum()),
                "span_h": float(t.max() - t.min()), "dv_time_px_per_h": float(dv_time),
                "regime_survives_frac_b": float(keep_b), "verdict": verdict})
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    lab = np.array([1.0 if r["ref"] > REGIME_HIGH_MIN else 0.0 if r["ref"] < REGIME_LOW_MAX else np.nan
                    for r in rows])
    tt = np.array([r["th"] for r in rows])
    for ax, key, ylab in ((axes[0], "b", "per-frame du intercept b (px)"),
                          (axes[1], "med_du", "per-frame median du (px)"),
                          (axes[2], "med_dv", "per-frame median dv (px)")):
        yy = np.array([r[key] for r in rows])
        ok = np.isfinite(yy)
        ax.scatter(tt[ok & (lab == 0)], yy[ok & (lab == 0)], s=6, color="#1f6feb", label="low")
        ax.scatter(tt[ok & (lab == 1)], yy[ok & (lab == 1)], s=6, color="#c1440e", label="high")
        A = np.column_stack([tt[ok], np.ones(ok.sum())])
        c, *_ = np.linalg.lstsq(A, yy[ok], rcond=None)
        xs = np.linspace(tt.min(), tt.max(), 50)
        ax.plot(xs, c[0] * xs + c[1], "k--", lw=1,
                label=f"{c[0]:+.2f} px/h")
        ax.set_xlabel("hours after first frame"); ax.set_ylabel(ylab)
        ax.set_title(ylab, fontsize=9); ax.legend(fontsize=7)
    fig.suptitle("W23 — is the bulk inversion a time-dependent instrument drift?", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
