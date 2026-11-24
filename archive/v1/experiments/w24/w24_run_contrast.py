# PURPOSE: Separate a discrete REGIME STEP in the disparity field from a slow TIME DRIFT without
#          the aliasing a 300 s bin induces when the regime run length is ~100 s.
#
#          WHY THE FIRST-DIFFERENCE CONTRAST IS PRIMARY. A monotonic (or any slow) time drift adds
#          the SAME sign to every regime transition, so it cancels exactly in
#          (J_LH - J_HL)/2; the regime effect cancels in (J_LH + J_HL)/2. The contrast therefore
#          needs no functional form for the drift, unlike a regression that assumes linearity.
#
#          WHY NOT THE CLEAR-SKY CONTROL. The 2025-05-22 field is the W11-B hallucination
#          (mean du +37.5 px against the cloudy day's ~13), so it cannot report the instrument's
#          state. The instrument is instead measured on the channel structurally blind to cloud
#          height — dv — through its LOW-ORDER spatial coefficients, which a rigid rig change must
#          move and scene noise will not.
#
#          The 17 LABELLED runs are the independent samples, not 372 frames and not 300 s bins.
# INPUTS: experiments/w4/matches_roma_20250523.npz, the DOL-2 log (regime labels only, G1).
# OUTPUTS: experiments/w24/w24_run_contrast.json, docs/report/w24_run_contrast.png.
# KEYWORDS: first_difference, contrast, de_aliasing, regime_step, time_drift, rigid_geometry,
#           dv_plane, bootstrap, sign_test, instrument_channel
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
OUT_JSON = os.path.join(HERE, "w24_run_contrast.json")
FIG = os.path.join(REPO, "docs", "report", "w24_run_contrast.png")

REGIME_LOW_MAX, REGIME_HIGH_MIN, REF_TOL_S = 2750.0, 3500.0, 120.0
CENTRE = 320.0
MIN_MATCHES = 100
N_BOOT = 10000
R2_INSTRUMENT = 0.3
ST = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


def ols(X, y):
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ c
    rss = float(((y - pred) ** 2).sum()); tss = float(((y - y.mean()) ** 2).sum())
    return c, float(1 - rss / tss) if tss > 0 else float("nan")


def main():
    d = np.load(DUMP, allow_pickle=True)
    series = [(x.time, x.h1) for x in C.parse_ceilometer_log(LOG) if x.h1 is not None]
    ts = np.array([t.timestamp() for t, _ in series])
    fr = []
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
        uc = a[:, 0] - CENTRE; vc = a[:, 1] - CENTRE
        ok = np.isfinite(du) & np.isfinite(dv) & np.isfinite(uc)
        du, dv, uc, vc = du[ok], dv[ok], uc[ok], vc[ok]
        if du.size < MIN_MATCHES:
            continue
        # per-frame intercept b and the dv plane (instrument channel)
        cb, _ = ols(np.column_stack([uc, np.ones_like(uc)]), du)
        cplane, r2p = ols(np.column_stack([uc, vc, np.ones_like(uc)]), dv)
        fr.append({"t": t, "ref": float(series[j][1]), "b": float(cb[1]),
                   "med_du": float(np.median(du)), "med_dv": float(np.median(dv)),
                   "c0": float(cplane[2]), "c1": float(cplane[0]), "c2": float(cplane[1]),
                   "dv_plane_r2": r2p})
    t0 = min(f["t"] for f in fr)
    for f in fr:
        f["th"] = (f["t"] - t0).total_seconds() / 3600.0
    lab = ["H" if f["ref"] > REGIME_HIGH_MIN else "L" if f["ref"] < REGIME_LOW_MAX else "."
           for f in fr]
    runs = []; cur = None
    for i, l in enumerate(lab):
        if l == ".":
            continue
        if cur and cur[0] == l:
            cur[2] = i
        else:
            if cur:
                runs.append(cur)
            cur = [l, i, i]
    if cur:
        runs.append(cur)
    print(f"frames {len(fr)}; labelled runs {len(runs)} "
          f"({sum(1 for r in runs if r[0]=='L')} low, {sum(1 for r in runs if r[0]=='H')} high)")

    def runmean(k):
        return np.array([np.mean([fr[i][k] for i in range(a, b + 1)]) for _, a, b in runs])
    bt = np.array([np.mean([fr[i]["th"] for i in range(a, b + 1)]) for _, a, b in runs])
    reg = np.array([1.0 if l == "H" else 0.0 for l, _, _ in runs])

    out = {"n_runs": len(runs), "n_frames": len(fr),
           "corr_time_regime": float(np.corrcoef(bt, reg)[0, 1]),
           "stats": {}, "instrument": {}}
    rng = np.random.default_rng(20261016)
    for key in ("b", "med_du", "med_dv"):
        y = runmean(key)
        pairs = [(i, 1.0 if reg[i] == 0 else 0.0) for i in range(len(y) - 1) if reg[i] != reg[i + 1]]
        dif = np.array([y[i + 1] - y[i] for i, _ in pairs])
        dirl = np.array([dirn for _, dirn in pairs])     # 1.0 = L->H, 0.0 = H->L
        jlh = float(dif[dirl == 1.0].mean()); jhl = float(dif[dirl == 0.0].mean())
        regest = (jlh - jhl) / 2.0; drift = (jlh + jhl) / 2.0
        boot = []
        idx = np.arange(len(dif))
        for _ in range(N_BOOT):
            s = rng.choice(idx, size=len(idx), replace=True)
            dl = dif[s][dirl[s] == 1.0]; dh = dif[s][dirl[s] == 0.0]
            if dl.size and dh.size:
                boot.append((dl.mean() - dh.mean()) / 2.0)
        lo, hi = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))) if boot else (np.nan, np.nan)
        # sign test: L->H positive and H->L negative
        k = int(np.sum((dif[dirl == 1.0] > 0)) + np.sum((dif[dirl == 0.0] < 0)))
        from math import comb
        n = len(dif)
        p = sum(comb(n, i) for i in range(k, n + 1)) / (2 ** n)
        unconditional = float(y[reg == 1].mean() - y[reg == 0].mean())
        coef, r2 = ols(np.column_stack([bt, reg, np.ones_like(bt)]), y)
        unc, r2u = ols(np.column_stack([reg, np.ones_like(reg)]), y)
        out["stats"][key] = {"J_LH": jlh, "J_HL": jhl, "regime_estimate": regest,
                             "drift_estimate": drift, "ci95": [lo, hi],
                             "sign_test_p": float(p), "n_pairs": int(n),
                             "unconditional_regime_diff": unconditional,
                             "step_fraction": float(regest / unconditional) if unconditional else float("nan"),
                             "run_ols_time_px_per_h": float(coef[0]), "run_ols_regime_px": float(coef[1]),
                             "run_ols_r2": r2}
        print(f"  {key:>6}: J_LH {jlh:+.3f} J_HL {jhl:+.3f} -> regime {regest:+.3f} "
              f"[{lo:+.3f},{hi:+.3f}] drift {drift:+.3f} | uncond {unconditional:+.3f} "
              f"step {100*regest/unconditional if unconditional else float('nan'):.0f}% | "
              f"run-OLS time {coef[0]:+.3f} px/h regime {coef[1]:+.3f} | sign p {p:.4f}")
    # instrument channel: dv plane coefficients vs time
    for key in ("c0", "c1", "c2"):
        y = runmean(key)
        coef, r2 = ols(np.column_stack([bt, np.ones_like(bt)]), y)
        out["instrument"][key] = {"time_slope": float(coef[0]), "r2": r2}
        print(f"  dv-plane {key}: time {coef[0]:+.5f} /h  R2 {r2:.3f}")
    active = [k for k, v in out["instrument"].items() if v["r2"] >= R2_INSTRUMENT]
    st_b = out["stats"]["b"]; st_d = out["stats"]["med_du"]
    step_ok = any(s["ci95"][0] > 0 and s["sign_test_p"] < 0.05 for s in (st_b, st_d))
    drift_dom = all(s["ci95"][0] <= 0 <= s["ci95"][1] for s in (st_b, st_d)) and \
        max(abs(s["run_ols_time_px_per_h"]) * (bt.max() - bt.min()) for s in (st_b, st_d)) >= 1.0
    verdict = ("REGIME STEP CONFIRMED (contrast CI excludes 0)" if step_ok else
               "DRIFT DOMINATES (contrast CI covers 0)" if drift_dom else "INCONCLUSIVE")
    verdict += (f"; instrument channel ACTIVE in {active}" if active
                else "; instrument channel quiet")
    print(f"\nstep fraction of the unconditional difference: b "
          f"{100*st_b['step_fraction']:.0f}%, median du {100*st_d['step_fraction']:.0f}%")
    print(f"VERDICT: {verdict}")
    out.update({"git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                      capture_output=True, text=True).stdout.strip(),
                "instrument_active": active, "verdict": verdict})
    out["runs"] = [{"regime": l, "start": a, "end": b, "t_mid": float(bt[k])}
                   for k, (l, a, b) in enumerate(runs)]
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, key, ylab in ((axes[0], "b", "run-mean intercept b (px)"),
                          (axes[1], "med_du", "run-mean median du (px)"),
                          (axes[2], "c0", "run-mean dv plane intercept c0 (px)")):
        y = runmean(key)
        for l, col in (("L", "#1f6feb"), ("H", "#c1440e")):
            m = np.array([rr[0] == l for rr in runs])
            ax.scatter(bt[m], y[m], color=col, s=30, label=f"{l} run")
        coef, r2 = ols(np.column_stack([bt, np.ones_like(bt)]), y)
        xs = np.linspace(bt.min(), bt.max(), 50)
        ax.plot(xs, coef[0] * xs + coef[1], "k--", lw=1, label=f"{coef[0]:+.2f} /h")
        ax.set_xlabel("hours after first frame"); ax.set_ylabel(ylab)
        ax.set_title(ylab, fontsize=9); ax.legend(fontsize=7)
    fig.suptitle("W24 — de-aliased regime step vs time drift (17 runs)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
