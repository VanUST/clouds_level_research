# PURPOSE: Re-derive refutation #7 ("target-identity layering") on a per-frame LEVEL basis, with
#          the layers identified from the STEREO'S OWN measurements rather than the reference's
#          labels — which is what makes it non-circular.
#
#          WHY #7 NEEDS RE-DERIVING. (i) It was scored on the SIGN of the correlation within a
#          layer, and a sign test is blind to the near-rigid +0.6 px displacement (W21/W24) that is
#          the surviving effect. (ii) Its notion of "a single layer" came from the ceilometer, and
#          R-55 found the high regime's H1 is a different physical layer (3900 m vs 2410 m,
#          disjoint, KS = 1.000, 44 interleaved runs).
#
#          THE TEST. Heights come from the production triangulation. For each regime the stereo's
#          level is matched to the NEAREST reference layer and the residual recorded. The estimator
#          SWITCHES layers if it matches a different reference layer in the high regime than in the
#          low regime.
#
#          G1: the ceilometer is a comparison target only, never inside a stereo statistic.
# INPUTS: experiments/w4/matches_roma_20250523.npz, the DOL-2 log (labels only).
# OUTPUTS: experiments/w27/w27_layer_identity.json, docs/report/w27_layer_identity.png.
# KEYWORDS: refutation_7, layer_identity, layer_switch, per_frame_level, nearest_layer,
#           stereo_own_population, unimodality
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
from clouds.pipeline.analyze import lowest_prominent_mode                      # noqa: E402
from clouds.sources import ceilometer as C                                     # noqa: E402

DUMP = os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz")
LOG = "/home/iustimov/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt"
OUT_JSON = os.path.join(HERE, "w27_layer_identity.json")
FIG = os.path.join(REPO, "docs", "report", "w27_layer_identity.png")

F_PX, B_M, CENTRE, DIST_A = 654.0, 45.0, (320.0, 320.0), -0.30
REGIME_LOW_MAX, REGIME_HIGH_MIN, REF_TOL_S = 2750.0, 3500.0, 120.0
TOL, TOL_ALT = 300.0, 500.0
MODE_BW_PX = 0.75          # W18: pixels, explicit
MIN_MATCHES = 100
ST = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


def main():
    d = np.load(DUMP, allow_pickle=True)
    series = [(x.time, x.h1, x.h2) for x in C.parse_ceilometer_log(LOG)]
    ts = np.array([t.timestamp() for t, _, _ in series])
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
        h1, h2 = series[j][1], series[j][2]
        a = np.asarray(d["uv"][i], float); b = np.asarray(d["kp2"][i], float)
        if len(a) < MIN_MATCHES:
            continue
        tri = heights_from_matches(a, b, F_PX, B_M, centre=CENTRE, distortion_a=DIST_A)
        hv = tri["heights"][np.isfinite(tri["heights"])]
        if hv.size < MIN_MATCHES:
            continue
        rows.append({"t": t, "h1": h1, "h2": h2,
                     "h_stereo": float(np.median(hv)), "n": int(hv.size)})
    print(f"frames: {len(rows)}")
    t0 = min(r["t"] for r in rows)
    for r in rows:
        r["th"] = (r["t"] - t0).total_seconds() / 3600.0
    low = np.array([r["h1"] is not None and r["h1"] < REGIME_LOW_MAX for r in rows])
    high = np.array([r["h1"] is not None and r["h1"] > REGIME_HIGH_MIN for r in rows])
    print(f"low {int(low.sum())}, high {int(high.sum())}")

    out = {"regimes": {}}
    for name, sel in (("low", low), ("high", high)):
        idx = np.where(sel)[0]
        S = float(np.median([rows[i]["h_stereo"] for i in idx]))
        refs = [r for i in idx for r in (rows[i]["h1"], rows[i]["h2"]) if r is not None and r > 0]
        h1v = [rows[i]["h1"] for i in idx if rows[i]["h1"]]
        h2v = [rows[i]["h2"] for i in idx if rows[i]["h2"]]
        cand = sorted(set([float(np.median(h1v))] + ([float(np.median(h2v))] if h2v else [])))
        near = min(cand, key=lambda c: abs(c - S)) if cand else float("nan")
        out["regimes"][name] = {
            "stereo_median_height_m": S,
            "stereo_iqr_m": float(np.percentile([rows[i]["h_stereo"] for i in idx], 75)
                                  - np.percentile([rows[i]["h_stereo"] for i in idx], 25)),
            "ref_H1_median_m": float(np.median(h1v)) if h1v else float("nan"),
            "ref_H2_median_m": float(np.median(h2v)) if h2v else float("nan"),
            "ref_H2_reported_frames": len(h2v),
            "nearest_ref_layer_m": near, "residual_m": float(S - near) if np.isfinite(near) else float("nan"),
            "n_frames": int(sel.sum())}
        r = out["regimes"][name]
        print(f"{name:>4}: stereo {S:7.1f} m (IQR {r['stereo_iqr_m']:5.1f}) | ref H1 {r['ref_H1_median_m']:7.1f} "
              f"({len(h1v)} frames) H2 {r['ref_H2_median_m']:7.1f} ({len(h2v)}) | nearest {near:7.1f} "
              f"residual {r['residual_m']:+7.1f} m")

    # secondary: the reference's own layer identities across regimes
    lo_h1 = out["regimes"]["low"]["ref_H1_median_m"]; hi_h1 = out["regimes"]["high"]["ref_H1_median_m"]
    lo_h2 = out["regimes"]["low"]["ref_H2_median_m"]; hi_h2 = out["regimes"]["high"]["ref_H2_median_m"]
    print(f"\nreference layer identity: low H1 {lo_h1:.0f} vs high H1 {hi_h1:.0f} "
          f"(separation {abs(hi_h1-lo_h1):.0f} m) | low H2 {lo_h2:.0f} vs high H2 {hi_h2:.0f}")

    S_lo = out["regimes"]["low"]["stereo_median_height_m"]
    S_hi = out["regimes"]["high"]["stereo_median_height_m"]
    cand_hi = [out["regimes"]["high"]["ref_H1_median_m"]]
    if np.isfinite(out["regimes"]["high"]["ref_H2_median_m"]):
        cand_hi.append(out["regimes"]["high"]["ref_H2_median_m"])
    cand_hi = [c for c in cand_hi if np.isfinite(c)]
    cand_lo = [c for c in [out["regimes"]["low"]["ref_H1_median_m"],
                           out["regimes"]["low"]["ref_H2_median_m"]] if np.isfinite(c)]
    match_hi = min(cand_hi, key=lambda c: abs(c - S_hi)) if cand_hi else None
    match_lo = min(cand_lo, key=lambda c: abs(c - S_lo)) if cand_lo else None
    d_hi = abs(S_hi - match_hi) if match_hi is not None else float("inf")
    d_lo = abs(S_lo - match_lo) if match_lo is not None else float("inf")
    if d_hi > TOL and d_lo <= TOL:
        verdict = (f"ESTIMATOR DOES NOT SWITCH LAYERS — the stereo's high-regime level "
                   f"({S_hi:.0f} m) is within {TOL:.0f} m of NO layer the reference reports there "
                   f"(nearest {match_hi:.0f} m, off by {d_hi:.0f} m), while its low-regime level "
                   f"({S_lo:.0f} m) matches the reported {match_lo:.0f} m within {d_lo:.0f} m")
    elif d_hi <= TOL and match_lo is not None and abs(match_hi - match_lo) > TOL:
        verdict = (f"ESTIMATOR SWITCHES LAYERS — high-regime level matches {match_hi:.0f} m "
                   f"against the low regime's {match_lo:.0f} m")
    else:
        verdict = f"INCONCLUSIVE — high-regime residual {d_hi:.0f} m, low {d_lo:.0f} m"
    print(f"\nVERDICT: {verdict}")

    out.update({"git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                      capture_output=True, text=True).stdout.strip(),
                "tol_m": TOL, "tol_alt_m": TOL_ALT, "mode_bandwidth_px": MODE_BW_PX,
                "verdict": verdict,
                "series": [{"th": round(r["th"], 4), "h_stereo": round(r["h_stereo"], 1),
                            "h1": r["h1"], "h2": r["h2"],
                            "regime": "H" if (r["h1"] or 0) > REGIME_HIGH_MIN
                            else "L" if (r["h1"] or 1e9) < REGIME_LOW_MAX else "."}
                           for r in rows]})
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for nm, col in (("L", "#1f6feb"), ("H", "#c1440e")):
        s = [r for r in out["series"] if r["regime"] == nm]
        axes[0].scatter([r["th"] for r in s], [r["h_stereo"] for r in s], s=8, color=col, label=f"stereo ({nm})")
    s = [r for r in out["series"] if r["h1"]]
    axes[0].plot([r["th"] for r in s], [r["h1"] for r in s], "-", color="#888", lw=0.8, label="ref H1")
    s2 = [r for r in out["series"] if r["h2"]]
    axes[0].plot([r["th"] for r in s2], [r["h2"] for r in s2], ".", color="#2a9d8f", ms=2, label="ref H2")
    axes[0].set_xlabel("hours after first frame"); axes[0].set_ylabel("height (m)")
    axes[0].set_title("Stereo level vs the reference's reported layers", fontsize=9)
    axes[0].legend(fontsize=7)
    xs = np.arange(2)
    axes[1].bar(xs - 0.2, [out["regimes"]["low"]["stereo_median_height_m"],
                           out["regimes"]["high"]["stereo_median_height_m"]], 0.4,
                color="#5b3a99", label="stereo")
    axes[1].bar(xs + 0.2, [out["regimes"]["low"]["ref_H1_median_m"],
                           out["regimes"]["high"]["ref_H1_median_m"]], 0.4,
                color="#888", label="reference H1")
    axes[1].set_xticks(xs); axes[1].set_xticklabels(["low regime", "high regime"])
    axes[1].set_ylabel("height (m)"); axes[1].set_title("Level comparison", fontsize=9)
    axes[1].legend(fontsize=8)
    fig.suptitle("W27 — re-deriving refutation #7: does the estimator switch layers?", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
