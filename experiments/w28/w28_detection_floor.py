# PURPOSE: Pivot 3 — re-run the detection-floor test of paper section 11 on the extended
#          08:00-16:00 UTC window, to ask whether any statistic of the per-match disparity
#          field carries the reference's variation once n_eff exceeds the 18.0 the shipped
#          2.22 h window supports.
#
#          The construction is W10's, unchanged (experiments/w10/w10_signal.py), so the only
#          differences are the window and the stride. Three arms are reported: the full 8 h,
#          the 09:00-14:00 subset (comparable with the paper and with the 63dbc1 run), and the
#          subset of stamps the shipped 386-frame dump covers (the stride-selection check).
#
#          SIGN RULE, fixed in the pre-registration: the statistics are on DISPARITY and the
#          reference is a HEIGHT, so the physically correct sign of corr(location statistic,
#          reference) is NEGATIVE. W10's own median correlation is +0.542 - the inversion.
#
#          G1: the ceilometer is a comparison target only; no statistic consults it.
# INPUTS: experiments/w28/matches_roma_full_20250523.npz, the shipped W4 dump (stamps only),
#         the DOL-2 log.
# OUTPUTS: experiments/w28/w28_detection_floor.json, docs/report/w28_detection_floor.png.
# KEYWORDS: W28, pivot3, detection_floor, n_eff, extended_window, bonferroni, inversion,
#           selection_stability, time_detrend
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys

import numpy as np
from scipy.stats import spearmanr, skew, kurtosis, t as tdist

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from clouds.pipeline.analyze import lowest_prominent_mode                   # noqa: E402
from clouds.sources import ceilometer as C                                   # noqa: E402
from clouds.validation import assert_bin_reference                           # noqa: E402
sys.path.insert(0, os.path.join(REPO, "experiments", "w1"))
from sun_reference import AZIMUTH_OFFSET, sun_position                       # noqa: E402

LOG = "/home/iustimov/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt"
OUT_JSON = os.path.join(HERE, "w28_detection_floor.json")
FIG = os.path.join(REPO, "docs", "report", "w28_detection_floor.png")
FULL = os.path.join(HERE, "matches_roma_full_20250523.npz")
W4 = os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz")
BIN_S = 300.0
MIN_MATCHES = 100
MODE_BW_PX = 0.75          # R-62: the shipped default is 25.0 in a metre-named parameter
MODE_SUB = 20000
OFFSET_S = 3 * 3600.0
F_PX, DIST_A = 654.0, -0.30   # production geometry, for the Sun-in-crop diagnostic only
LOCATION = ("mean", "median", "p10", "p25", "p75", "p90")
ST = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


def p10(v):
    return float(np.percentile(v, 10))


def parse_stamp(s):
    m = ST.search(str(s))
    if not m:
        return None
    return dt.datetime(int(m.group(1)[:4]), int(m.group(1)[5:7]), int(m.group(1)[8:10]),
                       int(m.group(2)), int(m.group(3)), int(m.group(4)))


def stats_of(du):
    m, _ = lowest_prominent_mode(du[:MODE_SUB], bandwidth_m=MODE_BW_PX)
    return {
        "mean": float(np.mean(du)), "median": float(np.median(du)),
        "mode": np.nan if m is None else float(m),
        "p10": float(np.percentile(du, 10)), "p25": float(np.percentile(du, 25)),
        "p75": float(np.percentile(du, 75)), "p90": float(np.percentile(du, 90)),
        "std": float(np.std(du)), "skew": float(skew(du)), "kurtosis": float(kurtosis(du)),
        "iqr_span_ratio": float((np.percentile(du, 75) - np.percentile(du, 25))
                                / max(np.percentile(du, 95) - np.percentile(du, 5), 1e-9)),
    }


def neff(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 4 or np.std(x) == 0:
        return 1.0
    r1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    r1 = max(min(r1, 0.999), -0.999)
    return max(1.0, len(x) * (1 - r1) / (1 + r1))


def critical_rho(n_eff, alpha=0.05):
    df = max(n_eff - 2.0, 1.0)
    tc = float(tdist.ppf(1 - alpha / 2, df))
    return tc / np.sqrt(tc ** 2 + df)


def neff_for(rho, power=0.80, alpha=0.05):
    # Fisher-z approximation, inverted; rho=0.37, power 0.8 -> ~60 (the paper's number)
    z = np.arctanh(rho); zc = float(tdist.ppf(1 - alpha / 2, 1e6)); zb = 0.8416
    return (zc + zb) ** 2 / z ** 2 + 3


def run_arm(label, stamps, uv, kp2, series_h1, series_p10, ts_h1, ts_p10):
    bins = {}
    for i, s in enumerate(stamps):
        t = parse_stamp(s)
        if t is None:
            continue
        a = np.asarray(uv[i], float); b = np.asarray(kp2[i], float)
        if len(a) < MIN_MATCHES:
            continue
        du = a[:, 0] - b[:, 0]
        du = du[np.isfinite(du)]
        if len(du) < MIN_MATCHES:
            continue
        bins.setdefault(int(t.timestamp() // BIN_S), []).append(du)
    rows = []
    for key in sorted(bins):
        du = np.concatenate(bins[key])
        if len(du) < MIN_MATCHES:
            continue
        t = dt.datetime.fromtimestamp(key * BIN_S)
        t0, t1 = t.timestamp(), t.timestamp() + BIN_S
        v1 = [h for tt, h in series_h1 if t0 <= tt < t1]
        v10 = [h for tt, h in series_p10 if t0 <= tt < t1]
        if len(v1) < 3:
            continue
        r_med = float(np.median(v1))
        assert_bin_reference((t0, t1), ts_h1, [h for _, h in series_h1], r_med, agg=np.median, min_n=3)
        s = stats_of(du); s.update(t=t, ref=r_med, ref_p10=float(np.median(v10)) if len(v10) >= 3 else np.nan)
        if len(v10) >= 3:
            assert_bin_reference((t0, t1), ts_p10, [h for _, h in series_h1], s["ref_p10"],
                                 agg=np.median, min_n=3)
        rows.append(s)
    if not rows:
        return None
    ref = np.array([r["ref"] for r in rows], float)
    tt = np.array([r["t"].timestamp() for r in rows], float)
    out = {"label": label, "n_bins": len(rows), "n_eff_ref": float(neff(ref)),
           "first": rows[0]["t"].strftime("%H:%M"), "last": rows[-1]["t"].strftime("%H:%M"),
           "statistics": {}}
    names = [k for k in rows[0] if k not in ("t", "ref", "ref_p10")]
    n_tests = 2 * len(names)
    alpha = 0.05 / n_tests
    for nm in names:
        v = np.array([r[nm] for r in rows], float)
        m = np.isfinite(v) & np.isfinite(ref)
        if m.sum() < 5 or np.std(v[m]) == 0:
            continue
        rho, p = spearmanr(v[m], ref[m])
        d1, d2 = np.diff(v[m]), np.diff(ref[m])
        rd, pd = (spearmanr(d1, d2) if len(d1) > 3 and np.std(d1) > 0 else (np.nan, np.nan))
        # ADDENDUM A2: report BOTH the nominal p (over the bins) and the p at the EFFECTIVE
        # sample size. The project's own rule is that n_eff, not the nominal length, governs a
        # significance claim; extending the window can raise N while the reference becomes
        # more autocorrelated, so the two can move in opposite directions. The verdict uses
        # the n_eff-adjusted p, which is the conservative one.
        n_eff_v = float(neff(v[m]))
        df = max(n_eff_v - 2.0, 1.0)
        rr = min(abs(float(rho)), 0.999999)
        tstat = rr * np.sqrt(df / max(1.0 - rr * rr, 1e-12))
        p_neff = float(2.0 * (1.0 - tdist.cdf(tstat, df)))
        rc = min(abs(float(rd)), 0.999999) if np.isfinite(rd) else None
        p_d_neff = (float(2.0 * (1.0 - tdist.cdf(rc * np.sqrt(df / max(1.0 - rc * rc, 1e-12)), df)))
                    if rc is not None else float("nan"))
        out["statistics"][nm] = {"level_rho": float(rho), "level_p": float(p),
                                 "level_p_neff": p_neff,
                                 "dynamics_rho": float(rd), "dynamics_p": float(pd),
                                 "dynamics_p_neff": p_d_neff,
                                 "n_eff": n_eff_v}
    out["alpha_bonferroni"] = alpha
    return out, rows, ref, tt


def read_dump(path):
    d = np.load(path, allow_pickle=True)
    return list(d["stamps"]), list(d["uv"]), list(d["kp2"])


def sun_in_crop_diagnostic():
    """Where is the Sun relative to the 640x640 analysis crop, hour by hour?

    The proposal recommends masking a 50 px disk around the Sun's ephemeris position to
    remove its aureole from the analysis. That is only meaningful if the Sun is inside the
    crop. This computes its position through the ephemeris, the fisheye mapping and the
    shipped affine, and reports the distance to the crop centre; the crop has a 320 px
    half-width, so a distance below 320 px means the mask would matter.
    """
    from clouds.config import load_config
    cfg = load_config(os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml"))
    M = np.array(cfg.calibration_record.matrix_2x3)
    rows = []
    for hh in range(8, 17):
        for mm in (0, 30):
            t = dt.datetime(2025, 5, 23, hh, mm, 0)
            zen, az = sun_position(t)
            ia = np.radians((az - AZIMUTH_OFFSET) % 360.0)
            th = np.radians(zen); tt = th
            for _ in range(30):
                tt -= (tt * (1.0 + DIST_A * tt * tt) - th) / (1.0 + 3.0 * DIST_A * tt * tt)
            r = F_PX * tt
            p = M @ np.array([960.0 + r * np.cos(ia), 960.0 + r * np.sin(ia), 1.0])
            cu, cv = p[0] - 640.0, p[1] - 640.0
            rows.append({"utc": f"{hh:02d}:{mm:02d}", "zenith_deg": float(zen),
                         "crop_xy": [float(cu), float(cv)],
                         "dist_to_crop_centre_px": float(np.hypot(cu - 320.0, cv - 320.0)),
                         "inside_crop": bool(0 <= cu < 640 and 0 <= cv < 640)})
    return {"rows": rows, "any_inside_crop": bool(any(x["inside_crop"] for x in rows)),
            "min_dist_px": float(min(x["dist_to_crop_centre_px"] for x in rows)),
            "half_width_px": 320.0, "mask_radius_px": 50.0}


def main():
    full = sys.argv[1] if len(sys.argv) > 1 else FULL
    if not os.path.exists(full):
        raise SystemExit(f"extended dump not present yet: {full}")
    stamps, uv, kp2 = read_dump(full)
    print(f"full dump: {len(stamps)} frames, {stamps[0]} .. {stamps[-1]}")
    series_all = C.parse_ceilometer_log(LOG)
    series_h1 = [(x.time.timestamp() - OFFSET_S, x.h1) for x in series_all if x.h1 is not None]
    ts_h1 = np.array([t for t, _ in series_h1])

    arms = {"full 08:00-16:00": (stamps, uv, kp2)}
    sel = [i for i, s in enumerate(stamps)
           if dt.time(9, 0) <= parse_stamp(s).time() < dt.time(14, 0)]
    arms["declared 09:00-14:00"] = ( [stamps[i] for i in sel], [uv[i] for i in sel], [kp2[i] for i in sel])
    w4_stamps = set(str(s) for s in np.load(W4, allow_pickle=True)["stamps"])
    sel2 = [i for i, s in enumerate(stamps) if str(s) in w4_stamps]
    arms["shipped 386 stamps"] = ([stamps[i] for i in sel2], [uv[i] for i in sel2], [kp2[i] for i in sel2])
    print(f"arms: " + ", ".join(f"{k}={len(v[0])} frames" for k, v in arms.items()))

    result = {"dump": os.path.basename(full), "bin_s": BIN_S, "mode_bandwidth_px": MODE_BW_PX,
              "git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                    capture_output=True, text=True).stdout.strip(), "arms": {}}
    result["sun_diagnostic"] = sun_in_crop_diagnostic()
    print(f"Sun-in-crop diagnostic: any_inside={result['sun_diagnostic']['any_inside_crop']}, "
          f"min distance {result['sun_diagnostic']['min_dist_px']:.0f} px "
          f"(crop half-width 320 px)")
    for label, (st, uu, kk) in arms.items():
        if not st:
            continue
        r = run_arm(label, st, uu, kk, series_h1, series_h1, ts_h1, ts_h1)
        if r is None:
            continue
        res, rows, ref, tt = r
        n_rho = critical_rho(res["n_eff_ref"])
        res["critical_abs_rho_p05"] = float(n_rho)
        res["n_eff_for_rho037_power80"] = float(neff_for(0.37))
        res["hours"] = (rows[-1]["t"] - rows[0]["t"]).total_seconds() / 3600.0
        # detrend check for any nominal hit
        res["time_detrended"] = {}
        for nm, stt in res["statistics"].items():
            if stt.get("level_p_neff", stt["level_p"]) < res["alpha_bonferroni"]:
                v = np.array([row[nm] for row in rows], float)
                m = np.isfinite(v) & np.isfinite(ref)
                coeff_v = np.polyfit(tt[m], v[m], 1); coeff_r = np.polyfit(tt[m], ref[m], 1)
                rv = v[m] - np.polyval(coeff_v, tt[m]); rr = ref[m] - np.polyval(coeff_r, tt[m])
                rho_d, p_d = spearmanr(rv, rr)
                res["time_detrended"][nm] = {"rho_detrended": float(rho_d), "p_detrended": float(p_d)}
        # verdict per the pre-registration
        hits = {nm: s for nm, s in res["statistics"].items()
                if abs(s["level_rho"]) > n_rho
                and s.get("level_p_neff", s["level_p"]) < res["alpha_bonferroni"]}
        corr = {nm: s for nm, s in hits.items() if nm in LOCATION and s["level_rho"] < 0}
        inv = {nm: s for nm, s in hits.items() if nm in LOCATION and s["level_rho"] > 0}
        if corr:
            res["verdict"] = (f"DETECTION (correct sign) in {list(corr)}, "
                              f"n_eff-adjusted")
        elif inv:
            res["verdict"] = (f"INVERSION CONFIRMED AT HIGHER POWER in {list(inv)}, "
                              f"n_eff-adjusted p below the Bonferroni threshold")
        else:
            res["verdict"] = (f"STILL BELOW THE FLOOR: no statistic reaches |rho|>{n_rho:.3f} "
                              f"at p<{res['alpha_bonferroni']:.5f}")
        print(f"\n[{label}] {res['n_bins']} bins, {res['hours']:.2f} h, n_eff {res['n_eff_ref']:.1f}, "
              f"|rho|crit {n_rho:.3f}, Bonferroni {res['alpha_bonferroni']:.5f}")
        print(f"{'statistic':>16} {'level':>9} {'p':>9} {'p_eff':>9} {'dyn':>9} {'p':>9}")
        for nm, s in res["statistics"].items():
            print(f"{nm:>16} {s['level_rho']:>+9.3f} {s['level_p']:>9.4f} "
                  f"{s.get('level_p_neff', float('nan')):>9.4f} "
                  f"{s['dynamics_rho']:>+9.3f} {s['dynamics_p']:>9.4f}")
        print(f"  VERDICT: {res['verdict']}")
        result["arms"][label] = res

    json.dump(result, open(OUT_JSON, "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = list(result["arms"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for lab in labels:
        names = list(result["arms"][lab]["statistics"])
        x = np.arange(len(names))
        axes[0].plot(x, [result["arms"][lab]["statistics"][n]["level_rho"] for n in names],
                     "o-", ms=3, label=lab)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(np.arange(len(names))); axes[0].set_xticklabels(names, fontsize=7, rotation=60)
    axes[0].set_ylabel("Spearman rho (disparity vs ref height)"); axes[0].legend(fontsize=6)
    axes[0].set_title("Level correlation by arm", fontsize=9)
    axes[1].bar(np.arange(len(labels)), [result["arms"][l]["n_eff_ref"] for l in labels], color="#1f6feb")
    axes[1].axhline(60.3, color="#c1440e", ls=":", label="n_eff needed for rho=0.37")
    axes[1].set_xticks(np.arange(len(labels))); axes[1].set_xticklabels(labels, fontsize=7, rotation=20)
    axes[1].set_ylabel("n_eff"); axes[1].legend(fontsize=7); axes[1].set_title("Effective sample size", fontsize=9)
    n_rhos = [critical_rho(result["arms"][l]["n_eff_ref"]) for l in labels]
    axes[2].bar(np.arange(len(labels)), n_rhos, color="#5b3a99")
    for i, r_ in enumerate(n_rhos):
        axes[2].text(i, r_ + 0.01, f"{r_:.2f}", ha="center", fontsize=8)
    axes[2].set_xticks(np.arange(len(labels))); axes[2].set_xticklabels(labels, fontsize=7, rotation=20)
    axes[2].set_ylabel("critical |rho| at p=0.05"); axes[2].set_title("Detection threshold", fontsize=9)
    fig.suptitle("W28 - Pivot 3: the detection floor at the extended window", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
