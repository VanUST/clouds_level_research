# PURPOSE: Pivot 2 — (A) does restricting the matched population to the zenith streamline
#          (the sky that advects over the ceilometer) track the reference better than the
#          whole field, and (B) does a lower-envelope reference (p10 / minimum) agree with
#          the stereo's level where the 300 s median does not?
#
#          WHY THE TWO ARMS ARE SEPARATE. R-55/R-71 already measured that the reference's
#          "rise" is a layer-identity switch and the stereo's high-regime level is 1774 m
#          below anything the reference reports. What is NOT tested is whether the
#          disagreement is the point-sensor's sampling (the supervisor's gap-shoot-through
#          mechanism) or a genuine disagreement between the instruments. The lower-envelope
#          arm decides that; the corridor arm asks a different question (colocation) and is
#          tested on its own.
#
#          G1: the ceilometer is a comparison target only. No corridor width, motion
#          direction or statistic consults it before the estimate exists.
# INPUTS: an .npz raw-match dump (W28 full, or the shipped W4 dump), the DOL-2 log.
# OUTPUTS: experiments/w29/w29_corridor_envelope.json, docs/report/w29_corridor_envelope.png.
# KEYWORDS: pivot2, zenith_streamline, corridor, lower_envelope, p10_reference,
#           gap_shoot_through, colocation, n_eff
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys

import cv2
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from clouds.geometry.imaging import center_crop, rotation_about                 # noqa: E402
from clouds.geometry.triangulation import heights_from_matches                 # noqa: E402
from clouds.sources import ceilometer as C                                     # noqa: E402
from clouds.validation import assert_bin_reference                             # noqa: E402

LOG = "/home/iustimov/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt"
IMAGES = "/home/iustimov/clouds_data/images"
OUT_JSON = os.path.join(HERE, "w29_corridor_envelope.json")
FIG = os.path.join(REPO, "docs", "report", "w29_corridor_envelope.png")
FULL_DUMP = os.path.join(REPO, "experiments", "w28", "matches_roma_full_20250523.npz")
W4_DUMP = os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz")

F_PX, B_M, CENTRE, DIST_A = 654.0, 45.0, (320.0, 320.0), -0.30
BIN_S = 300.0
MIN_MATCHES = 100
WIDTHS = (10.0, 20.0, 40.0)
NMOT = 60
REGIME_HIGH_M = 3500.0
REGIME_LOW_M = 2750.0
STEREO_LOW_M = 3000.0
ST = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


def p10(v):
    return float(np.percentile(v, 10))


def parse_stamp(s):
    m = ST.search(str(s))
    if not m:
        return None
    return dt.datetime(int(m.group(1)[:4]), int(m.group(1)[5:7]), int(m.group(1)[8:10]),
                       int(m.group(2)), int(m.group(3)), int(m.group(4)))


def neff(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 4 or np.std(x) == 0:
        return 1.0
    r1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    r1 = max(min(r1, 0.999), -0.999)
    return max(1.0, len(x) * (1 - r1) / (1 + r1))


def measure_direction(cfg, names):
    """Phase-correlate consecutive rectified camera-1 crops; circular median direction."""
    from clouds.config import load_config  # noqa: F401
    M = np.array(cfg.calibration_record.matrix_2x3)
    crop = cfg.camera.target_size[0]
    orig = cfg.camera.original_size
    idx = np.linspace(0, len(names) - 2, NMOT).astype(int)
    ang, mag = [], []
    for i in idx:
        n1, n2 = names[i], names[i + 1]
        i1 = cv2.imread(os.path.join(IMAGES, n1 + "devID1.jpg"))
        i2 = cv2.imread(os.path.join(IMAGES, n2 + "devID1.jpg"))
        if i1 is None or i2 is None:
            continue
        g1 = cv2.cvtColor(center_crop(cv2.warpAffine(i1, M, dsize=orig), crop, crop), cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(center_crop(cv2.warpAffine(i2, M, dsize=orig), crop, crop), cv2.COLOR_BGR2GRAY)
        g1 = g1.astype(np.float32); g2 = g2.astype(np.float32)
        win = cv2.createHanningWindow((crop, crop), cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(g1, g2, win)
        if resp < 0.05 or not np.isfinite(dx):
            continue
        ang.append(np.degrees(np.arctan2(dy, dx)) % 180.0)
        mag.append(float(np.hypot(dx, dy)))
    ang = np.array(ang); mag = np.array(mag)
    if len(ang) == 0:
        return {"n": 0}
    # CIRCULAR median over directions modulo 180: the candidate minimising the summed
    # angular distance. A plain median is biased by the 180-degree wrap; the complex mean
    # is biased by the outliers the phase correlation produces on featureless frames.
    def circ_dist(a, b):
        d = np.abs(a - b) % 180.0
        return np.minimum(d, 180.0 - d)
    cand = np.unique(np.round(ang, 1))
    th = float(cand[int(np.argmin([circ_dist(cand, c).sum() for c in cand]))])
    return {"n": int(len(ang)), "direction_deg": th,
            "angle_deg_median": float(np.median(ang)), "shift_px_median": float(np.median(mag)),
            "shift_px_p10": float(np.percentile(mag, 10)), "shift_px_p90": float(np.percentile(mag, 90)),
            "angles_deg": [round(float(a), 2) for a in ang]}


def corridor_mask(uv, theta_deg, width):
    th = np.radians(theta_deg)
    u = np.cos(th); v = np.sin(th)
    px = uv[:, 0] - CENTRE[0]; py = uv[:, 1] - CENTRE[1]
    return np.abs(-px * v + py * u) <= width


def ref_arms(t0, t1, series_h1, series_lowest, ts_h1, ts_low):
    """Every reference arm for one bin, each through the provenance guard."""
    h1 = [h for tt, h in series_h1 if t0 <= tt < t1]
    low = [h for tt, h in series_lowest if t0 <= tt < t1]
    out = {}
    if len(h1) >= 3:
        for nm, agg, s in (("median_h1", np.median, h1), ("p10_h1", p10, h1), ("min_h1", np.min, h1)):
            val = float(agg(s))
            assert_bin_reference((t0, t1), ts_h1, [h for _, h in series_h1], val, agg=agg, min_n=3)
            out[nm] = val
    if len(low) >= 3:
        for nm, agg, s in (("median_lowest", np.median, low), ("p10_lowest", p10, low)):
            val = float(agg(s))
            assert_bin_reference((t0, t1), ts_low, [h for _, h in series_lowest], val, agg=agg, min_n=3)
            out[nm] = val
    return out


def main():
    dump = sys.argv[1] if len(sys.argv) > 1 else (FULL_DUMP if os.path.exists(FULL_DUMP) else W4_DUMP)
    from clouds.config import load_config
    cfg = load_config(os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml"))
    d = np.load(dump, allow_pickle=True)
    _uv, _kp2, _stamps = list(d["uv"]), list(d["kp2"]), list(d["stamps"])
    print(f"dump {os.path.basename(dump)}: {len(_stamps)} frames")

    series = [(x.time, x.h1, x.h2) for x in C.parse_ceilometer_log(LOG)]
    # CLOCK: image stamps are UTC and the DOL-2 log is MSK (the +3 h offset is established
    # twice in the record). Both are naive datetimes, so the offset must be applied
    # explicitly or every bin looks up an empty reference window three hours away.
    OFFSET_S = 3 * 3600.0
    series_h1 = [(t.timestamp() - OFFSET_S, h1) for t, h1, _ in series if h1 is not None]
    series_lowest = [(t.timestamp() - OFFSET_S, min([x for x in (h1, h2) if x is not None]))
                     for t, h1, h2 in series if h1 is not None or h2 is not None]
    ts_h1 = np.array([t for t, _ in series_h1])
    ts_low = np.array([t for t, _ in series_lowest])

    names = [str(s) for s in _stamps if parse_stamp(s) is not None]
    mot = measure_direction(cfg, names)
    print(f"motion: {mot}")
    if "direction_deg" not in mot:
        raise SystemExit("motion measurement failed; refusing to place a corridor without a direction")
    theta = mot["direction_deg"]
    # CONTROL: q2 (experiments/temporal_alignment/q2_cloud_motion.py) measured the cloud
    # direction at 213.3 deg in the RAW devID1 frame. The match dump's uv live in the
    # affine-rectified frame, whose linear part is a rotation of ~89.92 deg, so the two are
    # comparable only after that rotation. A disagreement here would mean the corridor is
    # placed in the wrong frame, which is a control failure and not a result.
    A = np.array(cfg.calibration_record.matrix_2x3)[:, :2]
    aff_deg = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
    q2_rect = (213.3 + aff_deg) % 180.0
    d = abs(theta - q2_rect) % 180.0
    mot["q2_raw_deg"] = 213.3
    mot["affine_rotation_deg"] = aff_deg
    mot["q2_rectified_deg"] = q2_rect
    mot["q2_control_delta_deg"] = float(min(d, 180.0 - d))
    print(f"direction control: measured {theta:.1f} deg vs q2-derived {q2_rect:.1f} deg "
          f"(affine rotation {aff_deg:.2f} deg, delta {mot['q2_control_delta_deg']:.1f} deg)")

    rows = []
    for i in range(len(_stamps)):
        t = parse_stamp(_stamps[i])
        if t is None:
            continue
        a = np.asarray(_uv[i], float); b = np.asarray(_kp2[i], float)
        if len(a) < MIN_MATCHES:
            continue
        du = a[:, 0] - b[:, 0]
        m = np.isfinite(du)
        if m.sum() < MIN_MATCHES:
            continue
        tri = heights_from_matches(a, b, F_PX, B_M, centre=CENTRE, distortion_a=DIST_A)
        hg = tri["heights"]
        ok = m & np.isfinite(hg)
        row = {"t": t, "n": int(m.sum()),
               "du_whole": float(np.median(du[m])),
               "h_whole": float(np.median(hg[ok]))}
        for w in WIDTHS:
            sel = corridor_mask(a, theta, w) & ok
            row[f"n_c{w:.0f}"] = int(sel.sum())
            row[f"du_c{w:.0f}"] = float(np.median(du[sel])) if sel.sum() >= 50 else float("nan")
            row[f"h_c{w:.0f}"] = float(np.median(hg[sel])) if sel.sum() >= 50 else float("nan")
        rows.append(row)
    print(f"usable frames: {len(rows)}")
    if not rows:
        raise SystemExit("no usable frames")

    bins = {}
    for r in rows:
        bins.setdefault(int(r["t"].timestamp() // BIN_S), []).append(r)
    table = []
    for key in sorted(bins):
        rs = bins[key]
        if len(rs) < 3:
            continue
        t0 = dt.datetime.fromtimestamp(key * BIN_S)
        t1 = t0 + dt.timedelta(seconds=BIN_S)
        ref = ref_arms(t0.timestamp(), t1.timestamp(), series_h1, series_lowest, ts_h1, ts_low)
        if not ref:
            continue
        binrow = {"t": t0, "n_frames": len(rs), "ref": ref}
        for k in ("du_whole", "h_whole"):
            binrow[k] = float(np.nanmedian([r[k] for r in rs]))
        for w in WIDTHS:
            for k in ("du", "h"):
                binrow[f"{k}_c{w:.0f}"] = float(np.nanmedian([r[f"{k}_c{w:.0f}"] for r in rs]))
        table.append(binrow)
    print(f"bins: {len(table)} of {BIN_S:.0f} s, "
          f"{table[0]['t'].strftime('%H:%M')}-{table[-1]['t'].strftime('%H:%M')} UTC")

    out = {"dump": os.path.basename(dump), "motion": mot, "theta_deg": theta,
           "n_frames": len(rows), "n_bins": len(table), "bin_s": BIN_S,
           "widths_px": list(WIDTHS), "git":
           subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()}
    arms = ["du_whole", "h_whole"] + [f"{k}_c{w:.0f}" for w in WIDTHS for k in ("du", "h")]
    for refname in ("median_h1", "p10_h1", "min_h1", "median_lowest", "p10_lowest"):
        v = np.array([b["ref"].get(refname, np.nan) for b in table], float)
        if not np.isfinite(v).any():
            continue
        for arm in arms:
            x = np.array([b[arm] for b in table], float)
            m = np.isfinite(x) & np.isfinite(v)
            if m.sum() < 5 or np.std(x[m]) == 0:
                continue
            rho, p = spearmanr(x[m], v[m])
            d1 = np.diff(x[m]); d2 = np.diff(v[m])
            rd, pd = (spearmanr(d1, d2) if len(d1) > 3 and np.std(d1) > 0 else (np.nan, np.nan))
            out.setdefault("correlations", {}).setdefault(refname, {})[arm] = {
                "level_rho": float(rho), "level_p": float(p),
                "dynamics_rho": float(rd), "dynamics_p": float(pd), "n_eff": float(neff(v[m]))}

    # corridor no-op check: the median |du_corridor - du_whole| across the session
    for w in WIDTHS:
        dl = np.array([b[f"du_c{w:.0f}"] - b["du_whole"] for b in table], float)
        out.setdefault("corridor_shift_px", {})[f"{w:.0f}"] = {
            "median_abs_px": float(np.nanmedian(np.abs(dl))),
            "median_signed_px": float(np.nanmedian(dl)), "p90_abs_px": float(np.nanpercentile(np.abs(dl), 90))}

    # gap-shoot-through description
    med = np.array([b["ref"].get("median_h1", np.nan) for b in table], float)
    p10v = np.array([b["ref"].get("p10_h1", np.nan) for b in table], float)
    hs = np.array([b["h_whole"] for b in table], float)
    div = np.isfinite(med) & np.isfinite(hs) & (med > REGIME_HIGH_M) & (hs < STEREO_LOW_M)
    if div.sum():
        lower = np.isfinite(p10v[div]) & (p10v[div] < REGIME_LOW_M)
        out["gap_shoot_through"] = {
            "n_divergent_bins": int(div.sum()), "n_bins": len(table),
            "median_ref_h1_m": float(np.median(med[div])), "median_ref_p10_m": float(np.median(p10v[div])),
            "median_stereo_h_m": float(np.median(hs[div])),
            "frac_p10_at_lower_deck": float(lower.mean())}
        print(f"\ngap-shoot-through: {int(div.sum())}/{len(table)} bins divergent, "
              f"{100*lower.mean():.0f}% have p10(H1) at the lower deck")
    else:
        out["gap_shoot_through"] = {"n_divergent_bins": 0, "n_bins": len(table)}

    # verdicts
    verdicts = []
    c = out.get("correlations", {})
    if "p10_h1" in c and "h_whole" in c["p10_h1"]:
        pass
    for refname in ("median_h1", "p10_h1"):
        cc = c.get(refname, {})
        hw = cc.get("h_whole", {}); h20 = cc.get("h_c20", {})
        if hw and h20:
            verdicts.append(f"{refname}: whole-field height rho {hw['level_rho']:+.3f} (p {hw['level_p']:.3f}) "
                            f"vs corridor rho {h20['level_rho']:+.3f} (p {h20['level_p']:.3f})")
    sh = out.get("corridor_shift_px", {}).get("20", {})
    if sh:
        verdicts.append(f"corridor vs whole field, median |du| shift {sh['median_abs_px']:.3f} px "
                        f"({'NO-OP' if sh['median_abs_px'] < 0.2 else 'REAL SELECTION'})")
    out["verdicts"] = verdicts
    for v in verdicts:
        print("VERDICT " + v)
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    th = [(b["t"].hour + b["t"].minute / 60.0) for b in table]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    axes[0].plot(th, [b["h_whole"] for b in table], ".", ms=3, color="#1f6feb", label="whole-field median H")
    axes[0].plot(th, [b["h_c20"] for b in table], ".", ms=3, color="#c1440e", label="corridor 20 px median H")
    axes[0].plot(th, [b["ref"].get("median_h1", np.nan) for b in table], "-", color="#777", lw=1, label="ref median H1")
    axes[0].plot(th, [b["ref"].get("p10_h1", np.nan) for b in table], "-", color="#2a9d8f", lw=1.2, label="ref p10 H1")
    axes[0].set_xlabel("UTC hour"); axes[0].set_ylabel("height (m)"); axes[0].legend(fontsize=7)
    axes[0].set_title("Level: stereo (whole, corridor) vs reference arms", fontsize=9)
    ax = axes[1]
    for i, w in enumerate(WIDTHS):
        dl = [b[f"du_c{w:.0f}"] - b["du_whole"] for b in table]
        ax.plot(th, dl, ".", ms=2.5, label=f"{w:.0f} px")
    ax.axhline(0, color="k", lw=0.8); ax.axhline(0.2, color="#999", ls=":", lw=1)
    ax.axhline(-0.2, color="#999", ls=":", lw=1)
    ax.set_xlabel("UTC hour"); ax.set_ylabel("corridor $-$ whole-field median $du$ (px)")
    ax.set_title("Is the corridor a real selection?", fontsize=9); ax.legend(fontsize=7)
    fig.suptitle("W29 - Pivot 2: zenith streamline and lower-envelope reference", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
