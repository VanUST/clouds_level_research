# PURPOSE: Pivot 4 — does a full SO(3) rotation + baseline azimuth, fitted against the exact
#          3D epipolar residual, remove the static field's dominant term, and does it beat a
#          HORIZONTAL SCALE, the model class R-16 says that term is?
#
#          WHY THE COMPARISON IS THE EXPERIMENT. The supervisor's model (M1) is a rotation;
#          R-16/R-45 measured the static disparity term as a ~16.6 % horizontal scale carrying
#          42-66 % of the variance. A rotation is not a scale, so either M1 removes the term
#          (supervisor supported) or M2 does and M1 does not (R-16 supported). The R-69 result
#          that the dv step is a matcher offset is tested by TRANSFER: a rectification error
#          fitted on one regime must reduce the held-out residual on the other; a matcher
#          offset must not.
#
#          MODELS.  M0 identity (shipped) | M1 rotation(3)+azimuth | M2 scale+azimuth |
#          M3 rotation+scale+azimuth.  M0 is the baseline every model must beat; M2 exists so
#          a model that cannot represent the dominant term can be shown to lose to one that can.
#
#          G1: the ceilometer only labels regimes, never enters a fit or a metric.
# INPUTS: experiments/w4/matches_roma_20250523.npz, the DOL-2 log (regime labels only).
# OUTPUTS: experiments/w30/w30_spherical_fit.json, docs/report/w30_spherical_fit.png.
# KEYWORDS: pivot4, spherical_bundle, SO3, baseline_azimuth, epipolar_residual, scale,
#           attribution, transfer, regime
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from clouds.geometry.triangulation import pixels_to_rays                     # noqa: E402
from clouds.sources import ceilometer as C                                     # noqa: E402

DUMP = os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz")
LOG = "/home/iustimov/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt"
OUT_JSON = os.path.join(HERE, "w30_spherical_fit.json")
FIG = os.path.join(REPO, "docs", "report", "w30_spherical_fit.png")

F_PX, B_M, CENTRE, DIST_A = 654.0, 45.0, (320.0, 320.0), -0.30
NSUB = 800
SEED = 20261016
REGIME_LOW_MAX, REGIME_HIGH_MIN, REF_TOL_S = 2750.0, 3500.0, 120.0
MODELS = {"M0": (), "M1": ("rot",), "M2": ("scale",), "M3": ("rot", "scale")}
ST = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


def parse_stamp(s):
    m = ST.search(str(s))
    if not m:
        return None
    return dt.datetime(int(m.group(1)[:4]), int(m.group(1)[5:7]), int(m.group(1)[8:10]),
                       int(m.group(2)), int(m.group(3)), int(m.group(4)))


def build():
    """Subsample matches per frame and precompute the camera-1 rays (camera-1 geometry is
    fixed; camera-2 pixels are kept raw so the scale model can act on them)."""
    d = np.load(DUMP, allow_pickle=True)
    _uv, _kp2, _stamps = list(d["uv"]), list(d["kp2"]), list(d["stamps"])
    rng = np.random.default_rng(SEED)
    series = [(x.time, x.h1) for x in C.parse_ceilometer_log(LOG) if x.h1 is not None]
    ts = np.array([t.timestamp() for t, _ in series])
    D1, KP2, U, V, FIDX, T = [], [], [], [], [], []
    for i in range(len(_stamps)):
        t = parse_stamp(_stamps[i])
        if t is None:
            continue
        a = np.asarray(_uv[i], float)
        b = np.asarray(_kp2[i], float)
        if len(a) < 200:
            continue
        sel = rng.choice(len(a), min(NSUB, len(a)), replace=False)
        a, b = a[sel], b[sel]
        D1.append(pixels_to_rays(a, F_PX, CENTRE, DIST_A))
        KP2.append(b)
        U.append(a[:, 0]); V.append(a[:, 1])
        FIDX.append(np.full(len(a), len(FIDX)))
        T.append(np.full(len(a), t.timestamp()))
    out = {k: np.concatenate(v) for k, v in
           dict(D1=D1, KP2=KP2, U=U, V=V, FIDX=FIDX, T=T).items()}
    # per-frame reference label (nearest H1 within 120 s), a comparison target only (G1)
    ref = {}
    for i in range(len(_stamps)):
        t = parse_stamp(_stamps[i])
        if t is None:
            continue
        j = int(np.argmin(np.abs(ts - t.timestamp())))
        ref[i] = float(series[j][1]) if abs(ts[j] - t.timestamp()) <= REF_TOL_S else float("nan")
    out["ref_by_frame"] = ref
    out["n_frames"] = len(ref)
    return out


def params_of(p, spec):
    R, s, k = np.eye(3), 1.0, 0
    if "rot" in spec:
        R = Rotation.from_rotvec(p[k:k + 3]).as_matrix(); k += 3
    if "scale" in spec:
        s = float(p[k]); k += 1
    phi = float(p[k]) if k < len(p) else 0.0
    return R, s, phi


def residual(p, spec, D1, KP2):
    R, s, phi = params_of(p, spec)
    kp = np.asarray(CENTRE) + (KP2 - np.asarray(CENTRE)) * np.array([s, 1.0])
    d2 = pixels_to_rays(kp, F_PX, CENTRE, DIST_A)
    c = np.cross(D1, d2 @ R.T)
    b = np.array([np.cos(phi), np.sin(phi), 0.0])
    return B_M * (c @ b)


def n_params(spec):
    return 3 * ("rot" in spec) + 1 * ("scale" in spec) + 1


def fit(spec, D1, KP2):
    if not spec:
        return np.zeros(0)
    x0 = np.zeros(n_params(spec))
    for k, nm in enumerate(spec):
        if nm == "scale":
            x0[3 * ("rot" in spec)] = 1.0
    r = least_squares(residual, x0, args=(spec, D1, KP2), method="trf",
                      xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200)
    return r.x


def metrics(p, spec, D1, KP2, U, V, FIDX=None):
    res = residual(p, spec, D1, KP2)
    rms = float(np.sqrt(np.mean(res ** 2)))
    # linear-in-u component of the residual (the static field's geometric signature)
    A = np.vstack([U, np.ones_like(U)]).T
    coef, *_ = np.linalg.lstsq(A, res, rcond=None)
    pred = A @ coef
    ss_res = float(np.sum((res - pred) ** 2)); ss_tot = float(np.sum((res - res.mean()) ** 2))
    u_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    # same for v
    Av = np.vstack([V, np.ones_like(V)]).T
    cv, *_ = np.linalg.lstsq(Av, res, rcond=None)
    pv = Av @ cv
    v_r2 = 1.0 - float(np.sum((res - pv) ** 2)) / ss_tot if ss_tot > 0 else 0.0
    out = {"rms_m": rms, "u_R2": float(u_r2), "v_R2": float(v_r2),
           "u_slope_m_per_px": float(coef[0])}
    # ADDENDUM A1: the POOLED u_R2 above is confounded - the residual magnitude scales
    # with range (a fixed angular error is H metres), so pooling frames of different
    # height injects variance that dwarfs any within-frame ramp. The well-conditioned
    # estimator is the WITHIN-FRAME linear fit, whose R2 is reported as the median over
    # frames. Both are reported; the decision uses the within-frame value.
    if FIDX is not None:
        r2s, slopes = [], []
        x = U - 320.0
        for fid in np.unique(FIDX):
            sel = FIDX == fid
            if sel.sum() < 80:
                continue
            xx, rr = x[sel], res[sel]
            c = np.polyfit(xx, rr, 1)
            pr = np.polyval(c, xx)
            tot = float(np.sum((rr - rr.mean()) ** 2))
            if tot <= 0:
                continue
            r2s.append(1.0 - float(np.sum((rr - pr) ** 2)) / tot)
            slopes.append(float(c[0]))
        if r2s:
            out["u_R2_within_frame_median"] = float(np.median(r2s))
            out["u_R2_within_frame_p90"] = float(np.percentile(r2s, 90))
            out["u_slope_within_frame_median"] = float(np.median(slopes))
    return out


def splits_of(data):
    fidx = data["FIDX"]
    nf = data["n_frames"]
    ref = data["ref_by_frame"]
    order = np.arange(nf)
    half = nf // 2
    out = {}
    out["temporal A->B"] = (set(order[:half]), set(order[half:]))
    out["temporal B->A"] = (set(order[half:]), set(order[:half]))
    low = {i for i in order if ref.get(i, np.nan) == ref.get(i, np.nan) and ref[i] <= REGIME_LOW_MAX}
    high = {i for i in order if ref.get(i, np.nan) == ref.get(i, np.nan) and ref[i] >= REGIME_HIGH_MIN}
    if low and high:
        out["regime low->high"] = (low, high)
        out["regime high->low"] = (high, low)
    return out


def main():
    data = build()
    D1, KP2, U, V, FIDX = data["D1"], data["KP2"], data["U"], data["V"], data["FIDX"]
    print(f"frames {data['n_frames']}, matches {len(U):,}")
    splits = splits_of(data)
    result = {"n_frames": data["n_frames"], "n_matches": int(len(U)), "nsub": NSUB,
              "splits": {}, "bootstrap": {}}
    for name, (tr, te) in splits.items():
        mtr = np.isin(FIDX, list(tr)); mte = np.isin(FIDX, list(te))
        block = {"n_train": int(mtr.sum()), "n_test": int(mte.sum()), "models": {}}
        print(f"\n[{name}] train {mtr.sum():,} / test {mte.sum():,}")
        base = metrics(np.zeros(0), (), D1[mte], KP2[mte], U[mte], V[mte], FIDX[mte])
        block["models"]["M0"] = {**base, "reduction_vs_M0": 0.0, "params": []}
        print(f"  M0 identity        rms {base['rms_m']:8.4f} m  u_R2 {base['u_R2']:+.4f}")
        for mid, spec in MODELS.items():
            if not spec:
                continue
            p = fit(spec, D1[mtr], KP2[mtr])
            m = metrics(p, spec, D1[mte], KP2[mte], U[mte], V[mte], FIDX[mte])
            m["reduction_vs_M0"] = float(1.0 - m["rms_m"] / base["rms_m"])
            m["params"] = [float(x) for x in p]
            block["models"][mid] = m
            print(f"  {mid} {str(spec):20s} rms {m['rms_m']:8.4f} m  u_R2 {m['u_R2']:+.4f} "
                  f"reduction {100*m['reduction_vs_M0']:+6.1f}%")
        result["splits"][name] = block

    # frame-level bootstrap CI on the full-session M1/M2 fits
    order = np.arange(data["n_frames"])
    rng = np.random.default_rng(SEED + 1)
    for mid in ("M1", "M2", "M3"):
        spec = MODELS[mid]
        boot = []
        for _ in range(12):
            pick = rng.choice(order, len(order), replace=True)
            m = np.isin(FIDX, list(pick))
            boot.append(fit(spec, D1[m], KP2[m]))
        boot = np.array(boot)
        result["bootstrap"][mid] = {"mean": np.mean(boot, 0).tolist(),
                                    "ci95": [np.percentile(boot, 2.5, 0).tolist(),
                                             np.percentile(boot, 97.5, 0).tolist()]}
        print(f"\nbootstrap {mid}: mean {np.round(np.mean(boot,0),4).tolist()} "
              f"CI95 {np.round(np.percentile(boot,2.5,0),4).tolist()} .. "
              f"{np.round(np.percentile(boot,97.5,0),4).tolist()}")

    # verdict, on the discriminating splits only
    verdicts = []
    for name in ("regime low->high", "regime high->low", "temporal A->B", "temporal B->A"):
        if name not in result["splits"]:
            continue
        m = result["splits"][name]["models"]
        r1, r2 = m["M1"]["reduction_vs_M0"], m["M2"]["reduction_vs_M0"]
        w0 = m["M0"].get("u_R2_within_frame_median", m["M0"]["u_R2"])
        w1 = m["M1"].get("u_R2_within_frame_median", m["M1"]["u_R2"])
        if r1 < 0.25 and r2 < 0.25:
            verdicts.append(
                f"{name}: NO MODEL BEATS THE SHIPPED GEOMETRY (held-out M1 {r1:+.0%}, M2 {r2:+.0%}); "
                f"the M0 epipolar residual itself carries almost no linear-in-u term "
                f"(within-frame R2 {w0:.3f})")
        elif r1 >= 0.5 and w1 <= 0.05:
            verdicts.append(f"{name}: ROTATION EXPLAINS THE STATIC FIELD (M1 red {r1:+.0%}, within-frame u_R2 {w1:.3f})")
        elif r2 >= 2 * max(r1, 1e-9):
            verdicts.append(f"{name}: SCALE BEATS ROTATION (M2 {r2:+.0%} vs M1 {r1:+.0%})")
        else:
            verdicts.append(f"{name}: INCONCLUSIVE (M1 {r1:+.0%}, M2 {r2:+.0%})")
    for v in verdicts:
        print("VERDICT " + v)
    result["verdicts"] = verdicts
    result["git"] = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                   capture_output=True, text=True).stdout.strip()
    json.dump(result, open(OUT_JSON, "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    names = ["regime low->high", "regime high->low", "temporal A->B", "temporal B->A"]
    names = [n for n in names if n in result["splits"]]
    x = np.arange(len(names)); w = 0.2
    for k, mid in enumerate(("M1", "M2", "M3")):
        axes[0].bar(x + (k - 1) * w, [result["splits"][n]["models"][mid]["reduction_vs_M0"] for n in names],
                    w, label=mid)
    axes[0].axhline(0.5, color="#c1440e", ls=":", lw=1, label="50 % (M1 support)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, fontsize=8, rotation=12)
    axes[0].set_ylabel("held-out RMS reduction vs M0"); axes[0].legend(fontsize=7)
    axes[0].set_title("Cross-validated residual reduction by model", fontsize=9)
    axes[1].bar(x - w, [result["splits"][n]["models"]["M0"]["u_R2"] for n in names], w, label="M0")
    axes[1].bar(x, [result["splits"][n]["models"]["M1"]["u_R2"] for n in names], w, label="M1 rotation")
    axes[1].bar(x + w, [result["splits"][n]["models"]["M2"]["u_R2"] for n in names], w, label="M2 scale")
    axes[1].set_xticks(x); axes[1].set_xticklabels(names, fontsize=8, rotation=12)
    axes[1].set_ylabel("fraction of residual variance in u"); axes[1].legend(fontsize=7)
    axes[1].set_title("Is the linear-in-u static term removed?", fontsize=9)
    fig.suptitle("W30 - Pivot 4: spherical rotation vs scale against the epipolar residual", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
