# PURPOSE: Settle whether the inter-camera lag is resolvable at all at the 10 s frame step. Three independent
#          estimators on the same signals: a grid search, a parabolic refinement of the correlation peak,
#          and a phase-slope fit to the cross-spectrum (sub-sample by construction), each with an
#          uncertainty. Then the intervals are checked for compatibility and the phase estimator is run on
#          circularly shifted surrogates, where it must not return a stable lag.
# INPUTS: /tmp/temporal_frames (10 s pairs), earlier results for the height.
# OUTPUTS: experiments/v2/phase_lag.json (deterministic), tables on stdout.
# KEYWORDS: phase_slope, cross_spectrum, lag, uncertainty, null_model, resolvability
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "phase_lag.json"
WORK = Path("/tmp/temporal_frames")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
DAYS = ("2025-05-15", "2025-05-31")
R_BINS = 8
R_MAX = 300.0
DT = 10.0
# declared before looking at the result
BAND_HZ = (0.004, 0.040)   # below Nyquist 0.05 Hz, above one cycle per 250 s
MIN_COHERENCE = 0.5
N_SURR = 500


def radial_signal(img, centre, bins=R_BINS, r_max=R_MAX):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - centre[0], yy - centre[1])
    return np.array([float(img[(r >= r_max * k / bins) & (r < r_max * (k + 1) / bins)].mean())
                     if ((r >= r_max * k / bins) & (r < r_max * (k + 1) / bins)).any() else np.nan
                     for k in range(bins)])


def detrend(x, k=6):
    kernel = np.ones(k) / k
    tr = np.convolve(x, kernel, mode="same")
    e = k // 2
    tr[:e] = tr[e]; tr[-e:] = tr[-e - 1]
    return x - tr


def phase_slope(x1, x2):
    """Lag in samples from the slope of the cross-spectrum phase inside the declared band."""
    n = min(len(x1), len(x2))
    x1 = x1[:n] - x1[:n].mean(); x2 = x2[:n] - x2[:n].mean()
    win = np.hanning(n)
    f1 = np.fft.rfft(x1 * win); f2 = np.fft.rfft(x2 * win)
    freqs = np.fft.rfftfreq(n, d=DT)
    C = f1 * np.conj(f2)
    coh = np.abs(C) / (np.abs(f1) * np.abs(f2) + 1e-12)
    band = (freqs >= BAND_HZ[0]) & (freqs <= BAND_HZ[1]) & (coh >= MIN_COHERENCE)
    if band.sum() < 5:
        return None
    ph = np.unwrap(np.angle(C[band]))
    f = freqs[band]
    A = np.column_stack([np.ones_like(f), f])
    sol, res, *_ = np.linalg.lstsq(A, ph, rcond=None)
    slope = sol[1]
    pred = A @ sol
    resid = ph - pred
    dof = max(len(f) - 2, 1)
    sigma = float(np.sqrt((resid ** 2).sum() / dof) /
                  np.sqrt(((f - f.mean()) ** 2).sum())) if len(f) > 2 else float("nan")
    lag_s = float(-slope / (2 * np.pi))
    lag_err = float(sigma / (2 * np.pi))
    return {"lag_s": lag_s, "lag_err_s": lag_err, "bins": int(band.sum()),
            "coherence_median": float(np.median(coh[band]))}


def grid_and_parabola(x1, x2, lags):
    x1 = (x1 - x1.mean()) / (x1.std() + 1e-9)
    x2 = (x2 - x2.mean()) / (x2.std() + 1e-9)
    m = min(len(x1), len(x2))
    corr = np.array([float(np.corrcoef(x1[:m - l], x2[l:])[0, 1]) for l in lags])
    i = int(np.argmax(corr))
    lag = float(lags[i])
    if 0 < i < len(lags) - 1:
        y0, y1, y2 = corr[i - 1], corr[i], corr[i + 1]
        den = (y0 - 2 * y1 + y2)
        if abs(den) > 1e-9:
            lag += 0.5 * (y0 - y2) / den
    return {"grid_s": float(lags[i]) * DT, "parabola_s": lag * DT,
            "peak_corr": float(corr[i]), "curve": [round(float(c), 3) for c in corr]}


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load

    params = load(CALIB)
    c1, c2 = params.c1, params.c2
    report = {"declared": {"band_hz": BAND_HZ, "min_coherence": MIN_COHERENCE,
                           "detrend_samples": 6, "cadence_s": DT, "surrogates": N_SURR,
                           "lags_grid_s": [0, 10, 20, 30, 40, 50, 60]}, "days": {}}
    lags = np.arange(0, 7)
    for day in DAYS:
        d = WORK / day
        files1 = sorted(d.glob("*devID1.jpg")); files2 = sorted(d.glob("*devID2.jpg"))
        n = min(len(files1), len(files2))
        s1, s2 = [], []
        for i in range(n):
            im1 = cv2.imread(str(files1[i]), cv2.IMREAD_GRAYSCALE)
            im2 = cv2.imread(str(files2[i]), cv2.IMREAD_GRAYSCALE)
            if im1 is None or im2 is None:
                continue
            s1.append(radial_signal(im1, c1)); s2.append(radial_signal(im2, c2))
        x1 = detrend(np.nanmean(np.array(s1, float), axis=1))
        x2 = detrend(np.nanmean(np.array(s2, float), axis=1))
        ph = phase_slope(x1, x2)
        gp = grid_and_parabola(x1, x2, lags)
        rng = np.random.default_rng(20261124)
        surr = []
        m = min(len(x1), len(x2))
        for _ in range(N_SURR):
            xr = np.roll(x2, int(rng.integers(10, m - 10)))
            est = phase_slope(x1, xr)
            if est:
                surr.append(est["lag_s"])
        surr = np.array(surr)
        report["days"][day] = {"frames": int(m), "phase": ph, "grid_parabola": gp,
                               "null_phase": {"n": int(len(surr)),
                                              "median_s": round(float(np.median(surr)), 2),
                                              "p05_s": round(float(np.percentile(surr, 5)), 2),
                                              "p95_s": round(float(np.percentile(surr, 95)), 2),
                                              "std_s": round(float(np.std(surr)), 2)},
                               "compatible": (None if not ph else
                                              bool(abs(ph["lag_s"] - gp["parabola_s"]) <=
                                                   max(3 * ph["lag_err_s"], DT / 2)))}
        print(day, report["days"][day], flush=True)
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
