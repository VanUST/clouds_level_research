# PURPOSE: The 1 s cadence does not exist in the archives (measured: 33401 steps of 10 s against 694 of 11 s
#          and 419 of 9 s, and no 1 s step in four days), so the lag cannot be resolved directly. This
#          script instead measures how uncertain the 10 s-cadence lag really is, by splitting the hour
#          into halves and into quarters and comparing the lag estimates, and by reporting the width of
#          the correlation peak. That answers whether the earlier 4.07/4.24 s could be the 7.1/7.4 s the
#          height needs.
# INPUTS: /tmp/temporal_frames (10 s pairs), earlier results.
# OUTPUTS: experiments/v2/lag_uncertainty.json (deterministic), tables on stdout.
# KEYWORDS: lag_uncertainty, split_half, cadence_10s, temporal_baseline
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "lag_uncertainty.json"
WORK = Path("/tmp/temporal_frames")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
DAYS = ("2025-05-15", "2025-05-31")
R_BINS = 8
R_MAX = 300.0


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


def lag_estimate(x1, x2, lags):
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
    return lag, float(corr[i]), corr


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load

    params = load(CALIB)
    c1, c2 = params.c1, params.c2
    report = {"days": {}, "declared": {"cadence_s": 10.0, "lags_s": [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 40, 50, 60]}}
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
        lags = np.arange(1, 7)     # 1..6 frames = 10..60 s, in frame units for the curve
        full_lag, full_peak, corr = lag_estimate(x1, x2, lags)
        half = len(x1) // 2
        h1 = lag_estimate(x1[:half], x2[:half], lags)
        h2 = lag_estimate(x1[half:], x2[half:], lags)
        q = len(x1) // 4
        quads = [lag_estimate(x1[k * q:(k + 1) * q], x2[k * q:(k + 1) * q], lags) for k in range(4)]
        report["days"][day] = {
            "frames": int(len(x1)),
            "lag_frames_full": round(full_lag, 2), "lag_s_full": round(full_lag * 10.0, 2),
            "peak_corr": round(full_peak, 3),
            "corr_curve": [round(float(c), 3) for c in corr],
            "half_lags_s": [round(h1[0] * 10.0, 1), round(h2[0] * 10.0, 1)],
            "quarter_lags_s": [round(qq[0] * 10.0, 1) for qq in quads],
            "spread_half_s": round(abs(h1[0] - h2[0]) * 10.0, 1),
            "spread_quarter_s": round(float(np.max([qq[0] for qq in quads]) - np.min([qq[0] for qq in quads])) * 10.0, 1),
            "needed_lag_s": 7.1 if day == "2025-05-15" else 7.4}
        print(day, report["days"][day], flush=True)
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
