# PURPOSE: Resolve the inter-camera lag directly at 1 s cadence, where a 4-7 s lag falls inside several samples
#          instead of inside one. Same window, same days, same signal definition (eight radial-bin means,
#          detrend with a 6-sample moving average), same null model. The lag is reported with and without
#          parabolic interpolation and the height recomputed with the effective baseline measured earlier.
# INPUTS: ~/clouds_data archives at 1 s cadence; earlier temporal and projection results.
# OUTPUTS: experiments/v2/lag_at_1s.json (deterministic), tables on stdout.
# KEYWORDS: cadence_1s, cross_correlation, lag, null_model, temporal_baseline
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "lag_at_1s.json"
WORK = Path("/tmp/frames_1s")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
DAYS = {"2025-05-15": ("11:00:00", "11:05:00"), "2025-05-31": ("11:00:00", "11:05:00")}
R_BINS = 8
R_MAX = 300.0
MAX_LAG_S = 30
F_PX_PER_RAD = 653.8


def radial_signal(img, centre, bins=R_BINS, r_max=R_MAX):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - centre[0], yy - centre[1])
    out = []
    for k in range(bins):
        m = (r >= r_max * k / bins) & (r < r_max * (k + 1) / bins)
        out.append(float(img[m].mean()) if m.any() else np.nan)
    return np.array(out)


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load
    from cbh.geometry.model import project_camera2
    from cbh.sources.archive import discover_archives, materialize

    params = load(CALIB)
    c1, c2 = params.c1, params.c2
    proj = json.loads((REPO / "experiments" / "v2" / "baseline_projection.json").read_text())
    report = {"declared": {"cadence_s": 1.0, "r_bins": R_BINS, "r_max_px": R_MAX,
                           "detrend_samples": 6, "max_lag_s": MAX_LAG_S}, "days": {}}
    archives = discover_archives(Path("/home/iustimov/clouds_data"))
    for day, (start, end) in DAYS.items():
        out = WORK / day
        if not (out.is_dir() and any(out.glob("*devID1.jpg"))):
            entry = archives.get(day)
            path = entry["path"] if isinstance(entry, dict) else entry
            materialize(path, day, out, window_start=start, window_end=end, cadence_s=1.0, force=False)
        files1 = sorted(out.glob("*devID1.jpg")); files2 = sorted(out.glob("*devID2.jpg"))
        n = min(len(files1), len(files2))
        if n < 60:
            report["days"][day] = {"error": f"only {n} pairs"}
            continue
        s1, s2 = [], []
        prev = None
        shifts = []
        for i in range(n):
            im1 = cv2.imread(str(files1[i]), cv2.IMREAD_GRAYSCALE)
            im2 = cv2.imread(str(files2[i]), cv2.IMREAD_GRAYSCALE)
            if im1 is None or im2 is None:
                continue
            s1.append(radial_signal(im1, c1)); s2.append(radial_signal(im2, c2))
            crop = im1[int(c1[1]) - 256:int(c1[1]) + 256, int(c1[0]) - 256:int(c1[0]) + 256]
            if crop.shape == (512, 512):
                if prev is not None:
                    win = cv2.createHanningWindow((512, 512), cv2.CV_32F)
                    (dx, dy), resp = cv2.phaseCorrelate(np.float32(prev), np.float32(crop), win)
                    shifts.append([dx, dy])
                prev = crop.copy()
        x1 = np.nanmean(np.array(s1, float), axis=1)
        x2 = np.nanmean(np.array(s2, float), axis=1)

        def detrend(x, k=6):
            kernel = np.ones(k) / k
            tr = np.convolve(x, kernel, mode="same")
            e = k // 2
            tr[:e] = tr[e]; tr[-e:] = tr[-e - 1]
            return x - tr

        x1 = detrend(x1); x2 = detrend(x2)
        x1 = (x1 - x1.mean()) / (x1.std() + 1e-9); x2 = (x2 - x2.mean()) / (x2.std() + 1e-9)
        m = min(len(x1), len(x2))
        x1, x2 = x1[:m], x2[:m]
        lags = np.arange(0, MAX_LAG_S + 1)
        corr = np.array([float(np.corrcoef(x1[:m - l], x2[l:])[0, 1]) for l in lags])
        i_best = int(np.argmax(corr))
        lag_int = float(lags[i_best]); peak = float(corr[i_best])
        lag_sub = lag_int
        if 0 < i_best < len(lags) - 1:
            y0, y1, y2 = corr[i_best - 1], corr[i_best], corr[i_best + 1]
            den = (y0 - 2 * y1 + y2)
            if abs(den) > 1e-9:
                lag_sub = lag_int + 0.5 * (y0 - y2) / den
        # uncertainty: half-width of the region above 95 % of the peak
        thr = 0.95 * peak
        above = lags[corr >= thr]
        rng = [float(above.min()), float(above.max())] if len(above) else [lag_int, lag_int]
        rng2 = np.random.default_rng(20261124)
        null = []
        for _ in range(300):
            xr = np.roll(x2, int(rng2.integers(0, m)))
            null.append(float(np.max([np.corrcoef(x1[:m - l], xr[l:])[0, 1] for l in lags if m - l > 10])))
        null = np.array(null)
        p = float((null >= peak).mean())
        med = np.median(np.array(shifts, float), axis=0)
        speed_px_s = float(np.hypot(med[0], med[1]))
        omega = speed_px_s / F_PX_PER_RAD
        base_eff = proj["days"][day]["baseline_effective_m"]
        H = base_eff / (omega * lag_sub) if lag_sub > 0 else None
        report["days"][day] = {"pairs": int(n), "window": [start, end],
                               "shift_px_s": [round(float(med[0]), 3), round(float(med[1]), 3)],
                               "omega_rad_s": round(omega, 6),
                               "lag_int_s": lag_int, "lag_sub_s": round(lag_sub, 2),
                               "lag_95pct_range_s": rng,
                               "peak_corr": round(peak, 3), "null_p95": round(float(np.percentile(null, 95)), 3),
                               "null_median": round(float(np.median(null)), 3), "p_value": p,
                               "baseline_effective_m": base_eff,
                               "H_from_lag_m": None if H is None else round(H, 0),
                               "h_ref_median_m": proj["days"][day]["h_ref_median_m"],
                               "previous_lag_s": [4.07, 4.24][0 if day == "2025-05-15" else 1],
                               "predicted_lag_s": 7.1 if day == "2025-05-15" else 7.4}
        print(day, report["days"][day], flush=True)
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
