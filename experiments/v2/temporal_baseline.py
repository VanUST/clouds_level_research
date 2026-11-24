# PURPOSE: Feasibility of the temporal baseline. The archives were shot at 10 s; the data layer kept every
#          sixth frame. With wind 5-10 m/s the cloud moves 50-100 m in 10 s, more than the 45 m physical
#          baseline, so the two cameras should see the same cloud with a time lag. This script measures
#          the angular transfer rate from one camera alone (phase correlation), builds radial-bin time
#          signals for both cameras, cross-correlates them for lags up to a minute, tests the optimum
#          against a random-lag null, and computes H = B / (omega * dt).
# INPUTS: ~/clouds_data archives (10 s cadence, declared window), nothing else.
# OUTPUTS: experiments/v2/temporal_baseline.json (deterministic), tables on stdout.
# KEYWORDS: temporal_baseline, phase_correlation, cross_correlation, null_model, height
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "temporal_baseline.json"
WORK = Path("/tmp/temporal_frames")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
DAYS = {"2025-05-15": ("11:00:00", "12:00:00"), "2025-05-31": ("11:00:00", "12:00:00")}
BASELINE_M = 45.0
F_PX_PER_RAD = 654.0
R_BINS = 8
R_MAX = 300.0


def extract(day: str, start: str, end: str) -> Path:
    from cbh.sources.archive import discover_archives, materialize
    archives = discover_archives(Path("/home/iustimov/clouds_data"))
    entry = archives.get(day)
    path = entry["path"] if isinstance(entry, dict) else entry
    out = WORK / day
    if not (out.is_dir() and any(out.glob("*devID1.jpg"))):
        materialize(path, day, out, window_start=start, window_end=end, cadence_s=10.0, force=False)
    return out


def radial_signal(img, centre, bins=R_BINS, r_max=R_MAX):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - centre[0], yy - centre[1])
    vals = []
    for k in range(bins):
        lo = r_max * k / bins
        hi = r_max * (k + 1) / bins
        m = (r >= lo) & (r < hi)
        vals.append(float(img[m].mean()) if m.any() else np.nan)
    return np.array(vals)


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load
    from cbh.reference.layers import physical_gate, track_day
    from cbh.sources.ceilometer import parse_ceilometer_log

    params = load(CALIB)
    c1, c2 = params.c1, params.c2
    report = {"declared": {"baseline_m": BASELINE_M, "f_px_per_rad": F_PX_PER_RAD,
                           "r_bins": R_BINS, "r_max_px": R_MAX, "cadence_s": 10.0},
              "days": {}}
    for day, (start, end) in DAYS.items():
        t0 = time.time()
        d = extract(day, start, end)
        files1 = sorted(d.glob("*devID1.jpg"))
        files2 = sorted(d.glob("*devID2.jpg"))
        n = min(len(files1), len(files2))
        if n < 30:
            report["days"][day] = {"error": f"only {n} pairs"}
            continue
        sig1, sig2, shifts = [], [], []
        prev = None
        for i in range(n):
            im1 = cv2.imread(str(files1[i]), cv2.IMREAD_GRAYSCALE)
            im2 = cv2.imread(str(files2[i]), cv2.IMREAD_GRAYSCALE)
            if im1 is None or im2 is None:
                continue
            sig1.append(radial_signal(im1, c1))
            sig2.append(radial_signal(im2, c2))
            win = cv2.createHanningWindow((512, 512), cv2.CV_32F)
            crop = im1[int(c1[1]) - 256:int(c1[1]) + 256, int(c1[0]) - 256:int(c1[0]) + 256]
            if crop.shape == (512, 512):
                if prev is not None:
                    (dx, dy), resp = cv2.phaseCorrelate(np.float32(prev), np.float32(crop), win)
                    shifts.append((dx, dy, float(resp)))
                prev = crop.copy()
        s1 = np.array(sig1, float); s2 = np.array(sig2, float)
        shifts = np.array(shifts, float) if shifts else np.zeros((0, 3))
        speed_px_s = float(np.nanmedian(np.hypot(shifts[:, 0], shifts[:, 1]))) / 10.0 if len(shifts) else None
        omega = speed_px_s / F_PX_PER_RAD if speed_px_s else None
        # combine the eight radial bins into one scalar series per camera (mean over bins, normalised)
        x1 = np.nanmean(s1, axis=1); x2 = np.nanmean(s2, axis=1)

        def detrend(x, k=6):
            kernel = np.ones(k) / k
            trend = np.convolve(x, kernel, mode="same")
            edge = k // 2
            trend[:edge] = trend[edge]; trend[-edge:] = trend[-edge - 1]
            return x - trend

        x1 = detrend(x1); x2 = detrend(x2)
        x1 = (x1 - np.nanmean(x1)) / (np.nanstd(x1) + 1e-9)
        x2 = (x2 - np.nanmean(x2)) / (np.nanstd(x2) + 1e-9)
        m = min(len(x1), len(x2))
        x1, x2 = x1[:m], x2[:m]
        # cross-correlation for lags up to 6 frames (60 s), sub-frame by parabolic interpolation
        lags = np.arange(-6, 7)
        corr = np.array([float(np.corrcoef(x1[:m - abs(l)], x2[abs(l):] if l < 0 else x2[:m - l])[0, 1])
                         if l >= 0 else
                         float(np.corrcoef(x1[abs(l):], x2[:m - abs(l)])[0, 1]) for l in lags])
        best = float(lags[int(np.argmax(corr))])
        peak = float(np.max(corr))
        # sub-frame refinement by a parabola through the three points around the peak
        if 0 < int(np.argmax(corr)) < len(lags) - 1:
            i = int(np.argmax(corr))
            y0, y1, y2 = corr[i - 1], corr[i], corr[i + 1]
            denom = (y0 - 2 * y1 + y2)
            if abs(denom) > 1e-9:
                best += 0.5 * (y0 - y2) / denom
        # null: random circular shifts of x2 with the same lag range
        rng = np.random.default_rng(20261124)
        null = []
        for _ in range(300):
            sh = int(rng.integers(0, m))
            xr = np.roll(x2, sh)
            null.append(float(np.max([np.corrcoef(x1[:m - abs(l)], xr[abs(l):] if l < 0 else xr[:m - l])[0, 1]
                                      for l in lags if m - abs(l) > 10])))
        null = np.array(null)
        p = float((null >= peak).mean())
        dt_s = best * 10.0
        H = BASELINE_M / (omega * dt_s) if omega and dt_s else None
        try:
            samples = sorted(parse_ceilometer_log(Path("/home/iustimov/clouds_data/Звенигород/scilometer") /
                                                  ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")),
                             key=lambda s: s.time)
            slots, _ = track_day(samples, physical_gate())
            hh = [s["h1"] for s in slots if s["h1"] is not None]
            href = float(np.median(hh)) if hh else None
        except FileNotFoundError:
            href = None
        report["days"][day] = {"pairs": n, "seconds": round(time.time() - t0, 1),
                               "shift_px_per_s": None if speed_px_s is None else round(speed_px_s, 3),
                               "omega_rad_per_s": None if omega is None else round(omega, 6),
                               "best_lag_frames": best, "best_lag_s": dt_s,
                               "peak_corr": round(peak, 3), "null_p95": round(float(np.percentile(null, 95)), 3),
                               "p_value": p, "H_from_temporal_m": None if H is None else round(H, 0),
                               "h_ref_median_m": None if href is None else round(href, 0)}
        print(day, report["days"][day], flush=True)
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
