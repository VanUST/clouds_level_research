# PURPOSE: Recover the instrument separation vector from cloud drift and the lag, instead of assuming it.
#          The cloud layer's angular rate omega = w_perp / H comes from the displacement field of
#          consecutive frames of one camera inside the radial mask; H comes from the stereo height of
#          the same minute; the wind is w = omega * H. The lag tau is taken from the existing window
#          series. Then the separation vector is dr = w * tau: direction from the measured azimuth of
#          the drift, sign from the sign of the lag (positive tau = the rangefinder sees a change later
#          than the cameras, so the cloud travels from the cameras to the rangefinder).
#          Prediction: days whose drift is PARALLEL to the instrument line must carry a lag of a
#          predictable sign, days whose drift is PERPENDICULAR must not.
#          Method of the displacement field is the archived one (archive/v1/experiments/temporal_alignment/
#          q2_cloud_motion.py): band-passed frames, block matching on a patch grid, sub-pixel parabola,
#          robust median and a translating-plane fisheye fit; this script repeats it on the v2 radial
#          mask (src/cbh/data/mask.py, R_MASK_PX = 300) for every day that has an archive.
# INPUTS: ~/clouds_data/snapshots-<day>-*.7z (read only), experiments/v2/series_23days.json (per-frame
#         stereo H_m), experiments/v2/increment_lag.json (the existing window lag series),
#         archive/v1/experiments/w1/sun_reference.py (frame azimuth offset, solar exclusion),
#         the Google Earth screenshot 5319047311264521521.jpg (building bearing, measured below).
# OUTPUTS: experiments/v2/rig_vector.json and docs/research/figures/rig_vector.png, tables on stdout.
# KEYWORDS: cloud_advection, angular_rate, wind_vector, baseline_vector, lag_sign, parallel_perpendicular,
#           independent_check, google_earth
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "rig_vector.json"
FIG = REPO / "docs" / "research" / "figures" / "rig_vector.png"
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
LAGS = REPO / "experiments" / "v2" / "increment_lag.json"
ARCHIVES = Path.home() / "clouds_data"

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "archive" / "v1" / "experiments" / "w1"))
from sun_reference import AZIMUTH_OFFSET, sun_position   # noqa: E402  (the rig's own solar calibration)

from cbh.data.mask import R_MASK_PX, mask as in_mask      # noqa: E402  (the v2 radial mask, one radius)

F_PX_PER_RAD = 654.0     # the rig's declared scale (v2-final-report section 3; q2 used the same)
from cbh.conventions import sensor_centre  # noqa: E402  (the centre is a convention, not a literal)

CENTRE = float(sensor_centre()[0])   # principal point of devID1: the sensor centre, cbh.conventions
PATCH, SEARCH = 96, 60
BLUR_KSIZE = 241
SCORE_MIN = 0.7
SUN_EXCL_PX = 250.0
HOURS_UTC = (9, 10, 11, 12, 13, 14)   # 12:00-17:00 MSK, the metric's own window
BLOCK_MINUTES = (5, 20, 35, 50)       # one 1-minute block at each of them: 6 frames -> 5 pairs
MAX_STEP_PX = 40.0                    # keep the match peak off the +/-60 px search edge
MAX_HEIGHT_M, MIN_HEIGHT_M = 10000.0, 300.0
# Independent estimate from the brief and docs/research/paper-design.md section 4 ("оценка, а не снятая
# геометрия"): the rangefinder sits on one building, the cameras on the corner of the fluctuation block.
INDEPENDENT_SEPARATION_M = (500.0, 900.0)
# Bearing between those two buildings, measured on the Google Earth screenshot
# 5319047311264521521.jpg (north up, scale-independent): the roof carrying the red pin at pixel
# (470, 160) and the roof carrying the "Zverigorodskaya..." balloon at pixel (695, 440).
GE_A_PX, GE_B_PX = (470.0, 160.0), (695.0, 440.0)


def parse_stamp(name):
    base = Path(name).name.replace("img-", "")[: -len("devID1.jpg")]
    return dt.datetime.strptime(base, "%Y-%m-%dT%H-%M-%S")


def bandpass(gray):
    x = gray - cv2.blur(gray, (BLUR_KSIZE, BLUR_KSIZE))
    return x - x.mean()


def patch_centres(when, step=50.0):
    """Patch centres inside the v2 radial mask, with the match margin and the sun disc removed."""
    zen, az = sun_position(when)
    imaz = np.radians((az - AZIMUTH_OFFSET) % 360.0)
    sun_r = F_PX_PER_RAD * np.radians(zen)
    sx, sy = CENTRE + sun_r * np.cos(imaz), CENTRE + sun_r * np.sin(imaz)
    out = []
    n = int(R_MASK_PX / step)
    for iy in range(-n, n + 1):
        for ix in range(-n, n + 1):
            cx, cy = CENTRE + ix * step, CENTRE + iy * step
            if not in_mask(cx, cy, (CENTRE, CENTRE)):
                continue
            if np.hypot(cx - sx, cy - sy) < SUN_EXCL_PX:
                continue
            if (cx - PATCH // 2 - SEARCH < 0.0 or cy - PATCH // 2 - SEARCH < 0.0
                    or cx + PATCH // 2 + SEARCH > 1920.0 or cy + PATCH // 2 + SEARCH > 1920.0):
                continue
            out.append((cx, cy))
    return out


def subpixel_peak(res, peak):
    col, row = int(peak[0]), int(peak[1])

    def para(a, b, c):
        d = a - 2 * b + c
        return 0.0 if abs(d) < 1e-9 else 0.5 * (a - c) / d

    def get(r, c):
        if 0 <= r < res.shape[0] and 0 <= c < res.shape[1]:
            return float(res[r, c])
        return 0.0

    fx = np.clip(para(get(row, max(col - 1, 0)), get(row, col),
                      get(row, min(col + 1, res.shape[1] - 1))), -1, 1)
    fy = np.clip(para(get(max(row - 1, 0), col), get(row, col),
                      get(min(row + 1, res.shape[0] - 1), col)), -1, 1)
    return col - SEARCH + fx, row - SEARCH + fy


def plane_displacement(cx, cy, a, b):
    xr, yr = cx - CENTRE, cy - CENTRE
    r = np.hypot(xr, yr)
    theta = r / F_PX_PER_RAD
    phi = np.arctan2(yr, xr)
    xcap, ycap = np.tan(theta) * np.cos(phi), np.tan(theta) * np.sin(phi)
    xcap2, ycap2 = xcap + a, ycap + b
    rho2 = np.hypot(xcap2, ycap2)
    theta2 = np.arctan(rho2)
    phi2 = np.arctan2(ycap2, xcap2)
    return (F_PX_PER_RAD * (theta2 * np.cos(phi2) - theta * np.cos(phi)),
            F_PX_PER_RAD * (theta2 * np.sin(phi2) - theta * np.sin(phi)))


def fit_plane_translation(patches):
    from scipy.optimize import least_squares
    cx = np.array([p[0] for p in patches])
    cy = np.array([p[1] for p in patches])
    mx = np.array([p[2] for p in patches])
    my = np.array([p[3] for p in patches])

    def residual(p):
        dx, dy = plane_displacement(cx, cy, p[0], p[1])
        return np.concatenate([dx - mx, dy - my])

    try:
        sol = least_squares(residual, x0=[0.0, 0.0], method="trf", loss="huber",
                            f_scale=2.0, max_nfev=400)
    except Exception:  # noqa: BLE001 - a failed fit drops the pair, it does not invent a value
        return None
    r = residual(sol.x)
    return {"a": float(sol.x[0]), "b": float(sol.x[1]),
            "speed_factor": float(np.hypot(sol.x[0], sol.x[1])),
            "rms_px": float(np.sqrt(np.mean(r ** 2))), "n": int(cx.size)}


def frame_field(g0, g1, centres, when):
    b0, b1 = bandpass(g0.astype(np.float32)), bandpass(g1.astype(np.float32))
    zen, az = sun_position(when)
    imaz = np.radians((az - AZIMUTH_OFFSET) % 360.0)
    sun_r = F_PX_PER_RAD * np.radians(zen)
    sx, sy = CENTRE + sun_r * np.cos(imaz), CENTRE + sun_r * np.sin(imaz)
    patches, dxs, dys, scores = [], [], [], []
    for cx, cy in centres:
        if np.hypot(cx - sx, cy - sy) < SUN_EXCL_PX:
            continue
        cy, cx = int(cy), int(cx)
        tmpl = b0[cy - PATCH // 2: cy + PATCH // 2, cx - PATCH // 2: cx + PATCH // 2]
        y0, x0 = cy - PATCH // 2 - SEARCH, cx - PATCH // 2 - SEARCH
        search = b1[y0: y0 + PATCH + 2 * SEARCH, x0: x0 + PATCH + 2 * SEARCH]
        if search.shape[0] != PATCH + 2 * SEARCH or search.shape[1] != PATCH + 2 * SEARCH:
            continue
        res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, ml = cv2.minMaxLoc(res)
        if mx < SCORE_MIN:
            continue
        dx, dy = subpixel_peak(res, ml)
        patches.append((float(cx), float(cy), dx, dy, float(mx)))
        dxs.append(dx)
        dys.append(dy)
        scores.append(float(mx))
    if len(dxs) < 3:
        return None
    mags = np.hypot(dxs, dys)
    return {"patches": patches, "n_used": len(dxs),
            "spread_px": float(np.std(mags)),
            "iqr_px": float(np.percentile(mags, 75) - np.percentile(mags, 25)),
            "score_median": float(np.median(scores))}


def extract_day(day, work):
    """Pull the declared 1-minute blocks out of the day's archive (read-only source)."""
    hits = sorted(ARCHIVES.glob(f"snapshots-{day}-*.7z"))
    if not hits:
        return []
    pats = [f"snapshots-{day}/img-{day}T{h:02d}-{m:02d}-*devID1.jpg"
            for h in HOURS_UTC for m in BLOCK_MINUTES]
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run(["7z", "e", "-y", str(hits[0]), *pats, f"-o{work}"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return sorted(work.glob("img-*devID1.jpg"), key=parse_stamp)


def circ_stats(degs):
    a = np.radians(np.asarray(degs, float))
    if a.size == 0:
        return None, None
    m = np.arctan2(np.sin(a).mean(), np.cos(a).mean())
    r = np.hypot(np.sin(a).mean(), np.cos(a).mean())
    std = np.degrees(np.sqrt(max(0.0, -2.0 * np.log(max(r, 1e-9)))))
    return float(np.degrees(m) % 360.0), float(std)


def angle_between(a_deg, b_deg):
    return float((a_deg - b_deg + 180.0) % 360.0 - 180.0)


def make_figure(report, line_az, path):
    """Frame with the recovered separation arrow, plus the per-day vectors against the independent band."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    usable = {d: r for d, r in report["days"].items()
              if r.get("usable") and r.get("dr_m") is not None}
    if not usable:
        print("no usable day: figure skipped")
        return
    inside = {d: r for d, r in usable.items() if 500.0 <= r["dr_m"] <= 900.0}
    day = max(inside or usable, key=lambda d: (usable[d]["pairs"], d))
    rec = usable[day]

    series = json.loads(SERIES.read_text())
    frames = [f for f in series["frames"] if f["day"] == day and "t" in f and f.get("H_m")]
    with tempfile.TemporaryDirectory() as td:
        files = extract_day(day, Path(td))
        shot = None
        for p0, p1 in zip(files[:-1], files[1:]):
            t0, t1 = parse_stamp(p0), parse_stamp(p1)
            if (t1 - t0).total_seconds() != 10:
                continue
            near = [f for f in frames if abs(f["t"] - t0.timestamp()) <= 90.0]
            if not near:
                continue
            centres = patch_centres(t0)
            g0 = cv2.imread(str(p0), cv2.IMREAD_GRAYSCALE)
            g1 = cv2.imread(str(p1), cv2.IMREAD_GRAYSCALE)
            fld = frame_field(g0, g1, centres, t0)
            if fld is None:
                continue
            shot = (t0, g0, fld, near[0]["H_m"])
            break
    if shot is None:
        print("no frame for the figure")
        return
    t0, g0, fld, h = shot

    fig, ax = plt.subplots(1, 2, figsize=(15, 7.2), gridspec_kw={"width_ratios": [1.15, 1]})
    ax[0].imshow(g0, cmap="gray", vmin=0, vmax=255)
    circ = plt.Circle((CENTRE, CENTRE), R_MASK_PX, fill=False, color="tab:blue", lw=1.2,
                      ls="--", alpha=0.9)
    ax[0].add_patch(circ)
    for cx, cy, dx, dy, _s in fld["patches"]:
        ax[0].arrow(cx, cy, dx * 4.0, dy * 4.0, color="tab:green", width=1.2,
                    head_width=9, head_length=11, alpha=0.85, length_includes_head=True)
    # the recovered separation vector, drawn from the camera towards the rangefinder
    r_az = np.radians(rec["dr_azimuth_deg"])
    dx, dy = np.sin(r_az), -np.cos(r_az)          # screen: x east, y south (north up)
    L = 330.0
    ax[0].arrow(CENTRE, CENTRE, dx * L, dy * L, color="tab:red", width=5,
                head_width=26, head_length=34, length_includes_head=True, zorder=5)
    ax[0].text(CENTRE + dx * (L + 10), CENTRE + dy * (L + 10),
               f"Δr = {rec['dr_m']:.0f} м\nазимут {rec['dr_azimuth_deg']:.0f}°",
               color="tab:red", fontsize=13, fontweight="bold", ha="center", va="center",
               bbox={"boxstyle": "round", "fc": "white", "ec": "tab:red", "alpha": 0.85})
    # the independent direction from the Google Earth screenshot, drawn for comparison only
    i_az = np.radians(line_az)
    ix, iy = np.sin(i_az), -np.cos(i_az)
    ax[0].arrow(CENTRE, CENTRE, ix * 260.0, iy * 260.0, color="tab:purple", width=3,
                head_width=18, head_length=24, length_includes_head=True, ls="--", zorder=4)
    ax[0].text(CENTRE + ix * 285.0, CENTRE + iy * 285.0, f"снимок: {line_az:.0f}°",
               color="tab:purple", fontsize=11, fontweight="bold", ha="center", va="center",
               bbox={"boxstyle": "round", "fc": "white", "ec": "tab:purple", "alpha": 0.85})
    ax[0].set_xlim(560, 1360)
    ax[0].set_ylim(1360, 560)
    ax[0].set_title(f"{day} {t0.strftime('%H:%M')} UTC, кадр {Path(day).name}: поле смещения облаков\n"
                    f"зелёные стрелки — блоковые смещения (n={fld['n_used']}, "
                    f"IQR {fld['iqr_px']:.1f} px); красная — Δr = ω·H·τ, направление на дальномер\n"
                    f"ω = {rec['omega_rad_s_median']:.2e} рад/с, H = {rec['h_median_m']:.0f} м, "
                    f"w = {rec['wind_mps_median']:.2f} м/с, τ = {rec['lag_median_s']:+.0f} с",
                    fontsize=10.5)
    ax[0].set_xlabel("x, px (восток вправо, север вверх по калибровке кадра)")
    ax[0].set_ylabel("y, px (юг вниз)")

    days = sorted(usable)
    xs = [usable[d]["dr_azimuth_deg"] for d in days]
    ys = [usable[d]["dr_m"] for d in days]
    ax[1].axhspan(500.0, 900.0, color="tab:orange", alpha=0.15,
                  label="независимая оценка 500–900 м")
    ax[1].axvline(line_az, color="tab:purple", ls="--", lw=1.4,
                  label=f"азимут между зданиями {line_az:.0f}°")
    ax[1].scatter(xs, ys, s=42, c="tab:red", zorder=3)
    for d in days:
        ax[1].annotate(d[5:], (usable[d]["dr_azimuth_deg"], usable[d]["dr_m"]),
                       fontsize=7.5, xytext=(3, 3), textcoords="offset points")
    ax[1].set_xlim(0, 360)
    ax[1].set_ylim(0, max(1200.0, max(ys) * 1.15))
    ax[1].set_xlabel("азимут Δr, ° (направление, куда смотрит вектор)")
    ax[1].set_ylabel("|Δr| = w·|τ|, м")
    ax[1].set_title("Вектор разнесения по дням: величина и направление", fontsize=11)
    ax[1].legend(fontsize=8.5, loc="upper right")
    ax[1].grid(alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"wrote {path.relative_to(REPO)} (day {day})")


def main():
    if "--figure-only" in sys.argv:
        report = json.loads(OUT.read_text())
        make_figure(report, float(report["declared"]["independent_bearing_deg"]), FIG)
        return report
    series = json.loads(SERIES.read_text())
    lags = json.loads(LAGS.read_text())
    frames_by_day = {}
    for f in series["frames"]:
        frames_by_day.setdefault(f["day"], []).append(f)
    for v in frames_by_day.values():
        v.sort(key=lambda f: f.get("t", 0.0))

    line_az = float(np.degrees(np.arctan2(GE_B_PX[0] - GE_A_PX[0],
                                          -(GE_B_PX[1] - GE_A_PX[1]))) % 360.0)

    report = {
        "declared": {
            "f_px_per_rad": F_PX_PER_RAD, "r_mask_px": R_MASK_PX, "patch_px": PATCH,
            "search_px": SEARCH, "score_min": SCORE_MIN, "cadence": "consecutive frames, 10 s",
            "hours_utc": list(HOURS_UTC), "blocks_min": list(BLOCK_MINUTES),
            "azimuth_offset_deg": AZIMUTH_OFFSET,
            "azimuth_convention": "image azimuth = true azimuth - AZIMUTH_OFFSET; motion azimuth = "
                                  "frame angle + AZIMUTH_OFFSET (checked against the Sun's image position)",
            "lag_source": "experiments/v2/increment_lag.json, windows.per_day[day].lags_s (10 s grid, "
                          "60 min windows, 30 min step, +/-300 s)",
            "lag_sign": "tau > 0 means the rangefinder sees a change later than the cameras",
            "independent_separation_m": list(INDEPENDENT_SEPARATION_M),
            "independent_bearing_deg": round(line_az, 1),
            "independent_bearing_basis": "Google Earth screenshot 5319047311264521521.jpg, north up: "
                                         "roof at (470,160) -> roof at (695,440)",
        },
        "days": {}, "prediction": {},
    }

    for day in sorted(frames_by_day):
        per_day_lags = lags["windows"]["per_day"].get(day, {})
        lags_s = [float(x) for x in per_day_lags.get("lags_s", [])]
        with tempfile.TemporaryDirectory() as td:
            files = extract_day(day, Path(td))
            pairs = []
            rejected = 0
            for p0, p1 in zip(files[:-1], files[1:]):
                t0, t1 = parse_stamp(p0), parse_stamp(p1)
                step = (t1 - t0).total_seconds()
                if not (0 < step <= 20):
                    continue
                h_frames = [f for f in frames_by_day[day]
                            if "t" in f and abs(f["t"] - t0.timestamp()) <= 90.0]
                if not h_frames:
                    continue
                hf = min(h_frames, key=lambda f: abs(f["t"] - t0.timestamp()))
                h = hf.get("H_m")
                if h is None or not (MIN_HEIGHT_M <= h <= MAX_HEIGHT_M):
                    continue
                centres = patch_centres(t0)
                if len(centres) < 4:
                    continue
                g0 = cv2.imread(str(p0), cv2.IMREAD_GRAYSCALE)
                g1 = cv2.imread(str(p1), cv2.IMREAD_GRAYSCALE)
                if g0 is None or g1 is None:
                    continue
                fld = frame_field(g0, g1, centres, t0)
                if fld is None:
                    continue
                med_step = float(np.median([np.hypot(x[2], x[3]) for x in fld["patches"]]))
                if med_step > MAX_STEP_PX:
                    rejected += 1
                    continue
                fit = fit_plane_translation(fld["patches"])
                if fit is None:
                    continue
                omega = fit["speed_factor"] / step
                az = (np.degrees(np.arctan2(fit["b"], fit["a"])) + AZIMUTH_OFFSET) % 360.0
                pairs.append({
                    "t": t0.isoformat(), "omega_rad_s": float(omega),
                    "azimuth_deg": float(az), "h_m": float(h),
                    "speed_mps": float(omega * h), "rms_px": fit["rms_px"],
                    "n_used": fld["n_used"], "iqr_px": fld["iqr_px"],
                    "score_median": fld["score_median"],
                })
        # 15-minute windows first, the day is the median of windows: a single 10 s pair carries a
        # noisy azimuth, a window mean does not, and this is the grid the archive used for the day.
        win = {}
        for p in pairs:
            t = dt.datetime.fromisoformat(p["t"])
            win.setdefault((t.hour, t.minute // 15), []).append(p)
        win_az, win_omega = [], []
        for key in sorted(win):
            grp = win[key]
            if len(grp) < 3:
                continue
            a, _ = circ_stats([g["azimuth_deg"] for g in grp])
            win_az.append(a)
            win_omega.append(float(np.median([g["omega_rad_s"] for g in grp])))
        if len(win_az) < 2:
            report["days"][day] = {"pairs": len(pairs), "windows": len(win_az), "usable": False,
                                   "lag_median_s": (float(np.median(lags_s)) if lags_s else None),
                                   "lags_s": lags_s}
            continue
        omega = np.array(win_omega)
        hh = np.array([p["h_m"] for p in pairs])
        sp = np.array([p["speed_mps"] for p in pairs])
        az_mean, az_std = circ_stats(win_az)
        az_h1, _ = circ_stats(win_az[: len(win_az) // 2])
        az_h2, _ = circ_stats(win_az[len(win_az) // 2:])
        w = float(np.median(omega) * np.median(hh))
        tau = float(np.median(lags_s)) if lags_s else None
        rec = {
            "pairs": len(pairs), "windows": len(win_az), "rejected_magnitude": rejected,
            "usable": True, "lags_s": lags_s,
            "omega_rad_s_median": round(float(np.median(omega)), 6),
            "omega_rad_s_iqr": round(float(np.percentile(omega, 75) - np.percentile(omega, 25)), 6),
            "h_median_m": round(float(np.median(hh)), 1),
            "h_iqr_m": round(float(np.percentile(hh, 75) - np.percentile(hh, 25)), 1),
            "wind_mps_median": round(w, 2),
            "speed_mps_iqr": round(float(np.percentile(sp, 75) - np.percentile(sp, 25)), 2),
            "azimuth_deg_mean": round(az_mean, 1),
            "azimuth_circstd_deg": round(az_std, 1),
            "azimuth_first_half_deg": round(az_h1, 1),
            "azimuth_second_half_deg": round(az_h2, 1),
            "azimuth_half_drift_deg": round(angle_between(az_h2, az_h1), 1),
            "field_iqr_px_median": round(float(np.median([p["iqr_px"] for p in pairs])), 2),
            "plane_rms_px_median": round(float(np.median([p["rms_px"] for p in pairs])), 2),
            "patches_median": int(np.median([p["n_used"] for p in pairs])),
            "score_median": round(float(np.median([p["score_median"] for p in pairs])), 3),
            "lag_median_s": tau, "lag_windows": len(lags_s),
            "lag_both_signs": bool(lags_s) and any(x < 0 for x in lags_s) and any(x > 0 for x in lags_s),
        }
        if tau is not None:
            dr_m = w * abs(tau)
            dr_az = (az_mean if tau > 0 else (az_mean + 180.0)) % 360.0
            rec.update({
                "dr_m": round(dr_m, 0), "dr_azimuth_deg": round(dr_az, 1),
                "dr_projection_on_line": round(float(np.cos(np.radians(az_mean - line_az))), 3),
                "angle_to_independent_bearing_deg": round(angle_between(dr_az, line_az), 1),
            })
        report["days"][day] = rec

    # ---------------------------------------------------------------- prediction: parallel vs perpendicular
    rows = []
    for day, rec in report["days"].items():
        if not rec.get("usable") or rec.get("lag_median_s") is None:
            continue
        rows.append({"day": day,
                     "projection": float(np.cos(np.radians(rec["azimuth_deg_mean"] - line_az))),
                     "lags_s": [x for x in rec["lags_s"] if x != 0],
                     "lag_median_s": rec["lag_median_s"]})
    for g, lo, hi in (("parallel", 0.71, 1.01), ("oblique", 0.26, 0.71), ("perpendicular", -0.01, 0.26)):
        sel = [r for r in rows if lo <= abs(r["projection"]) < hi]
        agree = []
        for r in sel:
            pred = np.sign(r["projection"])
            if pred == 0 or not r["lags_s"]:
                continue
            agree.append(float(np.mean([np.sign(x) == pred for x in r["lags_s"]])))
        report["prediction"][g] = {
            "days": [r["day"] for r in sel],
            "n_days": len(sel), "n_windows": int(sum(len(r["lags_s"]) for r in sel)),
            "sign_agreement_mean": round(float(np.mean(agree)), 3) if agree else None,
            "days_majority_agree": int(sum(1 for a in agree if a > 0.5)),
        }
    if len(rows) > 3:
        proj = np.array([r["projection"] for r in rows])
        taus = np.array([r["lag_median_s"] for r in rows])
        report["prediction"]["correlation_lag_vs_projection"] = {
            "pearson_r": round(float(np.corrcoef(proj, taus)[0, 1]), 3),
            "n_days": len(rows),
        }

    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {OUT.relative_to(REPO)}")
    print(f"independent building bearing {line_az:.1f} deg (Google Earth screenshot)")
    print(f"{'day':11s} {'pairs':>5s} {'H m':>6s} {'omega':>11s} {'w m/s':>6s} "
          f"{'az':>5s} {'circstd':>7s} {'tau s':>6s} {'dr m':>7s} {'dr az':>6s} {'proj':>5s}")
    for day in sorted(report["days"]):
        r = report["days"][day]
        if not r.get("usable"):
            print(f"{day:11s} {r['pairs']:5d}   (not enough pairs)")
            continue
        print(f"{day:11s} {r['pairs']:5d} {r['h_median_m']:6.0f} {r['omega_rad_s_median']:11.6f} "
              f"{r['wind_mps_median']:6.2f} {r['azimuth_deg_mean']:5.0f} "
              f"{r['azimuth_circstd_deg']:7.1f} {r['lag_median_s']:6.0f} "
              f"{r.get('dr_m', float('nan')):7.0f} {r.get('dr_azimuth_deg', float('nan')):6.0f} "
              f"{r.get('dr_projection_on_line', float('nan')):5.2f}")
    for g, v in report["prediction"].items():
        if g == "correlation_lag_vs_projection":
            print(f"correlation lag vs projection: r={v['pearson_r']} on {v['n_days']} days")
        else:
            print(f"{g:14s} days {v['n_days']:2d} windows {v['n_windows']:3d} "
                  f"sign agreement {v['sign_agreement_mean']} days majority {v['days_majority_agree']}")
    make_figure(report, line_az, FIG)
    return report


if __name__ == "__main__":
    main()
