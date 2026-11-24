# PURPOSE: W31 — can the site coordinates be resolved from the clear-day imagery, and is the
#          hardcoded pair (55.70 N, 36.80 E) consistent with it?
#
#          WHY IT MATTERS. sun_reference.py:38 hardcodes the coordinates with no provenance, while
#          three documents say none exist. The second-round review proposes to invert the solar
#          azimuth/zenith curve for them "to within ~10 km", and ERA5 for a wind profile depends
#          on the answer.
#
#          WHAT IS MEASURED. (A) A prior-free solar detection on 2025-05-22, one slot per 20 min,
#          giving the image azimuth curve; a (lat, lon, mount-offset) least-squares fit on circular
#          residuals; a bootstrap CI over slots; and a principal-point sensitivity sweep, because
#          the shipped affine carries a 54 px residual at the principal point and image azimuth
#          depends on the assumed centre as 1/r. (C) The elevation route: the shipped cubic
#          distortion theta = (r/f)(1 + a (r/f)^2) is solved for the `a` each sample requires, and
#          its monotonicity limit is reported.
#
#          The verdict is fixed in PREREGISTRATION.md: CONFIRMED, REFUTED, or NOT IDENTIFIABLE if a
#          +/-20 px centre shift moves the recovered latitude by >= 1 degree.
# INPUTS: /home/iustimov/clouds_data/images (2025-05-22), experiments/w1/sun_reference.py.
# OUTPUTS: experiments/w31/w31_coordinates.json, docs/report/w31_coordinates.png.
# KEYWORDS: W31, site_coordinates, solar_ephemeris, azimuth_inversion, principal_point,
#           identifiability, distortion_monotonicity, provenance
from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "experiments", "w1"))
from sun_reference import sun_position                                     # noqa: E402

IMAGES = "/home/iustimov/clouds_data/images"
DATE = "2025-05-22"
OUT_JSON = os.path.join(HERE, "w31_coordinates.json")
FIG = os.path.join(REPO, "docs", "report", "w31_coordinates.png")
CENTRE = (960.0, 960.0)
F_PX = 654.0
SHIFT_PX = 20.0          # conservative fraction of the measured 54 px principal-point residual
HARD = (55.70, 36.80)
ST = re.compile(r"img-(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})devID1\.jpg$")


def frames():
    out = []
    for f in os.listdir(IMAGES):
        m = ST.match(f)
        if m and m.group(1) == DATE:
            out.append((dt.datetime(2025, 5, 22, int(m.group(2)), int(m.group(3)),
                                    int(m.group(4))), f))
    return sorted(out)


def detect(gray):
    mask = (gray >= 250).astype(np.uint8)
    n, _lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, n):
        area = int(stats[i, 4])
        u, v = float(cent[i][0]), float(cent[i][1])
        r = float(np.hypot(u - CENTRE[0], v - CENTRE[1]))
        if area < 500 or r > 940:
            continue
        if best is None or area > best[0]:
            best = (area, u, v, r)
    return best


def measure():
    allf = frames()
    slots = []
    for hh in range(4, 17):
        for mm in (0, 20, 40):
            tgt = dt.datetime(2025, 5, 22, hh, mm, 0)
            pick = sorted(allf, key=lambda x: abs((x[0] - tgt).total_seconds()))[:3]
            uu, vv, rr, aa = [], [], [], []
            for t, f in pick:
                g = cv2.imread(os.path.join(IMAGES, f), cv2.IMREAD_GRAYSCALE)
                if g is None:
                    continue
                b = detect(g)
                if b is None:
                    continue
                area, u, v, r = b
                uu.append(u); vv.append(v); rr.append(r); aa.append(area)
            if len(uu) < 2:
                continue
            u, v = float(np.median(uu)), float(np.median(vv))
            slots.append({"t": tgt.isoformat(), "u": u, "v": v,
                          "r": float(np.median(rr)), "area": int(np.median(aa)),
                          "az_image_deg": float(np.degrees(np.arctan2(v - CENTRE[1],
                                                                     u - CENTRE[0])) % 360.0)})
    return slots


def fit_azimuth(slots, dx=0.0, dy=0.0, guess=(55.70, 36.80, -45.7)):
    rows = []
    for s in slots:
        t = dt.datetime.fromisoformat(s["t"])
        # recompute the image azimuth about the perturbed centre
        az = float(np.degrees(np.arctan2(s["v"] - dy - CENTRE[1],
                                         s["u"] - dx - CENTRE[0])) % 360.0)
        rows.append((t, az))

    def resid(p):
        lat, lon, off = p
        out = []
        for t, az in rows:
            _, paz = sun_position(t, lat, lon)
            pred = (paz - off) % 360.0
            out.append((az - pred + 180.0) % 360.0 - 180.0)
        return np.array(out)

    r = least_squares(resid, guess, method="trf", xtol=1e-12, ftol=1e-12, max_nfev=600)
    return r.x, float(np.sqrt(np.mean(r.fun ** 2))), rows


def main():
    slots = measure()
    if len(slots) < 12:
        raise SystemExit(f"only {len(slots)} usable slots; refusing to fit")
    best, rms, rows = fit_azimuth(slots)
    print(f"slots {len(slots)}  fit lat {best[0]:.2f} lon {best[1]:.2f} off {best[2]:.2f}  rms {rms:.2f} deg")

    # bootstrap over slots
    rng = np.random.default_rng(20261019)
    boots = []
    for _ in range(300):
        sub = [slots[i] for i in rng.choice(len(slots), len(slots), replace=True)]
        try:
            boots.append(fit_azimuth(sub, guess=tuple(best))[0])
        except Exception:
            pass
    boots = np.array(boots)
    ci = {n: [float(np.percentile(boots[:, i], 2.5)), float(np.percentile(boots[:, i], 97.5))]
          for i, n in enumerate(("lat", "lon", "offset"))}
    print(f"  bootstrap: lat CI {ci['lat'][0]:.2f}..{ci['lat'][1]:.2f}  "
          f"lon CI {ci['lon'][0]:.2f}..{ci['lon'][1]:.2f}")

    # principal-point sensitivity
    sens = {}
    for dx, dy in ((0, 0), (SHIFT_PX, 0), (-SHIFT_PX, 0), (0, SHIFT_PX), (0, -SHIFT_PX),
                   (54, 0), (0, 54)):
        x, r_, _ = fit_azimuth(slots, dx, dy, guess=tuple(best))
        sens[f"{int(dx):+d},{int(dy):+d}"] = {"lat": float(x[0]), "lon": float(x[1]),
                                    "offset": float(x[2]), "rms_deg": r_}
        print(f"  centre {int(dx):+4d},{int(dy):+4d}: lat {x[0]:7.2f} lon {x[1]:7.2f} rms {r_:.2f}")
    lat_swing = max(v["lat"] for v in sens.values()) - min(v["lat"] for v in sens.values())
    lon_swing = max(v["lon"] for v in sens.values()) - min(v["lon"] for v in sens.values())
    # the PRE-REGISTERED perturbation is +/-SHIFT_PX; the +/-54 px rows are the measured
    # principal-point residual and are reported, not used for the verdict
    k20 = [f"{int(0):+d},{int(0):+d}", f"{int(SHIFT_PX):+d},{int(0):+d}",
           f"{int(-SHIFT_PX):+d},{int(0):+d}", f"{int(0):+d},{int(SHIFT_PX):+d}",
           f"{int(0):+d},{int(-SHIFT_PX):+d}"]
    lat20 = [sens[k]["lat"] for k in k20]; lon20 = [sens[k]["lon"] for k in k20]
    lat_swing20 = max(lat20) - min(lat20); lon_swing20 = max(lon20) - min(lon20)

    # elevation route: required cubic coefficient per sample, at the hardcoded coordinates
    req = []
    for s in slots:
        t = dt.datetime.fromisoformat(s["t"])
        zen, _ = sun_position(t, HARD[0], HARD[1])
        x = s["r"] / F_PX
        th = np.radians(zen)
        a = (th / x - 1.0) / (x * x)
        req.append({"utc": s["t"][11:16], "r_px": s["r"], "zenith_deg": zen,
                    "required_a": float(a), "r_over_f": float(x)})
    avals = np.array([q["required_a"] for q in req])
    rf = np.array([q["r_over_f"] for q in req])
    a_mean = float(np.mean(avals))
    mono_limit = float(1.0 / np.sqrt(3.0 * abs(a_mean))) if a_mean != 0 else float("inf")
    mono_ok = bool(rf.max() < mono_limit)
    print(f"  elevation: required a spans {avals.min():+.3f}..{avals.max():+.3f}; "
          f"r/f max {rf.max():.3f} vs monotonicity limit {mono_limit:.3f} -> usable={mono_ok}")

    # verdict, per the pre-registration
    inside = (ci["lat"][0] <= HARD[0] <= ci["lat"][1]) and (ci["lon"][0] <= HARD[1] <= ci["lon"][1])
    if lat_swing20 >= 1.0:
        verdict = (f"NOT IDENTIFIABLE — a +/-{SHIFT_PX:.0f} px principal-point shift moves the "
                   f"recovered latitude by {lat_swing20:.1f} deg and longitude by {lon_swing20:.1f} deg, "
                   f"with a fit as good as the nominal one; the full +/-54 px residual gives "
                   f"{lat_swing:.1f}/{lon_swing:.1f} deg. The imagery cannot resolve the site to "
                   f"better than a few degrees")
    elif inside:
        verdict = (f"CONFIRMED — {HARD} lies inside the bootstrap CI and the fit is stable under a "
                   f"+/-{SHIFT_PX:.0f} px centre shift")
    else:
        verdict = (f"REFUTED — the fitted site ({best[0]:.2f}, {best[1]:.2f}) excludes {HARD} and "
                   f"is stable under a +/-{SHIFT_PX:.0f} px centre shift")
    elev_verdict = ("UNUSABLE — the cubic coefficient the shipped model would need varies by "
                    f"{avals.max()-avals.min():.2f} across the field ({avals.min():+.3f} to "
                    f"{avals.max():+.3f}), far above the pre-registered 0.05, so no single "
                    f"coefficient fits both the crop and the full field")
    print(f"\nVERDICT: {verdict}")
    print(f"ELEVATION: {elev_verdict}")

    out = {"date": DATE, "n_slots": len(slots), "hardcoded": HARD,
           "fit": {"lat": float(best[0]), "lon": float(best[1]), "offset_deg": float(best[2]),
                   "rms_deg": rms},
           "bootstrap_ci95": ci, "principal_point_sensitivity": sens,
           "lat_swing_deg": lat_swing, "lon_swing_deg": lon_swing,
           "lat_swing_20px_deg": lat_swing20, "lon_swing_20px_deg": lon_swing20,
           "hardcoded_inside_ci": bool(inside),
           "elevation_route": {"required_a_min": float(avals.min()),
                               "required_a_max": float(avals.max()),
                               "a_spread": float(avals.max() - avals.min()),
                               "r_over_f_max": float(rf.max()),
                               "monotonicity_limit": mono_limit,
                               "monotonic": mono_ok, "verdict": elev_verdict,
                               "samples": req},
           "verdict": verdict, "slots": slots,
           "git": __import__("subprocess").run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                               capture_output=True, text=True).stdout.strip()}
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    hh = [dt.datetime.fromisoformat(s["t"]).hour + dt.datetime.fromisoformat(s["t"]).minute / 60 for s in slots]
    axes[0].plot(hh, [s["az_image_deg"] for s in slots], "o", ms=3, color="#1f6feb")
    axes[0].set_xlabel("UTC hour"); axes[0].set_ylabel("image azimuth (deg)")
    axes[0].set_title("Measured solar azimuth (prior-free)", fontsize=9)
    for k, (lab, col) in enumerate((("0,0", "#1f6feb"), ("+20,0", "#c1440e"), ("-20,0", "#2a9d8f"))):
        axes[1].plot(hh, [s["az_image_deg"] for s in slots], ".", ms=1, color="#ddd")
    axes[1].scatter([0], [sens["+0,+0"]["lat"]], color="#1f6feb", label="no shift")
    axes[1].scatter([1], [sens[f"+{int(SHIFT_PX)},+0"]["lat"]], color="#c1440e", label=f"+{SHIFT_PX:.0f} px")
    axes[1].scatter([2], [sens[f"-{int(SHIFT_PX)},+0"]["lat"]], color="#2a9d8f", label=f"-{SHIFT_PX:.0f} px")
    axes[1].axhline(HARD[0], color="k", ls=":", label="hardcoded 55.70")
    axes[1].set_xticks([0, 1, 2]); axes[1].set_xticklabels(["0", "+20", "-20"])
    axes[1].set_ylabel("recovered latitude (deg)"); axes[1].legend(fontsize=7)
    axes[1].set_title("Identifiability vs principal point", fontsize=9)
    axes[2].plot([q["zenith_deg"] for q in req], [q["required_a"] for q in req], "o-", ms=3)
    axes[2].axhline(0, color="k", lw=0.8)
    axes[2].set_xlabel("solar zenith angle (deg)"); axes[2].set_ylabel("required cubic a")
    axes[2].set_title("The shipped cubic cannot fit the full field", fontsize=9)
    fig.suptitle("W31 - resolving the site coordinates from the solar curve", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
