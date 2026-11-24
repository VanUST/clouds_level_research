# PURPOSE: Localise the sign inversion. Physics fixes the sign in advance: a LOWER cloud
#          gives a LARGER disparity (du ~ fB/H), so rho(du, H_ref) must be negative. It is
#          +0.427 in the 23-day series, and v1 had +0.663, so the defect survived a complete
#          geometry change. This script splits the correlation into its between-day part, its
#          within-day part (daily level removed from both series), the texture confound (match
#          count), the days with no layer change, and a direct two-date sign check.
# INPUTS: experiments/v2/series_23days.json (the 11060-frame series), the daily DOL-2 files.
# OUTPUTS: experiments/v2/inversion_localisation.json (deterministic), tables on stdout.
# KEYWORDS: inversion, sign, between_day, within_day, texture, tracked_reference
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
OUT = REPO / "experiments" / "v2" / "inversion_localisation.json"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 5:
        return float("nan"), int(len(a))
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return (float((ra * rb).sum() / den) if den else float("nan")), int(len(a))


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.reference.layers import physical_gate, track_day
    from cbh.sources.ceilometer import parse_ceilometer_log

    series = json.loads(SERIES.read_text())
    rows = [f for f in series["frames"]
            if isinstance(f.get("du_med_px"), (int, float)) and f.get("h_ref") is not None]
    report = {"frames": len(rows), "physics_sign": "negative: lower cloud -> larger du",
              "days": sorted({r["day"] for r in rows})}

    # layer changes per day, from the tracker
    switches = {}
    for day in report["days"]:
        try:
            samples = sorted(parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")),
                             key=lambda s: s.time)
        except FileNotFoundError:
            continue
        _slots, events = track_day(samples, physical_gate())
        switches[day] = len(events)
    report["layer_switches_per_day"] = switches

    # 1) between-day: day medians of du and of the reference height, same frames
    by_day = {}
    for day in report["days"]:
        d = [r for r in rows if r["day"] == day]
        if len(d) < 5:
            continue
        by_day[day] = {"frames": len(d),
                       "du_median": float(np.median([r["du_med_px"] for r in d])),
                       "href_median": float(np.median([r["h_ref"] for r in d])),
                       "n_median": float(np.median([r["n"] for r in d])),
                       "switches": switches.get(day)}
    days = sorted(by_day)
    du_d = [by_day[d]["du_median"] for d in days]
    hr_d = [by_day[d]["href_median"] for d in days]
    rho_b, n_b = spearman(du_d, hr_d)
    report["between_day"] = {"days": len(days), "rho": round(rho_b, 3), "n": n_b,
                             "per_day": {d: {"du": round(by_day[d]["du_median"], 2),
                                             "h_ref": round(by_day[d]["href_median"], 1),
                                             "n": round(by_day[d]["n_median"], 1),
                                             "switches": by_day[d]["switches"]} for d in days}}

    # 2) within-day: remove the daily level from both series on the same frames
    du_r, hr_r, n_r = [], [], []
    for r in rows:
        base = by_day.get(r["day"])
        if not base:
            continue
        du_r.append(r["du_med_px"] - base["du_median"])
        hr_r.append(r["h_ref"] - base["href_median"])
        n_r.append(r["n"] - base["n_median"])
    rho_w, n_w = spearman(du_r, hr_r)
    report["within_day"] = {"rho": round(rho_w, 3), "n": n_w,
                            "vs_between_day": round(rho_w - rho_b, 3)}

    # 3) texture confound: residuals of du against residuals (and levels) of the match count
    rho_tex_res, n_tex = spearman(du_r, n_r)
    rho_tex_day, _ = spearman(du_d, [by_day[d]["n_median"] for d in days])
    rho_ref_tex, _ = spearman(hr_d, [by_day[d]["n_median"] for d in days])
    report["texture_confound"] = {"rho_du_residual_vs_n_residual": round(rho_tex_res, 3),
                                  "n": n_tex,
                                  "rho_day_du_vs_day_n": round(rho_tex_day, 3),
                                  "rho_day_href_vs_day_n": round(rho_ref_tex, 3)}

    # 4) days with no layer change at all
    stable = [d for d in days if switches.get(d) == 0]
    if len(stable) >= 3:
        rho_s, n_s = spearman([by_day[d]["du_median"] for d in stable],
                              [by_day[d]["href_median"] for d in stable])
        report["stable_days"] = {"days": stable, "rho": round(rho_s, 3), "n": n_s}
    else:
        report["stable_days"] = {"days": stable,
                                 "rho": None, "note": "fewer than 3 days with zero layer changes"}

    # 5) direct sign check: the lowest-reference day against the highest-reference day
    low = min(days, key=lambda d: by_day[d]["href_median"])
    high = max(days, key=lambda d: by_day[d]["href_median"])
    report["direct_sign_check"] = {
        "low_day": {"day": low, "h_ref": round(by_day[low]["href_median"], 1),
                    "du": round(by_day[low]["du_median"], 2)},
        "high_day": {"day": high, "h_ref": round(by_day[high]["href_median"], 1),
                     "du": round(by_day[high]["du_median"], 2)},
        "expected": "the low day must have the LARGER du",
        "observed": ("low day has the larger du" if by_day[low]["du_median"] > by_day[high]["du_median"]
                     else "HIGH day has the larger du: sign error in the data or the model")}
    # 6) does the FITTED height show the same inversion at day level?
    h_day = {}
    for day in days:
        d = [r["H_m"] for r in rows if r["day"] == day and "H_m" in r]
        if len(d) >= 5:
            h_day[day] = float(np.median(d))
    rho_fit, n_fit = spearman([h_day[d] for d in days if d in h_day],
                              [by_day[d]["href_median"] for d in days if d in h_day])
    report["fitted_height_vs_reference_days"] = {"rho": round(rho_fit, 3), "n": n_fit,
                                                 "days": {d: round(h_day[d], 0) for d in h_day}}
    report["verdict"] = ("between-day" if rho_b > 0 and rho_w < 0 else
                         "within-day" if rho_b < 0 and rho_w > 0 else
                         "both" if rho_b > 0 and rho_w > 0 else "neither")
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print("between-day rho", round(rho_b, 3), "n", n_b)
    print("within-day rho", round(rho_w, 3), "n", n_w)
    print("texture:", report["texture_confound"])
    print("stable days:", report["stable_days"])
    print("direct:", report["direct_sign_check"]["low_day"], report["direct_sign_check"]["high_day"])
    print("  ->", report["direct_sign_check"]["observed"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
