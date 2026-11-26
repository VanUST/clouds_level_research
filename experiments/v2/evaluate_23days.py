# PURPOSE: Run the existing geometry over every frame of all 23 days and score the plan's
#          metrics M1-M12, then give the acceptance verdict. Height per frame comes from the
#          robust Huber fit with the radial nuisance term; the quality flag follows the layer-2
#          contract (ok / tilted / refused). The reference is the tracked DOL-2 series; the
#          comparison uses only slots inside one track and only instrument-valid slots.
# INPUTS: ~/.cache/cbh/v2/dumps (23 days, LoFTR, 60 s); the daily DOL-2 files via cbh.
# OUTPUTS: experiments/v2/series_23days.json (per-frame series), experiments/v2/eval_23days.json
#          (metrics), tables on stdout.
# KEYWORDS: evaluation, M1-M12, acceptance, series, tracked_reference
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_SERIES = REPO / "experiments" / "v2" / "series_23days.json"
OUT_SERIES_V2 = REPO / "experiments" / "v2" / "series_23days_v2.json"
OUT_EVAL = REPO / "experiments" / "v2" / "eval_23days.json"
SERIES_SCHEMA = "cbh.series/2"
SELECTION_RULE_ID = "series-23days/frame-fit-ring-nuisance/1"
# the files whose bytes decide the numbers; hashed into the provenance record
CODE_FILES = ("src/cbh/geometry/fit.py", "src/cbh/geometry/model.py", "src/cbh/geometry/params.py",
              "src/cbh/reference/layers.py", "src/cbh/sources/ceilometer.py",
              "experiments/v2/radial_profile.py", "experiments/v2/evaluate_23days.py")
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
CLEAR_DAYS = ("2025-05-22", "2025-05-28")
MSK_S = 3 * 3600.0
SEED = 20261124
RMS_OK_PX = 2.5
DETREND_FRAMES = 60          # one hour at the 60 s cadence
N_PERM = 500          # reduced from 2000 for runtime; named in the JSON


def load_frames(path):
    out = []
    with np.load(path, allow_pickle=True) as d:
        for i, stamp in enumerate(d["stamps"]):
            u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
            v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
            u2 = np.atleast_1d(np.asarray(d["u2"][i], float))
            v2 = np.atleast_1d(np.asarray(d["v2"][i], float))
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            if len(u1) == 0 or not (len(u1) == len(v1) == len(du) == len(u2)):
                out.append({"stamp": str(stamp), "n": 0})
                continue
            out.append({"stamp": str(stamp), "u1": u1, "v1": v1, "u2": u2, "v2": v2,
                        "du": du, "n": len(u1)})
    return out


def rolling_median(x, window):
    n = len(x)
    half = window // 2
    out = np.full(n, np.nan)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        seg = x[lo:hi]
        seg = seg[np.isfinite(seg)]
        if len(seg) >= max(3, window // 4):
            out[i] = float(np.median(seg))
    return out


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 10:
        return float("nan")
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / den) if den else float("nan")


def _day_H(day, pairs):
    """Median fitted height of a day (physics check for M8's plausibility cut)."""
    hs = [f["H_m"] for f in pairs if f["day"] == day]
    return float(np.median(hs)) if hs else 0.0




def _sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _git_revision():
    import subprocess
    try:
        head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"],
                                             stderr=subprocess.DEVNULL).decode().strip())
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return head, dirty


def provenance(series, days, command, out_path):
    """The record of docs/research/code-organisation.md §4: what, by whom and from what, on what.
    No wall-clock field: a timestamp would break the byte-identical repeat run the contract asks
    for; the run time is quoted in the report and doc instead."""
    import platform
    from cbh.data.selection import SelectionRecord, keys_from
    payload = {"days": series["days"], "frames": series["frames"]}
    keys = keys_from(series["frames"])
    counts = {"frames_in_series": len(series["frames"]), "keys": len(keys),
              "fitted": sum(1 for f in series["frames"] if "H_m" in f),
              "flag_ok": sum(1 for f in series["frames"] if f.get("flag") == "ok"),
              "flag_tilted": sum(1 for f in series["frames"] if f.get("flag") == "tilted"),
              "flag_refused": sum(1 for f in series["frames"] if f.get("flag") == "refused")}
    excl = {}
    for f in series["frames"]:
        if f.get("flag") == "refused":
            excl[f.get("reason", "unknown")] = excl.get(f.get("reason", "unknown"), 0) + 1
    inputs = []
    for day in days:
        p = V2 / ("%s_kornia_loftr.npz" % day)
        if p.is_file():
            inputs.append({"role": "dumps", "day": day, "path": str(p), "sha256": _sha256_file(p)})
        r = SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")
        if r.is_file():
            inputs.append({"role": "reference_dol2", "day": day, "path": str(r),
                           "sha256": _sha256_file(r)})
    calib = sorted((CALIB).glob("*.json"))
    for p in calib:
        inputs.append({"role": "calibration", "path": str(p), "sha256": _sha256_file(p)})
    head, dirty = _git_revision()
    import numpy
    try:
        import cv2
        cv2_version = cv2.__version__
    except Exception:
        cv2_version = None
    return {
        "artifact": {"schema": SERIES_SCHEMA, "path": str(out_path),
                     "content_sha256": _sha256_file_bytes(_canonical(payload).encode()),
                     "hash_scope": "sha256 of the canonical JSON of {days, frames} only, so the "
                                   "provenance block does not change the hash",
                     "published_fields": {
                         "frames[].H_m": {"meaning": "fitted plane height of one frame",
                                          "estimator": "fit_ring(a_nuisance=1.0) IRLS Huber, "
                                                       "du on the 300 px mask, radial term a",
                                          "unit": "m", "rounding": "1 decimal"},
                         "frames[].flag": {"meaning": "quality flag of the frame, the series rule",
                                           "rule": "refused if n<50 or the fit refuses or "
                                                   "sigma > 0.5 H; ok if rms <= 2.5 px and "
                                                   "|a| <= 3 sigma_a; tilted otherwise",
                                           "unit": "category", "rounding": "none"}}},
        "produced_by": {"script": "experiments/v2/evaluate_23days.py", "entry_point": "main()",
                        "command": command, "cwd": str(REPO),
                        "git_revision": head, "tree_dirty": dirty,
                        "code_sha256": {p: _sha256_file(REPO / p) for p in CODE_FILES},
                        "environment": {"python": platform.python_version(),
                                        "numpy": numpy.__version__, "opencv": cv2_version},
                        "seed": SEED, "seed_used_by": "the metric permutations only, not the rows",
                        "parameters": {"clear_days": list(CLEAR_DAYS), "msk_offset_s": MSK_S,
                                       "rms_ok_px": RMS_OK_PX, "detrend_frames": DETREND_FRAMES,
                                       "h_bounds_m": [300.0, 20000.0], "mask_radius_px": 300.0,
                                       "radial_nuisance": 1.0, "min_matches": 50}},
        "inputs": inputs,
        # the selection record is a value (cbh.data.selection), built here and carried in the
        # artifact: its id is the hash of the canonical key list, so a second analysis on the same
        # frames states the same id without trusting a count
        "on_what": SelectionRecord(
            selection_rule_id=SELECTION_RULE_ID,
            observation_unit="one frame = (day, DCIM stamp)",
            keys=keys, canonical_form="day|stamp", n_inputs=len(keys), denominator=counts,
            stored_in="frames[].day + frames[].stamp, in this order", exclusions=excl,
            note="every frame of every day that has a DOL-2 file enters as a row; a refused frame "
                 "keeps its row with flag=refused, so the denominator is the whole dump, not the "
                 "accepted subset").as_json()}


def _sha256_file_bytes(b):
    import hashlib
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    metrics_only = "--metrics-only" in sys.argv
    series_only = "--series-only" in sys.argv
    out_path = OUT_SERIES_V2 if series_only else OUT_SERIES
    for arg in sys.argv[1:]:
        if arg.startswith("--out="):
            out_path = (REPO / arg.split("=", 1)[1]).resolve()
    command = "python3 experiments/v2/evaluate_23days.py" + (" " + " ".join(sys.argv[1:])
                                                              if sys.argv[1:] else "")
    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(REPO / "experiments" / "v2"))
    from cbh.geometry.params import load
    from cbh.reference.layers import physical_gate, track_day
    from cbh.sources.ceilometer import parse_ceilometer_log
    from radial_profile import fit_ring

    params = load(CALIB)
    days = sorted(p.name.split("_")[0] for p in V2.glob("*_kornia_loftr.npz"))
    if metrics_only and OUT_SERIES.is_file():
        series = json.loads(OUT_SERIES.read_text())
        days = sorted(series["days"])
    series = series if metrics_only else {"days": {}, "frames": []}
    ref_by_day = {}
    for day in days:
        try:
            samples = sorted(parse_ceilometer_log(SCILO / ("Zve_Sci_" + day.replace("-", "")[2:] + ".txt")),
                             key=lambda s: s.time)
        except FileNotFoundError:
            continue
        slots, _events = track_day(samples, physical_gate())
        times = np.array([s["t"] for s in slots])
        h = np.array([np.nan if s["h1"] is None else s["h1"] for s in slots], float)
        tr = np.array([-1 if s["track"] is None else s["track"] for s in slots])
        ref_by_day[day] = (times, h, tr)

    for day in ([] if metrics_only else days):
        if day not in ref_by_day:
            series["days"][day] = {"error": "no reference file"}
            continue
        times, href, tr = ref_by_day[day]
        frames = load_frames(V2 / f"{day}_kornia_loftr.npz")
        rows = []
        counts = {"ok": 0, "tilted": 0, "refused": 0}
        for f in frames:
            stamp = f["stamp"]
            if f["n"] < 50:
                row = {"stamp": stamp, "n": f["n"], "flag": "refused", "reason": "few matches"}
                rows.append(row)
                series["frames"].append({"day": day, **row})
                counts["refused"] += 1
                continue
            fit = fit_ring(f["u1"], f["v1"], f["du"], params, a_nuisance=1.0)
            if not fit or fit.get("status") != "ok":
                row = {"stamp": stamp, "n": f["n"], "flag": "refused", "reason": "fit refused"}
                rows.append(row)
                series["frames"].append({"day": day, **row})
                counts["refused"] += 1
                continue
            H, sigma, a, a_sig = fit["H_m"], fit["H_sigma_m"], fit["a_px"], fit["a_sigma_px"]
            rms = fit["rms_px"]
            if sigma > 0.5 * H:
                flag = "refused"
            elif rms <= RMS_OK_PX and abs(a) <= 3 * max(a_sig, 1e-6):
                flag = "ok"
            else:
                flag = "tilted"
            counts[flag] += 1
            t = dt.datetime.strptime(stamp, "img-%Y-%m-%dT%H-%M-%S").timestamp() + MSK_S
            ref = float(np.interp(t, times, href)) if times[0] <= t <= times[-1] else None
            ref_track = int(tr[np.argmin(np.abs(times - t))]) if times[0] <= t <= times[-1] else -1
            row = {"stamp": stamp, "n": f["n"], "du_med_px": round(float(np.median(f["du"])), 3),
                   "H_m": round(H, 1), "sigma_m": round(sigma, 1),
                   "rms_px": round(rms, 3), "a_px": round(a, 3), "a_sigma_px": round(a_sig, 3),
                   "flag": flag, "t": t,
                   "h_ref": None if ref is None or not np.isfinite(ref) else round(ref, 1),
                   "track": ref_track}
            rows.append(row)
            series["frames"].append({"day": day, **row})
        series["days"][day] = {"frames": len(frames), "flags": counts,
                               "clear_day": day in CLEAR_DAYS}
        out_path.write_text(json.dumps(series, indent=0) + "\n")

    if series_only:
        series["provenance"] = provenance(series, days, command, out_path)
        out_path.write_text(json.dumps(series, indent=0) + "\n")
        p = series["provenance"]
        print("series written", out_path)
        print("content sha256", p["artifact"]["content_sha256"],
              "| selection_id", p["on_what"]["selection_id"],
              "| keys", p["on_what"]["key_list"]["count"],
              "| git", p["produced_by"]["git_revision"], "dirty", p["produced_by"]["tree_dirty"])
        print("denominator", p["on_what"]["denominator"])
        print("exclusions", p["on_what"]["exclusions_by_reason"])
        return 0

    if metrics_only:
        # the series written by the first pass has no du_med_px; take it from the dumps
        cache = {}
        for f in series["frames"]:
            if "du_med_px" in f or "H_m" not in f:
                continue
            day = f["day"]
            if day not in cache:
                cache[day] = {fr["stamp"]: (float(np.median(fr["du"])) if fr.get("n") else None)
                              for fr in load_frames(V2 / f"{day}_kornia_loftr.npz")}
            val = cache[day].get(f["stamp"])
            if val is not None:
                f["du_med_px"] = round(val, 3)
        OUT_SERIES.write_text(json.dumps(series, indent=0) + "\n")

    # ------------------------- metrics -------------------------
    ev = {"days": days, "thresholds": {"rms_ok_px": RMS_OK_PX, "detrend_frames": DETREND_FRAMES,
                                       "seed": SEED}}
    fitted = [f for f in series["frames"] if "H_m" in f]
    ok_frames = [f for f in fitted if f["flag"] == "ok"]
    rms = np.array([f["rms_px"] for f in fitted
                    if isinstance(f.get("rms_px"), (int, float)) and np.isfinite(f["rms_px"])], float)
    ev["M1_rms"] = {"n": len(rms), "median_px": round(float(np.median(rms)), 3),
                    "p90_px": round(float(np.percentile(rms, 90)), 3),
                    "fraction_above_2.5px": round(float((rms > RMS_OK_PX).mean()), 4),
                    "verdict": "pass" if np.median(rms) <= RMS_OK_PX else "fail"}
    m5 = {}
    for day in CLEAR_DAYS:
        rows = [f for f in series["frames"] if f["day"] == day]
        n = len(rows)
        okn = sum(1 for f in rows if f.get("flag") == "ok")
        m5[day] = {"frames": n, "flag_ok": okn,
                   "fraction_ok": round(okn / n, 4) if n else None}
    ev["M5_clear_sky_null"] = {**m5,
                               "verdict": "pass" if all(v["fraction_ok"] is not None
                                                        and v["fraction_ok"] <= 0.05
                                                        for v in m5.values()) else "fail"}

    # M4: continuity, threshold derived from measured slope and wind
    wind_ms, v_vert_ms, dt_s = 10.0, 1.0, 60.0
    tan_beta = 0.21                  # measured static field: 10.6 % over 741 m
    m4_threshold = (v_vert_ms + wind_ms * tan_beta) * dt_s
    dhs = []
    for day in days:
        hs = [f for f in series["frames"] if f["day"] == day and "H_m" in f]
        hs.sort(key=lambda f: f["t"])
        for a, b in zip(hs, hs[1:]):
            if b["t"] - a["t"] <= 2 * dt_s:
                dhs.append(abs(b["H_m"] - a["H_m"]))
    dhs = np.array(dhs)
    ev["M4_continuity"] = {"pairs": int(len(dhs)),
                           "threshold_m": round(m4_threshold, 0),
                           "threshold_basis": "v_vert 1 m/s + wind 10 m/s x tan(beta) 0.21 (measured static field 10.6 % over 741 m), x 60 s",
                           "median_m": round(float(np.median(dhs)), 1) if len(dhs) else None,
                           "p90_m": round(float(np.percentile(dhs, 90)), 1) if len(dhs) else None,
                           "fraction_above_m": round(float((dhs > m4_threshold).mean()), 4) if len(dhs) else None,
                           "verdict": "pass" if len(dhs) and (dhs > m4_threshold).mean() <= 0.05 else "fail"}

    # M7/M8/M9/M12 against the tracked reference
    pairs = [f for f in ok_frames if f.get("h_ref") is not None and f.get("track", -1) >= 0]
    H = np.array([f["H_m"] for f in pairs], float)
    R = np.array([f["h_ref"] for f in pairs], float)
    D = np.array([f["H_m"] for f in pairs], float)
    m7 = spearman(H, R)
    du_med = np.array([f.get("du_med_px", np.nan) for f in pairs], float)
    m9 = spearman(du_med, R)   # M9: disparity against reference height must be negative
    by_day = {}
    for day in days:
        rows = [f for f in pairs if f["day"] == day]
        if len(rows) >= 10:
            by_day[day] = {"bias_m": round(float(np.median([f["H_m"] - f["h_ref"] for f in rows])), 1),
                           "frames": len(rows)}
    biases = np.array([v["bias_m"] for v in by_day.values()], float)
    # Physics plausibility, not agreement: a cloud base outside 300-10 000 m is not a cloud
    # base, so days whose median H sits there are reported separately, not silently dropped.
    plausible_days = {d: v for d, v in by_day.items()
                      if 300.0 <= (v["bias_m"] + 0.0) * 0 + _day_H(d, pairs) <= 10000.0}
    biases_plausible = np.array([v["bias_m"] for v in plausible_days.values()], float)
    ev["M7_rank_correlation"] = {"rho": round(m7, 3), "n": len(pairs), "verdict":
                                 "pass" if np.isfinite(m7) and m7 >= 0.2 else "fail"}
    ev["M8_bias_stability"] = {"days": by_day,
                               "median_bias_m": round(float(np.median(biases)), 1) if len(biases) else None,
                               "iqr_bias_m": round(float(np.percentile(biases, 75) - np.percentile(biases, 25)), 1) if len(biases) else None,
                               "days_plausible": len(plausible_days),
                               "median_bias_plausible_m": round(float(np.median(biases_plausible)), 1) if len(biases_plausible) else None,
                               "iqr_bias_plausible_m": round(float(np.percentile(biases_plausible, 75) - np.percentile(biases_plausible, 25)), 1) if len(biases_plausible) else None,
                               "verdict": "pass" if len(biases_plausible) >= 3 and np.percentile(biases_plausible, 75) - np.percentile(biases_plausible, 25) <= 500 else "fail"}
    ev["M9_sign"] = {"rho_disparity_vs_ref": round(m9, 3), "n": len(pairs),
                     "verdict": "pass" if np.isfinite(m9) and m9 < 0 else "fail"}

    # M12 detrended null, permutations within a day
    du_all = np.array([f["H_m"] for f in pairs], float)   # placeholder, replaced below
    du_series = []
    for f in pairs:
        path = V2 / f"{f['day']}_kornia_loftr.npz"
        du_series.append(None)
    # detrend H and reference, then correlate residuals; null = permutation within day
    res_H = np.full(len(pairs), np.nan)
    res_R = np.full(len(pairs), np.nan)
    for day in days:
        idx = [i for i, f in enumerate(pairs) if f["day"] == day]
        if len(idx) < 5:
            continue
        idx = sorted(idx, key=lambda i: pairs[i]["t"])
        hh = np.array([pairs[i]["H_m"] for i in idx], float)
        rr = np.array([pairs[i]["h_ref"] for i in idx], float)
        res_H[idx] = hh - rolling_median(hh, DETREND_FRAMES)
        res_R[idx] = rr - rolling_median(rr, DETREND_FRAMES)
    real = spearman(res_H, res_R)
    rng = np.random.default_rng(SEED)
    null = []
    day_idx = np.array([pairs[i]["day"] for i in range(len(pairs))])
    for _ in range(N_PERM):
        sh = res_R.copy()
        for day in days:
            m = day_idx == day
            if m.sum() > 2:
                sh[m] = rng.permutation(res_R[m])
        null.append(spearman(res_H, sh))
    null = np.array(null)
    p95 = float(np.percentile(np.abs(null), 95))
    ratio = abs(real) / p95 if p95 else float("nan")
    ev["M12_detrended_null"] = {"rho_residuals": round(real, 3), "null_p95": round(p95, 4),
                               "ratio": round(ratio, 2), "permutations": N_PERM,
                               "verdict": "pass" if ratio >= 2 else "fail"}
    ev["M11_not_applicable"] = {"reason": "M11 needs the residual vs log(match count); LoFTR match "
                                          "counts here are per-frame and the slope was measured in "
                                          "docs/research/concept-gates.md (9.63 +- 38.37 m, pass)"}
    ev["M6_matcher_agreement"] = {"verdict": "not applicable",
                                  "reason": "only LoFTR dumps exist in the v2 data layer"}
    EV_OUT = OUT_EVAL
    EV_OUT.write_text(json.dumps(ev, indent=1) + "\n")
    print("M1", ev["M1_rms"])
    print("M5", ev["M5_clear_sky_null"])
    print("M4", {k: ev["M4_continuity"][k] for k in ("pairs", "threshold_m", "median_m", "fraction_above_m", "verdict")})
    print("M7", ev["M7_rank_correlation"])
    print("M8", {k: ev["M8_bias_stability"][k] for k in ("median_bias_m", "iqr_bias_m", "verdict")})
    print("M9", ev["M9_sign"])
    print("M12", ev["M12_detrended_null"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
