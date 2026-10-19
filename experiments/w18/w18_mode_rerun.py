# PURPOSE: Re-run W9's cross-validation with the mode statistic corrected for the two defects
#          recorded in experiments/w18/PREREGISTRATION.md, and report whether R-47 ("the mode
#          estimator is correctly signed out of sample, +0.217") survives.
#
#          D1 — the mode branch of w9_cv.estimate omits the negation the median/p25 branches
#               apply, so its rho carried the opposite sign convention to the banner
#               "POSITIVE rho is the correct sign".
#          D2 — lowest_prominent_mode's bandwidth floor is 25.0 in a parameter named
#               `bandwidth_m` (metres), but W9/W10 pass DISPARITY IN PIXELS, where 25 px is a
#               near-total smoothing of a ~37 px-wide distribution.
#
#          NOTHING ELSE CHANGES. main() runs untouched: same CV schemes, folds, seed,
#          corrections and other estimators. Only `estimate` is replaced.
#
#          ARTEFACT SAFETY. w9_cv.main() writes experiments/w9/w9_cv.json and
#          docs/report/w9_cv.png. Both are backed up first and restored afterwards; the patched
#          outputs are written under experiments/w18/.
# INPUTS: experiments/w9/w9_cv.py and the dumps it loads.
# OUTPUTS: experiments/w18/w18_mode_rerun.json, w18_mode_v1.json, w18_mode_v2.json, plus the
#          protected copies w9_cv.recorded.json / .png.
# KEYWORDS: w9_rerun, mode_sign_convention, bandwidth_units, R47, out_of_sample, harness_defect
from __future__ import annotations

import importlib
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
W9 = os.path.join(REPO, "experiments", "w9")
sys.path.insert(0, W9)
sys.path.insert(0, os.path.join(REPO, "src"))

RECORDED_JSON = os.path.join(W9, "w9_cv.json")
RECORDED_PNG = os.path.join(REPO, "docs", "report", "w9_cv.png")
BACKUP_JSON = os.path.join(HERE, "w9_cv.recorded.json")
BACKUP_PNG = os.path.join(HERE, "w9_cv.recorded.png")
OUT_JSON = os.path.join(HERE, "w18_mode_rerun.json")

BW_PRIMARY = 0.75      # px, pre-registered


# PURPOSE: Build the corrected estimator: mode negated (D1) with an explicit bandwidth (D2).
# INPUTS: bandwidth_px (float or None for the function's own default).
# OUTPUTS: callable (du, est) -> height-ordered statistic, NaN when unavailable.
# KEYWORDS: corrected_estimator, negated_mode, explicit_bandwidth
def make_estimator(W, bandwidth_px):
    def estimate(du, est):
        if len(du) < 50:
            return np.nan
        if est == "median":
            return float(-np.median(du))
        if est == "p25":
            return float(-np.percentile(du, 25))
        h, _ = W.lowest_prominent_mode(du, bandwidth_m=bandwidth_px)
        # D1 FIX: negate, exactly as the median and p25 branches do, so every rho shares
        # the height-ordered convention the module banner states.
        return np.nan if h is None else float(-h)
    return estimate


# PURPOSE: Run w9_cv.main() with a patched estimator and capture its results, restoring the
#          recorded artefacts afterwards.
# INPUTS: label (str), bandwidth_px (float or None).
# OUTPUTS: the results dict written by the run.
# KEYWORDS: run, capture, restore
def run_variant(label, bandwidth_px):
    shutil.copy(RECORDED_JSON, BACKUP_JSON)
    shutil.copy(RECORDED_PNG, BACKUP_PNG)
    print(f"\n{'='*78}\nVARIANT {label}: corrected mode, bandwidth_m={bandwidth_px}\n{'='*78}")
    import w9_cv as W
    importlib.reload(W)
    W.estimate = make_estimator(W, bandwidth_px)
    W.main()
    data = json.load(open(RECORDED_JSON))
    json.dump(data, open(os.path.join(HERE, f"w18_mode_{label}.json"), "w"), indent=1)
    shutil.copy(BACKUP_JSON, RECORDED_JSON)
    shutil.copy(BACKUP_PNG, RECORDED_PNG)
    print(f"[{label}] recorded artefacts restored")
    return data


# PURPOSE: Summarise a variant's mode and median level rho by scheme.
# INPUTS: results dict.
# OUTPUTS: dict scheme -> {"mode_best_level_rho", "mode_best_correction", "median_range"}.
# KEYWORDS: summarise, level_rho, mode, median
def summarise(data):
    out = {}
    for scheme in ("random (leaks)", "blocked", "blocked+embargo"):
        modes = [(v["level_rho"], v["correction"]) for k, v in data["results"].items()
                 if v["scheme"] == scheme and v["estimator"] == "mode" and np.isfinite(v["level_rho"])]
        meds = [v["level_rho"] for v in data["results"].values()
                if v["scheme"] == scheme and v["estimator"] == "median" and np.isfinite(v["level_rho"])]
        if modes:
            best = max(modes)
            out[scheme] = {"mode_best_level_rho": float(best[0]),
                           "mode_best_correction": best[1],
                           "median_min": float(min(meds)) if meds else float("nan"),
                           "median_max": float(max(meds)) if meds else float("nan")}
    return out


def main():
    print("recorded W9 verdict:", json.load(open(RECORDED_JSON)).get("verdict", "")[:120])
    out = {"defects": {
        "D1": "w9_cv.estimate mode branch omits the negation applied to median/p25; "
              "the module banner states positive rho is the correct sign",
        "D2": "lowest_prominent_mode bandwidth floor is 25.0 in `bandwidth_m` (metres); "
              "W9/W10 pass disparity in pixels"},
        "variants": {}}

    v2 = run_variant("v2", BW_PRIMARY)
    s2 = summarise(v2)
    out["variants"]["v2_sign_and_bandwidth"] = {
        "bandwidth_px": BW_PRIMARY, "verdict": v2.get("verdict"), "by_scheme": s2}

    v1 = run_variant("v1", None)
    s1 = summarise(v1)
    out["variants"]["v1_sign_only_default_bandwidth"] = {
        "bandwidth_px": None, "verdict": v1.get("verdict"), "by_scheme": s1}

    print("\n" + "=" * 78)
    print("R-47 test: does the CORRECTED mode stay correctly signed out of sample?")
    for name, s in (("v2 (sign+bandwidth)", s2), ("v1 (sign only)", s1)):
        b = s.get("blocked+embargo", {})
        rho = b.get("mode_best_level_rho", float("nan"))
        verdict = ("R-47 SURVIVES" if rho > 0 else "R-47 IS A CONVENTION ARTIFACT (mode inverted)")
        print(f"  {name:<22} blocked+embargo mode level rho {rho:+.3f} "
              f"({b.get('mode_best_correction','-')})  -> {verdict}")
        print(f"      median range over corrections {b.get('median_min', float('nan')):+.3f} .. "
              f"{b.get('median_max', float('nan')):+.3f}")
    out["r47_test"] = {name: ("survives" if s.get("blocked+embargo", {}).get("mode_best_level_rho", -1) > 0
                              else "convention_artifact")
                       for name, s in (("v2", s2), ("v1", s1))}
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()
