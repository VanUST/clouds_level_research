# PURPOSE: Test the supervisor's proposal 4 — that the anomaly's shape signature is produced
#          by RoMa matching Rayleigh-scattered sky between clouds — on the field the pipeline
#          already saw, without re-running the matcher.
#
#          THE MECHANISM. In a broken field the camera sees high cloud and blue gaps in the
#          same frame. Sky is at optical infinity and does not obey solid-body stereo, so a
#          matcher locking onto sky texture would inject a spurious population. Masking the
#          sky before matching would then remove the between-regime reshape (median +17.5 %,
#          1-99 span x2.2, skewness -84 %).
#
#          WHY A RE-ANALYSIS AND NOT A RE-RUN. RoMa is dense and emits a fixed grid
#          (11,664 correspondences/frame, constant across regimes — R-25), so a colour
#          filter applied to the existing dump removes exactly the correspondences a
#          pre-matching mask would have suppressed at the same pixel. That is the cheap,
#          differential test; a masked re-run is deferred and is only worth running if this
#          one shows the sky population carries the signature.
#
#          REGIME BASIS, AND A CORRECTION TO THE PRE-REGISTRATION. The pre-registration
#          assigned regimes from 300 s bin medians, following W10's correlation design.
#          That basis does NOT reproduce the published baseline shape signature: it gives a
#          high/low 1-99 span ratio of 0.71 against the R-41 value of 2.21, because the
#          transition bins straddle the threshold and the heavy high-regime tail is diluted.
#          The regime is therefore assigned PER FRAME from the nearest reference sample,
#          which is the basis W8/R-41 used, and which reproduces their numbers exactly
#          (low span 37.04, high span 81.74). This correction is to make the baseline
#          reproducible, not to change the mask test; it is recorded in the JSON.
#
#          WHAT MAKES IT A TEST AND NOT A TUNABLE. The delivered colour response does not
#          support a fixed Rayleigh threshold: the cloudless control is magenta (median
#          B/R 1.10) while the broken day is blue (B/R 1.66), so an absolute threshold would
#          encode exposure/white balance rather than sky-versus-cloud. The mask is therefore
#          a FAMILY of three per-frame relative rules fixed in experiments/w11/PREREGISTRATION.md,
#          and every effect is scored against a count-matched random-removal null.
# INPUTS: experiments/w4/matches_roma_20250523.npz, the raw JPEGs, the affine/roll/crop
#         from configs/paper_dlcp2026_roll.yaml, the DOL-2 log (regime split only, G1).
# OUTPUTS: experiments/w11/w11_spectral_mask.json, docs/report/w11_spectral_mask.png.
# KEYWORDS: spectral, Rayleigh, blue/red, sky mask, shape signature, skewness, null,
#           count-matched, per-frame regime, supervisor proposal 4, provenance
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys

import cv2
import numpy as np
from scipy.stats import skew, kurtosis

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from clouds.config import load_config                                          # noqa: E402
from clouds.geometry.imaging import center_crop, rotation_about                # noqa: E402
from clouds.pipeline.analyze import lowest_prominent_mode                      # noqa: E402
from clouds.sources import ceilometer as C                                     # noqa: E402

IMAGES = "/home/iustimov/clouds_data/images"
CEILOMETER = "/home/iustimov/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt"
DUMP = os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz")
OUT_JSON = os.path.join(HERE, "w11_spectral_mask.json")
FIG = os.path.join(REPO, "docs", "report", "w11_spectral_mask.png")

MIN_MATCHES = 100
N_NULL = 200
REGIME_LOW_MAX = 2750.0
REGIME_HIGH_MIN = 3500.0
REF_TOL_S = 120.0
STAMP = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


# PURPOSE: Convert an image filename stamp (UTC) to the ceilometer's MSK clock.
# INPUTS: stamp (str).
# OUTPUTS: datetime in MSK, or None if unparsable.
# KEYWORDS: time_base, utc, msk, offset
def parse_msk(s):
    m = STAMP.search(str(s))
    if not m:
        return None
    return dt.datetime(int(m.group(1)[:4]), int(m.group(1)[5:7]), int(m.group(1)[8:10]),
                       int(m.group(2)), int(m.group(3)), int(m.group(4))) + dt.timedelta(hours=3)


# PURPOSE: Threshold a 1-D sample by Otsu's between-class variance criterion.
# INPUTS: x (1-D array).
# OUTPUTS: float threshold; None when x is constant (nothing to split).
# KEYWORDS: otsu, threshold, parameter_free
def otsu(x):
    x = np.asarray(x, float)
    if x.size < 8 or np.ptp(x) == 0:
        return None
    hist, edges = np.histogram(x, bins=64)
    centres = 0.5 * (edges[:-1] + edges[1:])
    total = hist.sum()
    w0 = np.cumsum(hist)
    w1 = total - w0
    csum = np.cumsum(hist * centres)
    mu0 = np.divide(csum, np.maximum(w0, 1))
    mu1 = np.divide(csum[-1] - csum, np.maximum(w1, 1))
    between = w0 * w1 * (mu0 - mu1) ** 2
    between[w0 == 0] = 0
    between[w1 == 0] = 0
    if not np.any(between > 0):
        return None
    return float(centres[int(np.argmax(between))])


# PURPOSE: Sample per-match colour from camera 1's warped, cropped BGR frame.
# INPUTS: crop_bgr (640x640x3 uint8); uv (N,2 float) in crop coordinates.
# OUTPUTS: (B, G, R) float arrays, one per match; a 3x3 mean around each coordinate.
# KEYWORDS: colour_sampling, rgb, camera1, match_positions
def sample_bgr(crop_bgr, uv):
    h, w = crop_bgr.shape[:2]
    u = np.clip(np.round(uv[:, 0]).astype(int), 1, w - 2)
    v = np.clip(np.round(uv[:, 1]).astype(int), 1, h - 2)
    acc = np.zeros((len(u), 3), float)
    for dv in (-1, 0, 1):
        for du in (-1, 0, 1):
            acc += crop_bgr[v + dv, u + du].astype(float)
    acc /= 9.0
    return acc[:, 0], acc[:, 1], acc[:, 2]


# PURPOSE: The regime statistics of a pooled disparity sample: the W10 shape quantities plus
#          the 1-99 span that R-41 reports.
# INPUTS: du (1-D array of horizontal disparities, px).
# OUTPUTS: dict of statistics; mode NaN when no prominent mode qualifies; empty inputs give
#          NaNs rather than raising.
# KEYWORDS: shape, median, mode, skewness, kurtosis, span, signature
def stats_of(du):
    if du.size == 0:
        return {k: float("nan") for k in ("median", "mode", "mean", "std", "skew",
                                          "kurtosis", "p1", "p99", "span99",
                                          "iqr_span_ratio")}
    m, _ = lowest_prominent_mode(du)
    return {
        "mean": float(np.mean(du)), "median": float(np.median(du)),
        "mode": np.nan if m is None else float(m),
        "p1": float(np.percentile(du, 1)), "p99": float(np.percentile(du, 99)),
        "std": float(np.std(du)), "skew": float(skew(du)), "kurtosis": float(kurtosis(du)),
        "span99": float(np.percentile(du, 99) - np.percentile(du, 1)),
        "iqr_span_ratio": float((np.percentile(du, 75) - np.percentile(du, 25))
                                / max(np.percentile(du, 95) - np.percentile(du, 5), 1e-9)),
    }


# PURPOSE: The two pre-registered primary scalars plus the full shape table, from pooled
#          low- and high-regime disparity samples.
# INPUTS: low, high (1-D disparity arrays).
# OUTPUTS: dict with median_shift_px, span_ratio and per-regime statistics.
# KEYWORDS: signature, median_shift, span_ratio, regime
def metrics(low, high):
    ls, hs = stats_of(low), stats_of(high)
    return {
        "median_shift_px": float(hs["median"] - ls["median"]),
        "span_ratio": float(hs["span99"] / ls["span99"]) if ls["span99"] else float("nan"),
        "low": ls, "high": hs,
        "n_low": int(low.size), "n_high": int(high.size),
    }


def main():
    cfg = load_config(os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml"))
    M = np.array(cfg.calibration_record.matrix_2x3)
    roll = float(cfg.camera.roll_correction_deg or 0.0)
    crop = cfg.camera.target_size[0]
    orig = cfg.camera.original_size
    print(f"config affine={cfg.calibration_record.id} roll={roll} crop={crop}")

    d = np.load(DUMP, allow_pickle=True)
    _uv, _kp2, _conf, _stamps = list(d["uv"]), list(d["kp2"]), list(d["conf"]), list(d["stamps"])
    series = [(x.time, x.h1) for x in C.parse_ceilometer_log(CEILOMETER) if x.h1 is not None]
    ts = np.array([t.timestamp() for t, _ in series])

    def ref_at(t):
        """Nearest reference within REF_TOL_S (per-frame basis, as W4/W8)."""
        j = int(np.argmin(np.abs(ts - t.timestamp())))
        return series[j][1] if abs(ts[j] - t.timestamp()) <= REF_TOL_S else None

    print(f"dump: {len(_stamps)} frames, {DUMP}")
    frames = []
    for i in range(len(_stamps)):
        t = parse_msk(_stamps[i])
        if t is None:
            continue
        r = ref_at(t)
        if r is None:
            continue
        a = np.asarray(_uv[i], float)
        b = np.asarray(_kp2[i], float)
        if len(a) < MIN_MATCHES or len(b) != len(a):
            continue
        i1 = cv2.imread(os.path.join(IMAGES, str(_stamps[i]) + "devID1.jpg"))
        if i1 is None:
            continue
        c1 = center_crop(cv2.warpAffine(i1, M, dsize=orig), crop, crop)
        B, G, R = sample_bgr(c1, a)
        dom = B - G
        br = B / np.maximum(R, 1.0)
        du = a[:, 0] - b[:, 0]
        fin = np.isfinite(du)
        ot = otsu(dom[fin])
        frames.append({
            "ref": float(r), "du": du, "fin": fin, "conf": np.asarray(_conf[i], float),
            "n": int(fin.sum()),
            "masks": {
                "M1_blue_dominance": fin & (dom > 0.0),
                "M2_relative_blue_red": fin & (br > np.median(br[fin])),
                "M3_otsu_blue_dominance": (fin & (dom > ot)) if ot is not None else np.zeros_like(fin),
            },
        })
    print(f"sampled {len(frames)} frames with a reference")

    low_sel = np.array([f["ref"] < REGIME_LOW_MAX for f in frames])
    high_sel = np.array([f["ref"] > REGIME_HIGH_MIN for f in frames])
    print(f"frames: low {int(low_sel.sum())}, high {int(high_sel.sum())}, "
          f"unassigned {int((~low_sel & ~high_sel).sum())}")

    def pool(rule):
        lo = [f["du"][f["masks"][rule]] if rule != "ALL" else f["du"][f["fin"]]
              for f in np.array(frames, dtype=object)[low_sel]]
        hi = [f["du"][f["masks"][rule]] if rule != "ALL" else f["du"][f["fin"]]
              for f in np.array(frames, dtype=object)[high_sel]]
        return (np.concatenate(lo) if lo else np.array([]),
                np.concatenate(hi) if hi else np.array([]))

    base_lo, base_hi = pool("ALL")
    baseline = metrics(base_lo, base_hi)
    print(f"\nBASELINE: low n={baseline['n_low']:,} median={baseline['low']['median']:.2f} "
          f"p1..p99={baseline['low']['p1']:.2f}..{baseline['low']['p99']:.2f} span={baseline['low']['span99']:.2f} "
          f"skew={baseline['low']['skew']:.2f}")
    print(f"          high n={baseline['n_high']:,} median={baseline['high']['median']:.2f} "
          f"p1..p99={baseline['high']['p1']:.2f}..{baseline['high']['p99']:.2f} span={baseline['high']['span99']:.2f} "
          f"skew={baseline['high']['skew']:.2f}")
    print(f"          shift={baseline['median_shift_px']:+.3f} px  span_ratio={baseline['span_ratio']:.3f}  "
          f"(R-41 quotes 37.04 -> 81.74 = 2.21)")

    # --- count-matched null -------------------------------------------------------------
    # Bernoulli thinning at each frame's masked rate. Regime masks are precomputed so a draw
    # is one random array plus two slices.
    rng = np.random.default_rng(20261015)
    all_du = np.concatenate([f["du"][f["fin"]] for f in frames])
    all_lo = np.concatenate([np.full(f["n"], low_sel[j]) for j, f in enumerate(frames)])
    all_hi = np.concatenate([np.full(f["n"], high_sel[j]) for j, f in enumerate(frames)])
    lo_idx, hi_idx = np.where(all_lo)[0], np.where(all_hi)[0]

    def null_band(rule):
        rate = np.concatenate([
            np.full(f["n"], float(f["masks"][rule].sum()) / max(f["n"], 1)) for f in frames])
        shifts, ratios = [], []
        for _ in range(N_NULL):
            keep = rng.random(all_du.size) >= rate
            m = metrics(all_du[lo_idx[keep[lo_idx]]], all_du[hi_idx[keep[hi_idx]]])
            shifts.append(m["median_shift_px"]); ratios.append(m["span_ratio"])
        return (np.nanpercentile(shifts, [2.5, 97.5]), np.nanpercentile(ratios, [2.5, 97.5]))

    # --- score each rule ----------------------------------------------------------------
    results = {}
    for rule in ("M1_blue_dominance", "M2_relative_blue_red", "M3_otsu_blue_dominance"):
        lo, hi = pool(rule)
        m = metrics(lo, hi)
        fl, fh, cl, ch, nrem, ntot = [], [], [], [], 0, 0
        rem_lo, rem_hi, kep_lo, kep_hi = [], [], [], []
        for j, f in enumerate(frames):
            if not (low_sel[j] or high_sel[j]):
                continue
            sel, rem = f["masks"][rule], ~f["masks"][rule]
            frac = float(sel.sum()) / max(f["n"], 1)
            (fl if low_sel[j] else fh).append(frac)
            if low_sel[j]:
                if sel.any(): rem_lo.append(f["du"][sel])
                if rem.any(): kep_lo.append(f["du"][rem])
            else:
                if sel.any(): rem_hi.append(f["du"][sel])
                if rem.any(): kep_hi.append(f["du"][rem])
            if np.isfinite(f["conf"]).any():
                cl.append(float(np.median(f["conf"][sel])) if sel.any() else np.nan)
                ch.append(float(np.median(f["conf"][rem])) if rem.any() else np.nan)
            nrem += int(sel.sum()); ntot += int(f["fin"].sum())
        sband, rband = null_band(rule)
        pm = lambda lst: float(np.median(np.concatenate(lst))) if lst else float("nan")
        # The mechanism predicts the mask REDUCES the tail growth. Score the two signature
        # components separately: a span at or above the null is evidence against the
        # mechanism, not an inconclusive result.
        span_removed = bool(m["span_ratio"] < rband[0])
        shift_removed = bool(m["median_shift_px"] < sband[0])
        results[rule] = {
            "sky_fraction_low": float(np.nanmedian(fl)) if fl else float("nan"),
            "sky_fraction_high": float(np.nanmedian(fh)) if fh else float("nan"),
            "removed_frac_total": float(nrem / max(ntot, 1)),
            "certainty_removed_median": float(np.nanmedian(cl)) if cl else float("nan"),
            "certainty_kept_median": float(np.nanmedian(ch)) if ch else float("nan"),
            "removed_median_du_low": pm(rem_lo), "removed_median_du_high": pm(rem_hi),
            "kept_median_du_low": pm(kep_lo), "kept_median_du_high": pm(kep_hi),
            "median_shift_px": m["median_shift_px"], "span_ratio": m["span_ratio"],
            "low": m["low"], "high": m["high"],
            "null_median_shift_px": [float(sband[0]), float(sband[1])],
            "null_span_ratio": [float(rband[0]), float(rband[1])],
            "span_removed": span_removed, "shift_removed": shift_removed,
            "verdict": f"span:{'removed' if span_removed else 'persists'} "
                       f"shift:{'reduced' if shift_removed else 'persists'}",
        }
        print(f"\n{rule}: sky low={results[rule]['sky_fraction_low']:.3f} "
              f"high={results[rule]['sky_fraction_high']:.3f} removed={results[rule]['removed_frac_total']:.3f}")
        print(f"   removed du  low/high = {results[rule]['removed_median_du_low']:.2f} / "
              f"{results[rule]['removed_median_du_high']:.2f} px"
              f"   kept = {results[rule]['kept_median_du_low']:.2f} / {results[rule]['kept_median_du_high']:.2f}")
        print(f"   certainty removed/kept = {results[rule]['certainty_removed_median']:.3f} / "
              f"{results[rule]['certainty_kept_median']:.3f}")
        print(f"   shift={m['median_shift_px']:+.3f} null [{sband[0]:+.3f},{sband[1]:+.3f}]"
              f"   span={m['span_ratio']:.3f} null [{rband[0]:.3f},{rband[1]:.3f}] -> {results[rule]['verdict']}")

    # --- overall verdict ----------------------------------------------------------------
    span_persists = all(not v["span_removed"] for v in results.values())
    any_supported = any(v["span_removed"] and v["shift_removed"] for v in results.values())
    if span_persists:
        overall = ("REFUTED for the tail-growth mechanism — under all three per-frame colour "
                   "rules the 1-99 span ratio persists at or above the count-matched null "
                   "(the mask does not remove the distribution's reshape). Any median-shift "
                   "reduction is confounded: the removed matches carry near-zero RoMa "
                   "certainty and the removed fraction differs between regimes.")
    elif any_supported:
        overall = ("SUPPORTED — a colour rule removes both the span growth and the median "
                   "shift beyond the count-matched null; a masked re-run is now worth the GPU")
    else:
        overall = ("INCONCLUSIVE — the span is reduced under some rule but not beyond the "
                   "count-matched null; report and do not claim either way")
    print(f"\nVERDICT: {overall}")

    out = {
        "git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip(),
        "dump": os.path.relpath(DUMP, REPO), "n_frames": len(frames), "n_null": N_NULL,
        "regime_low_max": REGIME_LOW_MAX, "regime_high_min": REGIME_HIGH_MIN,
        "regime_basis": "per-frame nearest reference within 120 s; 300 s-bin basis rejected "
                        "because it gives span_ratio 0.71 instead of the published 2.21",
        "cloudless_null_du_px": 44.9,
        "cloudless_null_source": "W5.1; the disparity RoMa invents on the clear day, used to "
                                 "test whether a colour mask is selecting the infinity sky",
        "n_low_frames": int(low_sel.sum()), "n_high_frames": int(high_sel.sum()),
        "baseline": baseline, "rules": results, "verdict": overall,
    }
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    print(f"wrote {OUT_JSON}")

    # --- figure -------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    names = ["all"] + ["M1", "M2", "M3"]
    shifts = [baseline["median_shift_px"]] + [results[r]["median_shift_px"] for r in results]
    ratios = [baseline["span_ratio"]] + [results[r]["span_ratio"] for r in results]
    x = np.arange(len(names))
    a1.bar(x, shifts, color=["#5c6672"] + ["#1f6feb"] * len(results))
    a1.axhline(0, color="k", lw=0.8)
    for j, r in enumerate(results):
        lo, hi = results[r]["null_median_shift_px"]
        a1.plot([j + 1, j + 1], [lo, hi], color="k", lw=3, alpha=0.5)
    a1.set_xticks(x); a1.set_xticklabels(names)
    a1.set_ylabel("median(high) - median(low)   (px)")
    a1.set_title("Colour-mask effect on the median shift\n(bar = count-matched null 95%)", fontsize=9)
    a2.bar(x, ratios, color=["#5c6672"] + ["#c1440e"] * len(results))
    a2.axhline(1.0, color="k", lw=0.8)
    for j, r in enumerate(results):
        lo, hi = results[r]["null_span_ratio"]
        a2.plot([j + 1, j + 1], [lo, hi], color="k", lw=3, alpha=0.5)
    a2.set_xticks(x); a2.set_xticklabels(names)
    a2.set_ylabel("span99(high) / span99(low)")
    a2.set_title("Colour-mask effect on the span ratio\n(baseline reproduces R-41's 2.21)", fontsize=9)
    fig.suptitle("W11 — is the shape signature a sky-matching artefact?  2025-05-23, "
                 f"{len(frames)} frames", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"wrote {FIG}")


if __name__ == "__main__":
    main()
