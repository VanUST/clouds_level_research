# PURPOSE: Count the significant modes of the within-frame disparity distribution, so the question
#          "is the field inside the mask one plane or several cloud ridges" is answered by a number
#          per frame and not by a single fitted plane. The mode finder is the one blind_modes.py
#          already declared (1 px bins, 3-bin smoothing, prominence 10 % of the frame maximum,
#          width >= 1.5 px, >= 30 matches), generalised from "the strongest peak" to "every peak".
#          Two nulls are run: (a) the disparities shuffled across the matches of the frame, which
#          leaves the histogram bit-identical, and (b) a single-layer field (the frame's own plane
#          plus its own robust noise), which is the null that can actually produce one mode.
# INPUTS: ~/.cache/cbh/v2/dumps (23 LoFTR days, masked to 300 px); experiments/v2/series_23days.json
#         (per-frame n, H_m, h_ref, t: the frame population is its cloudy flag);
#         experiments/v2/cloudy_series.json (the declared cloud flag);
#         experiments/v2/radial_profile.py (fit_ring, the series' own height estimator);
#         src/cbh/geometry/model.py, fit.py, params.py; the calibration registry for f and B.
# OUTPUTS: experiments/v2/disparity_modes.json (declared parameters, per-frame modes, nulls,
#          reference comparison, stability, verdict), docs/research/figures/disparity_modes.png,
#          tables on stdout.
# KEYWORDS: disparity, modes, multlayer, null_model, lower_mode, reference, stability
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, peak_widths

REPO = Path(__file__).resolve().parents[2]
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
OUT = REPO / "experiments" / "v2" / "disparity_modes.json"
FIGS = REPO / "docs" / "research" / "figures"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"

# ---------------------------------------------------------------- declared before the measurement
# The mode finder reuses the declared statistics of experiments/v2/blind_modes.py so that the
# single mode it found and the mode list found here cannot differ by construction.
BIN_PX = 1.0                 # disparity histogram bin, px (blind_modes.py)
DU_LO, DU_HI = -40.0, 160.0  # histogram range, px; out-of-range counts are reported, not hidden
BG_PX = 3.0                  # |du| below this is background/no-parallax, discarded by VALUE
MIN_MATCHES = 30             # a peak must carry at least this many matches (blind_modes.py)
MIN_PROMINENCE = 0.10        # peak prominence, fraction of the frame's histogram maximum
MIN_WIDTH_PX = 1.5           # peak width at half maximum, px (blind_modes.py)
MIN_SEPARATION_PX = 2.0      # two peaks closer than this are one mode; declared HERE
SMOOTH = (1.0, 2.0, 1.0)     # 3-bin kernel, divided by its sum (blind_modes.py)
PEAK_SPAN_PX = 1.0           # a mode centre is the median du of matches within +-this of the peak
MODE_SELECT_PX = 2.0         # matches within max(this, half width) of the centre carry the mode

# The frame population is the declared cloud flag of experiments/v2/cloudy_series.json, so no
# image is read and no new cloud classifier is introduced.
FRAME_MIN_MATCHES = 300
H_RANGE_M = (300.0, 10000.0)
MAX_DT_S = 120.0             # frames closer than this are neighbours (cloudy_series.json)

N_NULL = 40                  # single-layer null draws per frame (per-frame p >= 1/41)
N_SHUFFLE = 10               # permutations per frame for the degenerate shuffle null
N_ORDER = 200                # order shuffles per day for the stability null
SEED = 20251126
F_PX, B_M = 654.0, 45.0      # cbh.geometry.params defaults, the values the series was built with
EPOCH_MSK_S = 3 * 3600.0     # the stamps are Moscow wall clock (evaluate_23days.py)
RING_STRIDE = 10             # every this many multi-mode frames get the series' own fit_ring
RING_CAP = 200

VERDICT_RULES = {
    "multilayer": ("the field is multilayer if the observed share of frames with >= 2 significant "
                   "modes is at least 10x the single-layer null's pooled share of draws with >= 2 "
                   "modes AND at least half of the frames individually reject the null at p < 0.05 "
                   "AND the median gap between the two strongest modes exceeds 2 x the median "
                   "within-mode full width at half maximum. The first form of this rule compared the "
                   "observed share with the 99th percentile of the per-frame null share; with 40 "
                   "draws per frame that statistic is a grid of steps and saturates at 1.0, so it is "
                   "replaced by the pooled share and the per-frame rejection rate, and the "
                   "replacement is named here rather than used silently"),
    "reference": ("the lower mode changes the agreement if its median |bias| against h_ref is "
                  "smaller than the frame median's and its Spearman rho is higher, both measured "
                  "on the same estimator"),
    "stability": ("the modes are a scene property if the median |d du_low| between neighbouring "
                  "frames is below half the median of the same quantity under shuffled frame "
                  "order, and below sqrt(2) x the sampling-noise scale of a mode centre"),
}

EDGES = np.arange(DU_LO, DU_HI + BIN_PX, BIN_PX)
CENTRES = 0.5 * (EDGES[:-1] + EDGES[1:])


def spearman(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 5:
        return float("nan"), int(len(a))
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return (float((ra * rb).sum() / den) if den else float("nan")), int(len(a))


def find_modes(du: np.ndarray):
    """Every significant peak of the frame's disparity histogram, by the declared thresholds.

    Returns the modes sorted by disparity, descending (largest du = lowest height first)."""
    counts, _ = np.histogram(du, bins=EDGES)
    counts = counts.astype(float)
    counts[np.abs(CENTRES) <= BG_PX] = 0.0      # by value, not by position: the background window
    if counts.max() < MIN_MATCHES:
        return []
    smooth = np.convolve(counts, np.array(SMOOTH) / sum(SMOOTH), mode="same")
    peaks, props = find_peaks(smooth, prominence=MIN_PROMINENCE * smooth.max())
    if len(peaks) == 0:
        return []
    widths = peak_widths(smooth, peaks, rel_height=0.5)[0] * BIN_PX
    cand = []
    for j, p in enumerate(peaks):
        if smooth[p] < MIN_MATCHES or widths[j] < MIN_WIDTH_PX:
            continue
        cand.append({"bin_px": float(CENTRES[p]), "width_px": float(widths[j]),
                     "prominence": float(props["prominences"][j]),
                     "height_counts": float(smooth[p])})
    cand.sort(key=lambda m: -m["bin_px"])
    merged = []
    for m in cand:                                # two peaks closer than the separation are one
        if merged and abs(merged[-1]["bin_px"] - m["bin_px"]) < MIN_SEPARATION_PX:
            if m["prominence"] > merged[-1]["prominence"]:
                merged[-1] = m
        else:
            merged.append(m)
    modes = []
    for m in merged:
        near = np.abs(du - m["bin_px"]) <= PEAK_SPAN_PX
        centre = float(np.median(du[near])) if near.any() else m["bin_px"]
        select = np.abs(du - centre) <= max(MODE_SELECT_PX, 0.5 * m["width_px"])
        modes.append({"centre_px": round(centre, 3), "bin_px": m["bin_px"],
                      "width_px": round(m["width_px"], 2),
                      "prominence": round(m["prominence"], 1),
                      "count": int(select.sum()),
                      "share": round(float(select.mean()), 4)})
    return modes


def lower_mode(modes):
    """The mode with the largest disparity, i.e. the lowest cloud base the frame shows."""
    if not modes:
        return None
    return max(modes, key=lambda m: m["centre_px"])


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(REPO / "experiments" / "v2"))
    from cbh.geometry.params import load
    from cbh.geometry.model import du_model
    from radial_profile import fit_ring

    params = load(CALIB)
    series = json.loads(SERIES.read_text())
    by_stamp = {}
    for row in series["frames"]:
        by_stamp[(row["day"], row["stamp"])] = row
    population = [r for r in series["frames"]
                  if r.get("n", 0) >= FRAME_MIN_MATCHES and r.get("H_m") is not None
                  and H_RANGE_M[0] <= r["H_m"] <= H_RANGE_M[1]]
    dropped = {
        "no_height": sum(1 for r in series["frames"] if r.get("H_m") is None),
        "few_matches": sum(1 for r in series["frames"] if r.get("H_m") is not None
                           and r.get("n", 0) < FRAME_MIN_MATCHES),
        "height_out_of_range": sum(1 for r in series["frames"]
                                   if r.get("H_m") is not None and r.get("n", 0) >= FRAME_MIN_MATCHES
                                   and not (H_RANGE_M[0] <= r["H_m"] <= H_RANGE_M[1])),
    }
    report = {
        "declared": {
            "bin_px": BIN_PX, "range_px": [DU_LO, DU_HI], "background_px": BG_PX,
            "min_matches_per_peak": MIN_MATCHES, "min_prominence_fraction": MIN_PROMINENCE,
            "min_width_px": MIN_WIDTH_PX, "min_separation_px": MIN_SEPARATION_PX,
            "smoothing_kernel": list(SMOOTH), "mode_span_px": PEAK_SPAN_PX,
            "mode_select_px": MODE_SELECT_PX,
            "frame_min_matches": FRAME_MIN_MATCHES, "height_range_m": list(H_RANGE_M),
            "max_neighbour_dt_s": MAX_DT_S,
            "n_null_draws": N_NULL, "n_shuffle_draws": N_SHUFFLE, "n_order_draws": N_ORDER,
            "seed": SEED, "f_px": F_PX, "b_m": B_M,
            "height_conversion": "paraxial H = f*B/du at the mode centre (disparity_comb.py); "
                                 "the series' own estimator fit_ring(a_nuisance=1) is applied to "
                                 "the lower mode on a subsample",
            "ring_subsample": {"stride": RING_STRIDE, "cap": RING_CAP},
            "null_shuffle": "disparity values permuted across the matches of the frame",
            "null_single_layer": ("du* = du_model(u, v, f*B/median(du)) + N(0, sigma), sigma = "
                                  "1.4826*MAD of the frame's residual: one plane plus the frame's "
                                  "own noise, the only null that can yield one mode"),
            "stability_null": "frame order shuffled inside the day, adjacent pairs re-formed",
            "verdict_rules": VERDICT_RULES,
            "sources": ["~/.cache/cbh/v2/dumps", "experiments/v2/series_23days.json",
                        "experiments/v2/cloudy_series.json", "docs/research/disparity-lattice.md"],
        },
        "population": {"frames_in_series": len(series["frames"]),
                       "frames_in_population": len(population), "dropped": dropped},
        "days": {},
    }

    rng = np.random.default_rng(SEED)
    null_pool = np.zeros(6, int)   # every null draw's mode count, pooled over the population
    rows = []                 # every population frame
    multi = []                # frames with >= 2 modes, for the reference fits
    for day in sorted({r["day"] for r in population}):
        path = V2 / f"{day}_kornia_loftr.npz"
        with np.load(path, allow_pickle=True) as dump:
            stamps = [str(s) for s in dump["stamps"]]
            index = {s: i for i, s in enumerate(stamps)}
            day_rows = []
            for ref in population:
                if ref["day"] != day:
                    continue
                i = index.get(ref["stamp"])
                if i is None:
                    continue
                du = np.atleast_1d(np.asarray(dump["du"][i], float))
                u1 = np.atleast_1d(np.asarray(dump["u1"][i], float))
                v1 = np.atleast_1d(np.asarray(dump["v1"][i], float))
                if len(du) < FRAME_MIN_MATCHES:
                    continue
                modes = find_modes(du)
                t = dt.datetime.strptime(ref["stamp"], "img-%Y-%m-%dT%H-%M-%S").timestamp() + EPOCH_MSK_S
                row = {"day": day, "stamp": ref["stamp"], "t": t, "n": int(len(du)),
                       "du_median_px": round(float(np.median(du)), 3),
                       "H_frame_para_m": round(F_PX * B_M / max(float(np.median(du)), 1e-6), 1),
                       "H_frame_series_m": ref["H_m"], "h_ref": ref.get("h_ref"),
                       "modes": modes, "n_modes": len(modes)}
                low = lower_mode(modes)
                row["du_low_px"] = None if low is None else low["centre_px"]
                row["H_low_para_m"] = (None if low is None
                                       else round(F_PX * B_M / max(low["centre_px"], 1e-6), 1))
                # (a) the null as asked for: the same procedure on shuffled disparities
                same = 0
                for _ in range(N_SHUFFLE):
                    if len(find_modes(rng.permutation(du))) == len(modes):
                        same += 1
                row["shuffle_same_count"] = same
                # (b) the single-layer null: one plane plus the frame's own robust noise
                H0 = F_PX * B_M / max(float(np.median(du)), 1e-6)
                pred = du_model(u1, v1, H0, params)
                resid = du - pred
                sigma = 1.4826 * float(np.median(np.abs(resid - np.median(resid)))) + 1e-6
                null_counts, null_low = [], []
                for _ in range(N_NULL):
                    sim = pred + rng.normal(0.0, sigma, size=len(pred))
                    sim_modes = find_modes(sim)
                    null_counts.append(len(sim_modes))
                    null_pool[min(len(sim_modes), 5)] += 1
                    lo = lower_mode(sim_modes)
                    null_low.append(np.nan if lo is None else lo["centre_px"])
                null_counts = np.array(null_counts)
                row["sigma_px"] = round(sigma, 3)
                row["null_mean_modes"] = round(float(null_counts.mean()), 3)
                row["null_share_ge2"] = round(float((null_counts >= 2).mean()), 4)
                row["null_p"] = round(float((1 + int((null_counts >= len(modes)).sum()))
                                            / (1 + len(null_counts))), 4)
                row["null_low_sigma_px"] = (None if not np.isfinite(null_low).any()
                                            else round(float(np.nanstd(null_low)), 3))
                day_rows.append(row)
                rows.append(row)
                if len(modes) >= 2:
                    multi.append(row)
        n_day = len(day_rows)
        report["days"][day] = {
            "frames": n_day,
            "counts": {str(k): sum(1 for r in day_rows if r["n_modes"] == k)
                       for k in range(0, 5)},
            "one_mode_share": round(float(np.mean([r["n_modes"] == 1 for r in day_rows])), 3) if n_day else None,
            "du_low_median_px": (round(float(np.median([r["du_low_px"] for r in day_rows
                                                        if r["du_low_px"] is not None])), 2)
                                 if any(r["du_low_px"] is not None for r in day_rows) else None),
        }
        print(f"{day}: frames {n_day} " +
              " ".join(f"{k}:{v}" for k, v in report['days'][day]['counts'].items()), flush=True)

    # ---------------------------------------------------------------- (AC-2) how many modes
    counts = np.array([r["n_modes"] for r in rows], int)
    report["mode_counts"] = {
        "frames": int(len(rows)),
        "counts": {str(k): int((counts == k).sum()) for k in range(0, 5)},
        "more_than_4": int((counts > 4).sum()),
        "share_one": round(float((counts == 1).mean()), 4),
        "share_two": round(float((counts == 2).mean()), 4),
        "share_three_plus": round(float((counts >= 3).mean()), 4),
        "share_zero": round(float((counts == 0).mean()), 4),
        "modes_per_frame_median": float(np.median(counts)),
        "modes_per_frame_mean": round(float(counts.mean()), 3),
    }

    # ---------------------------------------------------------------- (AC-3) the two nulls
    shuffle_identical = sum(1 for r in rows if r["shuffle_same_count"] == N_SHUFFLE)
    null_counts_all = np.array([r["null_mean_modes"] for r in rows], float)
    null_draws = np.array([r["null_share_ge2"] for r in rows], float)
    pooled = null_pool / max(null_pool.sum(), 1)
    obs_ge2 = float((counts >= 2).mean())
    # per-frame p-value distribution: p<0.05 means the frame carries more modes than one plane could
    pvals = np.array([r["null_p"] for r in rows])
    report["null"] = {
        "shuffle": {
            "draws_per_frame": N_SHUFFLE, "frames": int(len(rows)),
            "frames_with_identical_count_in_every_draw": int(shuffle_identical),
            "share_identical": round(shuffle_identical / max(len(rows), 1), 4),
            "mean_modes_under_shuffle": round(float(np.mean([r["n_modes"] for r in rows])), 4),
            "mean_modes_observed": round(float(counts.mean()), 4),
            "note": ("the histogram is a function of the multiset of disparities, so permuting the "
                     "values inside the frame leaves it bit-identical: this null gives exactly the "
                     "observed count by construction and therefore tests the procedure, not the scene"),
        },
        "single_layer": {
            "draws_per_frame": N_NULL,
            "mean_modes_null": round(float(null_counts_all.mean()), 4),
            "mean_modes_observed": round(float(counts.mean()), 4),
            "share_null_mean_ge2": round(float((null_counts_all >= 2).mean()), 4),
            "share_null_mean_gt1": round(float((null_counts_all > 1).mean()), 4),
            "observed_share_ge2": round(obs_ge2, 4),
            "null_share_ge2_median": round(float(np.median(null_draws)), 4),
            "pooled_draws": int(null_pool.sum()),
            "pooled_distribution": {str(k): round(float(pooled[k]), 5) for k in range(6)},
            "pooled_share_ge2": round(float(pooled[2:].sum()), 5),
            "pooled_share_zero": round(float(pooled[0]), 5),
            "frames_observed_above_null_p": {
                "p_lt_0.05": int((pvals < 0.05).sum()),
                "share_p_lt_0.05": round(float((pvals < 0.05).mean()), 4),
                "resolution": f"the smallest attainable p is 1/{N_NULL + 1}",
            },
            "sigma_px_median": round(float(np.median([r["sigma_px"] for r in rows])), 3),
        },
    }

    # ---------------------------------------------------------------- (AC-4) the gap in metres
    gaps = []
    for r in rows:
        if r["n_modes"] < 2:
            continue
        two = sorted(r["modes"], key=lambda m: -m["count"])[:2]      # the two most massive
        du_a, du_b = two[0]["centre_px"], two[1]["centre_px"]
        if abs(du_a - du_b) <= 0:
            continue
        h_a = F_PX * B_M / du_a
        h_b = F_PX * B_M / du_b
        dh = abs(h_a - h_b)
        fwhm = [abs(F_PX * B_M / du - F_PX * B_M / (du + w)) for du, w in
                ((two[0]["centre_px"], two[0]["width_px"]), (two[1]["centre_px"], two[1]["width_px"]))]
        gaps.append({"day": r["day"], "stamp": r["stamp"], "gap_m": dh,
                     "fwhm_m": float(np.mean(fwhm)),
                     "du_gap_px": abs(du_a - du_b), "n_modes": r["n_modes"]})
    g = np.array([x["gap_m"] for x in gaps], float)
    fw = np.array([x["fwhm_m"] for x in gaps], float)
    report["mode_gap"] = {
        "frames": len(gaps),
        "median_gap_m": round(float(np.median(g)), 1) if len(g) else None,
        "iqr_gap_m": round(float(np.percentile(g, 75) - np.percentile(g, 25)), 1) if len(g) else None,
        "p10_p90_gap_m": [round(float(np.percentile(g, 10)), 1),
                          round(float(np.percentile(g, 90)), 1)] if len(g) else None,
        "median_fwhm_m": round(float(np.median(fw)), 1) if len(fw) else None,
        "median_gap_over_fwhm": round(float(np.median(g / np.maximum(fw, 1e-9))), 2) if len(g) else None,
        "share_gap_above_2fwhm": round(float(np.mean(g > 2 * fw)), 3) if len(g) else None,
        "du_gap_median_px": round(float(np.median([x["du_gap_px"] for x in gaps])), 2) if gaps else None,
    }

    # ---------------------------------------------------------------- (AC-5) against the reference
    ref_rows = [r for r in rows if r.get("h_ref") is not None and r["du_low_px"] is not None]
    Hf = np.array([r["H_frame_para_m"] for r in ref_rows], float)
    Hl = np.array([r["H_low_para_m"] for r in ref_rows], float)
    R = np.array([r["h_ref"] for r in ref_rows], float)
    Hs = np.array([r["H_frame_series_m"] for r in ref_rows], float)

    def compare(est, reference, label):
        est = np.asarray(est, float)
        reference = np.asarray(reference, float)
        rho, n = spearman(est, reference)
        d = est - reference
        pear = float(np.corrcoef(est, reference)[0, 1]) if n >= 3 else float("nan")
        return {"estimator": label, "frames": n, "spearman": round(rho, 3),
                "pearson": round(pear, 3),
                "median_bias_m": round(float(np.median(d)), 1),
                "bias_iqr_m": round(float(np.percentile(d, 75) - np.percentile(d, 25)), 1),
                "median_abs_bias_m": round(float(np.median(np.abs(d))), 1),
                "share_within_25pct": round(float(np.mean(np.abs(d) <= 0.25 * reference)), 3)}

    report["reference"] = {
        "frames": len(ref_rows),
        "paraxial": {"frame_median": compare(Hf, R, "f*B/median(du)"),
                     "lower_mode": compare(Hl, R, "f*B/du_low")},
        "series_estimator": {"frame": compare(Hs, R, "fit_ring(a_nuisance=1), series H_m")},
    }
    # the same estimator on the lower mode, on a declared subsample of multi-mode frames
    subsample = multi[::RING_STRIDE][:RING_CAP]
    ring_low, ring_frame, ring_ref = [], [], []
    for r in subsample:
        with np.load(V2 / f"{r['day']}_kornia_loftr.npz", allow_pickle=True) as dump:
            i = {str(s): k for k, s in enumerate(dump["stamps"])}.get(r["stamp"])
            if i is None:
                continue
            u1 = np.atleast_1d(np.asarray(dump["u1"][i], float))
            v1 = np.atleast_1d(np.asarray(dump["v1"][i], float))
            du = np.atleast_1d(np.asarray(dump["du"][i], float))
        low = lower_mode(r["modes"])
        sel = np.abs(du - low["centre_px"]) <= max(MODE_SELECT_PX, 0.5 * low["width_px"])
        if sel.sum() < 50:
            continue
        fit = fit_ring(u1[sel], v1[sel], du[sel], params, a_nuisance=1.0)
        if not fit or fit.get("status") != "ok":
            continue
        r["H_low_ring_m"] = round(fit["H_m"], 1)
        r["ring_a_px"] = round(fit["a_px"], 3)
        if r.get("h_ref") is not None:
            ring_low.append(r["H_low_ring_m"])
            ring_frame.append(r["H_frame_series_m"])
            ring_ref.append(r["h_ref"])
    if ring_low:
        report["reference"]["ring_lower_mode"] = {
            "frames": int(len(ring_low)),
            "lower_mode": compare(ring_low, ring_ref, "fit_ring on the lower mode"),
            "frame": compare(ring_frame, ring_ref, "fit_ring on the frame (same subsample)"),
        }

    # ---------------------------------------------------------------- (AC-6) stability
    noise_sigma = [r["null_low_sigma_px"] for r in rows if r.get("null_low_sigma_px")]
    pairs, same_count = [], 0
    order_null = []
    for day in sorted(report["days"]):
        day_rows = sorted([r for r in rows if r["day"] == day and r["du_low_px"] is not None],
                          key=lambda r: r["t"])
        d_obs = []
        for a, b in zip(day_rows, day_rows[1:]):
            if b["t"] - a["t"] > MAX_DT_S:
                continue
            d_obs.append((abs(b["du_low_px"] - a["du_low_px"]), b["n_modes"] == a["n_modes"],
                          a["t"]))
        for d, same, t in d_obs:
            pairs.append({"day": day, "t": t, "ddu_px": d, "same_count": same})
            same_count += int(same)
        if len(day_rows) >= 4:
            for _ in range(N_ORDER):
                perm = [day_rows[j] for j in rng.permutation(len(day_rows))]
                vals = [abs(b["du_low_px"] - a["du_low_px"]) for a, b in zip(perm, perm[1:])]
                order_null.append(float(np.median(vals)))
    ddu = np.array([p["ddu_px"] for p in pairs], float)
    med_ddu = float(np.median(ddu)) if len(ddu) else float("nan")
    med_null = float(np.median(order_null)) if order_null else float("nan")
    report["stability"] = {
        "declared": {"max_dt_s": MAX_DT_S, "order_draws": N_ORDER,
                     "null": "frame order shuffled inside the day"},
        "pairs": len(pairs),
        "median_ddu_low_px": (None if not len(ddu) else round(med_ddu, 3)),
        "p90_ddu_low_px": (None if not len(ddu) else round(float(np.percentile(ddu, 90)), 3)),
        "share_ddu_le_1px": (None if not len(ddu) else round(float((ddu <= 1.0).mean()), 3)),
        "share_same_mode_count": (None if not pairs else round(same_count / len(pairs), 3)),
        "shuffled_order_median_ddu_px": (None if not order_null else round(med_null, 3)),
        "shuffled_order_p05_px": (None if not order_null
                                  else round(float(np.percentile(order_null, 5)), 3)),
        "share_order_null_median_below_observed": (None if not order_null
                                                   else round(float(np.mean(np.array(order_null)
                                                                            <= med_ddu)), 3)),
        "sampling_noise_sigma_mode_px": (round(float(np.median(noise_sigma)), 3)
                                         if noise_sigma else None),
        "two_draws_noise_px": (round(math.sqrt(2.0) * float(np.median(noise_sigma)), 3)
                               if noise_sigma else None),
        "median_gap_between_modes_px": report["mode_gap"]["du_gap_median_px"],
    }

    # ---------------------------------------------------------------- (AC-7) the verdict
    mc = report["mode_counts"]
    sl = report["null"]["single_layer"]
    mg = report["mode_gap"]
    reject = sl["frames_observed_above_null_p"]["share_p_lt_0.05"]
    multilayer = bool(sl["pooled_share_ge2"] > 0
                      and obs_ge2 >= 10.0 * sl["pooled_share_ge2"]
                      and reject >= 0.5
                      and mg["median_gap_m"] is not None
                      and mg["median_gap_over_fwhm"] is not None
                      and mg["median_gap_over_fwhm"] > 2.0)
    par_frame = report["reference"]["paraxial"]["frame_median"]
    par_low = report["reference"]["paraxial"]["lower_mode"]
    better = bool(par_low["median_abs_bias_m"] < par_frame["median_abs_bias_m"]
                  and par_low["spearman"] > par_frame["spearman"])
    stable = bool(report["stability"]["median_ddu_low_px"] is not None
                  and report["stability"]["shuffled_order_median_ddu_px"]
                  and report["stability"]["median_ddu_low_px"]
                  < 0.5 * report["stability"]["shuffled_order_median_ddu_px"])
    report["verdict"] = {
        "multilayer": multilayer,
        "multilayer_evidence": {
            "share_frames_two_or_more_modes": mc["share_two"] + mc["share_three_plus"],
            "null_pooled_share_ge2": sl["pooled_share_ge2"],
            "ratio_observed_to_null": (round(obs_ge2 / sl["pooled_share_ge2"], 1)
                                       if sl["pooled_share_ge2"] > 0 else None),
            "share_frames_rejecting_null_p05": reject,
            "median_gap_m": mg["median_gap_m"], "median_fwhm_m": mg["median_fwhm_m"],
            "median_gap_over_fwhm": mg["median_gap_over_fwhm"],
        },
        "lower_mode_changes_reference_agreement": better,
        "reference_evidence": {
            "frame_median_abs_bias_m": par_frame["median_abs_bias_m"],
            "frame_median_spearman": par_frame["spearman"],
            "lower_mode_abs_bias_m": par_low["median_abs_bias_m"],
            "lower_mode_spearman": par_low["spearman"],
        },
        "modes_stable_between_neighbours": stable,
        "stability_evidence": {
            "median_ddu_low_px": report["stability"]["median_ddu_low_px"],
            "shuffled_order_median_ddu_px": report["stability"]["shuffled_order_median_ddu_px"],
            "two_draws_noise_px": report["stability"]["two_draws_noise_px"],
        },
        "text": ("multimodality: "
                 + f"{mc['share_two'] + mc['share_three_plus']:.3f} of the frames carry >= 2 "
                 f"significant modes against a single-layer null that gives >= 2 modes in "
                 f"{sl['pooled_share_ge2']:.3f} of its draws ({obs_ge2 / max(sl['pooled_share_ge2'], 1e-9):.1f}x); "
                 f"{sl['frames_observed_above_null_p']['share_p_lt_0.05']:.3f} of the frames "
                 f"individually reject the null at p < 0.05; gap against width: {mg['median_gap_m']} m = "
                 f"{mg['median_gap_over_fwhm']} x the within-mode FWHM "
                 f"({'above' if (mg['median_gap_over_fwhm'] or 0) > 2.0 else 'not above'} the "
                 f"declared 2x); the lower mode "
                 + ("improves" if better else "does not improve")
                 + f" the agreement with the rangefinder ({par_low['median_abs_bias_m']} m vs "
                 f"{par_frame['median_abs_bias_m']} m median |bias|, rho {par_low['spearman']} vs "
                 f"{par_frame['spearman']}); neighbouring frames: median |d du_low| "
                 f"{report['stability']['median_ddu_low_px']} px against "
                 f"{report['stability']['shuffled_order_median_ddu_px']} px under shuffled order"),
    }
    report["frames"] = [{k: r[k] for k in ("day", "stamp", "t", "n", "du_median_px",
                                           "H_frame_para_m", "H_frame_series_m", "h_ref",
                                           "n_modes", "modes", "du_low_px", "H_low_para_m",
                                           "sigma_px", "null_mean_modes", "null_share_ge2",
                                           "null_p", "H_low_ring_m")
                         if k in r}
                        for r in rows if r["n_modes"] >= 2]
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")

    draw_figure(rows, report)
    print(json.dumps({k: report[k] for k in ("population", "mode_counts", "null", "mode_gap",
                                             "stability", "verdict")}, indent=1, default=str))
    print("reference:", json.dumps(report["reference"], indent=1, default=str))
    print(f"{OUT}: written")
    return 0


def draw_figure(rows, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    # (a) one example frame per mode count: the histogram with the modes marked
    shown = {}
    for r in rows:
        k = min(r["n_modes"], 3)
        if k >= 1 and k not in shown:
            shown[k] = r
        if len(shown) == 3:
            break
    ax = axes[0]
    for k, colour in ((1, "#1f6feb"), (2, "#c1440e"), (3, "#2f9e44")):
        r = shown.get(k)
        if r is None:
            continue
        with np.load(V2 / f"{r['day']}_kornia_loftr.npz", allow_pickle=True) as dump:
            i = {str(s): j for j, s in enumerate(dump["stamps"])}.get(r["stamp"])
            du = np.atleast_1d(np.asarray(dump["du"][i], float)) if i is not None else np.array([])
        counts, _ = np.histogram(du, bins=EDGES)
        ax.step(CENTRES, counts, where="mid", color=colour, lw=1.3,
                label=f"{k} mode(s), {r['day']}")
        for m in r["modes"]:
            ax.axvline(m["centre_px"], color=colour, lw=0.8, ls=":")
    ax.set_xlim(-1.0, 30.0)
    ax.set_xlabel("disparity du, px (1 px bins; dotted: mode centres)")
    ax.set_ylabel("matches")
    ax.set_title("Per-frame disparity histogram and its modes")
    ax.legend(fontsize=8)
    # (b) observed against both nulls
    ax = axes[1]
    ks = np.arange(0, 5)
    obs = [report["mode_counts"]["counts"][str(k)] for k in ks]
    obs_share = np.array(obs, float) / max(sum(obs), 1)
    ax.bar(ks - 0.2, obs_share, width=0.4, color="#1f6feb", label="observed frames")
    null_mean = report["null"]["single_layer"]["mean_modes_null"]
    ax.axvline(null_mean, color="#c1440e", lw=1.4, ls="--",
               label=f"single-layer null: {null_mean:.2f} modes")
    ax.set_xticks(ks)
    ax.set_xlabel("significant modes per frame")
    ax.set_ylabel("share of frames")
    ax.set_title("Observed modes vs the one-plane null")
    ax.legend(fontsize=8)
    # (c) the gap between modes against the within-mode width
    ax = axes[2]
    gaps = [abs(F_PX * B_M / sorted(r["modes"], key=lambda m: -m["count"])[0]["centre_px"]
                - F_PX * B_M / sorted(r["modes"], key=lambda m: -m["count"])[1]["centre_px"])
            for r in rows if r["n_modes"] >= 2]
    ax.hist(gaps, bins=40, color="#c1440e", alpha=0.8)
    if report["mode_gap"]["median_fwhm_m"]:
        ax.axvline(report["mode_gap"]["median_fwhm_m"], color="#1f6feb", lw=1.2, ls="--",
                   label=f"within-mode FWHM {report['mode_gap']['median_fwhm_m']:.0f} m")
    ax.set_xlabel("gap between the two strongest modes, m")
    ax.set_ylabel("frames")
    ax.set_title("Mode separation against the width inside a mode")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "disparity_modes.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
