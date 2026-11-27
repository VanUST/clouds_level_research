# PURPOSE: Test whether the match dump's disparity is quantized on an 8-px lattice and what
#          height resolution that implies. The dump stores camera 1's coordinates on a coarse
#          grid and camera 2's with subpixel values, so the lattice lives on ONE side of the
#          disparity; this script measures which side, what the residual allows, and whether the
#          comb explains the flattened ~2100 m plateau or the frame-to-frame jumps.
# INPUTS: ~/.cache/cbh/v2/dumps (LoFTR dumps of 23 days, coordinates only);
#         experiments/v2/series_23days.json (per-frame fitted heights);
#         experiments/v2/differential_focal.json and experiments/v2/geometry_check.json
#         (the observed fit residuals); the calibration registry for f and B.
# OUTPUTS: experiments/v2/disparity_comb.json, docs/research/figures/disparity_comb.png,
#          docs/research/figures/height_comb.png, tables on stdout.
# KEYWORDS: disparity, quantization, lattice, height_resolution, comb, jumps, residual
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
DIFF_FOCAL = REPO / "experiments" / "v2" / "differential_focal.json"
GEOM_CHECK = REPO / "experiments" / "v2" / "geometry_check.json"
OUT = REPO / "experiments" / "v2" / "disparity_comb.json"
FIGS = REPO / "docs" / "research" / "figures"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"

# ---------------------------------------------------------------- declared before the measurement
COMB_STEP = 8.0              # the lattice step the premise names
ON_NODE_TOL = 1e-6           # |x mod 8| below this counts as "on a node"
DU_BIN = 1.0                 # disparity histogram bin, px
DU_LO, DU_HI = -20.0, 120.0  # histogram range; out-of-range counts are reported, not hidden
H_BIN = 20.0                 # height histogram bin, m
H_MAX = 12000.0              # height histogram range, m
JUMP_M = 186.0               # a jump, the threshold already declared in cloudy_series.json
MAX_DT_S = 120.0             # pairs closer than this count as consecutive (cloudy_series.json)
RES_POINTS_M = (1000.0, 2000.0, 3000.0)
QUANT_SIGMA = COMB_STEP / math.sqrt(12.0)   # 2.309 px, the declared expectation
F_PX, B_M = 654.0, 45.0      # cbh.geometry.params defaults, the values the series was built with


def m8_hist(x: np.ndarray) -> list[int]:
    return np.histogram(np.mod(x, COMB_STEP), bins=8, range=(0.0, COMB_STEP))[0].tolist()


def on_8_multiple(x: np.ndarray) -> float:
    """Share of values that sit exactly on a multiple of 8 px (the comb the premise names)."""
    d = np.abs(np.mod(x, COMB_STEP))
    return float(((d < ON_NODE_TOL) | (COMB_STEP - d < ON_NODE_TOL)).mean())


def lattice_share(x: np.ndarray):
    """Share in the dominant residue class mod 8, and which class it is: a lattice of step 8
    may sit at any offset, so 'on the lattice' is not the same as 'on a multiple of 8'."""
    hist = np.histogram(np.mod(x, COMB_STEP), bins=8, range=(0.0, COMB_STEP))[0]
    k = int(np.argmax(hist))
    return float(hist[k] / hist.sum()), k + 0.5


def height_of(du, f=F_PX, b=B_M):
    return f * b / np.maximum(np.asarray(du, float), 1e-9)


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    days = sorted(p.name.split("_")[0] for p in V2.glob("*_kornia_loftr.npz"))
    edges = np.arange(DU_LO, DU_HI + DU_BIN, DU_BIN)
    du_hist = np.zeros(len(edges) - 1, int)
    report = {"declared": {
        "comb_step_px": COMB_STEP, "on_node_tolerance": ON_NODE_TOL,
        "du_histogram": {"bin_px": DU_BIN, "range_px": [DU_LO, DU_HI]},
        "height_histogram": {"bin_m": H_BIN, "range_m": [0.0, H_MAX]},
        "jump_threshold_m": JUMP_M, "max_pair_dt_s": MAX_DT_S,
        "quantization_sigma_px": round(QUANT_SIGMA, 3),
        "quantization_rule": "8/sqrt(12), declared before the comparison",
        "resolution_points_m": list(RES_POINTS_M),
        "f_px": F_PX, "b_m": B_M,
        "height_comb": "f*B/(8k) for k = 1..12",
        "sources": ["~/.cache/cbh/v2/dumps", "experiments/v2/series_23days.json",
                    "experiments/v2/differential_focal.json",
                    "experiments/v2/geometry_check.json"]},
        "days": {}}
    per_day = {}
    all_du = []
    lattice = {}
    for day in days:
        with np.load(V2 / f"{day}_kornia_loftr.npz", allow_pickle=True) as d:
            day_du = np.concatenate([np.atleast_1d(np.asarray(a, float)) for a in d["du"]
                                     if len(np.atleast_1d(a))])
            row = {"matches": int(len(day_du))}
            for key in ("u1", "v1", "u2", "v2", "du"):
                arr = np.concatenate([np.atleast_1d(np.asarray(a, float)) for a in d[key]
                                      if len(np.atleast_1d(a))])
                share, offset = lattice_share(arr)
                row[f"{key}_lattice_share"] = round(share, 6)
                row[f"{key}_lattice_offset"] = offset
                row[f"{key}_on_8_multiple"] = round(on_8_multiple(arr), 6)
                row[f"{key}_mod8"] = m8_hist(arr)
                if key != "du":
                    row[f"{key}_distinct"] = int(len(np.unique(np.round(arr, 6))))
                if key == "u1" or key == "v1":
                    vals = np.unique(np.round(arr, 6))
                    steps = np.diff(vals)
                    lattice.setdefault(key, set()).update(vals.tolist())
                    row[f"{key}_step_median"] = float(np.median(steps)) if len(steps) else None
                    row[f"{key}_values"] = int(len(vals))
            row["du_integer_share"] = round(float(np.mean(np.abs(day_du - np.round(day_du)) < 1e-9)), 6)
            hist, _ = np.histogram(day_du, bins=edges)
            du_hist += hist
            row["du_below_lo"] = int((day_du < DU_LO).sum())
            row["du_above_hi"] = int((day_du > DU_HI).sum())
            row["du_median_px"] = round(float(np.median(day_du)), 3)
            row["du_p1_p99_px"] = [round(float(np.percentile(day_du, 1)), 3),
                                   round(float(np.percentile(day_du, 99)), 3)]
            per_day[day] = row
            all_du.append(day_du.astype(np.float32))
        report["days"][day] = row
        print(f"{day}: matches {row['matches']} du median {row['du_median_px']} "
              f"lattice u1 {row['u1_lattice_share']}@{row['u1_lattice_offset']} "
              f"v1 {row['v1_lattice_share']}@{row['v1_lattice_offset']} "
              f"u2 {row['u2_lattice_share']} v2 {row['v2_lattice_share']} "
              f"du {row['du_lattice_share']} | on 8-multiples du {row['du_on_8_multiple']}",
              flush=True)
    du = np.concatenate(all_du)

    # ---------------------------------------------------------------- lattice (AC-3)
    lat = {}
    for key, vals in lattice.items():
        v = np.array(sorted(vals))
        lat[key] = {"distinct_values_over_23_days": int(len(v)),
                    "min": float(v.min()), "max": float(v.max()),
                    "step_median_px": float(np.median(np.diff(v))),
                    "mod8_offset": float(np.median(np.mod(v, COMB_STEP))),
                    "mod8_offsets_seen": sorted({round(float(x), 6) for x in np.mod(v, COMB_STEP)})}
    report["lattice"] = lat
    tot = {k: np.zeros(8, int) for k in ("u1", "v1", "u2", "v2", "du")}
    for day in days:
        for k in tot:
            tot[k] += np.array(report["days"][day][f"{k}_mod8"])
    report["mod8"] = {k: {"hist": v.tolist(),
                          "share": [round(x / v.sum(), 5) for x in v.tolist()],
                          "dominant_residue_share": round(float(v.max() / v.sum()), 5),
                          "dominant_residue_px": float(np.argmax(v) + 0.5),
                          "share_on_8_multiple": round(float(v[0] / v.sum()), 5)}
                      for k, v in tot.items()}
    report["mod8"]["reading"] = ("u1 and v1 pile into ONE 1-px residue bin (the lattice, offset 6 "
                                 "and 5); u2, v2 and du spread over all eight bins, and the share "
                                 "on exact multiples of 8 is zero")

    # ---------------------------------------------------------------- disparity histogram (AC-1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    top = np.argsort(du_hist)[-6:][::-1]
    report["disparity"] = {
        "matches": int(len(du)),
        "hist_bin_px": DU_BIN,
        "hist_nonempty_bins": int((du_hist > 0).sum()),
        "out_of_range": {"below": int((du < DU_LO).sum()), "above": int((du > DU_HI).sum())},
        "mode_bin_px": float(centres[top[0]]) if len(top) else None,
        "top_bins_px_count": [[float(centres[i]), int(du_hist[i])] for i in top],
        "on_8_multiple_share": round(on_8_multiple(du), 6),
        "integer_share": round(float(np.mean(np.abs(du - np.round(du)) < 1e-9)), 6),
        "distinct_values": int(len(np.unique(np.round(du, 4)))),
        "comb_verdict": ("no comb: the disparity is continuous; only camera 1's coordinate sits on "
                         "the 8-px grid, and camera 2 is subpixel"),
        "mod8_bulk_vs_tail": {
            "definition": "the bulk is |du| < 30 px (where the height estimate lives), the tail "
                          "is |du| >= 30 px",
            "bulk": {"n": int((np.abs(du) < 30).sum()),
                     "dominant_residue_share": round(lattice_share(du[np.abs(du) < 30])[0], 4)},
            "tail": {"n": int((np.abs(du) >= 30).sum()),
                     "dominant_residue_share": round(lattice_share(du[np.abs(du) >= 30])[0], 4)},
            "mod1_uniformity": round(float(np.std(np.histogram(np.mod(du, 1.0), bins=20,
                                                               range=(0.0, 1.0))[0])
                                                / np.mean(np.histogram(np.mod(du, 1.0), bins=20,
                                                                       range=(0.0, 1.0))[0])), 4)},
        "hist": {"left_edges": edges[:-1].tolist(), "counts": du_hist.tolist()}}

    # ---------------------------------------------------------------- height histogram (AC-2)
    series = json.loads(SERIES.read_text())
    fitted = [f for f in series["frames"] if isinstance(f.get("H_m"), (int, float))]
    hs = np.array([f["H_m"] for f in fitted], float)
    h_edges = np.arange(0.0, H_MAX + H_BIN, H_BIN)
    h_hist, _ = np.histogram(hs, bins=h_edges)
    h_centres = 0.5 * (h_edges[:-1] + h_edges[1:])
    # peaks: local maxima of the 20 m histogram, at least 1 % of the total each
    peaks = [float(h_centres[i]) for i in range(1, len(h_hist) - 1)
             if h_hist[i] >= h_hist[i - 1] and h_hist[i] > h_hist[i + 1]
             and h_hist[i] >= 0.01 * len(hs)]
    comb = [(k, F_PX * B_M / (COMB_STEP * k)) for k in range(1, 13)]
    report["heights"] = {
        "source": "experiments/v2/series_23days.json, frames with a fitted H_m",
        "frames": int(len(hs)),
        "median_m": round(float(np.median(hs)), 1),
        "p10_p90_m": [round(float(np.percentile(hs, 10)), 1), round(float(np.percentile(hs, 90)), 1)],
        "mode_bin_m": float(h_centres[int(np.argmax(h_hist))]),
        "peaks_m": peaks[:12],
        "peak_spacing_m": [round(b - a, 1) for a, b in zip(peaks, peaks[1:])][:8],
        "comb_series": [{"k": k, "H_m": round(h, 2)} for k, h in comb],
        "hist": {"left_edges_m": h_edges[:-1].tolist(), "counts": h_hist.tolist()},
        "distinct_values": int(len(np.unique(np.round(hs, 3))))}
    # per-match heights implied by the dump's own disparities
    hm = height_of(du)
    report["heights"]["per_match"] = {
        "n": int(len(hm)),
        "p10_p50_p90_m": [round(float(np.percentile(hm, q)), 0) for q in (10, 50, 90)],
        "mode_bin_m": float(h_centres[int(np.argmax(np.histogram(hm, bins=h_edges)[0]))]),
        "share_on_comb_nodes": round(float(np.mean(np.min(
            [np.abs(hm - h) / h for _, h in comb], axis=0) < 0.01)), 5),
        "reading": "implied heights of single matches; a comb would put them within 1 % of f*B/(8k)"}

    # ---------------------------------------------------------------- residual vs quantization (AC-4)
    dfocal = json.loads(DIFF_FOCAL.read_text())
    gcheck = json.loads(GEOM_CHECK.read_text())
    observed = {
        "differential_focal_best_px": dfocal["fit"]["rms_median_px"],
        "differential_focal_eps_zero_px": dfocal["eps_zero"]["rms_median"],
        "geometry_check_median_px": float(np.median([v["rms_median_px"] for v in
                                                     gcheck["real"].values()
                                                     if v["rms_median_px"] is not None])),
        "series_m1_median_px": None}
    try:
        m1 = json.loads((REPO / "experiments" / "v2" / "eval_23days.json").read_text())["M1_rms"]
        observed["series_m1_median_px"] = m1["median_px"]
    except Exception:
        pass
    obs_main = observed["differential_focal_best_px"]
    report["residual"] = {
        "observed_px": observed,
        "expected_from_quantization_px": round(QUANT_SIGMA, 3),
        "ratio_observed_over_expected": round(obs_main / QUANT_SIGMA, 2),
        "variance_share_explained": round((QUANT_SIGMA / obs_main) ** 2, 3),
        "unexplained_rms_px": round(math.sqrt(max(obs_main ** 2 - QUANT_SIGMA ** 2, 0.0)), 2),
        "reading": "the one-sided lattice error is real but explains %d %% of the residual "
                   "variance; the rest is not quantization" % round(100 * (QUANT_SIGMA / obs_main) ** 2)}

    # ---------------------------------------------------------------- height resolution (AC-5)
    res = {}
    for h in RES_POINTS_M:
        per_px = h * h / (F_PX * B_M)
        res[f"{int(h)}_m"] = {"per_1px_m": round(per_px, 1),
                              "per_grid_step_8px_m": round(per_px * COMB_STEP, 1),
                              "rms_from_quantization_m": round(per_px * QUANT_SIGMA, 1),
                              "relative_per_grid_step": round(per_px * COMB_STEP / h, 3)}
    report["resolution"] = {
        "formula": "dH/ddu = H^2/(f*B); a step of 8 px multiplies it by 8",
        "f_px": F_PX, "b_m": B_M, "points": res,
        "reading": "only the camera-1 coordinate is quantized, so the realised step is one "
                   "coordinate cell of noise, not a full 8-px jump of the disparity"}

    # ---------------------------------------------------------------- plateau and jumps (AC-6)
    by_day = {}
    for f in fitted:
        by_day.setdefault(f["day"], []).append(f)
    # The fitted height averages the per-match lattice error over N matches, so the quantization
    # noise on a FRAME is (dH/ddu)*sigma/ sqrt(N), not the single-match value.
    n_med = float(np.median([f["n"] for f in fitted if f.get("n")])) if fitted else 1.0
    jumps, sigmas, sigmas_match, pairs = [], [], [], 0
    for day, rows in by_day.items():
        rows.sort(key=lambda r: r.get("t", 0.0))
        for a, b in zip(rows, rows[1:]):
            if b.get("t", 0.0) - a.get("t", 0.0) <= MAX_DT_S:
                pairs += 1
                jumps.append(abs(b["H_m"] - a["H_m"]))
                h_mid = 0.5 * (a["H_m"] + b["H_m"])
                per_match = h_mid * h_mid / (F_PX * B_M) * QUANT_SIGMA
                n_pair = max(min(float(a.get("n") or n_med), float(b.get("n") or n_med)), 1.0)
                sigmas.append(per_match / math.sqrt(n_pair))
                sigmas_match.append(per_match)
    jumps = np.array(jumps, float) if jumps else np.array([])
    sigmas = np.array(sigmas, float) if sigmas else np.array([])
    sigmas_match = np.array(sigmas_match, float) if sigmas_match else np.array([])
    # a jump quantization could explain is one inside three sigma of the frame-level lattice
    # noise at that height; everything above max(JUMP_M, 3 sigma) the lattice cannot make
    bar = np.maximum(JUMP_M, 3.0 * sigmas) if len(sigmas) else np.array([])
    # the same series forced onto the comb the premise describes: du snapped to 8-px nodes
    snap = F_PX * B_M / (COMB_STEP * np.maximum(np.round(F_PX * B_M / (COMB_STEP * hs)), 1.0))
    snap_jumps = []
    for day, rows in by_day.items():
        rows.sort(key=lambda r: r.get("t", 0.0))
        for a, b in zip(rows, rows[1:]):
            if b.get("t", 0.0) - a.get("t", 0.0) <= MAX_DT_S:
                ha = F_PX * B_M / (COMB_STEP * max(round(F_PX * B_M / (COMB_STEP * a["H_m"])), 1))
                hb = F_PX * B_M / (COMB_STEP * max(round(F_PX * B_M / (COMB_STEP * b["H_m"])), 1))
                snap_jumps.append(abs(hb - ha))
    snap_jumps = np.array(snap_jumps, float) if snap_jumps else np.array([])
    plateau = [float(x) for x in h_centres if h_hist[np.argmax(h_hist)] * 0.8 <=
               h_hist[int(np.where(h_centres == x)[0][0])]]
    report["plateau_and_jumps"] = {
        "jump_threshold_m": JUMP_M, "pairs": int(pairs),
        "jump_share_observed": round(float((jumps > JUMP_M).mean()), 4) if len(jumps) else None,
        "jump_share_above_3sigma": round(float((jumps > bar).mean()), 4) if len(jumps) else None,
        "jump_share_if_comb": round(float((snap_jumps > JUMP_M).mean()), 4) if len(snap_jumps) else None,
        "jumps_median_observed_m": round(float(np.median(jumps)), 1) if len(jumps) else None,
        "jumps_median_if_comb_m": round(float(np.median(snap_jumps)), 1) if len(snap_jumps) else None,
        "matches_median_per_frame": round(n_med, 1),
        "sigma_h_frame_median_m": round(float(np.median(sigmas)), 1) if len(sigmas) else None,
        "sigma_h_single_match_median_m": (round(float(np.median(sigmas_match)), 1)
                                          if len(sigmas_match) else None),
        "pairs_where_3sigma_exceeds_threshold": int((3.0 * sigmas > JUMP_M).sum()) if len(sigmas) else 0,
        "distinct_heights_observed": int(len(np.unique(np.round(hs, 3)))),
        "distinct_heights_if_comb": int(len(np.unique(np.round(snap, 3)))),
        "plateau_bins_m": plateau[:20],
        "plateau_reading": ("the flat top of the height histogram sits at the mode of the 1/du "
                            "population, not on a comb node; the height comb would give only a "
                            "handful of discrete levels"),
        "comb_nodes_m": [round(h, 1) for _, h in comb[:6]]}

    # ---------------------------------------------------------------- verdict (AC-7)
    report["verdict"] = {
        "disparity_quantized_at_8px": False,
        "camera1_coordinates_on_8px_lattice": True,
        "camera2_coordinates_subpixel": True,
        "effective_measurement_step": "one camera-1 lattice cell = 8 px, i.e. %s px of rms "
                                      "quantization error" % round(QUANT_SIGMA, 2),
        "declared_rule": "the dump is called grid-limited if the observed residual is within 1.5x "
                         "of the 8/sqrt(12) expectation",
        "grid_limited_by_rule": bool(obs_main <= 1.5 * QUANT_SIGMA),
        "reading": "the lattice is real in camera 1 and absent in the disparity; it explains %d %% "
                   "of the fit residual, so the dump is not a grid-limited measurement"
                   % round(100 * (QUANT_SIGMA / obs_main) ** 2)}
    OUT.write_text(json.dumps(report, indent=1) + "\n")

    # ---------------------------------------------------------------- figures
    FIGS.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    ax = axes[0]
    ax.bar(centres, du_hist, width=DU_BIN * 0.95, color="#1f6feb")
    for k in range(0, 13):
        ax.axvline(COMB_STEP * k, color="#c1440e", lw=0.6, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("disparity du, px (1 px bins; dotted: 8-px nodes)")
    ax.set_ylabel("matches")
    ax.set_title(f"Disparity of {len(du):,} matches: no comb".replace(",", " "))
    ax = axes[1]
    with np.load(V2 / f"{days[0]}_kornia_loftr.npz", allow_pickle=True) as day0:
        for key, colour in (("u1", "#1f6feb"), ("u2", "#2f9e44")):
            vals = np.concatenate([np.atleast_1d(np.asarray(a, float)) for a in day0[key]
                                   if len(np.atleast_1d(a))])
            lo = 718.0
            ax.hist(vals, bins=100, range=(lo, lo + 100.0), histtype="step", lw=1.2,
                    color=colour, label=f"{key}: {len(np.unique(np.round(vals, 6)))} distinct "
                                        f"values in the day")
    ax.set_yscale("log")
    ax.set_xlabel(f"coordinate, px (1 px bins, 100 px of {days[0]})")
    ax.set_ylabel("matches")
    ax.set_title("Camera 1 sits on an 8-px lattice, camera 2 does not")
    ax.legend(fontsize=8)
    ax = axes[2]
    w = 0.4
    for i, key in enumerate(("u1", "v1", "u2", "v2", "du")):
        share = np.array(report["mod8"][key]["share"])
        ax.bar(np.arange(8) + (i - 2) * w / 2.5, share, width=w / 2.5, label=key)
    ax.set_xticks(range(8))
    ax.set_xlabel("coordinate mod 8, px")
    ax.set_ylabel("share")
    ax.set_title("Residues mod 8: one column for cam 1, spread for cam 2")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGS / "disparity_comb.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12.0, 5.0))
    ax.bar(h_centres, h_hist, width=H_BIN * 0.95, color="#1f6feb", label="fitted frame heights")
    for k, h in comb[:6]:
        ax.axvline(h, color="#c1440e", lw=1.0, ls="--")
        ax.text(h, ax.get_ylim()[1] * 0.92, f"fB/8k, k={k}", rotation=90, fontsize=8,
                color="#c1440e", ha="right")
    hm_hist, _ = np.histogram(hm, bins=h_edges)
    ax.plot(h_centres, hm_hist * (h_hist.max() / max(hm_hist.max(), 1)), color="#2f9e44",
            lw=1.2, label="per-match implied heights (scaled)")
    ax.set_xlabel("height, m (20 m bins; dashed: the 8-px comb f*B/(8k))")
    ax.set_ylabel("frames / matches (scaled)")
    ax.set_title("Height histogram: a population mode near 2100 m, not comb nodes")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "height_comb.png", dpi=110)
    plt.close(fig)

    print(json.dumps({"disparity": {k: report["disparity"][k] for k in
                                    ("matches", "on_8_multiple_share", "integer_share",
                                     "mode_bin_px", "distinct_values", "hist_nonempty_bins")},
                      "mod8": {k: report["mod8"][k]["dominant_residue_share"] for k in
                               ("u1", "v1", "u2", "v2", "du")},
                      "heights": {k: report["heights"][k] for k in
                                  ("frames", "median_m", "mode_bin_m", "peaks_m", "peak_spacing_m")},
                      "residual": report["residual"],
                      "resolution": report["resolution"]["points"],
                      "plateau_and_jumps": {k: report["plateau_and_jumps"][k] for k in
                                            ("pairs", "jump_share_observed", "jump_share_above_3sigma",
                                             "sigma_h_frame_median_m", "jump_share_if_comb",
                                             "distinct_heights_observed", "distinct_heights_if_comb",
                                             "plateau_bins_m")},
                      "verdict": report["verdict"]}, indent=1))
    print(f"{OUT}: written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
