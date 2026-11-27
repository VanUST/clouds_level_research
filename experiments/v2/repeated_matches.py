# PURPOSE: Test the second definition of a fixed-looking match: a REPEATED coordinate tuple, i.e.
#          one coordinate hit again and again across the day's frames. That is not the same object
#          as a static pixel: a repeated tuple can sit anywhere, and on an 8-px camera-1 lattice with
#          only ~4400 nodes inside the mask repetition is partly what the lattice alone produces.
#          This script declares the repetition threshold and the rounding BEFORE the count, measures
#          how many tuples repeat and what share of the matches they hold, compares both with what
#          chance on the SAME lattice gives, asks whether the repeated tuples are the static pixels
#          found earlier, and fits the height with them, without them and on them alone.
# INPUTS: ~/.cache/cbh/v2/dumps (the 23 LoFTR dumps, coordinates only);
#         experiments/v2/optic_pattern.json and experiments/v2/maps/optic_*.npz (the static pixel
#         sets found earlier); experiments/v2/disparity_comb.json (the 8-px camera-1 lattice);
#         archive/v1/configs/calib/2025-05-22_affine_old (the calibration);
#         src/cbh/geometry/{params,fit,model}.py (the height fit and the frame change).
# OUTPUTS: experiments/v2/repeated_matches.json, tables on stdout.
# KEYWORDS: repeated_matches, lattice, occupancy, null_model, shuffle_control, height, static_pixels, scatter
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
HERE = REPO / "experiments" / "v2"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
OUT = HERE / "repeated_matches.json"
OPTIC = HERE / "optic_pattern.json"
CALIB_NAME = "2025-05-22_affine_old"

# ---------------------------------------------------------------- declared before the measurement
REPEAT_FRAMES = 10        # N: a coordinate tuple is "repeated" when it appears in >= N of the day's
                          # frames. The smallest count that cannot come from one bad frame, 2.1 % of a
                          # 481-frame day. Declared a priori, before any count of repeats was made.
ROUND_PX = 1.0            # key = (round(u1), round(v1)): nearest whole pixel of the dump's stored
                          # camera-1 coordinate, in the dump (warped) frame. The stored values are
                          # integers on a step-8 lattice, so the key IS the lattice node; the integer
                          # share and the mod-8 node share of every day are reported as evidence.
BEYOND_SD = 3.0           # second, chance-referenced threshold, declared as a RULE: repeated beyond
                          # chance means a frame count of at least mu + 3 sd of the uniform-lattice
                          # null built from the same lattice sites and the same per-frame match counts.
NULL_DRAWS = 5            # draws of the uniform-lattice null per day (seeded)
SHUFFLE_DRAWS = 5         # coordinate shuffles per day (seeded)
SEED = 20260523
WORKERS = 10
STATIC_DAY = "2025-05-23"        # the day whose per-pixel maps are cached (optic_pattern.json)
STATIC_DAY_CLEAR = "2025-05-22"  # camera 1 only, the clear day
FIT_MIN = 50              # cbh.geometry.fit.fit_height's own minimum match count


def load_params():
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.params import load as _load
    return _load(CALIB, CALIB_NAME)


sys.path.insert(0, str(REPO / "src"))
from cbh.conventions import R_MASK_PX as R_MASK  # noqa: E402  (the mask's one radius, one owner)


def site_keys(u, v):
    """The declared rounding: nearest whole pixel, in the dump's stored frame."""
    return np.stack([np.round(np.asarray(u, float) / ROUND_PX).astype(np.int64),
                     np.round(np.asarray(v, float) / ROUND_PX).astype(np.int64)], axis=1)


def pair_key(a):
    """A 1-D sortable key for an (n, 2) integer array of pixel coordinates."""
    a = np.asarray(a, np.int64)
    return a[:, 0] * 100000 + a[:, 1]


def in_mask_lattice(sites, centre):
    return np.hypot(sites[:, 0] - centre[0], sites[:, 1] - centre[1]) <= R_MASK


def summarise(h):
    h = np.asarray([x for x in h if x is not None], float)
    if not len(h):
        return {"frames_ok": 0, "median_m": None, "mean_m": None, "sd_m": None,
                "q25_m": None, "q75_m": None, "p95_m": None, "max_m": None}
    return {"frames_ok": int(len(h)), "median_m": float(np.median(h)),
            "mean_m": float(h.mean()), "sd_m": float(h.std(ddof=1)) if len(h) > 1 else None,
            "q25_m": float(np.percentile(h, 25)), "q75_m": float(np.percentile(h, 75)),
            "p95_m": float(np.percentile(h, 95)), "max_m": float(h.max())}


def paired(a, b):
    """Per-frame paired comparison of two height series (None where a fit was refused)."""
    p = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not p:
        return {"frames": 0}
    A = np.array([x for x, _ in p], float)
    B = np.array([y for _, y in p], float)
    d = B - A
    return {"frames": int(len(p)), "median_delta_m": float(np.median(d)),
            "mean_delta_m": float(d.mean()),
            "sd_delta_m": float(d.std(ddof=1)) if len(d) > 1 else None,
            "max_abs_delta_m": float(np.abs(d).max()),
            "frames_delta_gt_100_m": int((np.abs(d) > 100).sum()),
            "frames_delta_gt_500_m": int((np.abs(d) > 500).sum())}


def uniform_null(n_f, n_sites, rng, draws):
    """Uniform-lattice null, drawn on the SAME footing as the dump: the dump never puts two matches
    of one frame on the same node (reported per day as within-frame duplicate pairs), so each
    frame here picks its sites WITHOUT replacement, uniformly from the same lattice universe and
    with the same per-frame match counts. Any threshold can be read off the same draws."""
    out = []
    for _ in range(draws):
        occ = np.zeros(n_sites, np.int64)
        for n in n_f:
            if n:
                pick = rng.choice(n_sites, size=min(int(n), n_sites), replace=False)
                occ += np.bincount(pick, minlength=n_sites)
        out.append(occ)
    return out


def analyse_day(day):
    """Everything for one day: counts, the null and shuffle controls, and the height fits."""
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.fit import fit_height
    params = load_params()
    c2 = np.array(params.c2, float)

    with np.load(V2 / f"{day}_kornia_loftr.npz", allow_pickle=True) as d:
        nfr = len(d["stamps"])
        U1 = [np.asarray(x, float) for x in d["u1"]]
        V1 = [np.asarray(x, float) for x in d["v1"]]
        DU = [np.asarray(x, float) for x in d["du"]]
        CF = [np.asarray(x, float) for x in d["conf"]]

    allu = np.concatenate(U1) if nfr else np.array([])
    allv = np.concatenate(V1) if nfr else np.array([])
    keys = site_keys(allu, allv)
    sites, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).ravel()
    fid = np.concatenate([np.full(len(x), i) for i, x in enumerate(U1)])
    # a tuple counted once per frame: if a site were matched twice in one frame the frame count would
    # be smaller than the match count, so this is measured and reported rather than assumed
    occ_pairs = np.unique(np.stack([inv, fid], axis=1), axis=0)
    occ = np.bincount(occ_pairs[:, 0], minlength=len(sites))
    within_dup = int(len(allu) - len(occ_pairs))

    # the lattice universe: the dump's own distinct u and v values, one node each, inside the mask
    gu = np.unique(np.round(allu / ROUND_PX) * ROUND_PX)
    gv = np.unique(np.round(allv / ROUND_PX) * ROUND_PX)
    GU, GV = np.meshgrid(gu, gv)
    grid = np.stack([GU.ravel(), GV.ravel()], axis=1)
    S = int(in_mask_lattice(grid, c2).sum())
    obs_in_mask = int(in_mask_lattice(sites, c2).sum())

    def node_share(x):
        m = np.mod(np.asarray(x, float), 8.0)
        return float(((m < 1e-6) | (8.0 - m < 1e-6)).mean())
    rounding = {"integer_share_u1": float(np.mean(np.abs(allu - np.round(allu)) < 1e-9)),
                "integer_share_v1": float(np.mean(np.abs(allv - np.round(allv)) < 1e-9)),
                "node_share_u1_mod8": node_share(allu), "node_share_v1_mod8": node_share(allv)}

    # the chance thresholds use only the per-frame match counts, never which tuple repeats;
    # without replacement inside a frame, as the dump itself behaves, the per-site frame count
    # is Poisson-binomial with p_f = n_f / S
    n_f = np.array([len(x) for x in U1], float)
    pf = np.clip(n_f / max(S, 1), 0.0, 1.0)
    mu = float(pf.sum())
    sd = float(np.sqrt((pf * (1.0 - pf)).sum()))
    thr = mu + BEYOND_SD * sd

    rng = np.random.default_rng(SEED)
    null_occ = uniform_null(n_f, S, rng, NULL_DRAWS)
    total = max(int(cnt.sum()), 1)

    def pop(occ, N):
        """Sites whose frame count reaches N; their share of the day's matches."""
        r = occ >= N
        return {"sites": int(r.sum()), "matches": int(occ[r].sum()),
                "share": float(occ[r].sum() / max(int(occ.sum()), 1))}

    def null_pop(N):
        vals = [pop(o, N) for o in null_occ]
        return {"sites_median": float(np.median([v["sites"] for v in vals])),
                "share_median": float(np.median([v["share"] for v in vals]))}

    # a read-off at a few thresholds, so the a-priori N=10 is not the only point shown
    sweep = {}
    for lbl, N in (("N10", REPEAT_FRAMES), ("N_quarter_frames", 0.25 * nfr),
                   ("N_half_frames", 0.5 * nfr), ("N_three_quarter_frames", 0.75 * nfr)):
        N = int(max(2, N))
        o = pop(occ, N)
        o.update({"N": N, **{k: v for k, v in null_pop(N).items()}})
        sweep[lbl] = o

    # shuffle control: permute the coordinate tuples across all matches. The multiset of tuples is
    # kept; only the assignment of tuple to frame is broken.
    sh = {"rep_sites": [], "rep_share": [], "beyond_sites": [], "beyond_share": [], "dup": []}
    for _ in range(SHUFFLE_DRAWS):
        perm = rng.permutation(inv)
        pp = np.unique(np.stack([perm, fid], axis=1), axis=0)
        o = np.bincount(pp[:, 0], minlength=len(sites))
        tot = max(int(cnt.sum()), 1)
        r = o >= REPEAT_FRAMES
        b = o >= thr
        sh["rep_sites"].append(int(r.sum()))
        sh["rep_share"].append(float(cnt[r].sum() / tot))
        sh["beyond_sites"].append(int(b.sum()))
        sh["beyond_share"].append(float(cnt[b].sum() / tot))
        sh["dup"].append(int(len(allu) - len(pp)))

    rep10 = occ >= REPEAT_FRAMES
    bey = occ >= thr

    # height passes: all matches, without the N=10 repeats, only beyond-chance repeats,
    # and without them
    site_key = pair_key(sites)
    H = {k: [] for k in ("all", "excl_n10", "rep_beyond", "rest_beyond")}
    remaining_n10 = []
    for i in range(nfr):
        u1f, v1f = U1[i], V1[i]
        if len(u1f) == 0:
            for k in H:
                H[k].append(None)
            continue
        du = DU[i]
        cf = CF[i]
        kf = site_keys(u1f, v1f)
        idx = np.clip(np.searchsorted(site_key, pair_key(kf)), 0, len(sites) - 1)
        found = np.all(sites[idx] == kf, axis=1)
        m_rep10 = rep10[idx] & found
        m_bey = bey[idx] & found
        keep = {"all": np.ones(len(u1f), bool),
                "excl_n10": ~m_rep10 & found,
                "rep_beyond": m_bey,
                "rest_beyond": ~m_bey & found}
        remaining_n10.append(int(keep["excl_n10"].sum()))
        for k, sel in keep.items():
            if sel.sum() < FIT_MIN:
                H[k].append(None)
                continue
            r = fit_height(u1f[sel], v1f[sel], du[sel], cf[sel], params)
            H[k].append(float(r["H_m"]) if r.get("status") == "ok" else None)

    return {
        "day": day, "frames": int(nfr), "matches": int(len(allu)),
        "sites_observed": int(len(sites)), "sites_in_mask": obs_in_mask,
        "lattice_sites_in_mask": S, "within_frame_duplicate_pairs": within_dup,
        "rounding": rounding,
        "repeat_N": {"N": REPEAT_FRAMES, "sites": int(rep10.sum()), "matches": int(cnt[rep10].sum()),
                     "share": float(cnt[rep10].sum() / total),
                     "null_sites_median": null_pop(REPEAT_FRAMES)["sites_median"],
                     "null_share_median": null_pop(REPEAT_FRAMES)["share_median"],
                     "shuffle_sites_median": float(np.median(sh["rep_sites"])),
                     "shuffle_share_median": float(np.median(sh["rep_share"])),
                     "shuffle_within_frame_duplicates_median": float(np.median(sh["dup"]))},
        "sweep": sweep,
        "beyond_chance": {"rule": f"count >= mu + {BEYOND_SD} sd of the uniform-lattice null",
                          "mu_frames": mu, "sd_frames": sd, "threshold_frames": thr,
                          "sites": int(bey.sum()), "matches": int(cnt[bey].sum()),
                          "share": float(cnt[bey].sum() / total),
                          "null_sites_median": null_pop(thr)["sites_median"],
                          "null_share_median": null_pop(thr)["share_median"],
                          "shuffle_sites_median": float(np.median(sh["beyond_sites"])),
                          "shuffle_share_median": float(np.median(sh["beyond_share"]))},
        "heights": {k: summarise(v) for k, v in H.items()},
        "paired": {"all_vs_excl_n10": paired(H["all"], H["excl_n10"]),
                   "all_vs_rest_beyond": paired(H["all"], H["rest_beyond"]),
                   "rep_beyond_vs_rest_beyond": paired(H["rep_beyond"], H["rest_beyond"])},
        "excl_n10": {"frames_with_fit_min": int(sum(1 for r in remaining_n10 if r >= FIT_MIN)),
                     "median_remaining_matches": float(np.median(remaining_n10)) if remaining_n10 else 0.0},
        "sites": sites.astype(int).tolist(), "counts": occ.astype(int).tolist(),
    }


def static_overlap(row, day, cam, centre, optic):
    """Do the repeated tuples sit on the static pixels found earlier? The comparison rate is the
    same share over ALL lattice sites in the mask, i.e. the lattice's own rate."""
    sys.path.insert(0, str(HERE))
    import optic_pattern as op          # reuse the earlier criterion instead of copying it
    maps = op.day_maps(day, cam)
    maps["grad"] = op.add_gradient(maps["median"])
    S_set, ins, th = op.static_set(maps, centre, *op.PRIMARY)
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.model import warped_to_camera1
    params = load_params()

    sites = np.array(row["sites"], np.int64)
    counts = np.array(row["counts"], np.int64)
    rep = counts >= row["beyond_chance"]["threshold_frames"]
    if cam == "devID1":
        q = warped_to_camera1(sites[:, 0].astype(float), sites[:, 1].astype(float), params)
        ys, xs = q[:, 1], q[:, 0]
    else:
        ys, xs = sites[:, 1].astype(float), sites[:, 0].astype(float)
    on = op.sample_on(S_set, ys, xs)
    mask_px = int(ins.sum())
    if cam in optic["static"] and day == STATIC_DAY:
        declared_px = optic["static"][cam]["primary"]["n_px"]
        agrees = declared_px == int(S_set[ins].sum())
    else:   # the clear day is recorded as a fraction of the mask, not as a pixel count
        frac = optic["static"]["cross_day_cam1"]["clear_area_fraction_of_mask"]
        declared_px = round(frac * mask_px)
        agrees = abs(frac - float(S_set[ins].mean())) < 1e-6
    return {"day": day, "camera": cam,
            "criterion": f"optic_pattern primary g{op.PRIMARY[0]:.0f}_s{op.PRIMARY[1]:.0f}",
            "thresholds": th, "area_px": int(S_set[ins].sum()),
            "area_fraction_of_mask": float(S_set[ins].mean()),
            "optic_pattern_declared_px": declared_px,
            "agrees_with_optic_pattern": agrees,
            "repeated_sites": int(rep.sum()), "repeated_on_static": int(on[rep].sum()),
            "repeated_share_on_static": float(on[rep].mean()) if rep.any() else None,
            "rest_sites": int((~rep).sum()), "rest_on_static": int(on[~rep].sum()),
            "rest_share_on_static": float(on[~rep].mean()) if (~rep).any() else None,
            "all_sites_on_static": float(on.mean()),
            "ratio_repeated_to_all_sites": (float(on[rep].mean() / on.mean())
                                            if rep.any() and on.mean() else None)}


def main():
    sys.path.insert(0, str(REPO / "src"))
    params = load_params()
    c1 = np.array(params.c1, float)
    c2 = np.array(params.c2, float)
    days = sorted(p.name.split("_")[0] for p in V2.glob("*_kornia_loftr.npz"))
    print(f"{len(days)} days, params f={params.f_px} b={params.b_m} c1={c1} c2={c2}", flush=True)

    report = {"declared": {
        "repeat_frames_N": REPEAT_FRAMES,
        "N_rule": "a coordinate tuple is repeated when it appears in at least N of the day's frames",
        "rounding_px": ROUND_PX,
        "rounding_rule": "key = (round(u1), round(v1)) in the dump's stored (warped) frame, nearest "
                         "whole pixel; the stored coordinates are integers on a step-8 lattice, so the "
                         "key is the lattice node",
        "beyond_chance_rule": f"count >= mu + {BEYOND_SD} sd of the uniform-lattice null (same lattice "
                              f"universe, same per-frame match counts, drawn WITHOUT replacement inside "
                              f"a frame as the dump itself does)",
        "shuffle_rule": "the coordinate tuples are permuted across all matches of a day; the multiset is "
                        "kept, the tuple-to-frame assignment is broken. The permutation cannot keep the "
                        "no-duplicate-per-frame property, so its median within-frame duplicate count is "
                        "reported and the chance number comes from the without-replacement null",
        "null_draws": NULL_DRAWS, "shuffle_draws": SHUFFLE_DRAWS, "seed": SEED,
        "mask_radius_px": R_MASK, "fit_min_matches": FIT_MIN, "calibration": CALIB_NAME,
        "sources": ["~/.cache/cbh/v2/dumps", "experiments/v2/optic_pattern.json",
                    "experiments/v2/maps", "experiments/v2/disparity_comb.json"]}}

    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        rows = list(ex.map(analyse_day, days))
    by_day = {r["day"]: r for r in rows}
    # the per-site arrays are needed below but not worth 6 MB of JSON: the summary carries them
    report["days"] = {r["day"]: {k: v for k, v in r.items() if k not in ("sites", "counts")}
                      for r in rows}

    for r in rows:
        q, b, h, p = r["repeat_N"], r["beyond_chance"], r["heights"], r["paired"]
        def f(x):
            return "  -  " if x is None else f"{x:7.0f}"
        dl = p["all_vs_rest_beyond"].get("median_delta_m")
        print(f"{r['day']}: {r['frames']} fr {r['matches']} m "
              f"{r['sites_observed']}/{r['lattice_sites_in_mask']} tuples | "
              f"N={REPEAT_FRAMES}: {q['sites']} tuples {100 * q['share']:5.2f} % of matches "
              f"(chance {100 * q['null_share_median']:5.2f} %, shuffle {100 * q['shuffle_share_median']:5.2f} %) | "
              f"beyond chance {b['sites']:4d} tuples {100 * b['share']:5.1f} % (thr {b['threshold_frames']:.0f} fr, "
              f"chance {100 * b['null_share_median']:.2f} %, shuffle {100 * b['shuffle_share_median']:4.1f} %) | "
              f"H all {f(h['all']['median_m'])} exclN10 {f(h['excl_n10']['median_m'])} "
              f"rep {f(h['rep_beyond']['median_m'])} rest {f(h['rest_beyond']['median_m'])} | "
              f"d(all-rest) {f(dl)} m", flush=True)

    # is the repeated set the same node set from day to day, i.e. does it belong to the matcher
    # rather than to the scene?
    rset = {}
    for r in rows:
        s = np.array(r["sites"], np.int64)
        c = np.array(r["counts"], np.int64)
        rset[r["day"]] = {tuple(x) for x in s[c >= r["beyond_chance"]["threshold_frames"]]}
    names = sorted(rset)
    jac = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = rset[names[i]], rset[names[j]]
            if a and b:
                jac.append(len(a & b) / len(a | b))
    inter = set.intersection(*rset.values())
    union = set.union(*rset.values())
    report["cross_day"] = {
        "repeated_sets_per_day": {k: len(v) for k, v in rset.items()},
        "pairwise_jaccard_median": float(np.median(jac)) if jac else None,
        "pairwise_jaccard_p10_p90": [float(np.percentile(jac, 10)), float(np.percentile(jac, 90))] if jac else None,
        "tuples_in_every_day": len(inter), "tuples_in_any_day": len(union),
        "all_lattice_sites_in_mask": rows[0]["lattice_sites_in_mask"]}
    print(f"cross-day: repeated set {report['cross_day']['pairwise_jaccard_median']:.3f} median Jaccard, "
          f"{len(inter)} tuples repeated on every day of {len(names)}, {len(union)} on any", flush=True)

    with open(OPTIC) as fh:
        optic = json.load(fh)
    ov = {}
    for cam, centre, dy in (("devID1", c1, STATIC_DAY), ("devID2", c2, STATIC_DAY),
                            ("devID1", c1, STATIC_DAY_CLEAR)):
        rec = static_overlap(by_day[dy], dy, cam, centre, optic)
        ov[f"{dy}_{cam}"] = rec
        print(f"{dy} {cam}: static {rec['area_px']} px (optic_pattern.json "
              f"{rec['optic_pattern_declared_px']}), repeated {rec['repeated_on_static']}/"
              f"{rec['repeated_sites']} = {100 * (rec['repeated_share_on_static'] or 0):.3f} % on "
              f"static, rest {100 * (rec['rest_share_on_static'] or 0):.3f} %, all lattice sites "
              f"{100 * rec['all_sites_on_static']:.3f} %", flush=True)
    report["static_overlap"] = ov

    with open(OUT, "w") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    print("wrote", OUT, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
