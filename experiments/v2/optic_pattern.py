# PURPOSE: Is there a fixed high-gradient pattern in front of the lens, and do the
#          matches land on it? Such a pattern is a physical structure on the window:
#          it sits on the SAME pixel in every frame and therefore gives zero
#          disparity, indistinguishable from cloud at infinite height. This script
#          builds the per-pixel map from the raw frames only (no matcher), isolates
#          the static high-gradient pixels by TWO criteria at once (spatial gradient
#          and temporal spread), and then asks the stored match dumps whether they
#          concentrate there. The dump's match coordinates are integers on an 8-px
#          lattice, so the expected rate is measured on that SAME lattice, not on the
#          continuous area: a 2-px speck can never be hit.
# INPUTS: ~/clouds_data/images (raw frames, both cameras, read-only);
#         ~/.cache/cbh/v2/dumps/2025-05-23_kornia_loftr.npz (match coordinates);
#         archive/v1/configs/calib/2025-05-22_affine_old.json (the affine);
#         archive/v1/experiments/temporal_alignment/static_{median,std}.png.
# OUTPUTS: experiments/v2/optic_pattern.json, experiments/v2/optic_pattern.png,
#          experiments/v2/maps/optic_<day>_<cam>.npz (cached per-pixel maps).
# KEYWORDS: static_pattern, window, condensation, temporal_spread, gradient, disparity, matches, height
from __future__ import annotations

import glob
import json
import os
import re
import sys

import cv2
import numpy as np
import scipy.ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))

IMAGES = os.path.expanduser("~/clouds_data/images")
DUMPS = os.path.expanduser("~/.cache/cbh/v2/dumps")
CALIB = os.path.join(REPO, "archive", "v1", "configs", "calib")
ARCH = os.path.join(REPO, "archive", "v1", "experiments", "temporal_alignment")
MAPDIR = os.path.join(HERE, "maps")
OUT_JSON = os.path.join(HERE, "optic_pattern.json")
OUT_PNG = os.path.join(HERE, "optic_pattern.png")

DAY = "2025-05-23"           # the cloudy day: the dump, the heights, the pseudo-pairs
DAY_CLEAR = "2025-05-22"     # the clear day: does the same pixel set stay static there?
CAMERAS = ("devID1", "devID2")
WINDOW = ("08:00", "16:00")  # the matcher's acquisition window (the dump is 481 frames at 60 s)
FRAME_STRIDE = 2             # every 2nd raw frame: 20 s sampling, 1442 of 2884 frames
DECIMATE = 8                 # every 8th kept frame goes into the median (20 s -> 160 s)
from cbh.conventions import R_MASK_PX as R_MASK  # noqa: E402  (the mask's one radius, one owner)
GRAD_SIGMA = 1.0             # smoothing before the gradient, so JPEG quantisation does not dominate
HP_SIGMA = 3.0               # high-pass scale: above the pattern, below the cloud
VARIANTS = ((95.0, 10.0), (95.0, 25.0), (95.0, 50.0),
            (99.0, 10.0), (99.0, 25.0), (99.0, 50.0))   # (gradient pct, spread pct)
PRIMARY = (99.0, 25.0)


def hhmm(path):
    m = re.search(r"T(\d\d)-(\d\d)-\d\d", os.path.basename(path))
    return m.group(1) + ":" + m.group(2)


def frame_paths(day, cam):
    files = sorted(glob.glob(os.path.join(IMAGES, f"img-{day}T*-*-*{cam}.jpg")))
    keep = [f for f in files if WINDOW[0] <= hhmm(f) <= WINDOW[1]]
    return files, keep


# PURPOSE: Build the per-pixel maps of one camera on one day from the raw frames.
# INPUTS: day, cam, force.
# OUTPUTS: dict of float32 maps (median, mean, std, hp_mean, hp_std) and a frame count.
def day_maps(day, cam, force=False):
    os.makedirs(MAPDIR, exist_ok=True)
    cache = os.path.join(MAPDIR, f"optic_{day}_{cam}.npz")
    if os.path.isfile(cache) and not force:
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    _, keep = frame_paths(day, cam)
    keep = keep[::FRAME_STRIDE]
    n = len(keep)
    s1 = np.zeros((1920, 1920), np.float32)
    s2 = np.zeros((1920, 1920), np.float32)
    h1 = np.zeros((1920, 1920), np.float32)
    h2 = np.zeros((1920, 1920), np.float32)
    kept = []
    for i, f in enumerate(keep):
        a = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if a is None:
            continue
        a = a.astype(np.float32)
        hp = a - cv2.GaussianBlur(a, (0, 0), HP_SIGMA)
        s1 += a
        s2 += a * a
        h1 += hp
        h2 += hp * hp
        if i % DECIMATE == 0:
            kept.append(a.astype(np.uint8))
        if (i + 1) % 500 == 0:
            print(f"  {day} {cam} {i+1}/{n}", flush=True)
    nf = float(n)
    mean = (s1 / nf).astype(np.float32)
    std = np.sqrt(np.maximum(s2 / nf - (s1 / nf) ** 2, 0.0)).astype(np.float32)
    hp_mean = (h1 / nf).astype(np.float32)
    hp_std = np.sqrt(np.maximum(h2 / nf - (h1 / nf) ** 2, 0.0)).astype(np.float32)
    stack = np.stack(kept).astype(np.float32)      # median in row bands: 5 GB at once is too much
    med = np.empty((1920, 1920), np.float32)
    for r0 in range(0, 1920, 256):
        med[r0:r0 + 256] = np.median(stack[:, r0:r0 + 256, :], axis=0)
    np.savez(cache, median=med, mean=mean, std=std, hp_mean=hp_mean, hp_std=hp_std, n=float(n))
    return {"median": med, "mean": mean, "std": std, "hp_mean": hp_mean,
            "hp_std": hp_std, "n": float(n)}


def add_gradient(med, sigma=GRAD_SIGMA):
    g = cv2.GaussianBlur(med, (0, 0), sigma)
    gy, gx = np.gradient(g.astype(np.float64))
    return np.hypot(gx, gy).astype(np.float32)


def centres():
    from pathlib import Path
    from cbh.config.calibration import load_calibration
    from cbh.data.mask import camera_centres
    cal = load_calibration(Path(CALIB), "2025-05-22_affine_old")
    c1, c2 = camera_centres(cal, (1920, 1920))
    return cal, c1, c2


def radius_field(centre):
    y, x = np.mgrid[0:1920, 0:1920]
    return np.hypot(x - centre[0], y - centre[1])


def static_set(maps, centre, grad_pct, spread_pct):
    """Static = high spatial gradient of the median AND low relative temporal spread.
    Two criteria at once: a moving cloud edge has gradient but no temporal stability,
    a smooth sky patch has stability but no gradient."""
    ins = radius_field(centre) <= R_MASK
    grad = maps["grad"]
    srel = maps["hp_std"] / (maps["median"] + 1.0)     # relative temporal spread, illumination-free
    gt = float(np.percentile(grad[ins], grad_pct))
    st = float(np.percentile(srel[ins], spread_pct))
    return ins & (grad >= gt) & (srel <= st), ins, {
        "grad_pct": grad_pct, "grad_threshold_DN_per_px": gt,
        "spread_pct": spread_pct, "spread_threshold": st}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(c - h), float(c + h))


def sample_on(S, ys, xs):
    return S[np.clip(np.round(ys).astype(int), 0, 1919), np.clip(np.round(xs).astype(int), 0, 1919)]


def main():
    cal, c1, c2 = centres()
    inv = cv2.invertAffineTransform(np.array(cal.matrix_2x3, float))
    print(f"c1={c1} c2={c2} centre_gap={np.hypot(*(c2 - c1)):.1f} px", flush=True)

    out = {"day": DAY, "day_clear": DAY_CLEAR, "window": list(WINDOW),
           "mask": {"r_px": R_MASK, "c1_px": [float(c1[0]), float(c1[1])],
                    "c2_px": [float(c2[0]), float(c2[1])]},
           "maps": {}, "static": {}, "matches": {}, "heights": {}, "archive": {}}

    maps = {}
    for day in (DAY, DAY_CLEAR):
        for cam in CAMERAS:
            if day == DAY_CLEAR and cam != "devID1":
                continue
            files, keep = frame_paths(day, cam)
            print(f"{day} {cam}: {len(keep)} frames in {WINDOW[0]}-{WINDOW[1]}, {len(files)} on disk", flush=True)
            m = day_maps(day, cam)
            m["grad"] = add_gradient(m["median"])
            maps[(day, cam)] = m
            centre = c1 if cam == "devID1" else c2
            ins = radius_field(centre) <= R_MASK
            pct = lambda a, qs: {f"p{q}": float(np.percentile(a[ins], q)) for q in qs}
            out["maps"][f"{day}_{cam}"] = {
                "frames": int(m["n"]), "frames_on_disk": len(files), "window": list(WINDOW),
                "median_DN": pct(m["median"], [1, 50, 99]),
                "temporal_std_DN": pct(m["std"], [1, 5, 50, 95, 99]),
                "hp_std_DN": pct(m["hp_std"], [1, 5, 50, 95, 99]),
                "grad_DN_per_px": pct(m["grad"], [50, 90, 95, 99, 99.9]),
                "rel_spread": pct(m["hp_std"] / (m["median"] + 1.0), [5, 25, 50, 75, 95]),
                "mask_px": int(ins.sum()), "mask_area_fraction": float(ins.mean())}

    # --- the match lattice: coordinates are integers on an 8-px grid ---
    d = np.load(os.path.join(DUMPS, f"{DAY}_kornia_loftr.npz"), allow_pickle=True)
    nfr = len(d["stamps"])
    U1 = [np.asarray(x, float) for x in d["u1"]]
    V1 = [np.asarray(x, float) for x in d["v1"]]
    U2 = [np.asarray(x, float) for x in d["u2"]]
    V2 = [np.asarray(x, float) for x in d["v2"]]
    u1 = np.concatenate(U1); v1 = np.concatenate(V1)
    u2 = np.concatenate(U2); v2 = np.concatenate(V2)
    q1 = np.stack([inv[0, 0] * u1 + inv[0, 1] * v1 + inv[0, 2],
                   inv[1, 0] * u1 + inv[1, 1] * v1 + inv[1, 2]], axis=1)
    us = np.unique(np.concatenate([np.asarray(x, float) for x in d["u1"]]))
    vs = np.unique(np.concatenate([np.asarray(x, float) for x in d["v1"]]))
    UU, VV = np.meshgrid(us, vs)
    ql = np.stack([inv[0, 0] * UU.ravel() + inv[0, 1] * VV.ravel() + inv[0, 2],
                   inv[1, 0] * UU.ravel() + inv[1, 1] * VV.ravel() + inv[1, 2]], axis=1)
    lat1 = np.hypot(ql[:, 0] - c1[0], ql[:, 1] - c1[1]) <= R_MASK
    lat2 = np.hypot(UU.ravel() - c2[0], VV.ravel() - c2[1]) <= R_MASK
    out["matches"] = {"frames": int(nfr), "n_matches": int(len(u1)),
                      "lattice_step_px": float(np.diff(us).min()),
                      "lattice_sites_cam1_in_mask": int(lat1.sum()),
                      "lattice_sites_cam2_in_mask": int(lat2.sum()),
                      "match_coords_cam1_in_mask": int((np.hypot(q1[:, 0] - c1[0],
                                                                 q1[:, 1] - c1[1]) <= R_MASK).sum()),
                      "variants": {}}

    # --- static high-gradient pixels, per camera, per threshold variant ---
    for cam in CAMERAS:
        centre = c1 if cam == "devID1" else c2
        out["static"][cam] = {"variants": {}}
        for gp, sp in VARIANTS:
            S, ins, th = static_set(maps[(DAY, cam)], centre, gp, sp)
            lab, ncl = ndi.label(S)
            sizes = np.array(ndi.sum(S, lab, range(1, ncl + 1))) if ncl else np.array([])
            out["static"][cam]["variants"][f"g{gp:.0f}_s{sp:.0f}"] = {
                "thresholds": th, "n_px": int(S[ins].sum()),
                "area_fraction_of_mask": float(S[ins].mean()), "clusters": int(ncl),
                "cluster_px_p50": float(np.median(sizes)) if ncl else 0.0,
                "cluster_px_p90": float(np.percentile(sizes, 90)) if ncl else 0.0,
                "cluster_px_max": float(sizes.max()) if ncl else 0.0}
            if (gp, sp) == PRIMARY:
                maps[(DAY, cam, "static")] = S
        S = maps[(DAY, cam, "static")]
        ins = radius_field(centre) <= R_MASK
        out["static"][cam]["primary"] = out["static"][cam]["variants"][
            f"g{PRIMARY[0]:.0f}_s{PRIMARY[1]:.0f}"]
        print(f"{cam} static primary: {int(S[ins].sum())} px = "
              f"{100 * S[ins].mean():.4f} % of mask, "
              f"{out['static'][cam]['primary']['clusters']} clusters", flush=True)

    # --- does the same pixel set stay static on the other day (a fixed pattern would)? ---
    S_clear, ins1, _ = static_set(maps[(DAY_CLEAR, "devID1")], c1, *PRIMARY)
    S_c = maps[(DAY, "devID1", "static")]
    out["static"]["cross_day_cam1"] = {
        "day_clear": DAY_CLEAR, "criterion": f"primary g{PRIMARY[0]:.0f}_s{PRIMARY[1]:.0f}",
        "clear_area_fraction_of_mask": float(S_clear[ins1].mean()),
        "overlap_of_clear_in_cloudy": float((S_clear & S_c)[ins1].sum() / max(S_clear[ins1].sum(), 1)),
        "jaccard": float((S_clear & S_c)[ins1].sum() / max((S_clear | S_c)[ins1].sum(), 1))}

    # --- where do the matches land, per variant: observed vs the same-lattice expectation ---
    for cam in CAMERAS:
        S1 = maps[(DAY, cam, "static")]
        lat = lat1 if cam == "devID1" else lat2
        ys = (q1[:, 1] if cam == "devID1" else v2)
        xs = (q1[:, 0] if cam == "devID1" else u2)
        yl = (ql[:, 1] if cam == "devID1" else VV.ravel())
        xl = (ql[:, 0] if cam == "devID1" else UU.ravel())
        nlat = int(lat.sum()); hitlat = sample_on(S1, yl[lat], xl[lat])
        exp_frac = float(hitlat.mean()) if nlat else float("nan")
        hit = sample_on(S1, ys, xs)
        frac = float(hit.mean())
        se = np.sqrt(exp_frac * (1 - exp_frac) / max(len(hit), 1))
        z = (frac - exp_frac) / se if se > 0 else float("nan")
        out["matches"]["variants"][cam] = {
            "observed_fraction": frac, "observed_wilson95": list(wilson(int(hit.sum()), len(hit))),
            "lattice_sites_on_static": int(hitlat.sum()), "lattice_sites_in_mask": nlat,
            "lattice_expected_fraction": exp_frac,
            "lattice_expected_counts": [int(hitlat.sum()), nlat],
            "ratio_to_lattice_expectation": float(frac / exp_frac) if exp_frac else None,
            "z_vs_lattice": float(z),
            "area_fraction_of_mask": out["static"][cam]["variants"][
                f"g{PRIMARY[0]:.0f}_s{PRIMARY[1]:.0f}"]["area_fraction_of_mask"]}
        # per-frame median fraction, primary variant only
        per = [float(sample_on(S1, V1[i], U1[i]).mean()) if len(U1[i]) else float("nan")
               for i in range(nfr)]
        per = np.array([p for p in per if np.isfinite(p)])
        out["matches"]["variants"][cam]["per_frame_mean_fraction"] = float(per.mean())
        out["matches"]["variants"][cam]["per_frame_n"] = int(len(per))
        # the same test at every threshold setting, so the verdict cannot be a threshold artefact
        allv = {}
        for gp, sp in VARIANTS:
            Sv, insv, _ = static_set(maps[(DAY, cam)],
                                     c1 if cam == "devID1" else c2, gp, sp)
            hv = sample_on(Sv, ys, xs)
            hl = sample_on(Sv, yl[lat], xl[lat])
            ef = float(hl.mean()) if hl.size else float("nan")
            allv[f"g{gp:.0f}_s{sp:.0f}"] = {
                "area_fraction_of_mask": float(Sv[insv].mean()),
                "observed_fraction": float(hv.mean()),
                "lattice_expected_fraction": ef,
                "ratio_to_lattice_expectation": float(hv.mean() / ef) if ef else None}
        out["matches"]["variants"][cam]["all_variants"] = allv
        print(f"{cam}: matches {100 * frac:.4f} % vs lattice {100 * exp_frac:.4f} % "
              f"({hitlat.sum()}/{nlat} sites), ratio {frac / exp_frac:.2f}, z {z:.1f}", flush=True)

    # --- the random-point control: the same mask, no match involved ---
    rng = np.random.default_rng(20260523)
    th = rng.uniform(0, 2 * np.pi, 400000)
    rad = np.sqrt(rng.uniform(0, 1, 400000)) * R_MASK
    xu = c1[0] + rad * np.cos(th); yu = c1[1] + rad * np.sin(th)
    S_c1 = maps[(DAY, "devID1", "static")]
    S_c2 = maps[(DAY, "devID2", "static")]
    hu = sample_on(S_c1, yu, xu)
    th2 = rng.uniform(0, 2 * np.pi, len(u1))
    rad2 = np.sqrt(rng.uniform(0, 1, len(u1))) * R_MASK
    xr = c1[0] + rad2 * np.cos(th2); yr = c1[1] + rad2 * np.sin(th2)
    hr = sample_on(S_c1, yr, xr)
    h2u = sample_on(S_c2, c2[1] + rad * np.sin(th), c2[0] + rad * np.cos(th))
    out["matches"]["control_uniform_random_points"] = {
        "n": int(len(hu)), "cam1_fraction": float(hu.mean()),
        "cam1_wilson95": list(wilson(int(hu.sum()), len(hu))),
        "cam2_fraction": float(h2u.mean()),
        "cam2_wilson95": list(wilson(int(h2u.sum()), len(h2u))),
        "second_draw_n": int(len(hr)), "second_draw_fraction": float(hr.mean()),
        "note": "uniform points in the SAME mask; unlike the matches they are not on the 8-px lattice"}

    # --- heights with and without the static-pixel matches ---
    from cbh.geometry.params import load as load_params
    from cbh.geometry.fit import fit_height
    params = load_params(CALIB, "2025-05-22_affine_old")
    S_c1 = maps[(DAY, "devID1", "static")]
    S_c2 = maps[(DAY, "devID2", "static")]
    heights = {k: [] for k in ("all", "excl_cam1", "excl_cam2", "excl_either")}
    paired = []
    for i in range(nfr):
        u1f, v1f, u2f, v2f = U1[i], V1[i], U2[i], V2[i]
        du = np.asarray(d["du"][i], float); cf = np.asarray(d["conf"][i], float)
        if len(u1f) == 0:
            continue
        qq = np.stack([inv[0, 0] * u1f + inv[0, 1] * v1f + inv[0, 2],
                       inv[1, 0] * u1f + inv[1, 1] * v1f + inv[1, 2]], axis=1)
        m1 = np.hypot(u1f - c2[0], v1f - c2[1]) <= R_MASK
        m2 = np.hypot(u2f - c2[0], v2f - c2[1]) <= R_MASK
        h1_ = (np.hypot(qq[:, 0] - c1[0], qq[:, 1] - c1[1]) <= R_MASK) & sample_on(S_c1, qq[:, 1], qq[:, 0])
        h2_ = m2 & sample_on(S_c2, v2f, u2f)
        both = m1 & m2
        got = {}
        for key, keep in (("all", both), ("excl_cam1", both & ~h1_),
                          ("excl_cam2", both & ~h2_), ("excl_either", both & ~(h1_ | h2_))):
            if keep.sum() < 50:
                continue
            r = fit_height(u1f[keep], v1f[keep], du[keep], cf[keep], params)
            if r.get("status") == "ok":
                heights[key].append(float(r["H_m"]))
                got[key] = float(r["H_m"])
            else:
                got[key] = None
        if "all" in got and got.get("excl_either") is not None:
            paired.append((str(d["stamps"][i]), got["all"], got["excl_either"],
                           int(h1_.sum()), int(h2_.sum())))
    for key, hs in heights.items():
        h = np.array(hs, float)
        out["heights"][key] = {"frames_ok": int(len(h)),
                               "median_m": float(np.median(h)) if len(h) else None,
                               "q25_m": float(np.percentile(h, 25)) if len(h) else None,
                               "q75_m": float(np.percentile(h, 75)) if len(h) else None,
                               "mean_m": float(h.mean()) if len(h) else None,
                               "p95_m": float(np.percentile(h, 95)) if len(h) else None,
                               "max_m": float(h.max()) if len(h) else None,
                               "frames_above_5000_m": int((h > 5000).sum()) if len(h) else 0}
    if out["heights"]["all"]["median_m"] is not None:
        for key in ("excl_cam1", "excl_cam2", "excl_either"):
            if out["heights"][key]["median_m"] is not None:
                out["heights"][key]["delta_median_m"] = (
                    out["heights"][key]["median_m"] - out["heights"]["all"]["median_m"])
    if paired:
        a = np.array([p[1] for p in paired], float); b = np.array([p[2] for p in paired], float)
        dd = b - a
        out["heights"]["paired"] = {
            "frames": int(len(paired)),
            "median_delta_m": float(np.median(dd)),
            "mean_delta_m": float(dd.mean()),
            "sd_delta_m": float(dd.std(ddof=1)),
            "max_abs_delta_m": float(np.abs(dd).max()),
            "frames_delta_gt_100_m": int((np.abs(dd) > 100).sum()),
            "frames_delta_gt_500_m": int((np.abs(dd) > 500).sum()),
            "top5_by_height_before": [{"stamp": p[0], "H_all_m": p[1], "H_excl_either_m": p[2],
                                       "static_hits_cam1": p[3], "static_hits_cam2": p[4]}
                                      for p in sorted(paired, key=lambda p: -p[1])[:5]]}

    # --- the archive's own static maps: does our picture agree with them? ---
    from PIL import Image
    for name in ("static_median", "static_std"):
        p = os.path.join(ARCH, name + ".png")
        if not os.path.isfile(p):
            continue
        im = np.asarray(Image.open(p).convert("L"), np.float64)
        if im.shape != (1920, 1920):
            continue
        a = maps[(DAY, "devID1")]["median"] if name == "static_median" else maps[(DAY, "devID1")]["std"]
        out["archive"][name + "_pearson_r_in_mask"] = float(np.corrcoef(a[ins1], im[ins1])[0, 1])
        out["archive"][name + "_pearson_r_in_image_circle"] = float(
            np.corrcoef(a[radius_field(c1) <= 860], im[radius_field(c1) <= 860])[0, 1])
    out["archive"]["source"] = ("archive/v1/experiments/temporal_alignment (PNG only, "
                                "no script, no frame count, no date in the PNG)")

    with open(OUT_JSON, "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    plot(maps, out, c1, c2)
    print("wrote", OUT_JSON, OUT_PNG, flush=True)


def plot(maps, out, c1, c2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sl = (slice(660, 1260), slice(660, 1260))
    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    for row, cam in enumerate(CAMERAS):
        centre = c1 if cam == "devID1" else c2
        m = maps[(DAY, cam)]
        S = maps[(DAY, cam, "static")]
        v = lambda a: np.clip((a[sl] - np.percentile(a, 2)) /
                              (np.percentile(a, 98) - np.percentile(a, 2) + 1e-9), 0, 1)
        axes[row, 0].imshow(v(m["median"]), cmap="gray"); axes[row, 0].set_title(f"{cam} median")
        axes[row, 1].imshow(v(m["std"]), cmap="gray"); axes[row, 1].set_title(f"{cam} temporal std")
        axes[row, 2].imshow(v(m["grad"]), cmap="inferno"); axes[row, 2].set_title(f"{cam} |grad median|")
        ov = np.dstack([v(m["median"])] * 3)
        ov[..., 0] = np.maximum(ov[..., 0], S[sl].astype(float))
        ov[..., 1] *= (1 - 0.6 * S[sl]); ov[..., 2] *= (1 - 0.6 * S[sl])
        axes[row, 3].imshow(ov)
        p = out["static"][cam]["primary"]
        axes[row, 3].set_title(f"{cam} static set (red): {100 * p['area_fraction_of_mask']:.2f}% "
                               f"of mask, {p['clusters']} clusters")
        for a in axes[row]:
            a.add_patch(plt.Circle((300, 300), R_MASK, fill=False, color="cyan", lw=0.8))
            a.set_xlim(0, 600); a.set_ylim(600, 0); a.axis("off")
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=90)
    print("wrote", OUT_PNG, flush=True)


if __name__ == "__main__":
    main()
