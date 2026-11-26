# PURPOSE: Decide whether the height's dependence on the mask radius is instrumental or
#          scenic. Three measurements: (1) the ring profile of H (six rings to R = 300) on
#          several days and both matchers, and whether its shape repeats; (2) one radial
#          nuisance term added to the fit (a * (r/R)^2 in disparity pixels), checking that H
#          becomes radius-independent and that the coefficient is stable across frames and
#          days; (3) the coefficient expressed as pixels at the mask edge and compared with
#          the measured static field (2.1 px).
# INPUTS: ~/.cache/cbh/multiday/dumps (8 days, RoMa and kornia LoFTR, 180 s cadence) and
#         ~/.cache/cbh/v2/dumps (23 days, LoFTR, 60 s); the frozen calibration.
# OUTPUTS: experiments/v2/radial_profile.json (deterministic), tables on stdout.
# KEYWORDS: flatness, ring_profile, nuisance_term, instrumental, scene, layer_2
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "radial_profile.json"
MD = Path.home() / ".cache" / "cbh" / "multiday" / "dumps"
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
RINGS = [0, 50, 100, 150, 200, 250, 300]

sys.path.insert(0, str(REPO / "src"))
from cbh.conventions import CROP_PX, R_MASK_PX  # noqa: E402  (the mask radius and the crop, one owner)

CROP_CENTRE = CROP_PX / 2.0     # the crop's own centre, in crop pixels of the multiday dumps
DAYS_MD = ("2025-05-15", "2025-05-18", "2025-05-21", "2025-05-24",
           "2025-05-28", "2025-05-31", "2025-06-03", "2025-06-06")
# additional LoFTR days that only exist in the v2 (60 s) dumps
DAYS_V2 = ("2025-05-16", "2025-05-23")


def load_frames(path, max_frames=120):
    """Read one dump. Two schemas: the v2 dumps store separate u1/v1/du in the full 1920
    frame; the earlier multiday dumps store kp1/kp2 in the 640 crop coordinates."""
    out = []
    with np.load(path, allow_pickle=True) as d:
        stamps = [str(s) for s in d["stamps"]]
        v2 = "u1" in d.files
        for i, stamp in enumerate(stamps[:max_frames]):
            if v2:
                u1 = np.atleast_1d(np.asarray(d["u1"][i], float))
                v1 = np.atleast_1d(np.asarray(d["v1"][i], float))
                du = np.atleast_1d(np.asarray(d["du"][i], float))
                if len(u1) == 0 or not (len(u1) == len(v1) == len(du)):
                    continue
            else:
                kp1 = np.atleast_2d(np.asarray(d["kp1"][i], float))
                kp2 = np.atleast_2d(np.asarray(d["kp2"][i], float))
                if kp1.size == 0 or kp2.size == 0 or kp1.shape[0] != kp2.shape[0]:
                    continue
                u1, v1 = kp1[:, 0], kp1[:, 1]
                du = u1 - kp2[:, 0]
            out.append({"stamp": stamp, "u1": u1, "v1": v1, "du": du})
    return out


def ring_profile(frames, params, centre, radius=R_MASK_PX):
    """Median H per ring across frames, and the per-frame profiles for spread."""
    profiles = []
    for f in frames:
        r = np.hypot(f["u1"] - centre[0], f["v1"] - centre[1])
        keep = r <= radius
        row = []
        for lo, hi in zip(RINGS[:-1], RINGS[1:]):
            m = keep & (r >= lo) & (r < hi)
            if m.sum() < 50:
                row.append(np.nan)
                continue
            fit = fit_ring(f["u1"][m], f["v1"][m], f["du"][m], params)
            row.append(fit["H_m"] if fit and fit.get("status") == "ok" else np.nan)
        if np.isfinite(row).sum() >= 3:
            profiles.append(row)
    if not profiles:
        return None, []
    P = np.array(profiles, float)
    return np.nanmedian(P, axis=0).tolist(), P


def fit_ring(u, v, du, params, a_nuisance=0.0):
    from cbh.geometry.fit import fit_height
    """Fit H (and optionally the nuisance a) on the given matches."""
    if len(u) < 50:
        return None
    if a_nuisance == 0.0:
        return fit_height(u, v, du, np.ones(len(du)), params)
    from cbh.geometry.model import du_model
    conf = np.ones(len(du))
    centre = float(np.median(du))
    H = float(np.clip(params.f_px * params.b_m / max(centre, 1e-6), 300.0, 20000.0))
    a = 0.0
    scale = 1.0
    for _ in range(30):
        pred = du_model(u, v, H, params) + a * rad2(u, v, params)
        r = du - pred
        scale = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-6
        w = np.where(np.abs(r) <= 1.345 * scale, 1.0, 1.345 * scale / np.maximum(np.abs(r), 1e-9))
        eps = max(1.0, H * 0.01)
        dH = (du_model(u, v, H + eps, params) - du_model(u, v, H - eps, params)) / (2 * eps)
        X = np.column_stack([dH, rad2(u, v, params)])
        try:
            step, *_ = np.linalg.lstsq(X * w[:, None], (r * w), rcond=None)
        except np.linalg.LinAlgError:
            break
        H = float(np.clip(H + step[0], 300.0, 20000.0))
        a = float(a + step[1])
        if abs(step[0]) < 0.5 and abs(step[1]) < 1e-4:
            break
    pred = du_model(u, v, H, params) + a * rad2(u, v, params)
    r = du - pred
    scale = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-6
    w = np.where(np.abs(r) <= 1.345 * scale, 1.0, 1.345 * scale / np.maximum(np.abs(r), 1e-9))
    eps = max(1.0, H * 0.01)
    dH = (du_model(u, v, H + eps, params) - du_model(u, v, H - eps, params)) / (2 * eps)
    X = np.column_stack([dH, rad2(u, v, params)])
    cov = (scale ** 2) * np.linalg.pinv((X * w[:, None]).T @ (X * w[:, None]))
    return {"status": "ok", "H_m": H, "a_px": a,
            "H_sigma_m": float(np.sqrt(max(cov[0, 0], 0))),
            "a_sigma_px": float(np.sqrt(max(cov[1, 1], 0))),
            "rms_px": float(np.sqrt(np.mean((r[w > 0.5]) ** 2))), "n": int(len(u))}


def rad2(u, v, params):
    r = np.hypot(np.asarray(u, float) - params.c2[0], np.asarray(v, float) - params.c2[1])
    return (r / 300.0) ** 2


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.geometry.params import load
    params = load(CALIB)
    report = {"rings_px": RINGS, "days": {}, "profiles": {}, "nuisance": {}, "v2_check": {}}

    profiles = {}
    for matcher in ("kornia_loftr", "roma"):
        for day in DAYS_MD:
            path = MD / f"{day}_{matcher}.npz"
            if not path.is_file():
                continue
            frames = load_frames(path, max_frames=60)
            prof, P = ring_profile(frames, params, (CROP_CENTRE, CROP_CENTRE))
            if prof is None:
                continue
            profiles[f"{day}_{matcher}"] = prof
            report["days"].setdefault(day, {})[matcher] = {
                "frames": len(P), "profile_m": [None if not np.isfinite(x) else round(x, 0) for x in prof],
                "iqr_m": [None if not np.isfinite(x) else round(float(np.nanpercentile(P[:, i], 75)
                                                                     - np.nanpercentile(P[:, i], 25)), 0)
                          for i, x in enumerate(prof)]}
    for day in DAYS_V2:
        path = V2 / f"{day}_kornia_loftr.npz"
        if not path.is_file():
            continue
        frames = load_frames(path, max_frames=60)
        prof, P = ring_profile(frames, params, params.c2)
        if prof is None:
            continue
        profiles[f"{day}_kornia_loftr_v2"] = prof
        report["days"].setdefault(day, {})["kornia_loftr_v2"] = {
            "frames": len(P),
            "profile_m": [None if not np.isfinite(x) else round(x, 0) for x in prof],
            "iqr_m": [None if not np.isfinite(x) else round(float(np.nanpercentile(P[:, i], 75)
                                                                 - np.nanpercentile(P[:, i], 25)), 0)
                      for i, x in enumerate(prof)]}
    report["profiles"] = profiles

    # does the shape repeat? correlation of the per-day profiles (matcher-specific and across)
    def corr(a, b):
        a = np.array(a, float); b = np.array(b, float)
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 3:
            return None
        return float(np.corrcoef(a[m], b[m])[0, 1])

    keys = sorted(profiles)
    pairs = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            c = corr(profiles[keys[i]], profiles[keys[j]])
            if c is not None:
                pairs.append({"a": keys[i], "b": keys[j], "corr": round(c, 3)})
    report["profile_correlation"] = {"pairs": pairs,
                                     "median_corr": round(float(np.median([p["corr"] for p in pairs])), 3)
                                     if pairs else None}

    # nuisance term: H and a jointly on the v2 dumps, then per-ring H with a frozen.
    # (The multiday dumps live in v1's aligned 640 crop frame, where this model does not
    # apply, so only the v2 dumps can carry the geometry.)
    for day in ("2025-05-16", "2025-05-21", "2025-05-23"):
        for matcher in ("kornia_loftr",):
            path = V2 / f"{day}_{matcher}.npz"
            if not path.is_file():
                continue
            frames = load_frames(path, max_frames=8)
            fits = []
            for f in frames:
                r = np.hypot(f["u1"] - params.c2[0], f["v1"] - params.c2[1])
                keep = r <= 300.0
                if keep.sum() < 50:
                    continue
                fit = fit_ring(f["u1"][keep], f["v1"][keep], f["du"][keep], params, a_nuisance=1.0)
                if fit and fit.get("status") == "ok":
                    fits.append(fit)
            if not fits:
                continue
            a_frozen = float(np.median([x["a_px"] for x in fits]))
            ring_h = []
            for lo, hi in zip(RINGS[:-1], RINGS[1:]):
                hs = []
                for f in frames:
                    r = np.hypot(f["u1"] - params.c2[0], f["v1"] - params.c2[1])
                    m = (r <= 300.0) & (r >= lo) & (r < hi)
                    if m.sum() < 50:
                        continue
                    fit = fit_ring(f["u1"][m], f["v1"][m],
                                   f["du"][m] - a_frozen * rad2(f["u1"][m], f["v1"][m], params),
                                   params)
                    if fit and fit.get("status") == "ok":
                        hs.append(fit["H_m"])
                ring_h.append(round(float(np.median(hs)), 0) if hs else None)
            report["nuisance"][f"{day}_{matcher}"] = {
                "frames": len(fits),
                "H_median_m": round(float(np.median([x["H_m"] for x in fits])), 0),
                "a_median_px_at_edge": round(a_frozen, 3),
                "a_iqr_px": round(float(np.percentile([x["a_px"] for x in fits], 75)
                                        - np.percentile([x["a_px"] for x in fits], 25)), 3),
                "a_sigma_median_px": round(float(np.median([x["a_sigma_px"] for x in fits])), 3),
                "rms_median_px": round(float(np.median([x["rms_px"] for x in fits])), 3),
                "rings_with_frozen_a": ring_h,
                "rings_flatness_m": (round(max(ring_h) - min(ring_h), 0)
                                     if all(v is not None for v in ring_h) else None)}

    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    for key, v in report["nuisance"].items():
        print(f"{key:24} H={v['H_median_m']:7.0f} m  a={v['a_median_px_at_edge']:+.3f} +- "
              f"{v['a_sigma_median_px']:.3f} px  rms={v['rms_median_px']:.2f}")
    print("corr median:", report["profile_correlation"]["median_corr"])
    for day, v in report["days"].items():
        for m, d in v.items():
            print(day, m, "profile", d["profile_m"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
