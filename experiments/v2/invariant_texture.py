# PURPOSE: Fix the texture measure and re-check conditional validity. The absolute threshold sigma >= 1.5
#          labels the real cloud texture as sky on days whose frame contrast is low (median sigma 0.75 on
#          2025-06-06), so the feature must be normalised by the frame itself. Here the point's sigma is
#          compared with the sigma distribution of random pixels inside the mask of the SAME frame
#          (percentile rank), the threshold is declared as the 80th percentile, and the split is redone.
#          A second candidate is tested: whether the disparity mode tracks the reference height, i.e.
#          whether mode movement predicts the error better than the texture share.
# INPUTS: the recorded LoFTR dumps (no new matcher runs) + the frame cache; saved RoMa/LoFTR aggregates.
# OUTPUTS: experiments/v2/invariant_texture.json (deterministic), tables on stdout.
# KEYWORDS: invariant_texture, percentile_rank, mode_movement, conditional_validity
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
FRAMES = Path.home() / ".cache" / "cbh" / "multiday"
OUT = REPO / "experiments" / "v2" / "invariant_texture.json"
COND = REPO / "experiments" / "v2" / "conditional_validity.json"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
PATCH = 2
PCT_MIN = 80.0          # declared: a point is textured when its sigma beats 80 % of the frame
MAX_FRAMES = 90
DAYS = ("2025-05-15", "2025-05-18", "2025-05-21", "2025-05-24", "2025-05-31", "2025-06-03", "2025-06-06")


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 4:
        return None
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return round(float((ra * rb).sum() / den), 3) if den else None


def blind_mode(du):
    if len(du) < 50:
        return None
    edges = np.arange(-40.0, 160.0 + 1.0, 1.0)
    counts, _ = np.histogram(du, bins=edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    counts = counts.astype(float); counts[np.abs(centres) <= 3.0] = 0.0
    smooth = np.convolve(counts, np.array([1.0, 2.0, 1.0]) / 4.0, mode="same")
    if smooth.max() < 0.01 * len(du):
        return None
    return float(centres[int(np.argmax(smooth))])


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load
    from cbh.geometry.fit import fit_height

    params = load(CALIB)
    centre = params.c2
    report = {"declared": {"percentile_min": PCT_MIN, "patch_px": 2 * PATCH + 1,
                           "normalisation": "point sigma vs sigma of 2000 random in-mask pixels of the same frame",
                           "split_rule": "median of the per-day share over the seven days"},
              "days": {}}
    for day in DAYS:
        fdir = FRAMES / day
        dump = V2 / f"{day}_kornia_loftr.npz"
        if not fdir.is_dir() or not dump.is_file():
            continue
        imgs = sorted(fdir.glob("*devID2.jpg"))
        if not imgs:
            continue
        d = np.load(dump, allow_pickle=True)
        cache, shares, modes, Hs = [], [], [], []
        for i in range(min(len(d["stamps"]), MAX_FRAMES)):
            du = np.atleast_1d(np.asarray(d["du"][i], float))
            u2 = np.atleast_1d(np.asarray(d["u2"][i], float))
            v2 = np.atleast_1d(np.asarray(d["v2"][i], float))
            if len(du) < 50:
                continue
            img = cv2.imread(str(imgs[i % len(imgs)]), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            hh, ww = img.shape
            ui = np.clip(np.round(u2).astype(int), PATCH, ww - PATCH - 1)
            vi = np.clip(np.round(v2).astype(int), PATCH, hh - PATCH - 1)
            sig = np.array([img[y - PATCH:y + PATCH + 1, x - PATCH:x + PATCH + 1].std()
                            for y, x in zip(vi, ui)])
            # frame reference: sigma of random points inside the mask radius
            rng = np.random.default_rng(11)
            ang = rng.uniform(0, 2 * np.pi, 2000); rad = np.sqrt(rng.uniform(0, 1, 2000)) * 300.0
            ru = np.clip(np.round(centre[0] + rad * np.cos(ang)).astype(int), PATCH, ww - PATCH - 1)
            rv = np.clip(np.round(centre[1] + rad * np.sin(ang)).astype(int), PATCH, hh - PATCH - 1)
            sig_ref = np.array([img[y - PATCH:y + PATCH + 1, x - PATCH:x + PATCH + 1].std()
                                for y, x in zip(rv, ru)])
            pct = np.array([100.0 * float((sig_ref < s).mean()) for s in sig])
            keep = pct >= PCT_MIN
            shares.append(float(keep.mean()))
            mode = blind_mode(du)
            modes.append(mode)
            if mode is not None and keep.any():
                sel = keep & (np.abs(du - mode) <= 2.0)
                if sel.sum() >= 50:
                    u1 = np.asarray(d["u1"][i], float); v1 = np.asarray(d["v1"][i], float)
                    fit = fit_height(u1[sel], v1[sel], du[sel], np.ones(int(sel.sum())), params,
                                     min_matches=50)
                    if fit.get("status") == "ok":
                        Hs.append(fit["H_m"])
        if not shares:
            continue
        report["days"][day] = {"frames": len(shares),
                               "invariant_texture_share": round(float(np.median(shares)), 3),
                               "mode_du_median_px": None if all(m is None for m in modes)
                               else round(float(np.median([m for m in modes if m is not None])), 2),
                               "H_mode_median_m": round(float(np.median(Hs)), 0) if Hs else None}
    # second criterion from the saved per-day aggregates (both matchers)
    cond = json.loads(COND.read_text())
    report["mode_movement"] = {}
    for name in ("loftr", "roma"):
        rows = [(d, e) for d, e in cond["days"].items()
                if e["matchers"].get(name, {}).get("H_mode_m") is not None and e["h_ref"] is not None]
        if len(rows) < 4:
            continue
        mode = [e["matchers"][name]["mode_du_px"] for _, e in rows]
        href = [e["h_ref"] for _, e in rows]
        rel = [abs(e["matchers"][name]["error_m"]) / max(e["h_ref"], 1.0) for _, e in rows]
        report["mode_movement"][name] = {
            "days": len(rows),
            "rho_mode_vs_href": spearman(mode, href),
            "rho_mode_vs_abs_rel_error": spearman(mode, rel),
            "rho_texture_share_vs_abs_rel_error": spearman(
                [e["matchers"][name]["texture_share"] for _, e in rows], rel),
            "days_with_mode": [d for d, _ in rows], "modes_px": mode, "rel_error": [round(r, 3) for r in rel]}
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    for day, v in report["days"].items():
        print(day, v)
    print("mode movement:", json.dumps(report["mode_movement"], indent=1)[:900])
    return 0


if __name__ == "__main__":
    sys.exit(main())
