# PURPOSE: Look at what the matcher physically locks onto. The dominant peak at 8-9 px carries
#          98 % of the matches, gives a false 3 km height and ignores the real cloud height. This
#          script pulls one real 2025-05-19 pair out of the archive, draws the peak group and the
#          background group on the camera-2 frame, cuts the densest peak region at 4x, shows the
#          same place in camera 1, and measures brightness and local contrast on the match points.
# INPUTS: ~/.cache/cbh/v2/dumps (coordinates only), one pair from ~/clouds_data.
# OUTPUTS: docs/research/figures/*.png + experiments/v2/match_inspection.json.
# KEYWORDS: inspection, overlay, crop, brightness, contrast, edge
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
V2 = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
FIGS = REPO / "docs" / "research" / "figures"
WORK = Path("/tmp/inspect_0519")
OUT = REPO / "experiments" / "v2" / "match_inspection.json"
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
DAY = "2025-05-19"
PEAK_PX, PEAK_HALF = 8.5, 2.0
BG_PX = 2.0


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from cbh.geometry.params import load
    from cbh.sources.archive import discover_archives, materialize

    FIGS.mkdir(parents=True, exist_ok=True)
    root = Path("/home/iustimov/clouds_data")
    archives = discover_archives(root)
    entry = archives.get(DAY) or next((v for k, v in archives.items() if DAY in str(k)), None)
    if entry is None:
        print("no archive for", DAY, list(archives)[:5])
        return 1
    path = entry["path"] if isinstance(entry, dict) else entry
    WORK.mkdir(parents=True, exist_ok=True)
    rec = materialize(path, DAY, WORK, window_start="09:00:00", window_end="09:06:00",
                      cadence_s=180.0, force=True)
    print("extracted", rec["pairs"] if "pairs" in rec else rec.get("members"))

    d = np.load(V2 / f"{DAY}_kornia_loftr.npz", allow_pickle=True)
    best = None
    for i, stamp in enumerate(d["stamps"]):
        du = np.atleast_1d(np.asarray(d["du"][i], float))
        if len(du) < 10:
            continue
        n_peak = int((np.abs(du - PEAK_PX) <= PEAK_HALF).sum())
        if best is None or n_peak > best[1]:
            best = (i, n_peak)
    idx, n_peak = best
    stamp = str(d["stamps"][idx])
    du = np.asarray(d["du"][idx], float)
    u1 = np.asarray(d["u1"][idx], float); v1 = np.asarray(d["v1"][idx], float)
    u2 = np.asarray(d["u2"][idx], float); v2 = np.asarray(d["v2"][idx], float)
    conf = np.asarray(d["conf"][idx], float)
    peak = np.abs(du - PEAK_PX) <= PEAK_HALF
    bg = np.abs(du) <= BG_PX

    imgs = sorted(WORK.glob(f"*{stamp.split('img-')[-1]}*devID2.jpg"))
    if not imgs:
        imgs = sorted(WORK.glob("*devID2.jpg"))
        imgs1 = sorted(WORK.glob("*devID1.jpg"))
    else:
        imgs1 = [Path(str(imgs[0]).replace("devID2", "devID1"))]
    img2 = cv2.imread(str(imgs[0]), cv2.IMREAD_GRAYSCALE)
    img1 = cv2.imread(str(imgs1[0]), cv2.IMREAD_GRAYSCALE) if imgs1 else None

    # overlay: camera-2 frame with the two groups
    vis = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    for uu, vv in zip(u2[peak], v2[peak]):
        cv2.circle(vis, (int(round(uu)), int(round(vv))), 2, (0, 0, 255), -1)
    for uu, vv in zip(u2[bg], v2[bg]):
        cv2.circle(vis, (int(round(uu)), int(round(vv))), 2, (255, 128, 0), -1)
    cv2.putText(vis, "red: peak 8.5 px   blue: background ~0 px", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    p_over = FIGS / "match_points_2025-05-19_camera2.png"
    cv2.imwrite(str(p_over), vis)

    # densest peak region
    H, W = img2.shape
    hb = np.zeros((H // 32 + 1, W // 32 + 1), int)
    for uu, vv in zip(u2[peak], v2[peak]):
        hb[min(int(vv) // 32, hb.shape[0] - 1), min(int(uu) // 32, hb.shape[1] - 1)] += 1
    cy, cx = np.unravel_index(int(np.argmax(hb)), hb.shape)
    x0, y0 = int(cx * 32 - 64), int(cy * 32 - 64)
    x0 = max(0, min(x0, img2.shape[1] - 128)); y0 = max(0, min(y0, img2.shape[0] - 128))
    crop2 = img2[y0:y0 + 128, x0:x0 + 128]
    crop2_big = cv2.resize(crop2, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    vis_crop = cv2.cvtColor(crop2_big, cv2.COLOR_GRAY2BGR)
    for uu, vv in zip(u2[peak], v2[peak]):
        if x0 <= uu < x0 + 128 and y0 <= vv < y0 + 128:
            cv2.circle(vis_crop, (int((uu - x0) * 4), int((vv - y0) * 4)), 6, (0, 0, 255), 2)
    p_crop = FIGS / "densest_peak_region_2025-05-19.png"
    cv2.imwrite(str(p_crop), vis_crop)

    # the same place in camera 1: warp camera 1 into camera 2's frame
    p_both = None
    if img1 is not None:
        M = np.array([[0.0014207, -0.999998, 1972.736], [0.999998, 0.0014207, 3.6708]])
        from cbh.config.calibration import load_calibration
        calib = load_calibration(CALIB, "2025-05-22_affine_old")
        M = np.asarray(calib.matrix_2x3, float)
        w1 = cv2.warpAffine(img1, M, dsize=(img1.shape[1], img1.shape[0]))
        crop1 = w1[y0:y0 + 128, x0:x0 + 128]
        both = np.hstack([cv2.resize(crop2, (512, 512), interpolation=cv2.INTER_NEAREST),
                          cv2.resize(crop1, (512, 512), interpolation=cv2.INTER_NEAREST)])
        both = cv2.cvtColor(both, cv2.COLOR_GRAY2BGR)
        cv2.putText(both, "camera 2", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(both, "camera 1 (warped)", (532, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        p_both = FIGS / "same_place_both_cameras_2025-05-19.png"
        cv2.imwrite(str(p_both), both)

    # brightness, local contrast, edge magnitude at the points (camera-2 image)
    def probe(mask):
        uu = np.clip(np.round(u2[mask]).astype(int), 2, W - 3)
        vv = np.clip(np.round(v2[mask]).astype(int), 2, H - 3)
        g = img2[vv, uu].astype(float)
        std = np.array([img2[max(0, y - 2):y + 3, max(0, x - 2):x + 3].std() for y, x in zip(vv, uu)])
        gx = cv2.Sobel(img2, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img2, cv2.CV_32F, 0, 1, ksize=3)
        edge = np.hypot(gx, gy)[vv, uu]
        return {"n": int(len(g)), "mean_gray": round(float(g.mean()), 1),
                "local_std": round(float(std.mean()), 2),
                "edge_magnitude": round(float(edge.mean()), 1),
                "conf": round(float(conf[mask].mean()), 3)}
    report = {"day": DAY, "stamp": stamp, "matches": int(len(du)),
              "peak_group": probe(peak), "background_group": probe(bg),
              "all_group": probe(np.ones(len(du), bool)),
              "densest_region_xy": [x0, y0],
              "figures": {"overlay": str(p_over.relative_to(REPO)),
                          "crop": str(p_crop.relative_to(REPO)),
                          "both_cameras": None if p_both is None else str(p_both.relative_to(REPO))}}
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
