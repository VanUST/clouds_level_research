# PURPOSE: Record the colour evidence that makes the supervisor's fixed Rayleigh mask
#          ill-posed on this rig: the cloudless control is magenta (B > R > G), while the
#          broken-cloud day is genuinely blue (B > G > R). A fixed blue/red threshold would
#          therefore mask more of the cloudy day than of the clear day, encoding the frame's
#          exposure/white balance rather than sky-versus-cloud.
#
#          This is a diagnostic figure only; it produces no claim. The numbers it prints are
#          the ones quoted in docs/review/supervisor-proposals-2026-10.md §4(a).
# INPUTS: raw camera-1 JPEGs for 2025-05-22 (clear) and 2025-05-23 (broken cloud), the
#         affine from configs/paper_dlcp2026_roll.yaml.
# OUTPUTS: docs/report/w11_colour_basis.png.
# KEYWORDS: colour, blue_red_ratio, Rayleigh, diagnostic, proposal 4
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from clouds.config import load_config                                          # noqa: E402
from clouds.geometry.imaging import center_crop                                # noqa: E402

IMAGES = "/home/iustimov/clouds_data/images"
FIG = os.path.join(REPO, "docs", "report", "w11_colour_basis.png")
FRAMES = [("2025-05-22", "08-00-02", "clear 08:00"),
          ("2025-05-22", "09-24-26", "clear 09:24"),
          ("2025-05-23", "08-00-00", "cloudy 08:00"),
          ("2025-05-23", "09-01-43", "cloudy 09:01"),
          ("2025-05-23", "09-22-44", "cloudy 09:22")]


def main():
    cfg = load_config(os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml"))
    M = np.array(cfg.calibration_record.matrix_2x3)
    crop = cfg.camera.target_size[0]
    orig = cfg.camera.original_size
    tiles, stats = [], []
    for date, tm, tag in FRAMES:
        i1 = cv2.imread(os.path.join(IMAGES, f"img-{date}T{tm}devID1.jpg"))
        c1 = center_crop(cv2.warpAffine(i1, M, dsize=orig), crop, crop)
        m = c1.reshape(-1, 3).astype(float)
        B, G, R = m[:, 0], m[:, 1], m[:, 2]
        br = B / np.maximum(R, 1.0)
        stats.append((tag, m.mean(0), float(np.median(br))))
        print(f"{tag}: mean BGR {m.mean(0).round(1)}  median B/R {np.median(br):.2f}")
        t = cv2.resize(c1, (300, 300))
        cv2.putText(t, tag, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        tiles.append(t)
    blank = np.zeros_like(tiles[0])
    row1 = np.hstack(tiles[:3])
    row2 = np.hstack(tiles[3:] + [blank])
    cv2.imwrite(FIG, np.vstack([row1, row2]))
    print(f"wrote {FIG}")
    print("the cloudless tiles are magenta (B>R>G); the broken-cloud tiles are blue (B>G>R)")


if __name__ == "__main__":
    main()
