# PURPOSE: The fixed calculation that proves the conventions refactor changed no behaviour. It
#          drives the public surface of the pipeline on one frozen input — the calibration record,
#          two synthetic 1920x1920 frames, a stub matcher with fixed keypoints — and prints every
#          value the four conventions produce (camera centres, crop origin, warped pixels, stored
#          match coordinates in the dump's frame, disparity, forward model, mask selection) as one
#          deterministic JSON with its SHA-256. The same command before and after the refactor must
#          print the same hash. Nothing is written into the tree.
# INPUTS: archive/v1/configs/calib/2025-05-22_affine_old.json (read-only), synthetic frames built
#         in a temporary directory, a stub matcher (no model, no weights, no dump files).
# OUTPUTS: one JSON on stdout (or to --out) with the fixed values, a per-section SHA-256 and a
#          total SHA-256; exit code 0.
# KEYWORDS: conventions, proof, fixed_calculation, byte_identical, read_only
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

CALIB = REPO / "archive" / "v1" / "configs" / "calib"
CALIB_ID = "2025-05-22_affine_old"

import cv2  # noqa: E402

from cbh.config.calibration import load_calibration  # noqa: E402
from cbh.data.mask import CROP_PX, R_CORE_PX, R_MASK_PX, camera_centres, describe, mask  # noqa: E402
from cbh.data.matches import match_frame, preprocess  # noqa: E402
from cbh.geometry.model import (  # noqa: E402
    camera1_to_warped,
    du_model,
    world_point,
    warped_to_camera1,
)
from cbh.geometry.params import load as load_params  # noqa: E402

# Fixed keypoints in crop pixels: inside the mask, on its edge and far outside it, so the
# selection rule and both directions of the affine are exercised, not just the happy path.
STUB_A = [[10.5, 20.25], [120.0, 400.0], [319.5, 319.5], [400.0, 120.0], [639.0, 639.0],
          [0.0, 0.0], [250.0, 350.0], [500.25, 500.75]]
STUB_B = [[8.5, 20.25], [125.5, 398.0], [321.0, 318.0], [402.5, 119.0], [637.0, 640.0],
          [1.0, 0.0], [247.5, 352.0], [498.0, 503.0]]
STUB_CONF = [0.95, 0.80, 0.65, 0.50, 0.40, 0.30, 0.90, 0.70]

U_GRID = [880.0, 940.0, 960.0, 1014.0, 1080.0]
V_GRID = [900.0, 960.0, 1020.0]
H_GRID = [500.0, 1500.0, 3000.0]
Q_POINTS = [[960.0, 960.0], [900.0, 1000.0], [1014.1016575538259, 965.0338454630249],
            [1200.0, 700.0], [640.0, 640.0]]


def stub_matcher(p1, p2, return_conf=True):
    """Fixed keypoints: the matcher's own pixels are irrelevant, only its coordinate frame is."""
    a = np.array(STUB_A, float)
    b = np.array(STUB_B, float)
    return a, b, np.array(STUB_CONF, float)


def frame_pattern(seed, shape=(1920, 1920)):
    """A deterministic frame: no RNG, no time, no file from the corpus."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return ((xx * 3 + yy * 5 + seed * 17) % 251).astype(np.uint8)


def array_block(array):
    """Exact values plus a content hash: a numpy array is compared by value here, not by shape."""
    flat = np.asarray(array, float).ravel()
    return {
        "shape": list(np.asarray(array).shape),
        "values": [float(value) for value in flat],
        "sha256": hashlib.sha256(flat.tobytes()).hexdigest(),
    }


def digest(section):
    text = json.dumps(section, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="conventions_fixed_calc.py", description=__doc__)
    parser.add_argument("--out", default=None, help="write the JSON here instead of stdout only")
    args = parser.parse_args(argv)

    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)

    calibration = load_calibration(CALIB, CALIB_ID)
    params = load_params(CALIB, CALIB_ID)
    c1, c2 = camera_centres(calibration)

    sections = {}
    # 1. the mask's own centres and radii
    sections["centres"] = {
        "c1": [float(c1[0]), float(c1[1])], "c2": [float(c2[0]), float(c2[1])],
        "gap_px": float(np.hypot(*(c2 - c1))),
        "describe": describe(calibration),
        "constants": {"crop_px": CROP_PX, "r_mask_px": R_MASK_PX, "r_core_px": R_CORE_PX},
    }

    # 2. the crop the matcher sees: its origin and the pixels after the affine warp
    workdir = Path(tempfile.mkdtemp(prefix="conventions-fixed-"))
    path1 = workdir / "frame1.png"
    path2 = workdir / "frame2.png"
    cv2.imwrite(str(path1), frame_pattern(1))
    cv2.imwrite(str(path2), frame_pattern(2))
    p1, p2, origin = preprocess(path1, path2, calibration)
    sections["crop"] = {
        "origin_px": [int(origin[0]), int(origin[1])],
        "crop_shape": [list(p1.shape), list(p2.shape)],
        "pixels_sha256": [hashlib.sha256(np.ascontiguousarray(p1).tobytes()).hexdigest(),
                          hashlib.sha256(np.ascontiguousarray(p2).tobytes()).hexdigest()],
        "p1_head": [int(value) for value in np.asarray(p1, int).ravel()[:16]],
    }

    # 3. stored match coordinates, disparity and the mask decisions on a stub matcher
    record = match_frame(stub_matcher, path1, path2, calibration, stamp="fixed")
    sections["dumps"] = {
        key: array_block(record[key]) for key in ("u1", "v1", "u2", "v2", "du", "dv", "conf")
    }
    sections["dumps"]["kept"] = int(len(record["u1"]))

    # 4. forward model and both directions of the affine
    grid = [{"u": u, "v": v, "H": h, "du_px": float(du_model(np.array([u]), np.array([v]), h, params)[0])}
            for u in U_GRID for v in V_GRID for h in H_GRID]
    sections["model"] = {
        "du_model": grid,
        "f_px": params.f_px, "k": list(params.k), "b_m": params.b_m, "roll_deg": params.roll_deg,
        "c1": list(params.c1), "c2": list(params.c2),
        "affine_2x3": [list(row) for row in params.affine],
        "matrix": array_block(params.matrix()),
        "inverse_matrix": array_block(params.inverse_matrix()),
    }

    q = np.array(Q_POINTS, float)
    warped = camera1_to_warped(q, params)
    back = warped_to_camera1(warped[:, 0], warped[:, 1], params)
    world = world_point(warped[:, 0], warped[:, 1], 1500.0, params)
    sections["frames"] = {
        "camera1_to_warped": array_block(warped),
        "roundtrip_back": array_block(back),
        "world_point_H1500": array_block(world),
    }

    # 5. the selection rule, measured on a fixed point cloud
    rr = np.hypot(q[:, 0] - c1[0], q[:, 1] - c1[1])
    sections["selection"] = {
        "r_own_frame": [float(value) for value in rr],
        "keep_mask": [bool(value) for value in mask(q[:, 0], q[:, 1], c1)],
        "keep_core": [bool(value) for value in mask(q[:, 0], q[:, 1], c1, R_CORE_PX)],
        "keep_c2": [bool(value) for value in mask(q[:, 0], q[:, 1], c2)],
        "count_mask": int(mask(q[:, 0], q[:, 1], c1).sum()),
        "count_core": int(mask(q[:, 0], q[:, 1], c1, R_CORE_PX).sum()),
    }

    per_section = {name: digest(section) for name, section in sections.items()}
    payload = {"calibration": CALIB_ID, "sections": sections, "section_sha256": per_section}
    payload["sha256"] = digest(payload)
    text = json.dumps(payload, sort_keys=True, indent=1) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print("fixed calculation sha256: " + payload["sha256"])
    for name in sorted(per_section):
        print("  %-10s %s" % (name, per_section[name]))
    print("crop origin: %s  centres: c1=%s c2=%s  kept matches: %d/%d"
          % (sections["crop"]["origin_px"], sections["centres"]["c1"], sections["centres"]["c2"],
             sections["dumps"]["kept"], len(STUB_A)))
    if not args.out:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())