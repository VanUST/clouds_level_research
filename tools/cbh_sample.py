# PURPOSE: CLI for the v2 data layer: sample one cadence grid per archive day, match every
#          pair with the vendored matcher, dump per-frame matches in full-frame 1920
#          coordinates inside the radial mask, and delete the frames once the day is dumped.
# INPUTS: --days/--all, --matcher, --cadence, --window, --calib-dir/--calib-id, --limit.
# OUTPUTS: dumps/<date>_<matcher>.npz (per-frame arrays) and manifest.json with per-day
#          numbers; one line per day on stdout.
# KEYWORDS: cli, data_layer, dump, manifest, radial_mask
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

DEFAULT_DATA_ROOT = "/home/iustimov/clouds_data"
DEFAULT_CALIB = REPO / "archive" / "v1" / "configs" / "calib"
DEFAULT_CALIB_ID = "2025-05-22_affine_old"


def build_parser():
    ap = argparse.ArgumentParser(prog="cbh_sample.py",
                                 description="v2 data layer: radial mask, cadence sampling, "
                                             "full-frame match dumps.")
    sel = ap.add_argument_group("selection")
    sel.add_argument("--days", nargs="+", metavar="YYYY-MM-DD")
    sel.add_argument("--all", action="store_true")
    sel.add_argument("--limit", type=int, default=0, help="first N pairs per day (smoke)")
    sel.add_argument("--matcher", default="kornia_loftr",
                     choices=["kornia_loftr", "roma", "all"])
    sel.add_argument("--cadence", type=float, default=60.0)
    sel.add_argument("--window-start", default="08:00:00")
    sel.add_argument("--window-end", default="16:00:00")
    out = ap.add_argument_group("output")
    out.add_argument("--workdir", default=os.path.expanduser("~/.cache/cbh/v2/work"))
    out.add_argument("--out", default=os.path.expanduser("~/.cache/cbh/v2/dumps"))
    out.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    out.add_argument("--calib-dir", default=str(DEFAULT_CALIB))
    out.add_argument("--calib-id", default=DEFAULT_CALIB_ID)
    out.add_argument("--r-mask", type=float, default=300.0)
    out.add_argument("--keep-frames", action="store_true")
    out.add_argument("--device", default="cuda")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    from cbh.config.calibration import load_calibration
    from cbh.data.mask import R_CORE_PX, camera_centres, describe
    from cbh.data.matches import match_frame
    from cbh.data.sample import cleanup, day_pairs
    from cbh.matching.matchers import create_matcher
    from cbh.sources.archive import discover_archives

    calib = load_calibration(Path(args.calib_dir), args.calib_id)
    centres = camera_centres(calib)
    archives = discover_archives(args.data_root)
    days = args.days if args.days else sorted(archives)
    matchers = ["kornia_loftr", "roma"] if args.matcher == "all" else [args.matcher]
    Path(args.workdir).mkdir(parents=True, exist_ok=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.out) / "manifest.json"
    manifest = {"mask": describe(calib), "window": [args.window_start, args.window_end],
                "cadence_s": args.cadence, "r_core_px": R_CORE_PX, "days": {}}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            pass
    expected = int(round((_seconds(args.window_end) - _seconds(args.window_start)) / args.cadence)) + 1
    for matcher_name in matchers:
        matcher = create_matcher(matcher_name, {} if matcher_name == "kornia_loftr" else
                                 {"grid_stride": 8, "certainty_threshold": 0.0}, args.device)
        for date in days:
            if date not in archives:
                manifest["days"].setdefault(date, {})["missing_archive"] = True
                continue
            started = time.time()
            day = day_pairs(archives[date], date, args.workdir, args.window_start,
                            args.window_end, args.cadence)
            pairs = day["pairs"][: args.limit] if args.limit else day["pairs"]
            frames = {}
            failures = []
            for path1, path2 in pairs:
                stamp = os.path.basename(path1).replace("devID1.jpg", "")
                try:
                    rec = match_frame(matcher, path1, path2, calib, args.r_mask, stamp)
                except Exception as exc:                       # noqa: BLE001 - reported
                    failures.append(f"{stamp}: {type(exc).__name__}: {exc}")
                    continue
                if "error" in rec:
                    failures.append(f"{stamp}: {rec['error']}")
                    continue
                frames[stamp] = rec
            stamps = sorted(frames)
            arrays = {k: [frames[s][k] for s in stamps]
                      for k in ("u1", "v1", "u2", "v2", "du", "dv", "conf")}
            target = Path(args.out) / f"{date}_{matcher_name}.npz"
            np.savez_compressed(target, stamps=np.array(stamps, dtype="U40"),
                                **{k: np.array(v, dtype=object) for k, v in arrays.items()})
            per_frame = [len(frames[s]["u1"]) for s in stamps]
            radii = []
            import cv2 as _cv
            from cbh.data.matches import _affine
            Minv = _cv.invertAffineTransform(_affine(calib))
            for s in stamps:
                wu, wv = frames[s]["u1"], frames[s]["v1"]
                qu = Minv[0, 0] * wu + Minv[0, 1] * wv + Minv[0, 2]
                qv = Minv[1, 0] * wu + Minv[1, 1] * wv + Minv[1, 2]
                r1 = np.hypot(qu - centres[0][0], qv - centres[0][1])
                r2 = np.hypot(frames[s]["u2"] - centres[1][0], frames[s]["v2"] - centres[1][1])
                radii.extend([r1, r2])
            rmax = float(max((r.max() for r in radii if len(r)), default=0.0))
            rec = {"pairs": len(pairs), "frames": len(stamps), "failures": len(failures),
                   "failure_examples": failures[:3],
                   "bytes": int(target.stat().st_size),
                   "matches": int(sum(per_frame)),
                   "per_frame": round(float(np.mean(per_frame)), 1) if per_frame else 0.0,
                   "max_radius_px": round(rmax, 2),
                   "expected_pairs": expected,
                   "partial": bool(len(pairs) < expected),
                   "wall_s": round(time.time() - started, 1)}
            manifest["days"].setdefault(date, {})[matcher_name] = rec
            manifest["days"][date]["window"] = [args.window_start, args.window_end]
            manifest["days"][date]["cadence_s"] = args.cadence
            manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
            print(f"{date} {matcher_name:14} pairs={rec['pairs']:3d}/{expected} "
                  f"frames={rec['frames']:3d} matches={rec['matches']:7d} "
                  f"per_frame={rec['per_frame']:7.1f} max_r={rec['max_radius_px']:6.1f} "
                  f"fail={rec['failures']} {'PARTIAL' if rec['partial'] else ''} "
                  f"{rec['wall_s']:6.1f}s")
            if not args.keep_frames:
                cleanup(args.workdir, date)
    print(f"manifest: {manifest_path}")
    return 0


def _seconds(hhmmss):
    h, m, s = (int(x) for x in hhmmss.split(":"))
    return h * 3600 + m * 60 + s


if __name__ == "__main__":
    sys.exit(main())
