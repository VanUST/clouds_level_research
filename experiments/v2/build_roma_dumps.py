# PURPOSE: Build RoMa match dumps in the SAME npz format as the LoFTR dumps (stamps, u1, v1, u2,
#          v2, du, dv, conf), so every existing analysis can be pointed at them unchanged. Full
#          60 s cadence inside a declared window for the two good days, sparser for the rest.
# INPUTS: ~/clouds_data archives (frame extraction) and the frame cache for the sparse days.
# OUTPUTS: ~/.cache/cbh/v2/dumps/<day>_roma.npz + <day>_roma.manifest.json.
# KEYWORDS: roma, dumps, npz, cadence, manifest
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DUMPS = Path.home() / ".cache" / "cbh" / "v2" / "dumps"
FRAMES = Path.home() / ".cache" / "cbh" / "multiday"
WORK = Path("/tmp/roma_frames")
CALIB = REPO / "archive" / "v1" / "configs" / "calib"
FULL_DAYS = {"2025-05-15": ("09:00:00", "15:00:00", 60.0),
             "2025-06-06": ("09:00:00", "15:00:00", 60.0)}
SPARSE_DAYS = {"2025-05-18": 300.0, "2025-05-21": 300.0, "2025-05-24": 300.0,
               "2025-05-31": 300.0, "2025-06-03": 300.0}


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.data.matches import match_frame
    from cbh.matching.matchers import create_matcher
    from cbh.config.calibration import load_calibration
    from cbh.sources.archive import discover_archives, materialize

    calib = load_calibration(CALIB, "2025-05-22_affine_old")
    matcher = create_matcher("roma", {}, "cuda")
    archives = discover_archives(Path("/home/iustimov/clouds_data"))
    DUMPS.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    report = {}

    for day, (start, end, cadence) in FULL_DAYS.items():
        entry = archives.get(day)
        path = entry["path"] if isinstance(entry, dict) else entry
        out = WORK / day
        t0 = time.time()
        rec = materialize(path, day, out, window_start=start, window_end=end,
                          cadence_s=cadence, force=False)
        pairs = sorted(out.glob("*devID1.jpg"))
        stamps, arrays = [], {k: [] for k in ("u1", "v1", "u2", "v2", "du", "dv", "conf")}
        n_pairs = 0
        for p1 in pairs:
            p2 = Path(str(p1).replace("devID1", "devID2"))
            if not p2.is_file():
                continue
            stamp = p2.name.split("devID")[0].replace("img-", "")
            r = match_frame(matcher, p1, p2, calib, 300.0, stamp=stamp)
            du = np.asarray(r.get("du", []), float)
            if len(du) == 0:
                continue
            stamps.append(stamp)
            for k in arrays:
                arrays[k].append(np.asarray(r[k], float))
            n_pairs += 1
        if not stamps:
            report[day] = {"error": "no pairs"}
            continue
        np.savez_compressed(DUMPS / f"{day}_roma.npz",
                            stamps=np.array(stamps, dtype=object),
                            **{k: np.array(v, dtype=object) for k, v in arrays.items()})
        manifest = {"day": day, "matcher": "roma", "window": [start, end], "cadence_s": cadence,
                    "pairs": n_pairs, "matches_total": int(sum(len(x) for x in arrays["du"])),
                    "seconds": round(time.time() - t0, 1), "npz": str(DUMPS / f"{day}_roma.npz")}
        (DUMPS / f"{day}_roma.manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
        report[day] = manifest
        print(json.dumps(manifest), flush=True)

    for day, cadence in SPARSE_DAYS.items():
        fdir = FRAMES / day
        if not fdir.is_dir():
            report[day] = {"error": "no cached frames"}
            continue
        pairs = sorted(fdir.glob("*devID1.jpg"))
        step = max(1, int(round(cadence / 180.0)))
        stamps, arrays = [], {k: [] for k in ("u1", "v1", "u2", "v2", "du", "dv", "conf")}
        t0 = time.time()
        n_pairs = 0
        for p1 in pairs[::step]:
            p2 = Path(str(p1).replace("devID1", "devID2"))
            if not p2.is_file():
                continue
            stamp = p2.name.split("devID")[0].replace("img-", "")
            r = match_frame(matcher, p1, p2, calib, 300.0, stamp=stamp)
            du = np.asarray(r.get("du", []), float)
            if len(du) == 0:
                continue
            stamps.append(stamp)
            for k in arrays:
                arrays[k].append(np.asarray(r[k], float))
            n_pairs += 1
        if not stamps:
            report[day] = {"error": "no pairs"}
            continue
        np.savez_compressed(DUMPS / f"{day}_roma.npz",
                            stamps=np.array(stamps, dtype=object),
                            **{k: np.array(v, dtype=object) for k, v in arrays.items()})
        manifest = {"day": day, "matcher": "roma", "window": "cached frames", "cadence_s": cadence,
                    "pairs": n_pairs, "matches_total": int(sum(len(x) for x in arrays["du"])),
                    "seconds": round(time.time() - t0, 1), "npz": str(DUMPS / f"{day}_roma.npz")}
        (DUMPS / f"{day}_roma.manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
        report[day] = manifest
        print(json.dumps(manifest), flush=True)

    (DUMPS / "_roma_build.json").write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
