# PURPOSE: Prove that the vendored modules in src/cbh compute exactly what the frozen
#          v1 modules in archive/v1/src/clouds compute. Four fixtures, each run through
#          both implementations and compared byte for byte (arrays via .tobytes()):
#          one reference day of the DOL-2 log, one frame window, one archive root and one
#          frame pair through kornia LoFTR on CPU. Also runs the cbh side twice, so a
#          non-deterministic matcher would show up as a diff rather than be assumed.
# INPUTS: ~/clouds_data (read-only): the DOL-2 log, the images directory and the archive
#         root. No new archive runs and no extraction.
# OUTPUTS: experiments/v2/parity_vendored.json (deterministic: no timestamps).
# KEYWORDS: parity, vendored, cbh, clouds, byte_comparison
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "parity_vendored.json"
DATA = Path("/home/iustimov/clouds_data")
IMAGES = DATA / "images"
LOG = DATA / "Звенигород" / "scilometer" / "Zve_Sci_250523.txt"
PAIR = ("img-2025-05-22T12-00-09devID1.jpg", "img-2025-05-22T12-00-09devID2.jpg")


def digest(obj) -> str:
    data = obj.encode() if isinstance(obj, str) else obj
    return hashlib.sha256(data).hexdigest()


def arrays_bytes(kp0, kp1) -> bytes:
    return np.asarray(kp0, np.float32).tobytes() + np.asarray(kp1, np.float32).tobytes()


def arrays_digest(kp0, kp1) -> str:
    return digest(arrays_bytes(kp0, kp1))


def compare(name, old, new, extra=None) -> dict:
    same = old == new
    row = {"fixture": name, "identical": bool(same),
           "old_sha256": digest(old), "new_sha256": digest(new)}
    if extra:
        row.update(extra)
    return row


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(REPO / "archive" / "v1" / "src"))
    from clouds.sources.archive import discover_archives as old_discover
    from clouds.sources.ceilometer import parse_ceilometer_log as old_parse
    from clouds.sources.images import find_pairs_in_window as old_pairs
    from cbh.sources.archive import discover_archives as new_discover
    from cbh.sources.ceilometer import parse_ceilometer_log as new_parse
    from cbh.sources.images import find_pairs_in_window as new_pairs

    rows = []
    # 1) one reference day of the DOL-2 log
    old_samples = [dataclasses.asdict(s) for s in old_parse(LOG)]
    new_samples = [dataclasses.asdict(s) for s in new_parse(LOG)]
    rows.append(compare("reference_day_ceilometer",
                        json.dumps(old_samples, sort_keys=True, default=str).encode(),
                        json.dumps(new_samples, sort_keys=True, default=str).encode(),
                        {"samples": len(old_samples), "log": str(LOG)}))

    # 2) one frame window
    old_window = old_pairs(str(IMAGES), "12-00-00", "12-10-00", "2025-05-22")
    new_window = new_pairs(str(IMAGES), "12-00-00", "12-10-00", "2025-05-22")
    rows.append(compare("frame_window",
                        json.dumps(old_window).encode(), json.dumps(new_window).encode(),
                        {"pairs": len(old_window)}))

    # 3) one archive root
    old_arch = old_discover(str(DATA))
    new_arch = new_discover(str(DATA))
    rows.append(compare("archive_root",
                        json.dumps(old_arch, sort_keys=True, default=str).encode(),
                        json.dumps(new_arch, sort_keys=True, default=str).encode(),
                        {"days": len(old_arch)}))

    # 4) one frame pair through kornia LoFTR, CPU, and a determinism re-run of cbh
    import cv2
    from clouds.matching.matchers import create_matcher as old_create
    from cbh.matching.matchers import create_matcher as new_create
    g0 = cv2.imread(str(IMAGES / PAIR[0]), cv2.IMREAD_GRAYSCALE)
    g1 = cv2.imread(str(IMAGES / PAIR[1]), cv2.IMREAD_GRAYSCALE)
    old_kp = old_create("kornia_loftr", {}, "cpu")(g0, g1)
    new_kp = new_create("kornia_loftr", {}, "cpu")(g0, g1)
    again_kp = new_create("kornia_loftr", {}, "cpu")(g0, g1)
    rows.append(compare("frame_pair_loftr",
                        arrays_bytes(*old_kp), arrays_bytes(*new_kp),
                        {"matches": int(len(old_kp[0])),
                         "cbh_rerun_sha256": arrays_digest(*again_kp),
                         "cbh_deterministic": arrays_digest(*again_kp) == arrays_digest(*new_kp)}))

    # 5) the config loader on the archived default config
    from clouds.config.load import load_config as old_load
    from cbh.config.load import load_config as new_load
    cfg_path = REPO / "archive" / "v1" / "configs" / "default.yaml"
    try:
        old_cfg = old_load(cfg_path)
        new_cfg = new_load(cfg_path)
        rows.append(compare("config_load",
                            json.dumps(dataclasses.asdict(old_cfg), sort_keys=True, default=str).encode(),
                            json.dumps(dataclasses.asdict(new_cfg), sort_keys=True, default=str).encode()))
    except Exception as exc:                                  # pragma: no cover - reported, not hidden
        rows.append({"fixture": "config_load", "identical": False,
                     "error": f"{type(exc).__name__}: {exc}"})

    report = {"fixtures": rows, "all_identical": all(r["identical"] for r in rows),
              "matcher_device": "cpu",
              "note": "arrays compared as float32 bytes; a GPU run is not byte-stable, "
                      "so the matcher fixture is taken on CPU and cbh is re-run to show "
                      "the comparison could have failed."}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    for r in rows:
        print(f"{r['fixture']:28} identical={r['identical']} "
              f"{r.get('samples', r.get('pairs', r.get('days', r.get('matches', ''))))}")
    print(f"all_identical={report['all_identical']}")
    print(f"json: {OUT.relative_to(REPO)}")
    return 0 if report["all_identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
