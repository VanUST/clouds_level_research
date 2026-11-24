# PURPOSE: Turn the W28 dump checkpoint into the consumable dump, WITHOUT deleting the
#          checkpoint. The full-window dump runs on a shared GPU and was interrupted by
#          another process taking 14 GiB; the checkpoint holds every frame matched so far.
#          Finalising it gives the analysis a usable extended window immediately, and the
#          resume run (w28_dump_full.py) can still extend it and re-finalise.
#
#          The sidecar JSON records the window ACTUALLY covered and marks it partial, so a
#          consumer can never mistake a partial dump for the pre-registered 08:00-16:00 one.
# INPUTS: experiments/w28/.w28_ckpt.npz.
# OUTPUTS: experiments/w28/matches_roma_full_20250523.npz, experiments/w28/w28_dump_full.json.
# KEYWORDS: W28, dump, checkpoint, finalize, partial window, provenance
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CKPT = os.path.join(HERE, ".w28_ckpt.npz")
OUT_NPZ = os.path.join(HERE, "matches_roma_full_20250523.npz")
OUT_JSON = os.path.join(HERE, "w28_dump_full.json")

WIN_START, WIN_END = "2025-05-23T08:00:00", "2025-05-23T16:00:00"


def main():
    if not os.path.exists(CKPT):
        raise SystemExit(f"no checkpoint at {CKPT}")
    c = np.load(CKPT, allow_pickle=True)
    stamps = [str(s) for s in c["stamps"]]
    uv = [np.asarray(x) for x in c["uv"]]
    kp2 = [np.asarray(x) for x in c["kp2"]]
    conf = [np.asarray(x) for x in c["conf"]]
    np.savez_compressed(OUT_NPZ, stamps=np.array(stamps, dtype="U32"),
                        uv=np.array(uv, dtype=object), kp2=np.array(kp2, dtype=object),
                        conf=np.array(conf, dtype=object))
    tot = sum(len(x) for x in uv)
    payload = {
        "git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip(),
        "config_sha256": hashlib.sha256(
            open(os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml"), "rb").read()).hexdigest(),
        "preregistered_window_utc": [WIN_START, WIN_END], "stride": 1,
        "calibration": "2025-05-22_affine_old",
        "n_frames": len(stamps), "n_matches": int(tot),
        "median_matches_per_frame": float(np.median([len(x) for x in uv])),
        "first_stamp": stamps[0], "last_stamp": stamps[-1],
        "partial": len(stamps) < 2878,
        "partial_reason": ("GPU OOM from a co-tenant process at ~frame 1950; checkpoint holds "
                           "every frame matched before the failure"),
        "npz": os.path.basename(OUT_NPZ)}
    json.dump(payload, open(OUT_JSON, "w"), indent=1)
    print(f"finalised {OUT_NPZ}: {len(stamps)} frames ({stamps[0]} .. {stamps[-1]}), "
          f"{tot} matches, partial={payload['partial']}")


if __name__ == "__main__":
    main()
