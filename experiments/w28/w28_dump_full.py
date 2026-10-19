# PURPOSE: Produce the extended raw-match dump Pivot 3 needs, over the full daylight
#          window, with the EXACT production preparation and no parameter changed except
#          the window and the stride.
#
#          WHY A NEW DUMP. The only artefact carrying raw matches plus RoMa certainty is
#          experiments/w4/matches_roma_20250523.npz, and its 386 frames span 08:00-10:13 UTC
#          because experiments/w4/dump_matches.py selects `names[::stride][:limit]` with
#          limit=400, stride=2 (`:53-60`). The image archive holds ~360 devID1 frames in
#          every hour of 2025-05-23, so the 2.22 h is a script argument, not a data limit.
#          This dump covers 08:00-16:00 UTC at stride 1 - 8 h, past the 7.5 h the paper's
#          own power calculation needs. The original dump is NOT overwritten.
#
#          PROVENANCE / LDD. Every frame emits one JSONL event (index, stamp, matches,
#          seconds, cumulative matches). A sidecar JSON records the git revision, the
#          window, the resolved calibration identity and the config hash, so the dump is
#          traceable exactly as a run manifest would make it. A checkpoint is written every
#          CKPT_EVERY frames and the script resumes from it, so a crash (the GPU is shared,
#          and RoMa emitted OOM-retry warnings during the timing probe) cannot discard 30
#          minutes of matching.
# INPUTS: the image archive, configs/paper_dlcp2026_roll.yaml.
# OUTPUTS: experiments/w28/matches_roma_full_20250523.npz (stamps, uv, kp2, conf),
#          experiments/w28/w28_dump_full.json, experiments/w28/w28_dump_full.jsonl.
# KEYWORDS: W28, pivot3, dump, full window, raw matches, certainty, detection floor
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))

IMAGES = "/home/iustimov/clouds_data/images"
DATE = "2025-05-23"
WIN_START = dt.datetime(2025, 5, 23, 8, 0, 0)
WIN_END = dt.datetime(2025, 5, 23, 16, 0, 0)
STRIDE = 1
CKPT_EVERY = 400
OUT_NPZ = os.path.join(HERE, "matches_roma_full_20250523.npz")
OUT_JSON = os.path.join(HERE, "w28_dump_full.json")
OUT_LOG = os.path.join(HERE, "w28_dump_full.jsonl")
CKPT = os.path.join(HERE, ".w28_ckpt.npz")

NAME = re.compile(r"^img-(\d{4})-(\d{2})-(\d{2})T(\d{2})-(\d{2})-(\d{2})devID1\.jpg$")


def stamp_of(name):
    m = NAME.match(name)
    if not m:
        return None
    y, mo, d, h, mi, s = (int(x) for x in m.groups())
    return dt.datetime(y, mo, d, h, mi, s)


def log_event(fh, **kw):
    fh.write(json.dumps(kw) + "\n")
    fh.flush()


def main():
    from clouds.config import load_config
    from clouds.geometry.imaging import center_crop, rotation_about
    from clouds.matching.matchers import create_matcher

    cfg = load_config(os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml"))
    M = np.array(cfg.calibration_record.matrix_2x3)
    roll = float(cfg.camera.roll_correction_deg or 0.0)
    crop = cfg.camera.target_size[0]
    orig = cfg.camera.original_size
    cxy = (orig[0] / 2.0, orig[1] / 2.0)

    names = []
    for f in sorted(os.listdir(IMAGES)):
        t = stamp_of(f)
        if t is not None and WIN_START <= t < WIN_END:
            names.append(f)
    names = names[::STRIDE]
    print(f"window {WIN_START} - {WIN_END} UTC, {len(names)} devID1 frames", flush=True)

    stamps, uv, kp2, conf = [], [], [], []
    start_i = 0
    if os.path.exists(CKPT):
        c = np.load(CKPT, allow_pickle=True)
        stamps = [str(s) for s in c["stamps"]]
        uv = [np.asarray(x) for x in c["uv"]]
        kp2 = [np.asarray(x) for x in c["kp2"]]
        conf = [np.asarray(x) for x in c["conf"]]
        start_i = len(stamps)
        print(f"resuming from checkpoint at frame {start_i}", flush=True)

    matcher = create_matcher("roma", {"grid_stride": 8, "certainty_threshold": 0.0}, "cuda")
    git = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    cfg_hash = hashlib.sha256(
        open(os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml"), "rb").read()
    ).hexdigest()

    log_fh = open(OUT_LOG, "a")
    log_event(log_fh, event="start", git=git, config_sha256=cfg_hash,
              window=[str(WIN_START), str(WIN_END)], stride=STRIDE,
              calibration=cfg.camera.calibration, n_names=len(names), start_i=start_i)

    t_all = time.perf_counter()
    for k in range(start_i, len(names)):
        nm = names[k]
        base = nm.replace("devID1.jpg", "")
        t0 = time.perf_counter()
        i1 = cv2.imread(os.path.join(IMAGES, nm))
        i2 = cv2.imread(os.path.join(IMAGES, base + "devID2.jpg"))
        if i1 is None or i2 is None:
            log_event(log_fh, event="skip", i=k, stamp=nm, reason="unreadable_or_missing")
            continue
        if roll:
            i2 = cv2.warpAffine(i2, rotation_about(cxy, roll), dsize=orig)
        w1 = cv2.warpAffine(i1, M, dsize=orig)
        g1 = cv2.cvtColor(center_crop(w1, crop, crop), cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(center_crop(i2, crop, crop), cv2.COLOR_BGR2GRAY)
        # The GPU is shared. A single-frame OOM is transient and must not discard the run:
        # free the cache, wait for the other process to release memory, and retry. The
        # checkpoint below means even a hard failure costs at most CKPT_EVERY frames.
        for attempt in range(8):
            try:
                a, b, c = matcher(g1, g2, return_conf=True)
                break
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                import torch
                torch.cuda.empty_cache()
                log_event(log_fh, event="oom_retry", i=k, attempt=attempt + 1)
                print(f"  OOM at frame {k}, retry {attempt + 1}", flush=True)
                time.sleep(20 + 10 * attempt)
        else:
            raise SystemExit(f"repeated CUDA OOM at frame {k}; checkpoint holds {len(stamps)} frames")
        a = np.asarray(a, float).reshape(-1, 2).astype(np.float32)
        b = np.asarray(b, float).reshape(-1, 2).astype(np.float32)
        c = np.asarray(c, float).reshape(-1).astype(np.float32)
        stamps.append(base)
        uv.append(a)
        kp2.append(b)
        conf.append(c)
        el = time.perf_counter() - t0
        if (k + 1) % 50 == 0 or k == len(names) - 1:
            log_event(log_fh, event="frame", i=k, stamp=base, matches=int(len(a)),
                      seconds=round(el, 3),
                      elapsed_s=round(time.perf_counter() - t_all, 1))
            print(f"  {k+1}/{len(names)} {base} {len(a)} matches {el:.2f}s", flush=True)
        if (k + 1) % CKPT_EVERY == 0:
            np.savez(CKPT, stamps=np.array(stamps, dtype="U32"),
                     uv=np.array(uv, dtype=object), kp2=np.array(kp2, dtype=object),
                     conf=np.array(conf, dtype=object))
            log_event(log_fh, event="checkpoint", n=len(stamps))

    tot = sum(len(x) for x in uv)
    np.savez_compressed(OUT_NPZ, stamps=np.array(stamps, dtype="U32"),
                        uv=np.array(uv, dtype=object), kp2=np.array(kp2, dtype=object),
                        conf=np.array(conf, dtype=object))
    if os.path.exists(CKPT):
        os.remove(CKPT)
    # COVERAGE, not frame count. Individual pairs are dropped when devID2 is missing or
    # unreadable (`skip` events), so `n_frames < len(names)` even on a complete run. What
    # says whether the pre-registered WINDOW was reached is the last stamp: a run that ends
    # before 15:59 UTC is partial, whatever its frame count.
    def _base_stamp(b):
        return dt.datetime.strptime(str(b)[4:23], "%Y-%m-%dT%H-%M-%S")

    first, last = _base_stamp(stamps[0]), _base_stamp(stamps[-1])
    partial = last < dt.datetime(2025, 5, 23, 15, 59, 0)
    json.dump({"git": git, "config_sha256": cfg_hash,
               "preregistered_window_utc": [str(WIN_START), str(WIN_END)], "stride": STRIDE,
               "calibration": cfg.camera.calibration,
               "n_names_in_window": len(names),
               "n_frames": len(stamps), "n_matches": int(tot),
               "first_stamp": str(stamps[0]), "last_stamp": str(stamps[-1]),
               "window_covered_hours": round((last - first).total_seconds() / 3600.0, 2),
               "partial": bool(partial),
               "partial_reason": (None if not partial else
                                  "run ended before the pre-registered 16:00 UTC boundary; "
                                  "see w28_dump_full.jsonl for skip/oom events"),
               "median_matches_per_frame": float(np.median([len(x) for x in uv])),
               "elapsed_s": round(time.perf_counter() - t_all, 1),
               "npz": os.path.basename(OUT_NPZ)}, open(OUT_JSON, "w"), indent=1)
    log_event(log_fh, event="done", n_frames=len(stamps), n_matches=int(tot))
    log_fh.close()
    print(f"\nwrote {OUT_NPZ}: {len(stamps)} frames, {tot} matches", flush=True)


if __name__ == "__main__":
    main()
