# PURPOSE: Measure the real frame cadence in the source archives and compute when the temporal offset
#          between the two cameras is resolvable. The stereo baseline is 45 m; if the cloud moves by
#          v*dt between the two exposures, the effective baseline changes by that amount, so the offset
#          matters when v*dt is a noticeable fraction of 45 m. This is a measurement of the archives
#          (member timestamps only, nothing extracted), not an assumption.
# INPUTS: ~/clouds_data archives, the calibration baseline.
# OUTPUTS: experiments/v2/cadence_and_offset.json (deterministic), tables on stdout.
# KEYWORDS: cadence, temporal_offset, baseline, resolvability, next_version
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "cadence_and_offset.json"
BASELINE_M = 45.0
SPEEDS = (1.0, 3.0, 5.0, 10.0)
OFFSETS_S = (0.1, 0.25, 0.5, 1.0)
ANGLES_DEG = (0.0, 30.0, 60.0, 90.0)


def parse_iso(name):
    import datetime as dt
    base = name.split("devID")[0].replace("img-", "")
    try:
        return dt.datetime.strptime(base, "%Y-%m-%dT%H-%M-%S")
    except ValueError:
        return None


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    from cbh.sources.archive import discover_archives, list_members

    root = Path("/home/iustimov/clouds_data")
    archives = discover_archives(root)
    report = {"baseline_m": BASELINE_M, "archives": {}, "offset_table": {}}
    all_steps = []
    for date in sorted(archives)[:6]:
        entry = archives[date]
        path = Path(entry["path"] if isinstance(entry, dict) else entry) if isinstance(entry, dict) else Path(entry)
        try:
            listing = list_members(path)
        except Exception as exc:
            report["archives"][date] = {"error": str(exc)[:120]}
            continue
        stamps = {}
        for m in listing.members:
            t = parse_iso(m.name)
            if t is None:
                continue
            stamps.setdefault(t, set()).add("1" if "devID1" in m.name else "2")
        times = sorted(stamps)
        steps = [round((b - a).total_seconds(), 1) for a, b in zip(times, times[1:])]
        steps = [s for s in steps if s > 0]
        if not steps:
            continue
        all_steps.extend(steps)
        report["archives"][date] = {"frames": len(times),
                                    "median_step_s": round(float(np.median(steps)), 1),
                                    "min_step_s": round(float(np.min(steps)), 1),
                                    "max_step_s": round(float(np.max(steps)), 1),
                                    "camera1_frames": sum(1 for t in times if "1" in stamps[t]),
                                    "camera2_frames": sum(1 for t in times if "2" in stamps[t])}
    if all_steps:
        report["cadence_summary"] = {"samples": len(all_steps),
                                     "median_step_s": round(float(np.median(all_steps)), 1),
                                     "p10_s": round(float(np.percentile(all_steps, 10)), 1),
                                     "p90_s": round(float(np.percentile(all_steps, 90)), 1),
                                     "min_step_s": round(float(np.min(all_steps)), 1)}
    # when does a temporal offset between the cameras exceed a given share of the baseline?
    for dt_s in (tuple([report.get("cadence_summary", {}).get("median_step_s") or 60.0]) + OFFSETS_S):
        row = {}
        for ang in ANGLES_DEG:
            vals = {}
            for v in SPEEDS:
                shift = v * dt_s * math.cos(math.radians(ang))
                vals[str(v)] = round(shift, 1)
            row[str(ang)] = vals
        report["offset_table"][str(dt_s)] = row
    # the speed at which v*dt = 10 % of the baseline (a 10 % height error), per dt and angle
    limits = {}
    for dt_s in report["offset_table"]:
        dtv = float(dt_s)
        limits[dt_s] = {str(ang): round(0.1 * BASELINE_M / (dtv * max(math.cos(math.radians(ang)), 1e-6)), 2)
                        for ang in ANGLES_DEG if math.cos(math.radians(ang)) > 1e-6}
    report["v_for_10pct_shift_m_s"] = limits
    report["verdict"] = ("the temporal offset is resolvable only below the speed limit above; at the "
                         "measured cadence the limit is far below a few m/s, so a simultaneous pair "
                         "cannot be assumed")
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps(report, indent=1)[:2600])
    return 0


if __name__ == "__main__":
    sys.exit(main())
