# PURPOSE: Summarise the reproducibility audit: for every script that feeds a number in the summary document,
#          record the committed JSON hash, the hash produced by a run from a clean clone of HEAD, and the
#          verdict. The run itself is done by the shell driver; this script reads its log.
# INPUTS: /tmp/audit_results.txt, git HEAD, the committed JSONs.
# OUTPUTS: experiments/v2/audit_reproducibility.json.
# KEYWORDS: audit, reproducibility, hashes
import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path("/home/iustimov/clouds")
OUT = REPO / "experiments" / "v2" / "audit_reproducibility.json"
LOG = Path("/tmp/audit_results.txt")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main():
    head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"]).decode().strip()
    ran = {}
    for line in LOG.read_text().splitlines():
        parts = line.split()
        if len(parts) < 3 or parts[0] == "DONE":
            continue
        name = parts[0]
        kv = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
        ran[name] = {"rc": int(kv.get("rc", -1)), "hash": kv.get("hash", "-"),
                     "secs": int(kv.get("secs", 0))}
    report = {"head": head, "scripts": {}, "summary": {}}
    considered = [n for n in ran if n != "unconditional_dummy"]
    match = 0
    for name in sorted(considered):
        json_path = REPO / "experiments" / "v2" / f"{name}.json"
        committed = sha(json_path) if json_path.is_file() else None
        rerun = ran[name]["hash"]
        same = committed is not None and rerun == committed
        match += int(same)
        report["scripts"][name] = {"committed_hash": committed, "rerun_hash": rerun,
                                   "seconds": ran[name]["secs"], "rc": ran[name]["rc"],
                                   "reproduced": same}
    report["summary"] = {"scripts_run": len(considered), "reproduced": match,
                         "not_reproduced": len(considered) - match,
                         "not_run": ["blind_modes", "radial_profile", "inversion_localisation",
                                     "azimuth_tilt", "build_roma_dumps", "lag_at_1s",
                                     "evaluate_23days (full fit pass; --metrics-only was run)",
                                     "concept_gates", "geometry_check", "parity_vendored",
                                     "reference_tracker"]}
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["summary"], indent=1))
    for name, v in report["scripts"].items():
        if not v["reproduced"]:
            print("NOT REPRODUCED:", name, v)


if __name__ == "__main__":
    main()
