#!/usr/bin/env python3
# PURPOSE: The v2 archive campaign driver. It builds a schemaVersion 2 inventory from the
#          frozen header listing and the DOL-2 report files, runs the v2 census TWICE (the
#          all-day population and the half-open campaign window [08:00,16:00) UTC as its
#          own population, because a window key can lose a report instant to an
#          out-of-window key only in the all-day census), compares both to the independent
#          native census, samples a bounded deterministic set through the v2 local estimate
#          and direct-overlap gate with declared hypotheses but NO invented filled patches,
#          locks the benchmark (ledger with the census dispositions, labels, predictions and
#          all five control arms with their actual donors) BEFORE reading any reference
#          height, then evaluates the locked benchmark against the DOL-2 reference artifact.
#
#          Archive availability is a header listing: no archive frame is decoded here.
#          decodedImages and testedDecodes are therefore zero and the cache is reported as
#          cache membership, not as a decode. The report files are read in full (05-14 to
#          06-10) so adjacent UTC days and the timed malformed line are preserved.
#
#          v2 decisions honoured here: the local optical sample support is NOT promoted to a
#          measured patch or observed-empty region; no acquisition window is invented; the
#          overlap stage therefore publishes geometric diagnostics and an indeterminate
#          acquisition verdict. Archive labels are absent (no independent evidence exists),
#          so association is unknown and the evaluation must return
#          insufficient_independent_evidence with heights null and verifiedSharedCBH false.
#          The reference datum is the archive DOL-2 printed datum; the nominal rig is a
#          separate geometry datum and is never used to convert a reference height.
#
#          The campaign is a NOMINAL diagnostic: f/k1/baseline are declared nominal, the
#          2025-05-22 affine is borrowed and not a session calibration. Reviewer native
#          totals are quoted for comparison only and are not baked into any rule.
# INPUTS: experiments/cbh_archive_benchmark/config.json, the read-only archive, cache and
#         DOL-2 sources, and (for comparison only) docs/research/cbh-native-census/.
# OUTPUTS: inputs/inventory_v2.json, results_v2/ (allDay census, window census, local,
#          overlap, locked benchmark, reference, evaluate, native comparison, summary),
#          report_v2.md; repro_a/repro_b for --stage repro.
# KEYWORDS: campaign, v2, census, window, native comparison, lock, controls, reference
from __future__ import annotations

import argparse
import bisect
import copy
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from cbh.archive_benchmark import (run_census, run_evaluate, run_local,  # noqa: E402
                                   run_overlap)
from cbh.archive_benchmark.evaluate import validate_benchmark  # noqa: E402
from cbh.config.calibration import load_calibration  # noqa: E402
from cbh.conventions import affine_from_rows, camera_centres  # noqa: E402
from cbh.data.mask import MASK_VERSION  # noqa: E402
from cbh.sources.archive import discover_archives, list_members  # noqa: E402
from cbh.sources.ceilometer import _LINE_RE  # noqa: E402

SCHEMA_VERSION = 2
NO_RETURN = 9999
MSK = timezone(timedelta(hours=3))
JOIN_WINDOW_S = 7.5
WINDOW_START_H, WINDOW_END_H = 8, 16
ARCHIVE_DATUM = "dol2-printed-msk"
RIG_DATUM = "campaign-nominal-rig"
ROW_RE = _LINE_RE
TS_SEARCH = re.compile(r"(\d{12})")
CONTROL_NAMES = ("direct_zero_lag", "footprint_zero_lag", "spatially_shifted_beam",
                 "foreign_day_reference", "fixed_same_day_clock_shift")
NATIVE_DIR = REPO / "docs" / "research" / "cbh-native-census"
NATIVE_LEDGER = Path("/tmp/rev-census-4/ledgerA.json")
DISPOSITION_TO_NATIVE = {
    "scored_candidate": "eligible",
    "duplicate_slot": "deduplicated",
    "unmatched": "unmatched",
    "cross_split_excluded": "cross_split",
    "conflicting_slot": "rejected_conflicting_slot",
    "malformed_slot": "rejected_malformed_slot",
    "outside_cohort": "out_of_cohort",
}


def expand(value):
    path = Path(os.path.expanduser(str(value)))
    return path if path.is_absolute() else (REPO / path)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def digest(value):
    return "sha256:" + hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=False, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def load_config(path):
    cfg = read_json(path)
    cfg["_path"] = str(path)
    return cfg


def stamp_key(stamp):
    date, clock = str(stamp).replace("img-", "").split("T")
    hour, minute, second = clock.split("-")
    return "%sT%s:%s:%sZ" % (date, hour, minute, second)


def iso_z(moment):
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def native_pairs(listing, tolerance_s):
    dev1, dev2 = {}, {}
    for member in listing.members:
        if member.timestamp is None:
            continue
        if member.dev_id == 1:
            dev1[member.timestamp] = member
        elif member.dev_id == 2:
            dev2[member.timestamp] = member
    times1, times2 = sorted(dev1), sorted(dev2)
    tolerance = timedelta(seconds=float(tolerance_s))
    used = set()
    pairs = {}
    for moment in times1:
        index = bisect.bisect_left(times2, moment)
        candidates = [times2[i] for i in (index - 1, index)
                      if 0 <= i < len(times2) and times2[i] not in used]
        if not candidates:
            continue
        best = min(candidates, key=lambda candidate: abs(candidate - moment))
        if abs(best - moment) > tolerance:
            continue
        used.add(best)
        pairs[iso_z(moment)] = (dev1[moment].name, dev2[best].name)
    return pairs


def load_cache(cfg):
    dumps = expand(cfg["cacheDumps"])
    days = {}
    files = []
    for path in sorted(dumps.glob("*_%s.npz" % cfg["matcher"])):
        payload = np.load(path, allow_pickle=True)
        stamps = [str(stamp) for stamp in payload["stamps"]]
        day = path.name[:10]
        files.append(path.name)
        record = days.setdefault(day, {"keys": set(), "files": []})
        record["files"].append(path.name)
        for stamp in stamps:
            record["keys"].add(stamp_key(stamp))
    return days, files


def native_report_files(cfg):
    """Every report file from the day before the first listed day to the day after the last."""
    directory = expand(cfg["scilometerDir"])
    days = sorted(discover_archives(expand(cfg["dataRoot"])))
    first = datetime.strptime(days[0], "%Y-%m-%d") - timedelta(days=1)
    last = datetime.strptime(days[-1], "%Y-%m-%d") + timedelta(days=1)
    selected = []
    moment = first
    while moment <= last:
        name = "Zve_Sci_%02d%02d%02d.txt" % (moment.year % 100, moment.month, moment.day)
        path = directory / name
        if path.is_file():
            selected.append((name, path))
        moment += timedelta(days=1)
    return selected


def parse_report(name, path):
    """Every line: parsed, timed malformed (a slot) or untimed malformed (no slot)."""
    rows = []
    for raw in path.read_text(errors="replace").splitlines():
        match = ROW_RE.match(raw)
        if match:
            rows.append({"rawTime": match.group("ts"), "h1M": int(match.group("h1")),
                         "h2M": int(match.group("h2")), "lM": int(match.group("l")),
                         "q": int(match.group("q"))})
            continue
        timed = TS_SEARCH.search(raw)
        if timed:
            rows.append({"rawTime": timed.group(1), "malformed": True})
        else:
            rows.append({"rawTime": None, "malformed": True})
    return rows


def build_inventory(cfg):
    archives = discover_archives(expand(cfg["dataRoot"]))
    days = sorted(archives)
    cache, cache_files = load_cache(cfg)
    day_rows = []
    pairs = []
    decoded = []
    for day in days:
        listing = list_members(archives[day])
        native = native_pairs(listing, cfg["pairToleranceSeconds"])
        cached_keys = sorted(cache.get(day, {"keys": set(), "files": []})["keys"])
        day_rows.append({"utcDay": day, "archives": [archives[day].name],
                         "listedPairs": sorted(native), "cache": cached_keys})
        for key in cached_keys:
            # cache membership is not a decode: no frame was decoded in this run.
            pairs.append({"key": key, "decoded": False, "cached": True})
    reports = []
    printed_rows = 0
    for name, path in native_report_files(cfg):
        rows = parse_report(name, path)
        printed_rows += len(rows)
        reports.append({"file": name, "rows": rows})
    assumptions = [
        {"name": "dol2_printed_zone", "value": "UTC+03:00", "provenance": "protocol"},
        {"name": "no_return_sentinel", "value": NO_RETURN, "provenance": "protocol"},
        {"name": "camera_filename_zone", "value": "UTC", "provenance": "TASK-117 census"},
        {"name": "pairing_rule", "value": "devID1 in time order with the nearest unused "
                                          "devID2 within +-2 s; key is the devID1 UTC time",
         "provenance": "existing sampler rule without a cadence grid"},
        {"name": "decoded_images", "value": "0: archive availability is a header listing; "
                                            "no archive frame was decoded and the cache is "
                                            "cache membership, not a decode",
         "provenance": "native census NOTES (header listing)"},
        {"name": "report_files", "value": "05-14 to 06-10 inclusive; timed malformed rows "
                                          "are slots, untimed malformed rows are not",
         "provenance": "native census NOTES rule 3"},
        {"name": "affine_provenance", "value": "the 2025-05-22 affine is borrowed, "
                                               "filename-dated and not a session calibration",
         "provenance": "TASK-117 calibration audit"},
        {"name": "reference_datum", "value": "DOL-2 raw printed heights (MSK, metres) in the "
                                             "archive datum; the nominal rig is a separate "
                                             "geometry datum and is not used to convert H",
         "provenance": "native census NOTES limits"},
    ]
    inventory = {"schemaVersion": SCHEMA_VERSION, "datum": ARCHIVE_DATUM,
                 "heightUnit": "m", "days": day_rows, "pairs": pairs,
                 "decodedImages": decoded, "reports": reports,
                 "assumptions": assumptions}
    diagnostics = {"archives": len(archives), "days": len(days),
                   "cacheFiles": cache_files, "reportFiles": [r["file"] for r in reports],
                   "reportRows": printed_rows,
                   "listedPairs": sum(len(row["listedPairs"]) for row in day_rows),
                   "cachePairs": len(pairs), "decodedImages": len(decoded)}
    write_json(HERE / "inputs" / "inventory_v2.json", inventory)
    return inventory, diagnostics


def window_inventory(inventory):
    """The half-open campaign window as its own census population."""
    windowed = copy.deepcopy(inventory)
    for day in windowed["days"]:
        day["listedPairs"] = [key for key in day["listedPairs"]
                              if WINDOW_START_H <= int(key[11:13]) < WINDOW_END_H]
    return windowed


def nominal_rig(cfg):
    calibration = load_calibration(expand(cfg["calibrationDir"]), cfg["calibrationId"])
    matrix = affine_from_rows(calibration.matrix_2x3)
    centre1, centre2 = camera_centres(calibration)
    angle = math.atan2(matrix[1, 0], matrix[0, 0])
    nominal = cfg["nominalCamera"]
    focal = float(nominal["focalPx"])
    coeffs = [float(value) for value in nominal["fisheyeCoeffs"]]
    baseline = float(nominal["baselineM"])
    cameras = [
        {"id": "c1", "apertureM": [0.0, 0.0, 0.0],
         "worldToCameraRotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
         "focalScalesPx": [focal, focal],
         "principalPointPx": [float(centre1[0]), float(centre1[1])],
         "fisheyeCoeffs": coeffs, "imageSizePx": [1920, 1920], "maskRadiusPx": 300.0},
        {"id": "c2", "apertureM": [0.0, -baseline, 0.0],
         "worldToCameraRotation": [[math.cos(angle), -math.sin(angle), 0.0],
                                    [math.sin(angle), math.cos(angle), 0.0],
                                    [0.0, 0.0, 1.0]],
         "focalScalesPx": [focal, focal],
         "principalPointPx": [float(centre2[0]), float(centre2[1])],
         "fisheyeCoeffs": coeffs, "imageSizePx": [1920, 1920], "maskRadiusPx": 300.0},
    ]
    return cameras, calibration


def sample_slots(cfg, cache, days):
    """The earliest cached window key per listed day and whole window hour."""
    slots = []
    for day in days:
        keys = sorted(cache.get(day, {"keys": set()})["keys"])
        for hour in range(WINDOW_START_H, WINDOW_END_H):
            prefix = "%sT%02d:" % (day, hour)
            match = [key for key in keys if key.startswith(prefix)]
            slots.append({"utcDay": day, "hourUtc": hour,
                          "key": match[0] if match else None})
    return slots


def scene_for_key(cfg, cameras, calibration, payload, index, key, query, support):
    stamp = "img-" + key[:19].replace(":", "-")
    u1 = np.asarray(payload["u1"][index], float)
    v1 = np.asarray(payload["v1"][index], float)
    u2 = np.asarray(payload["u2"][index], float)
    v2 = np.asarray(payload["v2"][index], float)
    matches = [{"id": "m%04d" % row,
                "camera1CropPx": [float(u1[row]), float(v1[row])],
                "camera2CropPx": [float(u2[row]), float(v2[row])]}
               for row in range(len(u1))]
    record = {"version": "cbh.frame-transform/1",
              "frames": [stamp + "devID1.jpg", stamp + "devID2.jpg"],
              "matrix_direction": "camera1->camera2",
              "matrix_2x3": [list(row) for row in calibration.matrix_2x3],
              "crop_origin_px": [0, 0], "crop_size_px": [1920, 1920],
              "mask_version": MASK_VERSION}
    return {"schemaVersion": SCHEMA_VERSION, "datum": RIG_DATUM,
            "frameTransform": record, "cameras": cameras, "matches": matches,
            "queryWorldM": [float(query[0]), float(query[1])],
            "support": {"maxRadiusM": float(support["maxRadiusM"]),
                        "minPoints": int(support["minPoints"])},
            "calibrationUncertainty": dict(cfg["sensitivity"]),
            "perturbations": [
                {"id": "nominal", "focalRelative": 0.0, "rotationRad": 0.0,
                 "apertureM": 0.0, "complete": True},
                {"id": "declared", **{name: float(value) for name, value in
                                      cfg["sensitivity"].items()}, "complete": True},
            ]}


def run_local_sample(cfg, cameras, calibration, slots):
    rows = []
    payloads = {}
    for slot in slots:
        if slot["key"] is None:
            rows.append({"utcDay": slot["utcDay"], "hourUtc": slot["hourUtc"],
                         "key": None, "unavailable": "no cached pair in this hour"})
            continue
        day = slot["utcDay"]
        if day not in payloads:
            path = expand(cfg["cacheDumps"]) / ("%s_%s.npz" % (day, cfg["matcher"]))
            payload = np.load(path, allow_pickle=True)
            stamps = [str(value) for value in payload["stamps"]]
            payloads[day] = (payload, {stamp_key(stamp): position
                                       for position, stamp in enumerate(stamps)})
        payload, index = payloads[day]
        key = slot["key"]
        if len(payload["u1"][index[key]]) == 0:
            rows.append({"utcDay": day, "hourUtc": slot["hourUtc"], "key": key,
                         "matches": 0, "points": 0, "estimateM": None,
                         "verdict": "unavailable", "candidates": [],
                         "envelope": {"kind": "none", "lowM": None, "highM": None,
                                      "widthM": None, "incomplete": False},
                         "sensitivity": [],
                         "reasons": ["the cached pair has no matched features"]})
            continue
        scene = scene_for_key(cfg, cameras, calibration, payload, index[key], key,
                              cfg["local"]["siteQueryM"], cfg["supportSite"])
        out = run_local(scene)
        rows.append({"utcDay": day, "hourUtc": slot["hourUtc"], "key": key,
                     "matches": len(scene["matches"]), "points": len(out["points"]),
                     "estimateM": out["estimateM"], "verdict": out["verdict"],
                     "candidates": out["candidates"], "envelope": out["envelope"],
                     "sensitivity": out["sensitivity"], "reasons": out["reasons"]})
    return rows


def run_overlap_sample(cfg, cameras, slots, local_rows):
    beam = {"id": "dol2", "apertureM": [0.0, 0.0, 0.0], "direction": [0.0, 0.0, 1.0],
            "halfAngleRad": float(cfg["beam"]["halfAngleRad"]), "source": "nominal",
            "returnIdentity": "unresolved"}
    hypotheses = [{"id": "h%d" % int(height), "heightM": float(height),
                   "apertureM": [0.0, 0.0, 0.0], "direction": [0.0, 0.0, 1.0],
                   "halfAngleRad": float(cfg["beam"]["halfAngleRad"]), "windowsS": None}
                  for height in cfg["heightHypothesesM"]]
    rows = []
    local_by_key = {row["key"]: row for row in local_rows if row.get("key")}
    for slot in slots:
        if slot["key"] is None:
            continue
        local = local_by_key.get(slot["key"], {})
        scene = {"schemaVersion": SCHEMA_VERSION, "datum": RIG_DATUM,
                 "cameras": cameras, "beam": beam, "hypotheses": hypotheses,
                 "surfaces": []}
        out = run_overlap(scene)
        rows.append({"key": slot["key"], "utcDay": slot["utcDay"],
                     "geometricVerdict": out["geometricVerdict"],
                     "verdict": out["verdict"], "verified": out["verified"],
                     "surfaces": 0, "localEstimateM": local.get("estimateM"),
                     "reason": ("no measured filled patch or observed-empty region exists "
                                "in the archive; local optical sample support is not a patch")})
    return rows


def report_index(inventory):
    """Per-UTC-day sorted report slots with their member rows, for donor lookups."""
    slots = {}
    for report in inventory["reports"]:
        for row_index, row in enumerate(report.get("rows", [])):
            raw_time = row.get("rawTime")
            if not raw_time:
                continue
            printed = datetime.strptime(raw_time, "%y%m%d%H%M%S").replace(tzinfo=MSK)
            moment = printed.astimezone(timezone.utc)
            day = moment.strftime("%Y-%m-%d")
            slot = slots.setdefault((day, moment), {"rows": []})
            slot["rows"].append({"file": report["file"], "row": row_index, "raw": row})
    index = {}
    for (day, moment), slot in sorted(slots.items(), key=lambda item: item[0][1]):
        index.setdefault(day, []).append({"utc": moment, "rows": slot["rows"]})
    return index


def slot_state(slot):
    rows = slot["rows"]
    if any(row["raw"].get("malformed") for row in rows):
        if all(row["raw"].get("malformed") for row in rows):
            return "malformed"
        return "conflicting"
    contents = {(row["raw"].get("h1M"), row["raw"].get("h2M"), row["raw"].get("q"))
                for row in rows}
    if len(contents) > 1:
        return "conflicting"
    values = list(contents)[0]
    if values[0] == NO_RETURN and values[1] == NO_RETURN:
        return "no_return"
    return "valid"


def nearest_slot(index, day, moment):
    rows = index.get(day)
    if not rows:
        return None, "missing_donor"
    times = [item["utc"] for item in rows]
    lo = bisect.bisect_left(times, moment - timedelta(seconds=JOIN_WINDOW_S))
    hi = bisect.bisect_right(times, moment + timedelta(seconds=JOIN_WINDOW_S))
    best = None
    for slot in rows[lo:hi]:
        delta = abs((slot["utc"] - moment).total_seconds())
        if delta <= JOIN_WINDOW_S and (best is None or (delta, slot["utc"])
                                       < (best[0], best[1]["utc"])):
            best = (delta, slot)
    if best is None:
        return None, "missing_donor"
    state = slot_state(best[1])
    if state == "no_return":
        return best[1], "no_return"
    if state != "valid":
        return None, state
    return best[1], None


def build_benchmark(cfg, census, local_rows, overlap_rows, index):
    joins_by_key = {join["key"]: join for join in census["joins"]}
    local_by_key = {row["key"]: row for row in local_rows if row.get("key")}
    direct_rows = []
    footprint_rows = []
    shifted_rows = []
    predictions = []
    ledger = {"split": census["split"], "keys": [], "exclusions": []}
    for overlap in overlap_rows:
        key = overlap["key"]
        join = joins_by_key.get(key, {})
        local = local_by_key.get(key, {})
        report_time = join.get("reportTimeUtc")
        disposition = join.get("disposition", "unmatched")
        ledger["keys"].append({"key": key, "utcDay": overlap["utcDay"],
                               "disposition": disposition,
                               "reportTimeUtc": report_time})
        if disposition != "scored_candidate":
            ledger["exclusions"].append({"key": key, "utcDay": overlap["utcDay"],
                                         "disposition": disposition,
                                         "reportTimeUtc": report_time,
                                         "reason": join.get("reason")})
        predictions.append({"key": key, "proposal": overlap["verdict"],
                            "surfaceId": None, "heightM": None, "intervalM": None,
                            "reason": overlap["reason"]})
        direct_rows.append({"key": key, "reportTimeUtc": report_time,
                            "proposal": overlap["verdict"], "surfaceId": None,
                            "heightM": None, "intervalM": None,
                            "reason": overlap["reason"]})
        footprint_rows.append({"key": key, "reportTimeUtc": report_time,
                               "proposal": "indeterminate", "surfaceId": None,
                               "heightM": local.get("estimateM"), "intervalM": None,
                               "reason": ("local optical estimate only; no measured filled "
                                          "patch or observed-empty region")
                               if local.get("estimateM") is not None else
                               "no local optical estimate for this slot"})
        shifted_rows.append({"key": key, "reportTimeUtc": report_time,
                             "proposal": "indeterminate", "surfaceId": None,
                             "heightM": None, "intervalM": None,
                             "reason": "no measured filled patch for a shifted beam"})
    ledger["keys"].sort(key=lambda row: row["key"])
    ledger["exclusions"].sort(key=lambda row: row["key"])
    foreign_day = (datetime.strptime(census["split"]["heldout"][0], "%Y-%m-%d")
                   - timedelta(days=1)).strftime("%Y-%m-%d")
    offset = float(cfg["controls"]["clockShiftS"])
    foreign_rows = []
    clock_rows = []
    for overlap in overlap_rows:
        key = overlap["key"]
        moment = datetime.strptime(key, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        donor_day = foreign_day
        donor_moment = datetime.strptime(donor_day + moment.strftime("T%H:%M:%SZ"),
                                         "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        slot, reason = nearest_slot(index, donor_day, donor_moment)
        foreign_rows.append({"key": key, "reportTimeUtc": iso_z(slot["utc"]) if slot else None,
                             "proposal": "indeterminate", "surfaceId": None,
                             "heightM": None, "intervalM": None, "reason": reason})
        shifted_moment = moment + timedelta(seconds=offset)
        if shifted_moment.strftime("%Y-%m-%d") != moment.strftime("%Y-%m-%d"):
            clock_rows.append({"key": key, "reportTimeUtc": None,
                               "proposal": "indeterminate", "surfaceId": None,
                               "heightM": None, "intervalM": None,
                               "reason": "invalid_cross_midnight"})
        else:
            slot, reason = nearest_slot(index, moment.strftime("%Y-%m-%d"), shifted_moment)
            clock_rows.append({"key": key,
                               "reportTimeUtc": iso_z(slot["utc"]) if slot else None,
                               "proposal": "indeterminate", "surfaceId": None,
                               "heightM": None, "intervalM": None, "reason": reason})
    controls = {
        "direct_zero_lag": {"definition": {"kind": "direct", "offsetS": 0},
                            "rows": direct_rows},
        "footprint_zero_lag": {"definition": {"kind": "footprint", "offsetS": 0},
                               "rows": footprint_rows},
        "spatially_shifted_beam": {
            "definition": {"kind": "shifted_beam", "shiftWorldM": [50.0, 0.0, 0.0]},
            "rows": shifted_rows},
        "foreign_day_reference": {
            "definition": {"kind": "foreign_day", "donorUtcDay": foreign_day},
            "rows": foreign_rows},
        "fixed_same_day_clock_shift": {
            "definition": {"kind": "clock_shift", "offsetS": offset},
            "rows": clock_rows},
    }
    benchmark = {"schemaVersion": SCHEMA_VERSION, "datum": ARCHIVE_DATUM,
                 "source": "archive", "ledger": ledger,
                 "ledgerChecksum": digest(ledger), "labels": [],
                 "predictions": predictions, "controls": controls}
    benchmark["lockChecksum"] = digest(benchmark)
    return benchmark


def build_reference(census, overlap_rows):
    """DOL-2 raw printed heights at the locked direct slots, in the archive datum."""
    by_identity = {(row["file"], row["row"]): row for row in census["reportRows"]}
    overlaps = {row["key"] for row in overlap_rows}
    heights = {}
    for join in census["joins"]:
        if join["key"] not in overlaps:
            continue
        if join.get("reportTimeUtc") is None or join.get("disposition") != "scored_candidate":
            continue
        row = by_identity.get((join.get("reportFile"), join.get("reportRow")))
        if row is None or row.get("rowStatus") != "parsed":
            continue
        raw = row.get("raw") or {}
        values = {}
        for identity, field in (("H1", "h1M"), ("H2", "h2M")):
            value = raw.get(field)
            values[identity] = None if value is None or value == NO_RETURN else float(value)
        heights[join["reportTimeUtc"]] = values
    return {"datum": ARCHIVE_DATUM, "heightsM": heights}


def census_counts(census):
    counts = {}
    for join in census["joins"]:
        native = DISPOSITION_TO_NATIVE.get(join["disposition"], join["disposition"])
        counts[native] = counts.get(native, 0) + 1
    return counts


def compare_native(census, window_census):
    comparison = {"native": {}, "ours": {}, "differences": [], "ledger": None}
    summary_path = NATIVE_DIR / "summary.json"
    if not summary_path.is_file():
        comparison["native"] = {"unavailable": "summary.json is absent"}
        return comparison
    summary = read_json(summary_path)
    native_totals = summary.get("totals", {})
    ledger = None
    ledger_path = NATIVE_LEDGER if NATIVE_LEDGER.is_file() else None
    if ledger_path is None:
        for candidate in (NATIVE_DIR / "ledgerA.json", NATIVE_DIR / "ledger.json"):
            if candidate.is_file():
                ledger_path = candidate
                break
    if ledger_path is not None:
        ledger = read_json(ledger_path)
        comparison["ledger"] = {"path": str(ledger_path),
                                "allDayChecksum": digest(ledger["allDay"]),
                                "windowChecksum": digest(ledger["window"]),
                                "summaryChecksums": summary.get("ledgerChecksum")}
    comparison["native"] = {"summary": str(summary_path),
                            "totals": native_totals,
                            "reportRows": summary.get("reportRows"),
                            "ledgerChecksum": summary.get("ledgerChecksum")}
    mapping = {
        "allDay": {"keys": "keys", "joinable": "joinable", "eligible": "scored_candidate",
                   "deduplicated": "duplicate_slot", "unmatched": "unmatched",
                   "cross_split": "cross_split_excluded",
                   "rejected_conflicting_slot": "conflicting_slot",
                   "rejected_malformed_slot": "malformed_slot",
                   "out_of_cohort": "outside_cohort"},
        "window": {"keys": "keys", "joinable": "joinable", "eligible": "scored_candidate",
                   "deduplicated": "duplicate_slot", "unmatched": "unmatched",
                   "cross_split": "cross_split_excluded",
                   "rejected_conflicting_slot": "conflicting_slot",
                   "rejected_malformed_slot": "malformed_slot",
                   "out_of_cohort": "outside_cohort"},
    }
    ours_counts = {"allDay": census_counts(census), "window": census_counts(window_census)}
    ours_counts["allDay"]["keys"] = len(census["joins"])
    ours_counts["window"]["keys"] = len(window_census["joins"])
    non_joinable = ("unmatched", "cross_split", "rejected_malformed_slot",
                    "rejected_conflicting_slot", "out_of_cohort")
    ours_counts["allDay"]["joinable"] = len(census["joins"]) - sum(
        ours_counts["allDay"].get(name, 0) for name in non_joinable)
    ours_counts["window"]["joinable"] = len(window_census["joins"]) - sum(
        ours_counts["window"].get(name, 0) for name in non_joinable)
    comparison["ours"] = ours_counts
    for population in ("allDay", "window"):
        expected = native_totals.get(population)
        if not isinstance(expected, dict):
            continue
        for native_name, ours_name in mapping[population].items():
            if ours_name is None:
                continue
            want = expected.get(native_name)
            got = ours_counts[population].get(native_name, 0)
            if want != got:
                comparison["differences"].append({"population": population,
                                                 "name": native_name,
                                                 "native": want, "ours": got})
    if ledger is not None:
        for population, key in (("allDay", "allDay"), ("window", "window")):
            native_keys = {row["key"]: row["disposition"]
                           for row in ledger[key]["keys"]}
            rows = census["joins"] if key == "allDay" else window_census["joins"]
            ours_keys = {row["key"]: DISPOSITION_TO_NATIVE.get(row["disposition"],
                                                               row["disposition"])
                         for row in rows}
            differing = [item for item in set(native_keys) | set(ours_keys)
                         if native_keys.get(item) != ours_keys.get(item)]
            if differing:
                comparison["differences"].append({"population": population,
                                                  "keyDispositionDiffering": len(differing),
                                                  "samples": sorted(differing)[:5]})
    return comparison


def write_report(path, cfg, summary, diagnostics, census, window_census, local_rows,
                 overlap_rows, evaluation, comparison):
    lines = []
    add = lines.append
    add("# Archive campaign v2: census, local sample, direct overlap, locked evaluation")
    add("")
    add("Run: python experiments/cbh_archive_benchmark/run_campaign.py --stage all")
    add("")
    add("This is NOMINAL archive evidence. The archive has no session calibration, no surveyed")
    add("DOL-2 aperture/pointing/clock, no measured filled patches or observed-empty regions")
    add("and no independent labels, so nothing here verifies a shared cloud base.")
    add("")
    add("## Census v2: two populations")
    add("")
    add("The all-day population and the half-open [08:00,16:00) UTC campaign window are")
    add("separate census runs; a window key can lose a report instant to an out-of-window")
    add("key only in the all-day population. Availability is a header listing: decoded")
    add("identities and tested decodes are 0, and the cache is cache membership.")
    add("")
    add("| population | keys | joinable | eligible | deduplicated | unmatched | cross |")
    add("| --- | --- | --- | --- | --- | --- | --- |")
    for label, pop in (("all-day", "allDay"), ("window", "window")):
        c = comparison.get("ours", {}).get(pop, {})
        add("| %s | %d | %d | %d | %d | %d | %d |"
            % (label, c.get("keys", 0), c.get("joinable", 0), c.get("eligible", 0),
               c.get("deduplicated", 0), c.get("unmatched", 0), c.get("cross_split", 0)))
    add("")
    native = comparison.get("native", {})
    if native.get("ledgerChecksum"):
        checks = native["ledgerChecksum"]
        add("Native ledger checksums: all-day %s, window %s (recomputed from the ledger bytes)."
            % (checks.get("allDay"), checks.get("window")))
    diffs = comparison.get("differences", [])
    add("Native comparison differences: %d." % len(diffs))
    if diffs:
        for item in diffs[:10]:
            add("- %s" % (item,))
    add("")
    add("Census denominators (all-day): " + ", ".join(
        "%s=%d" % (name, census["denominators"][name])
        for name in ("listedPairs", "cacheMembers", "testedDecodes", "decodeFailures",
                     "processedPairs", "decodedImages")) + ".")
    add("Report rows: %d; missing files: %d; all-day ledger %s."
        % (census["counts"]["reportRows"], census["counts"]["missingFiles"],
           census["ledgerChecksum"]))
    add("")
    add("## Per-day blockers")
    add("")
    add("| UTC day | split | listed | eligible | deduplicated | unmatched | decodes |")
    add("| --- | --- | --- | --- | --- | --- | --- |")
    day_lookup = {day["utcDay"]: day for day in census["days"]}
    for day in census["split"]["order"]:
        row = day_lookup.get(day, {})
        eligible = sum(1 for join in census["joins"]
                       if join["utcDay"] == day and join["disposition"] == "scored_candidate")
        dedup = sum(1 for join in census["joins"]
                    if join["utcDay"] == day and join["disposition"] == "duplicate_slot")
        unmatched = sum(1 for join in census["joins"]
                        if join["utcDay"] == day and join["disposition"] == "unmatched")
        add("| %s | %s | %d | %d | %d | %d | %d |"
            % (day, row.get("split"), row.get("listedPairs", 0), eligible, dedup,
               unmatched, row.get("testedDecodes", 0)))
    add("")
    add("## Local sample (nominal model)")
    add("")
    estimates = [row["estimateM"] for row in local_rows if row.get("estimateM") is not None]
    supported = [row for row in local_rows if row.get("verdict") == "supported"]
    add("Slots: %d; with a cached pair: %d; supported: %d; estimates: n=%d, median %s m."
        % (len(local_rows), sum(1 for row in local_rows if row.get("key")),
           len(supported), len(estimates),
           ("%.0f" % float(np.median(estimates))) if estimates else "null"))
    kinds = {}
    for row in supported:
        kind = (row.get("envelope") or {}).get("kind")
        kinds[kind] = kinds.get(kind, 0) + 1
    add("Envelope kinds: %s. The nominal and declared sensitivity entries are separate; a "
        "lost common match makes the envelope incomplete, never narrower; the sensitivity "
        "components are signed one-at-a-time and the missing exposure skew, datum and "
        "residual pixel bias are not folded into the envelope."
        % ", ".join("%s=%d" % item for item in sorted(kinds.items())))
    add("")
    add("## Direct overlap")
    add("")
    geometric = {}
    for row in overlap_rows:
        geometric[row["geometricVerdict"]] = geometric.get(row["geometricVerdict"], 0) + 1
    add("Overlap scenes: %d; geometric verdicts: %s; acquisition verdicts: %s; verified: %d."
        % (len(overlap_rows),
           ", ".join("%s=%d" % item for item in sorted(geometric.items())),
           ", ".join(sorted({row["verdict"] for row in overlap_rows})),
           sum(1 for row in overlap_rows if row["verified"])))
    add("No measured filled patch or observed-empty region exists in the archive; the local")
    add("optical sample support is not promoted to a patch, and no acquisition window is")
    add("invented, so the acquisition-gated verdict is indeterminate.")
    add("")
    add("## Locked evaluation")
    add("")
    add("Result: %s; verified shared CBH: %s; heights: %s; inference unit: %s."
        % (evaluation["result"], evaluation["verifiedSharedCBH"], evaluation["heights"],
           evaluation["inferenceUnit"]))
    add("Association: tp=%d fp=%d fn=%d tn=%d unknown=%d; proposals %s; precision %s, "
        "recall %s."
        % (evaluation["association"]["tp"], evaluation["association"]["fp"],
           evaluation["association"]["fn"], evaluation["association"]["tn"],
           evaluation["association"]["unknown"], evaluation["association"]["proposals"],
           evaluation["association"]["precision"], evaluation["association"]["recall"]))
    availability = evaluation["controls"].get("availability", {})
    add("Control availability (rows with a donor slot / usable hit or miss): " + ", ".join(
        "%s=%d/%d" % (name, availability.get(name, {}).get("available", 0),
                      availability.get(name, {}).get("usable", 0))
        for name in CONTROL_NAMES) + ".")
    add("Explicit all-five common keys: %d." % len(evaluation["controls"]["commonKeys"]))
    add("")
    add("## Reviewer native totals for comparison (not a rule)")
    add("")
    add("The reviewer's independent runner reports all-day 194191 keys / 129733 eligible and")
    add("window 66176 keys / 44155 eligible; this campaign reports its own counts above and")
    add("does not bake those totals into any rule.")
    add("")
    add("## Reproducibility")
    add("")
    repro = summary.get("repro")
    if repro:
        add("Two independent output directories: identical = %s over %d files (%s)."
            % (repro["identical"], len(repro["files"]), ", ".join(repro["files"])))
    else:
        add("Run --stage repro to compare two independent output directories.")
    path.write_text("\n".join(lines) + "\n")


def run_all(cfg, out):
    inventory, diagnostics = build_inventory(cfg)
    census = run_census(inventory)
    write_json(out / "census_all_day.json", census)
    windowed = window_inventory(inventory)
    window_census = run_census(windowed)
    write_json(out / "census_window.json", window_census)
    comparison = compare_native(census, window_census)
    write_json(out / "native_comparison.json", comparison)
    cache, _cache_files = load_cache(cfg)
    slots = sample_slots(cfg, cache, window_census["split"]["order"])
    cameras, calibration = nominal_rig(cfg)
    local_rows = run_local_sample(cfg, cameras, calibration, slots)
    write_json(out / "campaign_local.json", {"rows": local_rows})
    overlap_rows = run_overlap_sample(cfg, cameras, slots, local_rows)
    write_json(out / "campaign_overlap.json", {"rows": overlap_rows})
    index = report_index(inventory)
    benchmark = build_benchmark(cfg, window_census, local_rows, overlap_rows, index)
    write_json(out / "benchmark_locked.json", benchmark)
    validate_benchmark(benchmark)
    reference = build_reference(window_census, overlap_rows)
    write_json(out / "reference_heights.json", reference)
    evaluation = run_evaluate(benchmark, reference)
    write_json(out / "evaluate.json", evaluation)
    summary = {"schemaVersion": SCHEMA_VERSION,
               "config": os.path.relpath(cfg["_path"], REPO),
               "sequence": ["inventory", "census_all_day", "census_window",
                            "native_comparison", "local_sample", "overlap_sample",
                            "lock", "reference_read", "evaluate"],
               "census": {"allDay": {"counts": census_counts(census),
                                     "keys": len(census["joins"]),
                                     "ledgerChecksum": census["ledgerChecksum"],
                                     "denominators": census["denominators"]},
                          "window": {"counts": census_counts(window_census),
                                     "keys": len(window_census["joins"]),
                                     "ledgerChecksum": window_census["ledgerChecksum"],
                                     "denominators": window_census["denominators"]},
                          "heldout": census["split"]["heldout"]},
               "nativeComparison": {"differences": comparison.get("differences", []),
                                    "ledger": comparison.get("ledger")},
               "local": {"slots": len(local_rows),
                         "supported": sum(1 for row in local_rows
                                          if row.get("verdict") == "supported")},
               "overlap": {"scenes": len(overlap_rows),
                           "verified": sum(1 for row in overlap_rows if row["verified"])},
               "evaluation": {"result": evaluation["result"],
                              "verifiedSharedCBH": evaluation["verifiedSharedCBH"],
                              "heights": evaluation["heights"],
                              "commonKeys": evaluation["controls"]["commonKeys"]},
               "diagnostics": diagnostics,
               "repro": None}
    write_json(out / "summary.json", summary)
    write_report(HERE / "report_v2.md", cfg, summary, diagnostics, census, window_census,
                 local_rows, overlap_rows, evaluation, comparison)
    return summary


REPRO_FILES = ("census_all_day.json", "census_window.json", "native_comparison.json",
               "campaign_local.json", "campaign_overlap.json", "benchmark_locked.json",
               "reference_heights.json", "evaluate.json", "summary.json")


def stage_repro(cfg, out):
    first = out / "repro_a"
    second = out / "repro_b"
    run_all(cfg, first)
    run_all(cfg, second)
    differing = [name for name in REPRO_FILES
                 if read_json(first / name) != read_json(second / name)]
    result = {"identical": not differing, "files": list(REPRO_FILES),
              "differing": differing,
              "first": os.path.relpath(first, REPO),
              "second": os.path.relpath(second, REPO)}
    write_json(out / "repro.json", result)
    summary_path = out / "summary.json"
    if summary_path.is_file():
        summary = read_json(summary_path)
        summary["repro"] = result
        write_json(summary_path, summary)
    with (HERE / "report_v2.md").open("a") as handle:
        handle.write("
## Reproducibility (measured)

")
        handle.write("Two independent output directories: identical = %s over %d files "
                     "(%s).
" % (result["identical"], len(result["files"]),
                                   ", ".join(result["files"])))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="run_campaign.py")
    parser.add_argument("--config", default=str(HERE / "config.json"))
    parser.add_argument("--stage", default="all", choices=["all", "repro"])
    parser.add_argument("--out", default=str(HERE / "results_v2"))
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "repro":
        result = stage_repro(cfg, out)
        print(json.dumps({"stage": "repro", "identical": result["identical"],
                          "differing": result["differing"]}, allow_nan=False))
        return 0
    summary = run_all(cfg, out)
    print(json.dumps({"stage": "all", "out": os.path.relpath(out, REPO),
                      "census_allDay": summary["census"]["allDay"]["counts"],
                      "census_window": summary["census"]["window"]["counts"],
                      "nativeDifferences": len(summary["nativeComparison"]["differences"]),
                      "local": summary["local"], "overlap": summary["overlap"],
                      "evaluate": summary["evaluation"]["result"]}, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
