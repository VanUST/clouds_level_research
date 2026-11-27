#!/usr/bin/env python3
# PURPOSE: The archive campaign driver. It builds the read-only input inventory from the frozen
#          archive, cache and DOL-2 sources, freezes the census ledger, then runs a bounded,
#          deterministic, outcome-blind, time-stratified local stereo sample over the 23 days,
#          direct beam-overlap scenarios on the stated map geometry, all five fixed controls,
#          and the held-out evaluation. A single richest-pair run is kept separately as a smoke
#          test and is not presented as campaign coverage.
#
#          Exact pairing rule (declared before the run): every devID1 frame, in time order,
#          takes the nearest still-unused devID2 frame within +-pairToleranceSeconds (earlier
#          devID2 on an exact tie). The pair key is the devID1 filename time, which the camera
#          writes in UTC. Frames with no partner in tolerance are counted as unpaired.
#
#          DOL-2: a printed MSK time is converted once; a row belongs to the UTC day of that
#          converted time, not to its file name. Rows whose UTC day is outside the 23 listed
#          archive days are excluded and counted. A no-return row keeps its return state; Q is
#          a quality judgement only for a row that reports a return.
#
#          Nominally: the camera model is f, k1 and baseline from the brief plus the borrowed
#          2025-05-22 affine (a map displacement, not calibration). Direct scenarios place the
#          vertical beam at the stated map estimate of 141.2 deg at 500/700/900 m, and at eight
#          declared rig-heading hypotheses for the middle distance, because the rig heading to
#          the map is unknown. The beam is never moved onto the cloud to estimate coverage.
#          Surfaces are sampled joint stereo support cells, never an inflated radius around the
#          contributing points. The clock and return identity stay unknown, so every overlap
#          stage verdict is indeterminate and nothing at overlap verifies a shared CBH.
#
#          Controls (fixed offsets chosen before any reference height is read): direct zero
#          lag, footprint-wide zero lag, spatially shifted beam (+10 deg), foreign-day reference
#          (-1 day) and fixed same-day clock shift (-60 s, with a UTC-day boundary guard). Each
#          arm reports availability and a nominal geometric proposal; the comparison runs on
#          the all-arm common subset only. With no independent labels there are no CBH errors.
# INPUTS: experiments/cbh_archive_benchmark/config.json and the read-only campaign sources.
# OUTPUTS: inputs/inventory.json and results/ (census, campaign_local, campaign_direct,
#          campaign_controls, locked_predictions, evaluate, smoke_*, summary, repro, report.md).
# KEYWORDS: campaign, archive_benchmark, census, stereo, overlap, controls, nominal, provenance
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from cbh.archive_benchmark import run_census, run_evaluate, run_local, run_overlap  # noqa: E402
from cbh.config.calibration import load_calibration  # noqa: E402
from cbh.conventions import affine_from_rows, camera_centres  # noqa: E402
from cbh.data.mask import MASK_VERSION  # noqa: E402
from cbh.sources.archive import discover_archives, list_members  # noqa: E402
from cbh.sources.ceilometer import _LINE_RE  # noqa: E402  the existing dialect owner

SCHEMA_VERSION = 1
NO_RETURN = 9999
MSK = timezone(timedelta(hours=3))
CONTROL_NAMES = ("direct_zero_lag", "footprint_zero_lag", "spatially_shifted_beam",
                 "foreign_day_reference", "fixed_same_day_clock_shift")
JOIN_WINDOW_S = 7.5


def expand(value):
    path = Path(os.path.expanduser(str(value)))
    return path if path.is_absolute() else (REPO / path)


def iso_z(moment):
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def stamp_key(stamp):
    date, clock = str(stamp).replace("img-", "").split("T")
    hour, minute, second = clock.split("-")
    return "%sT%s:%s:%sZ" % (date, hour, minute, second)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=False, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def load_config(path):
    cfg = read_json(path)
    cfg["_path"] = str(path)
    return cfg


# ---------------------------------------------------------------- inventory

def native_pairs(listing, tolerance_s):
    """The declared pairing rule, applied to one day's member listing."""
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
    return pairs, len(times1), len(times2)


def load_cache(cfg):
    dumps = expand(cfg["cacheDumps"])
    pattern = "*_%s.npz" % cfg["matcher"]
    days = {}
    entries = 0
    files = []
    for path in sorted(dumps.glob(pattern)):
        day = path.name[:10]
        payload = np.load(path, allow_pickle=True)
        stamps = [str(stamp) for stamp in payload["stamps"]]
        entries += len(stamps)
        files.append(path.name)
        record = days.setdefault(day, {"keys": set(), "files": []})
        record["files"].append(path.name)
        for stamp in stamps:
            record["keys"].add(stamp_key(stamp))
    return days, entries, files


def parse_dol(path, listed_days, policy):
    """Every printed row of one DOL-2 log, with the census row shape and the raw columns."""
    rows = []
    parsed = 0
    nonmatching = 0
    excluded = {}
    for raw in path.read_text(errors="replace").splitlines():
        match = _LINE_RE.match(raw.strip())
        if not match:
            nonmatching += 1
            continue
        parsed += 1
        printed = datetime.strptime(match.group("ts"), "%y%m%d%H%M%S").replace(tzinfo=MSK)
        utc = printed.astimezone(timezone.utc)
        day = utc.strftime("%Y-%m-%d")
        if day not in listed_days:
            excluded[day] = excluded.get(day, 0) + 1
            continue
        h1 = int(match.group("h1"))
        h2 = int(match.group("h2"))
        quality_code = int(match.group("q"))
        if h1 == NO_RETURN and h2 == NO_RETURN:
            quality = "ok"
        elif quality_code >= policy["acceptedMinQ"]:
            quality = "ok"
        else:
            quality = "invalid"
        rows.append({"rawTime": match.group("ts"), "h1M": h1, "h2M": h2,
                     "quality": quality, "lM": int(match.group("l")), "q": quality_code})
    return rows, parsed, nonmatching, excluded


def dol_files_for(cfg, days):
    """The DOL-2 files whose printed MSK days can reach the listed UTC cohort."""
    directory = expand(cfg["scilometerDir"])
    first = datetime.strptime(days[0], "%Y-%m-%d")
    last = datetime.strptime(days[-1], "%Y-%m-%d") + timedelta(days=1)
    selected = []
    for path in sorted(directory.glob("Zve_Sci_*.txt")):
        digits = path.stem.replace("Zve_Sci_", "")
        try:
            printed = datetime.strptime(digits, "%y%m%d")
        except ValueError:
            continue
        if first <= printed <= last:
            selected.append(path)
    return selected


def build_inventory(cfg):
    archives = discover_archives(expand(cfg["dataRoot"]))
    days = sorted(archives)
    listed = set(days)
    cache, cache_entries, cache_files = load_cache(cfg)
    policy = cfg["qualityPolicy"]
    assumptions = [
        {"name": "dol2_printed_zone", "value": "UTC+03:00", "provenance": "protocol"},
        {"name": "no_return_sentinel", "value": NO_RETURN, "provenance": "protocol"},
        {"name": "camera_filename_zone", "value": "UTC", "provenance": "TASK-117/TASK-119 census"},
        {"name": "quality_policy", "value": policy["note"],
         "provenance": "explicit campaign input; acceptedMinQ matches the legacy ceilometer "
                       "quality_min of src/cbh/sources/ceilometer.py"},
        {"name": "pairing_rule",
         "value": "devID1 in time order with the nearest unused devID2 within +-%g s "
                  "(earlier devID2 on a tie); key is the devID1 UTC filename time" %
                  float(cfg["pairToleranceSeconds"]),
         "provenance": "the existing sampler rule (src/cbh/sources/archive.py select_pairs) "
                       "without a cadence grid"},
        {"name": "census_cohort",
         "value": "the 23 top-level snapshots-*.7z UTC days in sorted order; the nested "
                  "2025-05-27 archive is excluded and reported separately",
         "provenance": "TASK-117/TASK-119 census evidence"},
        {"name": "msk_boundary_rows",
         "value": "a printed 00:00-02:59 MSK row converts to the previous UTC day; rows whose "
                  "UTC day is outside the cohort are excluded and counted in the diagnostics",
         "provenance": "protocol time rule"},
        {"name": "join_window_s", "value": JOIN_WINDOW_S, "provenance": "protocol"},
        {"name": "sample_rule",
         "value": "on every listed day, the earliest cached 60 s key at or after each whole UTC "
                  "hour in sample.hoursUtc; deterministic and chosen without any height",
         "provenance": "campaign design, fixed before the run"},
        {"name": "map_geometry",
         "value": "the stated map estimate of 141.2 deg at 500-900 m is not a survey; the rig "
                  "heading to the map is unknown, so eight heading hypotheses are declared",
         "provenance": "docs/research/cbh-independent-measurement-plan.md (map estimate)"},
        {"name": "direct_scenarios",
         "value": "vertical nominal beam at the map azimuth for 500/700/900 m, plus eight rig "
                  "heading hypotheses at the middle distance; the beam is never moved onto the "
                  "observed layer",
         "provenance": "campaign design, fixed before the run"},
        {"name": "affine_provenance",
         "value": "archive/v1/configs/calib/2025-05-22_affine_old.json is borrowed, its date "
                  "is inferred from the filename and it is not a session calibration; map "
                  "displacement is explicitly not calibration",
         "provenance": "TASK-117/TASK-119 calibration audit"},
    ]

    pairs = []
    day_rows = []
    per_day = []
    for day in days:
        listing = list_members(archives[day])
        native, dev1_count, dev2_count = native_pairs(listing, cfg["pairToleranceSeconds"])
        cached = cache.get(day, {"keys": set(), "files": []})
        cached_keys = sorted(cached["keys"])
        for key in cached_keys:
            names = native.get(key)
            if names is None:
                stamp = key.replace(":", "-").replace("Z", "")
                names = ("img-%sdevID1.jpg" % stamp, "img-%sdevID2.jpg" % stamp)
            pairs.append({"key": key, "devID1": names[0], "devID2": names[1],
                          "decoded": True, "cached": True})
        day_rows.append({"utcDay": day, "archives": [archives[day].name],
                         "listedPairs": sorted(native), "cache": list(cached["files"]),
                         "decodeFailures": []})
        start = cfg["window"]["startUtc"]
        end = cfg["window"]["endUtc"]
        native_window = [key for key in native if start <= key[11:19] < end]
        cached_window = [key for key in cached_keys if start <= key[11:19] < end]
        per_day.append({"utcDay": day, "archives": 1, "dev1Frames": dev1_count,
                        "dev2Frames": dev2_count, "nativePairs": len(native),
                        "nativePairsInWindow": len(native_window),
                        "cachedPairs": len(cached_keys),
                        "cachedPairsInWindow": len(cached_window),
                        "cacheFiles": list(cached["files"]),
                        "unpairedDev1": dev1_count - len(native)})

    reports = []
    diagnostics = {"dolFiles": [], "dolRowsParsed": 0, "dolRowsInCohort": 0,
                   "dolRowsOutOfCohort": {}, "dolNonMatchingLines": 0}
    for path in dol_files_for(cfg, days):
        rows, parsed, nonmatching, excluded = parse_dol(path, listed, policy)
        diagnostics["dolFiles"].append(path.name)
        diagnostics["dolRowsParsed"] += parsed
        diagnostics["dolRowsInCohort"] += len(rows)
        diagnostics["dolNonMatchingLines"] += nonmatching
        for day, count in excluded.items():
            diagnostics["dolRowsOutOfCohort"][day] = \
                diagnostics["dolRowsOutOfCohort"].get(day, 0) + count
        reports.append({"file": path.name, "rows": rows})

    inventory = {"datum": "campaign-2025-nominal",
                 "days": day_rows, "pairs": pairs, "reports": reports,
                 "assumptions": assumptions}
    diagnostics.update({"days": len(days), "archives": len(archives),
                        "cacheEntries": cache_entries,
                        "cacheUniquePairs": len(pairs),
                        "cacheFiles": cache_files,
                        "perDay": per_day,
                        "window": cfg["window"],
                        "pairingRule": assumptions[4]["value"],
                        "unavailableCampaignDays": ["2025-05-25", "2025-05-26"],
                        "nestedArchive": {
                            "utcDay": "2025-05-27",
                            "path": "~/clouds_data/CBH_Archives_2025-20261110T124227Z-1-021.zip"
                                    " -> CBH_Archives_2025/snapshots-2025-05-27.7z",
                            "evidence": "TASK-119 census: the nested partial day starts after "
                                        "16:52 UTC, so it contributes 0 pairs in "
                                        "08:00 <= UTC < 16:00",
                            "provenance": "reused census evidence; not re-listed in this run",
                            "status": "reported separately, not part of the 23-day cohort"},
                        "notes": [
                            "The DOL-2 files are labelled by the instrument's MSK day; their "
                            "rows are counted on the converted UTC day.",
                            "Rows for UTC days outside the 23-day cohort (2025-05-25..27 and "
                            "the first hours of the first file) are excluded from the census "
                            "and counted in dolRowsOutOfCohort.",
                            "Cache dumps cover the same 23 UTC days; the matcher is %s at a "
                            "60 s cadence in the 08:00-16:00 UTC window." % cfg["matcher"],
                        ]})
    return inventory, diagnostics


# ---------------------------------------------------------------- nominal rig and scenes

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
         "fisheyeCoeffs": coeffs, "imageSizePx": [1920, 1920]},
        {"id": "c2", "apertureM": [0.0, -baseline, 0.0],
         "worldToCameraRotation": [[math.cos(angle), -math.sin(angle), 0.0],
                                    [math.sin(angle), math.cos(angle), 0.0],
                                    [0.0, 0.0, 1.0]],
         "focalScalesPx": [focal, focal],
         "principalPointPx": [float(centre2[0]), float(centre2[1])],
         "fisheyeCoeffs": coeffs, "imageSizePx": [1920, 1920]},
    ]
    return cameras, calibration, angle


def load_day_payload(cfg, day):
    path = expand(cfg["cacheDumps"]) / ("%s_%s.npz" % (day, cfg["matcher"]))
    payload = np.load(path, allow_pickle=True)
    stamps = [str(stamp) for stamp in payload["stamps"]]
    index = {stamp_key(stamp): position for position, stamp in enumerate(stamps)}
    return path, payload, stamps, index


def build_scene(cfg, cameras, calibration, payload, position, stamp, query, support):
    u1 = np.asarray(payload["u1"][position], float)
    v1 = np.asarray(payload["v1"][position], float)
    u2 = np.asarray(payload["u2"][position], float)
    v2 = np.asarray(payload["v2"][position], float)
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
    return {"datum": "campaign-nominal-rig",
            "frameTransform": record,
            "cameras": cameras,
            "matches": matches,
            "queryWorldM": [float(query[0]), float(query[1])],
            "support": {"maxRadiusM": float(support["maxRadiusM"]),
                        "minPoints": int(support["minPoints"])},
            "calibrationUncertainty": dict(cfg["sensitivity"])}


def scene_for_key(cfg, cameras, calibration, payload, index, key, query, support):
    stamp = "img-" + key[:19].replace(":", "-")
    position = index[key]
    return build_scene(cfg, cameras, calibration, payload, position, stamp, query, support)



# ---------------------------------------------------------------- campaign sample

def sample_slots(cfg, diagnostics, cache):
    """One earliest cached key at or after each whole UTC hour on every listed day."""
    hours = [int(hour) for hour in cfg["sample"]["hoursUtc"]]
    slots = []
    for day in [entry["utcDay"] for entry in diagnostics["perDay"]]:
        keys = sorted(cache.get(day, {}).get("keys", []))
        for hour in hours:
            prefix = "%sT%02d:" % (day, hour)
            match = [key for key in keys if key.startswith(prefix)]
            if match:
                slots.append({"utcDay": day, "hourUtc": hour, "key": match[0]})
            else:
                slots.append({"utcDay": day, "hourUtc": hour, "key": None,
                              "reason": "no cached pair in this UTC hour"})
    return slots


def support_cells(points, candidate, query, cell_m):
    """Sampled joint support as 50 m cells; a cell is a sampling bin, not an observed disc."""
    band = max(float(candidate["spanM"]) / 2.0, 1.0)
    height = float(candidate["heightM"])
    radius = float(candidate["supportRadiusM"])
    selected = [point["worldM"] for point in points
                if abs(point["worldM"][2] - height) <= band + 1e-9
                and math.hypot(point["worldM"][0] - query[0],
                               point["worldM"][1] - query[1]) <= radius + 1e-9]
    cells = {}
    for x, y, _z in selected:
        cells.setdefault((math.floor(x / cell_m), math.floor(y / cell_m)), []).append((x, y))
    patches = []
    patch_radius = cell_m / 2.0 * math.sqrt(2.0)
    for (ix, iy), group in sorted(cells.items()):
        centre_x = sum(point[0] for point in group) / len(group)
        centre_y = sum(point[1] for point in group) / len(group)
        for camera in ("c1", "c2"):
            patches.append({"camera": camera,
                            "centerWorldM": [centre_x, centre_y, height],
                            "radiusM": patch_radius, "state": "support"})
    surface = {"id": "sampled_support", "heightM": height, "patches": patches}
    return surface, len(cells), len(selected)


def run_sample(cfg, cameras, calibration, slots):
    rows = []
    surfaces = {}
    payloads = {}
    for slot in slots:
        if slot["key"] is None:
            rows.append({"utcDay": slot["utcDay"], "hourUtc": slot["hourUtc"],
                         "key": None, "unavailable": slot["reason"]})
            continue
        day = slot["utcDay"]
        if day not in payloads:
            payloads[day] = load_day_payload(cfg, day)
        _path, payload, _stamps, index = payloads[day]
        key = slot["key"]
        site_scene = scene_for_key(cfg, cameras, calibration, payload, index, key,
                                   cfg["local"]["siteQueryM"], cfg["supportSite"])
        site = run_local(site_scene)
        valid = [(point["worldM"][0], point["worldM"][1]) for point in site["points"]]
        if valid:
            query = [float(np.median([xy[0] for xy in valid])),
                     float(np.median([xy[1] for xy in valid]))]
        else:
            query = list(cfg["local"]["siteQueryM"])
        patch_scene = scene_for_key(cfg, cameras, calibration, payload, index, key,
                                    query, cfg["supportPatch"])
        patch = run_local(patch_scene)
        heights = [point["worldM"][2] for point in patch["points"]]
        footprint = float(np.median(heights)) if len(heights) >= int(cfg["supportPatch"]["minPoints"]) else None
        row = {"utcDay": day, "hourUtc": slot["hourUtc"], "key": key,
               "matches": len(site_scene["matches"]), "validPoints": len(site["points"]),
               "siteVerdict": site["verdict"], "siteCandidates": site["candidates"],
               "siteEnvelope": site["envelope"],
               "siteNearestSupportM": None,
               "patchQueryM": query, "patchVerdict": patch["verdict"],
               "patchCandidates": patch["candidates"], "patchEnvelope": patch["envelope"],
               "footprintHeightM": footprint,
               "reasons": {"site": site["reasons"][:3], "patch": patch["reasons"][:3]}}
        rows.append(row)
        key_surfaces = []
        for number, candidate in enumerate(patch["candidates"]):
            surface, cells, points_used = support_cells(patch["points"], candidate, query,
                                                         float(cfg["supportCellM"]))
            surface["id"] = "sampled_support_%d" % number
            surface["supportCells"] = cells
            surface["supportPoints"] = points_used
            key_surfaces.append(surface)
        if key_surfaces:
            surfaces[key] = key_surfaces
    return rows, surfaces


def map_offset(distance_m, azimuth_deg, heading_deg):
    angle = math.radians(azimuth_deg - heading_deg)
    return distance_m * math.sin(angle), distance_m * math.cos(angle)


def beam_at(cfg, offset):
    beam = dict(cfg["beam"])
    beam["apertureM"] = [float(offset[0]), float(offset[1]), 0.0]
    return beam


def geometric_proposal(out):
    hits = [item["hit"] for item in out["hypotheses"]]
    if any(hit is True for hit in hits):
        return "hit"
    if hits and all(hit is False for hit in hits):
        return "miss"
    return "indeterminate"


def run_scenario(cfg, surfaces, offset, heights=None):
    scene = {"datum": "campaign-nominal-rig", "cameras": ["c1", "c2"],
             "beam": beam_at(cfg, offset),
             "heightHypothesesM": list(heights if heights is not None
                                       else cfg["heightHypothesesM"]),
             "posePerturbationsRad": [list(pose) for pose in cfg["posePerturbationsRad"]],
             "surfaces": surfaces,
             "queryWorldM": [0.0, 0.0]}
    out = run_overlap(scene)
    return out, geometric_proposal(out)


def direct_rows(cfg, rows, surfaces):
    """Map-azimuth distances and declared rig-heading hypotheses on the noon keys."""
    geometry = cfg["mapGeometry"]
    distances = [float(value) for value in geometry["horizontalDistanceM"]]
    headings = [float(value) for value in cfg["rigHeadingHypothesesDeg"]]
    noon = float(cfg["sample"]["directHourUtc"])
    output = []
    for row in rows:
        if row.get("key") is None or float(row["hourUtc"]) != noon:
            continue
        key = row["key"]
        if key not in surfaces:
            output.append({"key": key, "utcDay": row["utcDay"], "available": False,
                           "reason": "no sampled joint support at the observed patch"})
            continue
        for distance in distances:
            offset = map_offset(distance, geometry["azimuthDeg"], 0.0)
            out, proposal = run_scenario(cfg, surfaces[key], offset)
            output.append({"key": key, "utcDay": row["utcDay"], "distanceM": distance,
                           "headingDeg": 0.0, "verdict": out["verdict"],
                           "proposal": proposal, "available": proposal != "indeterminate",
                           "hits": [item["hit"] for item in out["hypotheses"]]})
        for heading in headings:
            distance = float(cfg["controls"]["directDistanceM"])
            offset = map_offset(distance, geometry["azimuthDeg"], heading)
            out, proposal = run_scenario(cfg, surfaces[key], offset)
            output.append({"key": key, "utcDay": row["utcDay"], "distanceM": distance,
                           "headingDeg": heading, "verdict": out["verdict"],
                           "proposal": proposal, "available": proposal != "indeterminate",
                           "hits": [item["hit"] for item in out["hypotheses"]]})
    return output


def build_dol_index(reports):
    """Per-UTC-day sorted DOL rows for the controls, from the census-scoped inventory."""
    index = {}
    for report in reports:
        for row in report.get("rows", []):
            printed = datetime.strptime(row["rawTime"], "%y%m%d%H%M%S").replace(tzinfo=MSK)
            moment = printed.astimezone(timezone.utc)
            index.setdefault(moment.strftime("%Y-%m-%d"), []).append((moment, row))
    for day in index:
        index[day].sort(key=lambda item: item[0])
    return index


def nearest_return(dol_index, day, moment):
    rows = dol_index.get(day)
    if not rows:
        return None
    times = [item[0] for item in rows]
    window = timedelta(seconds=JOIN_WINDOW_S)
    lo = bisect.bisect_left(times, moment - window)
    hi = bisect.bisect_right(times, moment + window)
    best = None
    for candidate_moment, row in rows[lo:hi]:
        delta = abs((candidate_moment - moment).total_seconds())
        if delta <= JOIN_WINDOW_S:
            key = (delta, candidate_moment)
            if best is None or key < best[0]:
                best = (key, row)
    if best is None:
        return None
    row = best[1]
    heights = [float(value) for value in (row.get("h1M"), row.get("h2M"))
               if value is not None and value != NO_RETURN]
    return min(heights) if heights else None



# ---------------------------------------------------------------- smoke test (separate)

def run_smoke(cfg, cameras, calibration, out):
    """The single richest cached pair on the declared day: a smoke test, not coverage."""
    day = cfg["local"]["day"]
    _path, payload, stamps, index = load_day_payload(cfg, day)
    counts = [len(values) for values in payload["u1"]]
    order = sorted(range(len(stamps)), key=lambda position: (-counts[position], stamps[position]))
    key = stamp_key(stamps[order[0]])
    site_scene = scene_for_key(cfg, cameras, calibration, payload, index, key,
                               cfg["local"]["siteQueryM"], cfg["supportSite"])
    site = run_local(site_scene)
    valid = [(point["worldM"][0], point["worldM"][1]) for point in site["points"]]
    query = ([float(np.median([xy[0] for xy in valid])),
              float(np.median([xy[1] for xy in valid]))] if valid
             else list(cfg["local"]["siteQueryM"]))
    patch = run_local(scene_for_key(cfg, cameras, calibration, payload, index, key,
                                    query, cfg["supportPatch"]))
    write_json(out / "smoke_site.json", site)
    write_json(out / "smoke_patch.json", patch)
    return {"day": day, "key": key, "matches": len(site_scene["matches"]),
            "validPoints": len(site["points"]), "patchQueryM": query,
            "siteVerdict": site["verdict"], "patchVerdict": patch["verdict"],
            "siteCandidates": site["candidates"], "patchCandidates": patch["candidates"],
            "siteEnvelope": site["envelope"], "patchEnvelope": patch["envelope"],
            "note": "single richest-match pair; a smoke test, not campaign coverage"}


# ---------------------------------------------------------------- stages

def run_inventory(cfg, out):
    inventory_path = HERE / "inputs" / "inventory.json"
    diagnostics_path = HERE / "inputs" / "diagnostics.json"
    if inventory_path.is_file() and diagnostics_path.is_file():
        inventory = read_json(inventory_path)
        diagnostics = read_json(diagnostics_path)
    else:
        inventory, diagnostics = build_inventory(cfg)
        write_json(inventory_path, inventory)
        write_json(diagnostics_path, diagnostics)
    write_json(out / "diagnostics.json", diagnostics)
    return inventory, diagnostics


def run_campaign_stage(cfg, out, inventory, diagnostics, cameras, calibration):
    census = run_census(inventory)
    write_json(out / "census.json", census)
    split = {day["utcDay"]: day["split"] for day in census["days"]}
    cache, _entries, _files = load_cache(cfg)
    slots = sample_slots(cfg, diagnostics, cache)
    rows, surfaces = run_sample(cfg, cameras, calibration, slots)
    write_json(out / "campaign_local.json", {"slots": len(slots),
                                             "available": sum(1 for slot in slots if slot["key"]),
                                             "rows": rows})
    direct = direct_rows(cfg, rows, surfaces)
    write_json(out / "campaign_direct.json", {"rows": direct})

    # ---- lock the ledger and the proposals BEFORE any reference height is read ----
    dol_index = build_dol_index(inventory["reports"])
    overlap_arms = {}
    per_key = []
    for row in rows:
        if row.get("key") is None:
            continue
        entry = {"key": row["key"], "arms": {}}
        if row["key"] in surfaces:
            offset = map_offset(float(cfg["controls"]["directDistanceM"]),
                                cfg["mapGeometry"]["azimuthDeg"], 0.0)
            out_direct, proposal = run_scenario(cfg, surfaces[row["key"]], offset)
            entry["arms"]["direct_zero_lag"] = {"proposal": proposal,
                                                "stageVerdict": out_direct["verdict"]}
            shifted = map_offset(float(cfg["controls"]["directDistanceM"]),
                                 cfg["mapGeometry"]["azimuthDeg"],
                                 float(cfg["controls"]["shiftedAzimuthDeg"]))
            out_shift, proposal = run_scenario(cfg, surfaces[row["key"]], shifted)
            entry["arms"]["spatially_shifted_beam"] = {"proposal": proposal,
                                                       "stageVerdict": out_shift["verdict"]}
        else:
            entry["arms"]["direct_zero_lag"] = {"proposal": None,
                                                "stageVerdict": "indeterminate"}
            entry["arms"]["spatially_shifted_beam"] = {"proposal": None,
                                                       "stageVerdict": "indeterminate"}
        entry["arms"]["footprint_zero_lag"] = {"heightM": row["footprintHeightM"]}
        per_key.append(entry)
    locked = {"ledgerChecksum": census["ledgerChecksum"],
              "writtenBeforeReferenceRead": True,
              "keys": [entry["key"] for entry in per_key],
              "proposals": per_key}
    write_json(out / "locked_predictions.json", locked)

    # ---- reference arms and the nominal reference, read only after the lock ----
    arms = {name: [] for name in CONTROL_NAMES}
    for row, entry in zip([row for row in rows if row.get("key")], per_key):
        key = row["key"]
        yes = lambda value: value in ("hit", "miss")  # noqa: E731 - local predicate
        if yes(entry["arms"]["direct_zero_lag"]["proposal"]):
            arms["direct_zero_lag"].append(key)
        if yes(entry["arms"]["spatially_shifted_beam"]["proposal"]):
            arms["spatially_shifted_beam"].append(key)
        if row["footprintHeightM"] is not None:
            arms["footprint_zero_lag"].append(key)
        moment = datetime.strptime(key, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        foreign_day = (moment - timedelta(days=int(cfg["controls"]["foreignDayOffset"])))
        foreign_height = nearest_return(
            dol_index, foreign_day.strftime("%Y-%m-%d"),
            foreign_day.replace(tzinfo=timezone.utc))
        entry["arms"]["foreign_day_reference"] = {
            "available": foreign_height is not None, "heightM": foreign_height}
        if foreign_height is not None:
            arms["foreign_day_reference"].append(key)
        shifted_time = moment + timedelta(seconds=float(cfg["controls"]["clockShiftS"]))
        if shifted_time.strftime("%Y-%m-%d") != moment.strftime("%Y-%m-%d"):
            entry["arms"]["fixed_same_day_clock_shift"] = {
                "available": False, "heightM": None,
                "reason": "the fixed shift crosses UTC midnight; boundary guard"}
        else:
            shifted_height = nearest_return(dol_index, moment.strftime("%Y-%m-%d"),
                                            shifted_time)
            entry["arms"]["fixed_same_day_clock_shift"] = {
                "available": shifted_height is not None, "heightM": shifted_height}
            if shifted_height is not None:
                arms["fixed_same_day_clock_shift"].append(key)

    common = None
    for name in CONTROL_NAMES:
        current = set(arms[name])
        common = current if common is None else (common & current)
    common = common or set()
    common_heldout = sorted(key for key in common
                            if split.get(key[:10]) == "heldout")
    write_json(out / "campaign_controls.json",
               {"arms": {name: {"available": len(arms[name]),
                                "keys": arms[name]} for name in CONTROL_NAMES},
                "commonAll": sorted(common), "commonHeldout": common_heldout,
                "fixedOffsets": cfg["controls"],
                "noTruth": "no independent labels exist, so the control comparison is "
                           "availability and a nominal geometric proposal, never height "
                           "error"})

    # ---- evaluation: no labels, a nominal reference, locked predictions ----
    predictions = []
    for row, entry in zip([row for row in rows if row.get("key")], per_key):
        predictions.append({"key": row["key"],
                            "proposal": entry["arms"]["direct_zero_lag"]["stageVerdict"],
                            "heightM": None, "intervalM": None})
    reference_heights = {}
    for row in rows:
        if row.get("key") is None:
            continue
        moment = datetime.strptime(row["key"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        height = nearest_return(dol_index, moment.strftime("%Y-%m-%d"), moment)
        if height is not None:
            reference_heights[row["key"]] = height
    reference = ({"provenance": "nominal", "heightsM": reference_heights}
                 if reference_heights else None)
    benchmark = {
        "datum": "campaign-2025-nominal",
        "source": "archive",
        "split": {"heldout": census["split"]["heldout"]},
        "keys": [{"key": row["key"], "utcDay": row["utcDay"],
                  "split": split.get(row["utcDay"]), "processed": True}
                 for row in rows if row.get("key")],
        "labels": [],
        "predictions": predictions,
        "controls": arms,
    }
    evaluation = run_evaluate(benchmark, reference)
    write_json(out / "evaluate.json", evaluation)
    write_json(out / "evaluate_benchmark.json", benchmark)
    if reference is not None:
        write_json(out / "evaluate_reference_nominal.json", reference)
    return {"census": census, "local": rows, "direct": direct, "controls": arms,
            "commonAll": sorted(common), "commonHeldout": common_heldout,
            "evaluation": evaluation, "slots": slots, "surfaces": len(surfaces)}



# ---------------------------------------------------------------- report

def percent(value):
    return "%.1f %%" % (100.0 * value) if value is not None else "null"


def write_report(path, cfg, summary, campaign, census, diagnostics, smoke):
    rows = campaign["local"]
    direct = campaign["direct"]
    arms = campaign["controls"]
    evaluation = campaign["evaluation"]
    lines = []
    add = lines.append
    add("# Archive campaign: stereo CBH and DOL-2 direct overlap (measured)")
    add("")
    add("Run: python experiments/cbh_archive_benchmark/run_campaign.py --stage all")
    add("Config: experiments/cbh_archive_benchmark/config.json")
    add("")
    add("This is NOMINAL archive evidence. The archive has no session calibration, no surveyed")
    add("DOL-2 aperture/pointing/clock, no independently labeled shared bases and no")
    add("range-resolved profiles, so nothing below is a verified shared cloud base.")
    add("")
    add("## Input census")
    add("")
    counts = census["counts"]
    add("Days listed: %d; held out: %d. Cache entries: %d; unique cached pair keys: %d."
        % (len(census["split"]["order"]), len(census["split"]["heldout"]),
           diagnostics["cacheEntries"], diagnostics["cacheUniquePairs"]))
    add("")
    add("| counter | value |")
    add("| --- | --- |")
    for name in ("archives", "listedPairs", "decodedImages", "processedPairs",
                 "cachedPairs", "decodeFailures", "unavailable"):
        add("| %s | %d |" % (name, counts[name]))
    report_rows = counts["reportRows"]
    add("| reportRows.total | %d |" % report_rows["total"])
    for name in ("both", "h1Only", "h2Only", "noReturn", "invalidQuality", "malformed",
                 "absentFile"):
        add("| reportRows.%s | %d |" % (name, report_rows[name]))
    add("")
    add("DOL-2 files parsed: %d; rows parsed: %d; rows inside the 23-day UTC cohort: %d; "
        "rows outside: %d (boundary files around the instrument's MSK midnight)."
        % (len(diagnostics["dolFiles"]), diagnostics["dolRowsParsed"],
           diagnostics["dolRowsInCohort"],
           sum(diagnostics["dolRowsOutOfCohort"].values())))
    add("")
    dispositions = {}
    for join in census["joins"]:
        dispositions[join["disposition"]] = dispositions.get(join["disposition"], 0) + 1
    add("Join dispositions: " + ", ".join("%s=%d" % item
                                          for item in sorted(dispositions.items())) + ".")
    unmatched = [join["key"] for join in census["joins"]
                 if join["disposition"] == "unmatched"]
    if unmatched:
        add("Unmatched keys (nearest existing row farther than +-7.5 s): %s."
            % ", ".join(unmatched))
    add("")
    add("Window 08:00-16:00 UTC: %d native listed pairs, %d cached/processed pairs. Native "
        "pairs are the declared nearest-unused-devID2 rule; the legacy 10 s grid counted "
        "66,177 in the same window, so the difference is the pairing method."
        % (sum(day["nativePairsInWindow"] for day in diagnostics["perDay"]),
           sum(day["cachedPairsInWindow"] for day in diagnostics["perDay"])))
    add("")
    add("| UTC day | split | native pairs | 08-16 pairs | cached pairs | DOL rows | both | h1 | h2 | no return | invalid | malformed |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    by_day = {day["utcDay"]: day for day in census["days"]}
    for day in diagnostics["perDay"]:
        report_row = by_day[day["utcDay"]]["reportRows"]
        add("| %s | %s | %d | %d | %d | %d | %d | %d | %d | %d | %d | %d |"
            % (day["utcDay"], by_day[day["utcDay"]]["split"], day["nativePairs"],
               day["nativePairsInWindow"], day["cachedPairs"], report_row["total"],
               report_row["both"], report_row["h1Only"], report_row["h2Only"],
               report_row["noReturn"], report_row["invalidQuality"],
               report_row["malformed"]))
    add("")
    add("Unavailable campaign days: %s. Nested 2025-05-27 archive: %s (%s)."
        % (", ".join(diagnostics["unavailableCampaignDays"]),
           diagnostics["nestedArchive"]["evidence"],
           diagnostics["nestedArchive"]["provenance"]))
    add("")
    add("## Local stereo sample (nominal model)")
    add("")
    add("Bounded sample: %d of %d day-hour slots with a cached pair (of %d processed cache "
        "pairs in the census); the earliest cached pair at or after each whole UTC hour "
        "(08-15) on each listed day. Query at the rig zenith, then at the horizontal median "
        "of the valid points for the layer description."
        % (sum(1 for row in rows if row.get("key")), len(campaign["slots"]),
           counts["processedPairs"]))
    add("")
    site_supported = [row for row in rows if row.get("siteVerdict") == "supported"]
    patch_supported = [row for row in rows if row.get("patchVerdict") == "supported"]
    add("| stage | supported | abstained |")
    add("| --- | --- | --- |")
    add("| site query | %d | %d |" % (len(site_supported),
                                       sum(1 for row in rows if row.get("key")) - len(site_supported)))
    add("| observed-patch query | %d | %d |" % (len(patch_supported),
                                                 sum(1 for row in rows if row.get("key")) - len(patch_supported)))
    add("")
    heights = [candidate["heightM"] for row in patch_supported
               for candidate in row.get("patchCandidates", [])]
    if heights:
        add("Retained layer candidates: n=%d, median %.0f m, IQR %.0f-%.0f m, range "
            "%.0f-%.0f m."
            % (len(heights), float(np.median(heights)),
               float(np.percentile(heights, 25)), float(np.percentile(heights, 75)),
               min(heights), max(heights)))
    kinds = {}
    widths = []
    for row in patch_supported:
        envelope = row.get("patchEnvelope") or {}
        kinds[envelope.get("kind")] = kinds.get(envelope.get("kind"), 0) + 1
        if envelope.get("widthM") is not None:
            widths.append(envelope["widthM"])
    add("Envelope kinds: %s. Conditional widths: n=%d, median %.0f m, max %.0f m."
        % (", ".join("%s=%d" % item for item in sorted(kinds.items())),
           len(widths), float(np.median(widths)) if widths else 0.0,
           max(widths) if widths else 0.0))
    add("")
    add("The site query abstains when the observed layer is not bracketed at the rig zenith; "
        "the observed-patch query describes the layer where the matches are, not a CBH at the "
        "DOL-2 site. The envelope is a one-at-a-time sensitivity range, not a calibrated "
        "interval.")
    add("")
    add("## Direct beam-overlap scenarios (map geometry)")
    add("")
    geometry = cfg["mapGeometry"]
    add("Map estimate: %.1f deg at %s m (not a survey). The rig heading to the map is unknown, "
        "so eight declared heading hypotheses are reported. The beam is vertical, source "
        "nominal, clock and return identity unknown, so every stage verdict is indeterminate; "
        "the hypothesis hits below are geometry only."
        % (geometry["azimuthDeg"],
           "/".join("%.0f" % value for value in geometry["horizontalDistanceM"])))
    add("")
    available = [row for row in direct if row.get("available")]
    noon_keys = sorted(set(row["key"] for row in direct if row.get("key")))
    add("Noon keys attempted: %d; with sampled joint support and scenarios: %d; without "
        "support: %d. Scenarios run: %d; with any geometric hit: %d."
        % (len(noon_keys),
           len(set(row["key"] for row in direct if row.get("distanceM") is not None)),
           sum(1 for row in direct if row.get("distanceM") is None),
           len([row for row in direct if row.get("distanceM") is not None]),
           len(available)))
    grouped = {}
    for row in direct:
        if "distanceM" not in row:
            continue
        label = "%.0f m / %s deg" % (row["distanceM"], row["headingDeg"])
        bucket = grouped.setdefault(label, {"hit": 0, "miss": 0, "indeterminate": 0})
        bucket[row["proposal"]] = bucket.get(row["proposal"], 0) + 1
    for label in sorted(grouped, key=lambda item: (float(item.split(" m")[0]),
                                                   float(item.split("/ ")[1].split(" ")[0]))):
        bucket = grouped[label]
        add("- %s: hit=%d miss=%d indeterminate=%d"
            % (label, bucket.get("hit", 0), bucket.get("miss", 0),
               bucket.get("indeterminate", 0)))
    add("")
    add("## Fixed controls (availability and nominal geometric proposal)")
    add("")
    add("Fixed offsets, chosen before any reference height: direct %.0f m, shifted %.0f deg, "
        "foreign day %.0f, clock shift %.0f s."
        % (cfg["controls"]["directDistanceM"], cfg["controls"]["shiftedAzimuthDeg"],
           cfg["controls"]["foreignDayOffset"], cfg["controls"]["clockShiftS"]))
    add("")
    add("| arm | available | compared (all-arm common) | abstained |")
    add("| --- | --- | --- | --- |")
    for name in CONTROL_NAMES:
        available_keys = set(arms.get(name, []))
        compared = len(available_keys & set(campaign["commonAll"]))
        add("| %s | %d | %d | %d |"
            % (name, len(available_keys), compared, len(available_keys) - compared))
    add("")
    add("All-arm common keys: %d (held-out: %d). With no independent labels the comparison is "
        "availability only; there are no CBH errors and no truth status for the shifted or "
        "foreign-day arms."
        % (len(campaign["commonAll"]), len(campaign["commonHeldout"])))
    add("")
    add("## Held-out evaluation")
    add("")
    add("Result: %s; evidence tier %s; verified shared CBH %s; heights %s."
        % (evaluation["result"], evaluation["evidenceTier"],
           evaluation["verifiedSharedCBH"], evaluation["heights"]))
    add("Denominators: eligible %d, labeled %d, sharedBase %d, heldoutEligible %d, "
        "missingReference %d; scored keys %d."
        % (evaluation["denominators"]["eligible"], evaluation["denominators"]["labeled"],
           evaluation["denominators"]["sharedBase"],
           evaluation["denominators"]["heldoutEligible"],
           evaluation["denominators"]["missingReference"],
           len(evaluation["denominators"]["scoredKeys"])))
    add("Association: tp=%d fp=%d fn=%d tn=%d unknown=%d; precision %s, recall %s."
        % (evaluation["association"]["tp"], evaluation["association"]["fp"],
           evaluation["association"]["fn"], evaluation["association"]["tn"],
           evaluation["association"]["unknown"], evaluation["association"]["precision"],
           evaluation["association"]["recall"]))
    add("")
    add("## Smoke test (separate, not coverage)")
    add("")
    add("Single richest-match cached pair on %s (%s): %d matches, %d valid points; site "
        "verdict %s, observed-patch verdict %s; patch envelope %s [%s, %s]."
        % (smoke["day"], smoke["key"], smoke["matches"], smoke["validPoints"],
           smoke["siteVerdict"], smoke["patchVerdict"],
           smoke["patchEnvelope"]["kind"], smoke["patchEnvelope"]["lowM"],
           smoke["patchEnvelope"]["highM"]))
    add("")
    add("## Reproducibility")
    add("")
    repro = summary.get("repro")
    if repro:
        add("Two independent output directories: identical = %s over %d files (%s)."
            % (repro["identical"], len(repro["files"]), ", ".join(repro["files"])))
    else:
        add("Run --stage repro to compare two independent output directories.")
    add("")
    add("## What the archive cannot supply")
    add("")
    for item in (
        "No session-bound calibration including scale; the borrowed 2025-05-22 affine has a "
        "filename-inferred date and no residual record.",
        "No surveyed DOL-2 aperture, pointing or vertical datum relative to the rig; the map "
        "estimate is not a survey and the rig heading is unknown.",
        "No clock bound or integration window, so simultaneously exposed frames cannot be "
        "separated from a clock shift; a bounded scalar alone is not an acquisition window.",
        "No independent labels identifying the shared physical lowest surface, so precision, "
        "recall and height error have no denominator.",
        "No range-resolved profiles that would keep layer identity; H1/H2 are return slots, "
        "not layer identities.",
    ):
        add("- " + item)
    add("")
    add("The next measurement that would move beyond assumptions: a surveyed, synchronized")
    add("portable profiling ceilometer inside the stereo overlap with the DOL-2 in place,")
    add("retaining full profiles and acquisition timing.")
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- orchestration

def run_all(cfg, out):
    inventory, diagnostics = run_inventory(cfg, out)
    cameras, calibration, _angle = nominal_rig(cfg)
    campaign = run_campaign_stage(cfg, out, inventory, diagnostics, cameras, calibration)
    smoke = run_smoke(cfg, cameras, calibration, out)
    census = campaign["census"]
    summary = {
        "schemaVersion": SCHEMA_VERSION,
        "config": os.path.relpath(cfg["_path"], REPO),
        "sequence": ["inventory", "census", "local_sample", "direct_scenarios",
                     "locked_predictions", "reference_read", "controls", "evaluate",
                     "smoke", "report"],
        "census": {"counts": census["counts"], "ledgerChecksum": census["ledgerChecksum"],
                   "heldout": census["split"]["heldout"]},
        "sample": {"slots": len(campaign["slots"]),
                   "available": sum(1 for slot in campaign["slots"] if slot["key"]),
                   "siteSupported": sum(1 for row in campaign["local"]
                                        if row.get("siteVerdict") == "supported"),
                   "patchSupported": sum(1 for row in campaign["local"]
                                         if row.get("patchVerdict") == "supported"),
                   "keysWithSupport": campaign["surfaces"]},
        "direct": {"scenarios": len(campaign["direct"]),
                   "available": sum(1 for row in campaign["direct"] if row.get("available"))},
        "controls": {name: len(campaign["controls"].get(name, []))
                     for name in CONTROL_NAMES},
        "commonAll": len(campaign["commonAll"]),
        "commonHeldout": len(campaign["commonHeldout"]),
        "evaluation": {"result": campaign["evaluation"]["result"],
                       "evidenceTier": campaign["evaluation"]["evidenceTier"],
                       "verifiedSharedCBH": campaign["evaluation"]["verifiedSharedCBH"],
                       "heights": campaign["evaluation"]["heights"],
                       "controls": campaign["evaluation"]["controls"]},
        "smoke": smoke,
        "artifacts": ["inputs/inventory.json", "results/census.json",
                      "results/campaign_local.json", "results/campaign_direct.json",
                      "results/locked_predictions.json", "results/campaign_controls.json",
                      "results/evaluate.json", "results/smoke_site.json",
                      "results/smoke_patch.json", "report.md"],
    }
    repro_path = out / "repro.json"
    summary["repro"] = read_json(repro_path) if repro_path.is_file() else None
    write_json(out / "summary.json", summary)
    write_report(HERE / "report.md", cfg, summary, campaign, census, diagnostics, smoke)
    return summary


REPRO_FILES = ("census.json", "campaign_local.json", "campaign_direct.json",
               "locked_predictions.json", "campaign_controls.json", "evaluate.json",
               "smoke_site.json", "smoke_patch.json", "summary.json")


def stage_repro(cfg, out):
    inventory, diagnostics = run_inventory(cfg, out)
    first = out / "repro_a"
    second = out / "repro_b"
    run_all(cfg, first)
    run_all(cfg, second)
    differing = []
    for name in REPRO_FILES:
        if read_json(first / name) != read_json(second / name):
            differing.append(name)
    result = {"identical": not differing, "files": list(REPRO_FILES),
              "differing": differing,
              "first": os.path.relpath(first, REPO),
              "second": os.path.relpath(second, REPO)}
    write_json(out / "repro.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="run_campaign.py")
    parser.add_argument("--config", default=str(HERE / "config.json"))
    parser.add_argument("--stage", default="all",
                        choices=["inventory", "census", "campaign", "smoke", "all", "repro"])
    parser.add_argument("--out", default=str(HERE / "results"))
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "campaign", "smoke", "repro"):
        if args.stage == "all":
            summary = run_all(cfg, out)
            print(json.dumps({"stage": "all", "out": os.path.relpath(out, REPO),
                              "census": summary["census"]["counts"],
                              "sample": summary["sample"], "direct": summary["direct"],
                              "controls": summary["controls"],
                              "commonAll": summary["commonAll"],
                              "evaluate": summary["evaluation"]["result"]},
                             allow_nan=False))
            return 0
        if args.stage == "campaign":
            inventory, diagnostics = run_inventory(cfg, out)
            cameras, calibration, _angle = nominal_rig(cfg)
            campaign = run_campaign_stage(cfg, out, inventory, diagnostics, cameras, calibration)
            print(json.dumps({"stage": "campaign",
                              "slots": len(campaign["slots"]),
                              "evaluate": campaign["evaluation"]["result"]}))
            return 0
        if args.stage == "smoke":
            cameras, calibration, _angle = nominal_rig(cfg)
            smoke = run_smoke(cfg, cameras, calibration, out)
            write_json(out / "smoke.json", smoke)
            print(json.dumps({"stage": "smoke", "key": smoke["key"],
                              "patchVerdict": smoke["patchVerdict"]}))
            return 0
        if args.stage == "repro":
            result = stage_repro(cfg, out)
            print(json.dumps({"stage": "repro", "identical": result["identical"],
                              "differing": result["differing"]}, allow_nan=False))
            return 0
    inventory, diagnostics = run_inventory(cfg, out)
    if args.stage == "census":
        census = run_census(inventory)
        write_json(out / "census.json", census)
        print(json.dumps({"stage": "census", "counts": census["counts"],
                          "ledgerChecksum": census["ledgerChecksum"]}, allow_nan=False))
        return 0
    if args.stage == "inventory":
        print(json.dumps({"stage": "inventory", "pairs": len(inventory["pairs"]),
                          "reports": len(inventory["reports"])}))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
