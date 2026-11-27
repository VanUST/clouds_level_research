#!/usr/bin/env python3
"""Build the CONTRACT.md v2 fixtures and the public oracle digest.

Schema v2 only. The oracle values are constructed or derived from the frozen
protocol; nothing is read from the product. Run:
    python docs/cases/cbh-acceptance/v2/build_fixtures.py
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures"


def canon(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def digest(value):
    return "sha256:" + hashlib.sha256(canon(value).encode("utf-8")).hexdigest()


def relock(bench):
    bench = json.loads(json.dumps(bench))
    bench.pop("lockChecksum", None)
    bench["lockChecksum"] = digest(bench)
    return bench


def write(name, obj):
    (FIX / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def row(raw, h1, h2, quality="ok", l=250, q=1):
    return {"rawTime": raw, "h1M": h1, "h2M": h2, "quality": quality, "lM": l, "q": q}


def day_entries(days, pairs):
    """Duplicate day entries carry disjoint native keys; they collapse to one day."""
    entries, first = [], {}
    for d in days:
        keys = [p["key"] for p in pairs if p["key"].startswith(d)]
        cache = [p["key"] for p in pairs if p["cached"] and p["key"].startswith(d)]
        if d in first:
            prev = entries[first[d]]["listedPairs"]
            half = len(prev) // 2
            entries[first[d]]["listedPairs"] = prev[:half]
            entries[first[d]]["cache"] = entries[first[d]]["cache"][:half]
            keys = prev[half:]
            cache = cache[half:]
        else:
            first[d] = len(entries)
        entries.append({"utcDay": d, "archives": ["a-" + d],
                        "listedPairs": keys, "cache": cache})
    return entries


def census_fixture():
    days = ["2025-06-02", "2025-06-01", "2025-06-03", "2025-06-06",
            "2025-06-04", "2025-06-05", "2025-06-01"]  # duplicate day must dedupe
    decoded = []
    pairs = []
    for day in ("2025-06-01", "2025-06-02", "2025-06-03"):
        for i, t in enumerate(("06:00:00", "06:00:19", "06:00:20",
                               "06:00:30", "06:00:07.500", "06:00:08")):
            key = "%sT%sZ" % (day, t)
            pairs.append({"key": key, "devID1": "d1-" + key, "devID2": "d2-" + key,
                          "decoded": True, "cached": True})
            decoded += [{"utcDay": day, "camera": "d1", "imageId": "d1-" + key},
                        {"utcDay": day, "camera": "d2", "imageId": "d2-" + key}]
    cross = "2025-06-03T00:00:00Z"
    pairs.append({"key": cross, "devID1": "d1-" + cross, "devID2": "d2-" + cross,
                  "decoded": True, "cached": True})
    decoded += [{"utcDay": "2025-06-03", "camera": "d1", "imageId": "d1-" + cross},
                {"utcDay": "2025-06-03", "camera": "d2", "imageId": "d2-" + cross}]
    cache_only = "2025-06-05T06:00:00Z"
    pairs.append({"key": cache_only, "devID1": "d1-" + cache_only,
                  "devID2": "d2-" + cache_only, "decoded": False, "cached": True})
    reports = [
        {"file": "dol-2025-06-01.csv", "rows": [
            row("2025-06-01 09:00:00", 1200, 9999),
            row("2025-06-01 09:00:00", 1300, 1250),
            row("2025-06-01 09:00:20", 9999, 1100),
            row("2025-06-01 09:00:40", 1400, 9999, quality="invalid", l=9999, q=9),
            row("2025-06-01T06:00:00Z", 1500, 1500),
            row("not-a-time", 1000, 1000),
            row("2025-06-01 09:10:00", 9999, 9999, l=9999, q=9),
            row("2025-06-01 09:11:00", None, 1750, l=0, q=0),
            row("2025-06-01 09:02:00", 1050, 1040),
            row("2025-06-01 09:02:10", 1100, 1090),
            row("2025-06-01 09:05:00", 1200, 1190),
            row("2025-06-01 09:00:07.5", 1250, 1240),
            row("2025-06-01T09:00:00Z", 1450, 1440),
            row("2025-06-01 09:03:00", 9999, 9999, l=3, q=2),
            row("2025-06-01 09:03:02", 1200, 1190, l=4, q=1),
        ]},
        {"file": "dol-2025-06-02.csv", "rows": [
            row("2025-06-02 00:00:02", 1300, 1290),
        ]},
        {"file": "dol-2025-06-03.csv", "rows": [
            row("2025-06-03 00:00:00", 1400, 1390),
            row("2025-06-03 02:59:58", 1350, 1340),
            row("2025-06-03 02:59:58", 1351, 1341),
        ]},
        {"file": "dol-2025-06-04.csv", "missing": True},
        {"file": "dol-2025-06-05.csv", "rows": [
            # two rows normalize to the same UTC instant with different content
            row("2025-06-05 03:00:00", 1500, 1500),
            row("2025-06-05T00:00:00Z", 1700, 1700),
        ]},
    ]
    split_order = sorted(days)
    held = [d for i, d in enumerate(split_order) if (i + 1) % 3 == 0]
    ledger = {"split": {"order": split_order, "heldout": held},
              "keys": [{"key": p["key"], "utcDay": p["key"][:10],
                        "disposition": "target"}
                       for p in pairs if p["decoded"]],
              "exclusions": []}
    inv = {"schemaVersion": 2, "datum": "fixture-local", "heightUnit": "m",
           "days": day_entries(days, pairs),
           "pairs": pairs, "decodedImages": decoded, "reports": reports,
           "assumptions": [{"name": "dol2_printed_zone", "value": "UTC+03:00",
                            "provenance": "protocol"}],
           "ledger": ledger, "ledgerChecksum": digest(ledger)}
    bad = json.loads(json.dumps(inv))
    bad["decodedImages"].append(dict(decoded[0]))  # duplicate identity
    return inv, bad, ledger


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def matvec(a, v):
    return [sum(a[i][k] * v[k] for k in range(3)) for i in range(3)]


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return [[1, 0, 0], [0, c, -s], [0, s, c]]


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, 0, s], [0, 1, 0], [-s, 0, c]]


def project(cam, world, origin):
    d = [world[i] - cam["apertureM"][i] for i in range(3)]
    x, y, z = matvec(cam["worldToCameraRotation"], d)
    norm = math.sqrt(x * x + y * y + z * z)
    theta = math.acos(max(-1.0, min(1.0, z / norm)))
    k1, k2, k3, k4 = cam["fisheyeCoeffs"]
    t2 = theta * theta
    td = theta * (1 + k1 * t2 + k2 * t2 ** 2 + k3 * t2 ** 3 + k4 * t2 ** 4)
    phi = math.atan2(y, x)
    fx, fy = cam["focalScalesPx"]
    cx, cy = cam["principalPointPx"]
    return [cx + fx * td * math.cos(phi) - origin[0],
            cy + fy * td * math.sin(phi) - origin[1]]


def local_camera(cid, x):
    return {"id": cid, "apertureM": [x, 0.0, 0.0],
            "worldToCameraRotation": matmul(rot_x(0.03), rot_y(-0.02)) if x < 0
            else matmul(rot_x(-0.025), rot_y(0.035)),
            "focalScalesPx": [654.0, 654.0], "principalPointPx": [960.0, 960.0],
            "fisheyeCoeffs": [-0.30, 0, 0, 0], "imageSizePx": [1920, 1920],
            "maskRadiusPx": 300.0}


LOCAL_ORIGIN = (694, 645)
LOCAL_C1 = local_camera("c1", -22.5)
LOCAL_C2 = local_camera("c2", 22.5)


def local_matches(points):
    out = []
    for i, point in enumerate(points):
        p1 = project(LOCAL_C1, point, LOCAL_ORIGIN)
        p2 = project(LOCAL_C2, point, LOCAL_ORIGIN)
        out.append({"id": "m%02d" % i, "camera1CropPx": p1, "camera2CropPx": p2})
    return out


def local_scene(matches, perturbations, query=(300.0, 200.0), extra=None):
    scene = {"schemaVersion": 2, "datum": "fixture-local",
             "frameTransform": {"version": "cbh.frame-transform/1",
                                "frames": ["f1.png", "f2.png"],
                                "matrix_direction": "camera1",
                                "matrix_2x3": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                                "crop_origin_px": list(LOCAL_ORIGIN),
                                "crop_size_px": [640, 640],
                                "mask_version": "cbh.mask/1"},
             "cameras": [LOCAL_C1, LOCAL_C2], "matches": matches,
             "queryWorldM": list(query),
             "support": {"maxRadiusM": 60.0, "minPoints": 3},
             "calibrationUncertainty": {"focalRelative": 0.01, "rotationRad": 0.001,
                                        "apertureM": 0.1},
             "perturbations": perturbations}
    if extra:
        scene.update(extra)
    return scene


def geometry():
    def cam(cid, x):
        return {"id": cid, "apertureM": [x, 0.0, 0.0],
                "worldToCameraRotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "focalScalesPx": [654.0, 654.0],
                "principalPointPx": [960.0, 960.0],
                "fisheyeCoeffs": [-0.30, 0, 0, 0], "imageSizePx": [1920, 1920],
                "maskRadiusPx": 300.0}
    return cam("c1", -22.5), cam("c2", 22.5)


def overlap_scene(patches, windows=True, hypothesis_ids=("h900", "h1000", "h1100")):
    c1, c2 = geometry()
    heights = (900.0, 1000.0, 1100.0)
    hyps = []
    for hid, h in zip(hypothesis_ids, heights):
        win = {"c1": [0.0, 1.0], "c2": [0.0, 1.0], "beam": [0.0, 1.0]} if windows else None
        hyps.append({"id": hid, "heightM": h, "apertureM": [0.0, 0.0, 0.0],
                     "direction": [0.10, 0.05, 1.0], "halfAngleRad": 0.0045,
                     "windowsS": win})
    return {"schemaVersion": 2, "datum": "fixture-local",
            "cameras": [c1, c2],
            "beam": {"id": "dol2", "apertureM": [0.0, 0.0, 0.0],
                     "direction": [0.10, 0.05, 1.0], "halfAngleRad": 0.0045,
                     "source": "surveyed", "returnIdentity": "resolved"},
            "hypotheses": hyps,
            "surfaces": [{"id": s["id"], "heightM": s["heightM"],
                          "patches": s["patches"]} for s in patches]}


def patch(pid, centre, radius, state, views):
    return {"id": pid, "centerWorldM": list(centre), "radiusM": radius,
            "state": state, "views": list(views)}


def with_camera_mask(scene, camera_id, radius):
    scene = json.loads(json.dumps(scene))
    for cam in scene["cameras"]:
        if cam["id"] == camera_id:
            cam["maskRadiusPx"] = radius
    return scene


def with_direction(scene, direction):
    scene = json.loads(json.dumps(scene))
    scene["beam"]["direction"] = list(direction)
    for h in scene["hypotheses"]:
        h["direction"] = list(direction)
    return scene


def with_windows(scene, windows):
    scene = json.loads(json.dumps(scene))
    for h, win in zip(scene["hypotheses"], windows):
        h["windowsS"] = win
    return scene


def overlap_fixtures():
    q = [100.0, 50.0, 1000.0]
    hit = overlap_scene([{"id": "cloud", "heightM": 1000.0,
                          "patches": [patch("p-hit", q, 150.0, "support", ["c1", "c2"])]}])
    partial = overlap_scene([
        {"id": "cloud", "heightM": 1000.0,
         "patches": [patch("p-edge", [140.0, 50.0, 1000.0], 60.0, "observed_empty", ["c1", "c2"]),
                     patch("p-support", [40.0, 50.0, 1000.0], 60.0, "support", ["c1", "c2"])]}])
    full_empty = overlap_scene([
        {"id": "cloud", "heightM": 1000.0,
         "patches": [patch("p-empty", q, 200.0, "observed_empty", ["c1", "c2"])]}])
    disjoint = overlap_scene([
        {"id": "cloud", "heightM": 1000.0,
         "patches": [patch("p-c1", q, 150.0, "support", ["c1"]),
                     patch("p-c2", [160.0, 50.0, 1000.0], 150.0, "support", ["c2"])]}])
    unknown_window = overlap_scene([{"id": "cloud", "heightM": 1000.0,
                                     "patches": [patch("p-hit", q, 150.0, "support",
                                                       ["c1", "c2"])]}],
                                   windows=False)
    tilted = with_direction(
        overlap_scene([{"id": "cloud", "heightM": 1000.0,
                        "patches": [patch("p-tilt", [500.0, 100.0, 1000.0], 200.0,
                                          "support", ["c1", "c2"])]}]),
        [0.5, 0.1, 1.0])
    mask_edge = with_camera_mask(hit, "c2", 1.0)
    mixed_window = with_windows(hit, [
        {"c1": [0.0, 1.0], "c2": [0.0, 1.0], "beam": [0.0, 1.0]},
        None,
        {"c1": [0.0, 1.0], "c2": [0.0, 1.0], "beam": [0.0, 1.0]},
    ])
    touching = with_windows(hit, [
        {"c1": [0.0, 1.0], "c2": [1.0, 2.0], "beam": [0.5, 1.5]}
        for _ in hit["hypotheses"]])
    common = with_windows(hit, [
        {"c1": [0.0, 2.0], "c2": [0.5, 1.5], "beam": [0.2, 1.8]}
        for _ in hit["hypotheses"]])
    return {"overlap_hit": hit, "overlap_partial_empty": partial,
            "overlap_full_empty": full_empty, "overlap_disjoint": disjoint,
            "overlap_unknown_window": unknown_window,
            "overlap_tilted_hit": tilted, "overlap_mask_edge": mask_edge,
            "overlap_mixed_window": mixed_window,
            "overlap_touching_window": touching,
            "overlap_common_window": common}


def benchmark_fixtures():
    keys = [
        {"key": "2025-06-03T06:00:00Z", "utcDay": "2025-06-03", "disposition": "target"},
        {"key": "2025-06-03T06:10:00Z", "utcDay": "2025-06-03", "disposition": "target"},
        {"key": "2025-06-03T06:20:00Z", "utcDay": "2025-06-03", "disposition": "target"},
        {"key": "2025-06-03T06:30:00Z", "utcDay": "2025-06-03", "disposition": "target"},
        {"key": "2025-06-03T06:40:00Z", "utcDay": "2025-06-03", "disposition": "target"},
        {"key": "2025-06-03T06:50:00Z", "utcDay": "2025-06-03", "disposition": "target"},
        {"key": "2025-06-03T07:00:00Z", "utcDay": "2025-06-03", "disposition": "target"},
        {"key": "2025-06-03T07:10:00Z", "utcDay": "2025-06-03", "disposition": "target"},
        {"key": "2025-06-03T07:20:00Z", "utcDay": "2025-06-03", "disposition": "target"},
    ]
    slot = {k["key"]: "2025-06-03T09:%02d:00.000Z" % (i * 10) for i, k in enumerate(keys)}
    ledger = {"split": {"order": ["2025-06-01", "2025-06-03"],
                        "heldout": ["2025-06-03"]},
              "keys": [dict(k, reportTimeUtc=slot[k["key"]]) for k in keys],
              "exclusions": []}

    def evidence(k, surface, lowest=False, excludes=False, ret="H1"):
        return {"source": "independent", "datum": "fixture-local",
                "reportTimeUtc": slot[k], "returnIdentity": ret,
                "surfaceId": surface, "rigRecord": "rig/1",
                "beamRecord": "beam/1", "timingRecord": "timing/1",
                "surfaceRecord": surface, "lowestSharedBase": lowest,
                "excludesSharedBase": excludes}

    labels = [
        {"key": keys[0]["key"], "label": "shared_base",
         "evidence": evidence(keys[0]["key"], "surf-low", lowest=True)},
        {"key": keys[1]["key"], "label": "shared_base",
         "evidence": evidence(keys[1]["key"], "surf-low", lowest=True)},
        {"key": keys[2]["key"], "label": "shared_base",
         "evidence": evidence(keys[2]["key"], "surf-low", lowest=True)},
        {"key": keys[3]["key"], "label": "not_shared",
         "evidence": evidence(keys[3]["key"], "surf-other", excludes=True)},
        {"key": keys[4]["key"], "label": "shared_base",
         "evidence": evidence(keys[4]["key"], "surf-low", lowest=True)},
        {"key": keys[7]["key"], "label": "not_shared",
         "evidence": evidence(keys[7]["key"], "surf-other", excludes=True)},
        {"key": keys[5]["key"], "label": "shared_base",
         "evidence": evidence(keys[5]["key"], "surf-low", lowest=True, ret="H2")},
    ]
    predictions = [
        {"key": keys[0]["key"], "proposal": "hit", "surfaceId": "surf-low",
         "heightM": 1000.0, "intervalM": [980, 1020]},
        {"key": keys[1]["key"], "proposal": "hit", "surfaceId": "surf-low",
         "heightM": 1100.0, "intervalM": [1080, 1120]},
        {"key": keys[2]["key"], "proposal": "hit", "surfaceId": "surf-low",
         "heightM": 900.0, "intervalM": [885, 915]},
        {"key": keys[3]["key"], "proposal": "hit", "surfaceId": "surf-other",
         "heightM": 1050.0, "intervalM": [1030, 1070]},
        {"key": keys[4]["key"], "proposal": "indeterminate", "surfaceId": None,
         "heightM": None, "intervalM": None},
        {"key": keys[5]["key"], "proposal": "hit", "surfaceId": "surf-low",
         "heightM": 1010.0, "intervalM": [990, 1030]},
        {"key": keys[6]["key"], "proposal": "miss", "surfaceId": None,
         "heightM": None, "intervalM": None},
        {"key": keys[8]["key"], "proposal": "indeterminate", "surfaceId": None,
         "heightM": None, "intervalM": None},
    ]
    controls = {}
    arm_keys = {"direct_zero_lag": (0, 1), "footprint_zero_lag": (0, 1, 2),
                "spatially_shifted_beam": (0, 1), "foreign_day_reference": (0,),
                "same_day_clock_shift": (0, 1)}
    definitions = {"direct_zero_lag": {"offsetS": 0},
                   "footprint_zero_lag": {"offsetS": 0},
                   "spatially_shifted_beam": {"shiftM": 50.0},
                   "foreign_day_reference": {"donorUtcDay": "2025-06-01"},
                   "same_day_clock_shift": {"offsetS": 2.0}}
    for arm, definition in definitions.items():
        controls[arm] = {"definition": definition,
                         "rows": [{"key": keys[i]["key"], "reportTimeUtc": slot[keys[i]["key"]],
                                   "proposal": "hit", "surfaceId": "surf-low",
                                   "heightM": 1000.0, "intervalM": [980, 1020],
                                   "reason": None} for i in arm_keys[arm]]}
    bench = {"schemaVersion": 2, "datum": "fixture-local", "source": "archive",
             "ledger": ledger, "ledgerChecksum": digest(ledger),
             "labels": labels, "predictions": predictions, "controls": controls}
    bench["lockChecksum"] = digest({k: v for k, v in bench.items() if k != "lockChecksum"})
    reference = {"datum": "fixture-local", "heightsM": {
        slot[keys[0]["key"]]: {"H1": 990.0, "H2": None},
        slot[keys[1]["key"]]: {"H1": 1110.0, "H2": None},
        slot[keys[2]["key"]]: {"H1": 905.0, "H2": None},
        slot[keys[5]["key"]]: {"H1": 1000.0, "H2": None},
    }}
    bad_checksum = json.loads(json.dumps(bench))
    bad_checksum["lockChecksum"] = "sha256:" + "0" * 64
    archive_inline = json.loads(json.dumps(bench))
    archive_inline["reference"] = reference
    archive_inline.pop("lockChecksum")
    archive_inline["lockChecksum"] = digest({k: v for k, v in archive_inline.items()
                                             if k != "lockChecksum"})
    duplicate = json.loads(json.dumps(bench))
    duplicate["labels"].append(dict(duplicate["labels"][0]))
    duplicate.pop("lockChecksum")
    duplicate["lockChecksum"] = digest({k: v for k, v in duplicate.items() if k != "lockChecksum"})
    misbound = json.loads(json.dumps(bench))
    for lab in misbound["labels"]:
        if lab["key"] == keys[2]["key"]:
            lab["evidence"]["reportTimeUtc"] = "2025-06-03T23:00:00.000Z"
    misbound = relock(misbound)
    nominal = json.loads(json.dumps(bench))
    for lab in nominal["labels"]:
        lab["evidence"]["source"] = "nominal"
    nominal = relock(nominal)
    synthetic = json.loads(json.dumps(bench))
    synthetic["source"] = "synthetic"
    synthetic.pop("lockChecksum")
    synthetic["lockChecksum"] = digest({k: v for k, v in synthetic.items() if k != "lockChecksum"})
    return {"benchmark": bench, "reference": reference,
            "benchmark_bad_checksum": bad_checksum,
            "benchmark_archive_inline_reference": archive_inline,
            "benchmark_duplicate_label": duplicate,
            "benchmark_misbound_label": misbound,
            "benchmark_nominal_evidence": nominal,
            "benchmark_synthetic": synthetic}


def grid(cx, cy, height, half, n):
    pts = []
    for ix in range(n):
        for iy in range(n):
            x = cx - half + 2 * half * ix / (n - 1)
            y = cy - half + 2 * half * iy / (n - 1)
            pts.append([x, y, height])
    return pts


COMPLETE = [{"id": "nominal", "focalRelative": 0.0, "rotationRad": 0.0,
             "apertureM": 0.0, "complete": True},
            {"id": "wide", "focalRelative": 0.02, "rotationRad": 0.002,
             "apertureM": 0.2, "complete": True}]
INCOMPLETE = [{"id": "nominal", "focalRelative": 0.0, "rotationRad": 0.0,
               "apertureM": 0.0, "complete": True},
              {"id": "pose_lost", "focalRelative": 0.0, "rotationRad": 0.05,
               "apertureM": 0.0, "complete": False}]


def local_fixtures():
    valid_pts = grid(300.0, 200.0, 1500.0, 16.0, 5)
    matches = local_matches(valid_pts)
    bad = [{"id": "m90", "camera1CropPx": [300.0, 300.0],
            "camera2CropPx": [10.0, 600.0]},
           {"id": "m91", "camera1CropPx": [310.0, 300.0],
            "camera2CropPx": [620.0, 10.0]}]
    complete = local_scene(matches + bad, COMPLETE,
                           extra={"rejectedMatchIds": ["m90", "m91"],
                                  "expectedHeightM": 1500.0, "tolM": 5.0})
    incomplete = local_scene(matches, INCOMPLETE,
                             extra={"expectedHeightM": 1500.0, "tolM": 5.0})
    layered = local_scene(local_matches(grid(0.0, 0.0, 900.0, 10.0, 3)
                                       + grid(0.0, 0.0, 1400.0, 25.0, 5)),
                          COMPLETE, query=(0.0, 0.0),
                          extra={"expectedLayersM": [900.0, 1400.0], "tolM": 20.0})
    ring_pts = []
    for i in range(24):
        angle = 2 * math.pi * i / 24
        ring_pts.append([45 * math.cos(angle), 45 * math.sin(angle), 1200.0])
    hole = local_scene(local_matches(ring_pts), COMPLETE, query=(0.0, 0.0),
                       extra={"expectedVerdict": "abstain"})
    return {"local_complete": complete, "local_incomplete": incomplete,
            "local_two_layers": layered, "local_hole": hole}


def main():
    FIX.mkdir(parents=True, exist_ok=True)
    inv, bad, ledger = census_fixture()
    write("census.json", inv)
    write("census_bad_duplicate.json", bad)
    for name, obj in local_fixtures().items():
        write(name + ".json", obj)
    for name, obj in overlap_fixtures().items():
        write(name + ".json", obj)
    for name, obj in benchmark_fixtures().items():
        write(name + ".json", obj)
    expected = {
        "census": {"listedPairs": 19, "decodedImages": 36, "cacheOnly": 1,
                   "conflictRows": 2, "checksumRule": "ledger canonical JSON"},
        "overlap": {"hit": "hit", "partial_empty": "indeterminate",
                    "full_empty": "miss", "disjoint": "indeterminate",
                    "unknown_window": {"geometric": "hit", "verdict": "indeterminate"}},
        "benchmark": {"tp": 4, "fp": 1, "fn": 1, "tn": 0, "unknown": 1,
                      "knownPositiveAbstention": 1, "negativeAbstentions": 1,
                      "missingPrediction": 1, "referenceMissing": 1,
                      "perDay": ["2025-06-03"], "inferenceUnit": "day"},
    }
    (HERE / "expected" / "oracle.json").write_text(json.dumps(expected, indent=2) + "\n")
    print("wrote %d v2 fixtures" % len(list(FIX.glob("*.json"))))


if __name__ == "__main__":
    main()
