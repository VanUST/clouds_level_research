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
from datetime import datetime, timedelta, timezone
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
            row("2025-06-03 09:00:00", 1500, 1490),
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


def _slot(t, state="valid"):
    return {"reportTimeUtc": t, "utcDay": t[:10], "state": state}


def benchmark_fixtures():
    # Frozen literal slot catalog (hand-computed, independent of keys/donors).
    # Schedules: direct = key+2 s; clock = key+10 s; foreign = previous UTC day,
    # same clock time as the key (+2 s slot).  Cross-midnight clock is refused.
    literal = [
        # standard held-out direct slots
        ("2025-06-03T06:00:02.000Z", "valid"), ("2025-06-03T06:10:02.000Z", "valid"),
        ("2025-06-03T06:20:02.000Z", "valid"), ("2025-06-03T06:30:02.000Z", "valid"),
        ("2025-06-03T06:39:58.000Z", "no_return"),
        ("2025-06-03T06:40:02.000Z", "valid"), ("2025-06-03T06:45:02.000Z", "valid"),
        ("2025-06-03T06:50:02.000Z", "valid"), ("2025-06-03T07:00:02.000Z", "valid"),
        ("2025-06-03T07:10:02.000Z", "valid"), ("2025-06-03T07:20:02.000Z", "valid"),
        ("2025-06-03T07:30:02.000Z", "valid"), ("2025-06-03T07:40:02.000Z", "malformed"),
        ("2025-06-03T23:59:56.000Z", "valid"),
        # clock query slots: key+10 s
        ("2025-06-03T06:00:10.000Z", "valid"), ("2025-06-03T06:10:10.000Z", "valid"),
        ("2025-06-03T06:20:10.000Z", "valid"), ("2025-06-03T06:30:10.000Z", "valid"),
        ("2025-06-03T06:40:07.000Z", "valid"), ("2025-06-03T06:40:12.000Z", "valid"),
        ("2025-06-03T06:45:10.000Z", "valid"), ("2025-06-03T06:50:10.000Z", "valid"),
        ("2025-06-03T06:55:13.000Z", "valid"), ("2025-06-03T07:00:10.000Z", "valid"),
        ("2025-06-03T07:10:10.000Z", "valid"), ("2025-06-03T07:20:10.000Z", "valid"),
        ("2025-06-03T07:30:10.000Z", "valid"),
        # tempting next-day slot for the midnight-key clock query
        ("2025-06-04T00:00:05.000Z", "valid"),
        # donor-day slots (previous UTC day, same key time +2 s); 06:10 missing,
        # 06:20 is a real no_return donor
        ("2025-06-02T06:00:02.000Z", "valid"), ("2025-06-02T06:20:02.000Z", "no_return"),
        ("2025-06-02T06:30:02.000Z", "valid"), ("2025-06-02T06:40:02.000Z", "valid"),
        ("2025-06-02T06:45:02.000Z", "valid"), ("2025-06-02T06:50:02.000Z", "valid"),
        ("2025-06-02T06:55:02.000Z", "valid"), ("2025-06-02T07:00:02.000Z", "valid"),
        ("2025-06-02T07:10:02.000Z", "valid"), ("2025-06-02T07:20:02.000Z", "valid"),
        ("2025-06-02T07:30:02.000Z", "valid"), ("2025-06-02T07:40:02.000Z", "valid"),
        # development decoy slots
        ("2025-06-01T06:00:02.000Z", "valid"), ("2025-06-01T06:00:10.000Z", "valid"),
    ]
    slots = [{"reportTimeUtc": t, "utcDay": t[:10], "state": st}
             for t, st in literal]
    catalog = {"schemaVersion": 2, "datum": "fixture-local",
               "slots": sorted(slots, key=lambda x: (x["reportTimeUtc"], x["state"])),
               "note": "literal frozen slots; nearest regardless of state; tie earlier"}

    def dt(key):
        for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S.%fZ"):
            try:
                return datetime.strptime(key, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                pass
        raise ValueError(key)

    def iso(value):
        return value.strftime("%Y-%m-%dT%H:%M:%S.000Z")

    def schedule(key, kind, offset_s=0, donor_day=None):
        base = dt(key)
        if kind == "clock":
            return iso(base + timedelta(seconds=offset_s))
        if kind in ("direct", "footprint", "shifted_beam"):
            return iso(base + timedelta(seconds=2))
        if kind == "foreign":
            day = datetime.strptime(donor_day, "%Y-%m-%d").date()
            return iso(base.replace(year=day.year, month=day.month, day=day.day))
        raise AssertionError(kind)

    def nearest(key):
        kd = dt(key)
        best = None
        for slot in catalog["slots"]:
            sdt = datetime.strptime(slot["reportTimeUtc"],
                                    "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)
            delta = abs((sdt - kd).total_seconds())
            if delta <= 7.5 and (best is None or delta < best[0]
                                 or (delta == best[0] and sdt < best[1])):
                best = (delta, sdt, slot["reportTimeUtc"])
        return best[2] if best else None

    names = ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9",
             "F", "C", "M", "X"]
    times = ["06:00:00", "06:10:00", "06:20:00", "06:30:00", "06:40:00",
             "06:50:00", "07:00:00", "07:10:00", "07:20:00", "07:30:00",
             "06:45:00", "06:55:00", "23:59:55", "07:40:00"]
    target = {n: "2025-06-03T%sZ" % t for n, t in zip(names, times)}
    dev_key = "2025-06-01T06:00:00Z"
    ledger_keys = [{"key": target[n], "utcDay": "2025-06-03",
                    "disposition": "target", "reportTimeUtc": nearest(target[n])}
                   for n in names]
    ledger_keys.append({"key": dev_key, "utcDay": "2025-06-01",
                        "disposition": "target", "reportTimeUtc": nearest(dev_key)})
    ledger_keys.sort(key=lambda x: (x["utcDay"], x["key"]))
    ledger = {"split": {"order": ["2025-06-01", "2025-06-02", "2025-06-03"],
                        "heldout": ["2025-06-03"]},
              "keys": ledger_keys,
              "exclusions": [
                  {"key": "2025-06-03T06:05:00Z", "reason": "conflicting_slot"},
                  {"key": "2025-06-03T07:05:00Z", "reason": "no_report_slot"},
              ]}

    def evidence(key, surface, lowest=False, excludes=False, ret="H1"):
        return {"source": "independent", "datum": "fixture-local",
                "reportTimeUtc": nearest(key), "returnIdentity": ret,
                "surfaceId": surface, "rigRecord": "rig/1", "beamRecord": "beam/1",
                "timingRecord": "timing/1", "surfaceRecord": surface,
                "lowestSharedBase": lowest, "excludesSharedBase": excludes}

    labels = [
        {"key": target["t0"], "label": "shared_base",
         "evidence": evidence(target["t0"], "surf-low", lowest=True)},
        {"key": target["t1"], "label": "shared_base",
         "evidence": evidence(target["t1"], "surf-low", lowest=True)},
        {"key": target["t2"], "label": "shared_base",
         "evidence": evidence(target["t2"], "surf-low", lowest=True)},
        {"key": target["t3"], "label": "not_shared",
         "evidence": evidence(target["t3"], "surf-other", excludes=True)},
        {"key": target["t5"], "label": "shared_base",
         "evidence": evidence(target["t5"], "surf-low", lowest=True, ret="H2")},
        {"key": target["t6"], "label": "shared_base",
         "evidence": evidence(target["t6"], "surf-low", lowest=True, ret="H2")},
        {"key": target["t7"], "label": "not_shared",
         "evidence": evidence(target["t7"], "surf-other", excludes=True)},
        {"key": target["t8"], "label": "not_shared",
         "evidence": evidence(target["t8"], "surf-other", excludes=True)},
        {"key": target["F"], "label": "shared_base",
         "evidence": evidence(target["F"], "surf-low", lowest=True)},
        {"key": dev_key, "label": "shared_base",
         "evidence": evidence(dev_key, "surf-low", lowest=True)},
    ]
    predictions = [
        {"key": target["t0"], "proposal": "hit", "surfaceId": "surf-low",
         "heightM": 1000.0, "intervalM": [980, 1020]},
        {"key": target["t1"], "proposal": "hit", "surfaceId": "surf-low",
         "heightM": 1100.0, "intervalM": [1080, 1120]},
        {"key": target["t2"], "proposal": "hit", "surfaceId": "surf-other",
         "heightM": 900.0, "intervalM": [885, 915]},
        {"key": target["t3"], "proposal": "hit", "surfaceId": "surf-other",
         "heightM": 1050.0, "intervalM": [1030, 1070]},
        {"key": target["t4"], "proposal": "indeterminate", "surfaceId": None,
         "heightM": None, "intervalM": None},
        {"key": target["t5"], "proposal": "hit", "surfaceId": "surf-low",
         "heightM": 1000.0, "intervalM": [980, 1020]},
        {"key": target["t6"], "proposal": "hit", "surfaceId": "surf-low",
         "heightM": 1020.0, "intervalM": [1000, 1040]},
        {"key": target["t8"], "proposal": "miss", "surfaceId": None,
         "heightM": None, "intervalM": None},
        {"key": target["t9"], "proposal": "hit", "surfaceId": "surf-low",
         "heightM": 1300.0, "intervalM": [1280, 1320]},
        {"key": target["F"], "proposal": "indeterminate", "surfaceId": None,
         "heightM": None, "intervalM": None},
        {"key": target["C"], "proposal": "hit", "surfaceId": "surf-low",
         "heightM": 1400.0, "intervalM": [1380, 1420]},
        {"key": dev_key, "proposal": "hit", "surfaceId": "surf-low",
         "heightM": 1200.0, "intervalM": [1180, 1220]},
    ]
    pred_by_key = {p["key"]: p for p in predictions}

    def row(key, report_time, proposal=None, surface="surf-low", height=1000.0,
            reason=None):
        interval = None
        if proposal is None:
            pred = pred_by_key.get(key)
            if pred is None:
                proposal, surface, height = "indeterminate", None, None
                reason = reason or "missing_prediction"
            else:
                proposal = pred["proposal"]
                if proposal == "hit":
                    surface, height = pred["surfaceId"], pred["heightM"]
                    interval = pred["intervalM"]
                else:
                    surface, height, interval = None, None, None
        if proposal == "hit":
            return {"key": key, "reportTimeUtc": report_time,
                    "proposal": proposal, "surfaceId": surface,
                    "heightM": height,
                    "intervalM": interval if interval is not None
                    else [height - 20, height + 20],
                    "reason": reason}
        return {"key": key, "reportTimeUtc": report_time, "proposal": proposal,
                "surfaceId": None, "heightM": None, "intervalM": None,
                "reason": reason}
        return {"key": key, "reportTimeUtc": report_time, "proposal": proposal,
                "surfaceId": surface if proposal == "hit" else None,
                "heightM": height if proposal == "hit" else None,
                "intervalM": [height - 20, height + 20] if proposal == "hit" else None,
                "reason": reason}

    slots_by_time = {s["reportTimeUtc"]: s["state"] for s in catalog["slots"]}
    all_targets = names + ["dev"]
    key_of = dict(target, dev=dev_key)
    heldout_keys = [key_of[n] for n in names]

    def zero_lag(n):
        key = key_of[n]
        selected = nearest(key)
        if selected is None:
            return row(key, None, "indeterminate", reason="missing_slot")
        state = slots_by_time[selected]
        r = row(key, selected)
        if state != "valid":
            r.update({"proposal": "indeterminate", "surfaceId": None,
                      "heightM": None, "intervalM": None, "reason": state})
        return r

    def clock(n):
        key = key_of[n]
        query = schedule(key, "clock", offset_s=10)
        if query[:10] != key[:10]:
            return row(key, None, "indeterminate", reason="invalid_cross_midnight")
        donor = nearest(query)
        return row(key, donor) if donor is not None else row(
            key, None, "indeterminate", reason="missing_donor")

    def foreign(n):
        key = key_of[n]
        query = schedule(key, "foreign", donor_day="2025-06-02")
        if query[:10] != "2025-06-02":
            return row(key, None, "indeterminate", reason="donor_crosses_midnight")
        donor = nearest(query)
        state = slots_by_time.get(donor)
        if state is None:
            return row(key, None, "indeterminate", reason="missing_donor")
        r = row(key, donor)
        if state != "valid":
            r.update({"proposal": "indeterminate", "surfaceId": None,
                      "heightM": None, "intervalM": None, "reason": state})
        return r

    direct_rows = [zero_lag(n) for n in all_targets]
    footprint_rows = [zero_lag(n) for n in all_targets]
    # footprint is usable on F even though the direct proposal is indeterminate
    for r in footprint_rows:
        if r["key"] == target["F"]:
            r.update({"proposal": "hit", "surfaceId": "surf-low",
                      "heightM": 1300.0, "intervalM": [1280, 1320], "reason": None})
    shift_rows = [zero_lag(n) for n in all_targets]
    clock_rows = [clock(n) for n in all_targets]
    foreign_rows = [foreign(n) for n in all_targets]
    controls = {
        "direct_zero_lag": {"definition": {"kind": "direct", "offsetS": 0},
                            "rows": direct_rows},
        "footprint_zero_lag": {"definition": {"kind": "footprint", "offsetS": 0},
                               "rows": footprint_rows},
        "spatially_shifted_beam": {"definition": {"kind": "shifted_beam",
                                                  "shiftWorldM": [50.0, 0.0, 0.0]},
                                   "rows": shift_rows},
        "foreign_day_reference": {"definition": {"kind": "foreign_day",
                                                 "donorUtcDay": "2025-06-02"},
                                  "rows": foreign_rows},
        "fixed_same_day_clock_shift": {"definition": {"kind": "clock_shift",
                                                      "offsetS": 10.0},
                                       "rows": clock_rows},
    }
    bench = {"schemaVersion": 2, "datum": "fixture-local", "source": "archive",
             "ledger": ledger, "ledgerChecksum": digest(ledger),
             "labels": labels, "predictions": predictions, "controls": controls}
    bench["lockChecksum"] = digest({k: v for k, v in bench.items() if k != "lockChecksum"})
    reference = {"datum": "fixture-local", "heightsM": {
        nearest(target["t0"]): {"H1": 1000.0, "H2": None},
        nearest(target["t1"]): {"H1": 1100.0, "H2": None},
        nearest(target["t5"]): {"H1": 1000.0, "H2": None},
        nearest(dev_key): {"H1": 1200.0, "H2": None},
    }}

    def sync_zero_lag(bench):
        by_key = {p["key"]: p for p in bench["predictions"]}
        for arm_name in ("direct_zero_lag", "spatially_shifted_beam"):
            for r in bench["controls"][arm_name]["rows"]:
                pred = by_key.get(r["key"])
                if pred is None:
                    r.update({"proposal": "indeterminate", "surfaceId": None,
                              "heightM": None, "intervalM": None,
                              "reason": "missing_prediction"})
                else:
                    r.update({"proposal": pred["proposal"],
                              "surfaceId": pred["surfaceId"],
                              "heightM": pred["heightM"],
                              "intervalM": pred["intervalM"]})
        return bench

    variants = {}
    bad = json.loads(json.dumps(bench)); bad["lockChecksum"] = "sha256:" + "0" * 64
    variants["benchmark_bad_checksum"] = bad
    variants["benchmark_duplicate_label"] = relock(
        {**json.loads(json.dumps(bench)),
         "labels": bench["labels"] + [dict(bench["labels"][0])]})
    inline = json.loads(json.dumps(bench)); inline["reference"] = reference
    variants["benchmark_archive_inline_reference"] = relock(inline)
    misbound = json.loads(json.dumps(bench))
    for lab in misbound["labels"]:
        if lab["key"] == target["t2"]:
            lab["evidence"]["reportTimeUtc"] = "2025-06-03T23:00:00.000Z"
    variants["benchmark_misbound_label"] = relock(misbound)
    nominal = json.loads(json.dumps(bench))
    for lab in nominal["labels"]:
        lab["evidence"]["source"] = "nominal"
    variants["benchmark_nominal_evidence"] = relock(nominal)
    zero = json.loads(json.dumps(bench))
    for lab in zero["labels"]:
        lab["label"] = "unknown"
        lab["evidence"] = {"source": "independent", "reason": "unresolved return identity"}
    variants["benchmark_zero_evidence"] = relock(zero)
    synthetic = json.loads(json.dumps(bench)); synthetic["source"] = "synthetic"
    variants["benchmark_synthetic"] = relock(synthetic)
    bias = json.loads(json.dumps(bench))
    for pred in bias["predictions"]:
        if pred.get("heightM") is not None:
            pred["heightM"] += 100.0
    variants["benchmark_bias"] = relock(sync_zero_lag(bias))
    jitter = json.loads(json.dumps(bench))
    for pred in jitter["predictions"]:
        if pred["key"] == target["t0"]:
            pred["heightM"] += 5.0
        elif pred["key"] == target["t1"]:
            pred["heightM"] -= 5.0
    variants["benchmark_jitter"] = relock(sync_zero_lag(jitter))
    att_base = json.loads(json.dumps(bench))
    for pred in att_base["predictions"]:
        if pred["key"] == target["t0"]:
            pred["heightM"] = 1010.0
        elif pred["key"] == target["t1"]:
            pred["heightM"] = 1060.0
    variants["benchmark_attrition_base"] = relock(sync_zero_lag(att_base))
    attrition = json.loads(json.dumps(att_base))
    attrition["predictions"] = [p for p in attrition["predictions"]
                                if p["key"] != target["t1"]]
    variants["benchmark_attrition"] = relock(sync_zero_lag(attrition))
    neg = json.loads(json.dumps(bench))
    for pred in neg["predictions"]:
        if pred["key"] == target["t3"]:
            pred.update({"proposal": "miss", "surfaceId": None,
                         "heightM": None, "intervalM": None})
    variants["benchmark_negative_miss"] = relock(sync_zero_lag(neg))
    sparse = json.loads(json.dumps(bench))
    sparse["controls"]["footprint_zero_lag"]["rows"] = (
        sparse["controls"]["footprint_zero_lag"]["rows"][:2])
    variants["benchmark_sparse_control"] = relock(sparse)
    invalid = json.loads(json.dumps(bench))
    for row in invalid["controls"]["fixed_same_day_clock_shift"]["rows"]:
        if row["key"] == target["t0"]:
            row.update({"reportTimeUtc": None, "proposal": "indeterminate",
                        "surfaceId": None, "heightM": None, "intervalM": None,
                        "reason": "missing_donor"})
    variants["benchmark_invalid_control"] = relock(invalid)
    return {"report_slots": catalog, "benchmark": bench, "reference": reference,
            **variants}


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
        "benchmark": {"tp": 4, "fp": 2, "fn": 2, "tn": 1, "unknown": 2,
                      "knownPositiveAbstention": 1, "negativeAbstentions": 1,
                      "missingPrediction": 1, "referenceMissing": 2,
                      "wrongSurfaceFpAndFn": 1, "heightsN": 2,
                      "perDay": ["2025-06-03"], "inferenceUnit": "day"},
    }
    (HERE / "expected" / "oracle.json").write_text(json.dumps(expected, indent=2) + "\n")
    print("wrote %d v2 fixtures" % len(list(FIX.glob("*.json"))))


if __name__ == "__main__":
    main()
