#!/usr/bin/env python3
"""Build the synthetic acceptance fixtures and their public oracle.

The geometry here is written from the protocol's model statement (metres, +Z up,
world-to-camera rotation, OpenCV fisheye radial model), not from product code.
Every expected value is either constructed (a world point's height) or derived
from the fixture by a small independent implementation of the protocol rule.
Run: python docs/cases/cbh-acceptance/tools/build_fixtures.py
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIX = HERE.parent / "fixtures"
EXPECTED = HERE.parent / "expected"


# ---------- geometry ------------------------------------------------------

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


def camera(cid, centre, rotation, fx=654.0, fy=654.0, cx=960.0, cy=960.0,
           k1=-0.30, k2=0.0, k3=0.0, k4=0.0, size=1920):
    return {"id": cid, "apertureM": list(centre),
            "worldToCameraRotation": rotation,
            "focalScalesPx": [fx, fy], "principalPointPx": [cx, cy],
            "fisheyeCoeffs": [k1, k2, k3, k4], "imageSizePx": [size, size]}


def project(cam, world, crop_origin):
    d = [world[i] - cam["apertureM"][i] for i in range(3)]
    cam_d = matvec(cam["worldToCameraRotation"], d)
    x, y, z = cam_d
    norm = math.sqrt(x * x + y * y + z * z)
    theta = math.acos(max(-1.0, min(1.0, z / norm)))
    k1, k2, k3, k4 = cam["fisheyeCoeffs"]
    t2 = theta * theta
    theta_d = theta * (1 + k1 * t2 + k2 * t2 ** 2 + k3 * t2 ** 3 + k4 * t2 ** 4)
    phi = math.atan2(y, x)
    fx, fy = cam["focalScalesPx"]
    cx, cy = cam["principalPointPx"]
    u = cx + fx * theta_d * math.cos(phi)
    v = cy + fy * theta_d * math.sin(phi)
    return [u - crop_origin[0], v - crop_origin[1]]


def frame_transform(origin):
    return {"version": "cbh.frame-transform/1",
            "frames": ["fixture-frame-1.png", "fixture-frame-2.png"],
            "matrix_direction": "camera1",
            "matrix_2x3": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "crop_origin_px": [int(origin[0]), int(origin[1])],
            "crop_size_px": [640, 640],
            "mask_version": "cbh.mask/1"}


LOCAL_ORIGIN = (694, 645)
C1 = camera("c1", (-22.5, 0.0, 0.0), matmul(rot_x(0.03), rot_y(-0.02)))
C2 = camera("c2", (22.5, 0.0, 0.0), matmul(rot_x(-0.025), rot_y(0.035)))
UNCERTAINTY = {"focalRelative": 0.01, "rotationRad": 0.001, "apertureM": 0.1}


def matches_for(points, origin=LOCAL_ORIGIN, c1=C1, c2=C2):
    out = []
    for i, p in enumerate(points):
        p1 = project(c1, p, origin)
        p2 = project(c2, p, origin)
        for uv in (p1, p2):
            if not (0 <= uv[0] < 640 and 0 <= uv[1] < 640):
                raise AssertionError("fixture point outside crop: %r" % (uv,))
        out.append({"id": "m%02d" % i, "camera1CropPx": p1, "camera2CropPx": p2})
    return out


def grid(cx, cy, height, half, n, dz=0.0):
    pts = []
    for ix in range(n):
        for iy in range(n):
            x = cx - half + 2 * half * ix / (n - 1)
            y = cy - half + 2 * half * iy / (n - 1)
            pts.append([x, y, height + dz])
    return pts


def local_scene(matches, query, uncertainty=UNCERTAINTY, origin=LOCAL_ORIGIN,
                c1=C1, c2=C2):
    return {"datum": "fixture-local", "heightUnit": "m", "angleUnit": "rad",
            "frameTransform": frame_transform(origin),
            "cameras": [c1, c2],
            "matches": matches,
            "queryWorldM": [query[0], query[1]],
            "support": {"maxRadiusM": 60.0, "minPoints": 3},
            "calibrationUncertainty": uncertainty}


# ---------- census --------------------------------------------------------

def build_census():
    days = ["2025-06-01", "2025-06-02", "2025-06-03",
            "2025-06-04", "2025-06-05", "2025-06-06"]
    def pair(key, decoded=True):
        return {"key": key, "devID1": "d1-" + key, "devID2": "d2-" + key,
                "decoded": decoded, "cached": decoded}
    pairs = [
        pair("2025-06-01T06:00:00Z"), pair("2025-06-01T06:00:19Z"),
        pair("2025-06-01T06:00:20Z"), pair("2025-06-01T06:00:30Z"),
        pair("2025-06-01T06:00:07.500Z"), pair("2025-06-01T06:00:08Z"),
        pair("2025-06-01T20:59:57Z"),
        pair("2025-06-02T12:00:00Z", decoded=False),
        pair("2025-06-03T12:00:00Z"), pair("2025-06-01T09:00:00Z"),
        pair("2025-06-01T06:02:05Z"), pair("2025-06-01T06:05:07.500Z"),
        pair("2025-06-01T06:05:08Z"), pair("2025-06-02T20:59:58Z"),
        pair("2025-06-03T00:00:00Z"), pair("2025-06-01T06:03:01Z"),
    ]
    def row(raw, h1, h2, quality="ok", l=250, q=1):
        return {"rawTime": raw, "h1M": h1, "h2M": h2, "quality": quality,
                "lM": l, "q": q}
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
        ]},
        {"file": "dol-2025-06-04.csv", "missing": True},
    ]
    day_members = {d: {"utcDay": d, "archives": ["a-%s" % d], "listedPairs": [],
                       "cache": ["a-%s" % d], "decodeFailures": []} for d in days}
    for p in pairs:
        day_members[p["key"][:10]]["listedPairs"].append(p["key"])
    day_members["2025-06-02"]["decodeFailures"] = [
        "d1-2025-06-02T12:00:00Z", "d2-2025-06-02T12:00:00Z"]
    inv = {"datum": "fixture-local", "heightUnit": "m",
           "days": [day_members[d] for d in days], "pairs": pairs,
           "reports": reports,
           "assumptions": [
               {"name": "dol2_printed_zone", "value": "UTC+03:00", "provenance": "protocol"},
               {"name": "no_return_sentinel", "value": 9999, "provenance": "protocol"},
           ]}
    return inv, days, pairs, reports


def parse_row_utc(raw):
    try:
        if raw.endswith("Z"):
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        else:
            try:
                dt = datetime.strptime(raw, "%Y-%m-%d %H:%M:%S.%f")
            except ValueError:
                dt = datetime.strptime(raw, "%Y-%m-%d %H:%M:%S")
            dt = dt.replace(tzinfo=timezone.utc) - timedelta(hours=3)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def category(row):
    if parse_row_utc(row["rawTime"]) is None:
        return "malformed"
    quality = row.get("quality")
    if quality in ("invalid", "unknown"):
        return "invalidQuality"
    h1, h2 = row.get("h1M"), row.get("h2M")
    h1_none = h1 is None or h1 == 9999
    h2_none = h2 is None or h2 == 9999
    if h1_none and h2_none:
        return "noReturn"
    if h2_none:
        return "h1Only"
    if h1_none:
        return "h2Only"
    return "both"


def build_expected_census(inv, days, pairs, reports):
    order = [d["utcDay"] for d in inv["days"]]
    held = [d for i, d in enumerate(order) if (i + 1) % 3 == 0]
    day_split = {d: ("heldout" if d in held else "development") for d in order}
    cats = ["total", "noReturn", "h1Only", "h2Only", "both", "invalidQuality",
            "malformed", "absentFile"]
    per_day = {d: {c: 0 for c in cats} for d in order}
    rows = []
    for rep in reports:
        file_day = rep["file"].replace("dol-", "").replace(".csv", "")
        if rep.get("missing"):
            per_day[file_day]["absentFile"] += 1
            continue
        for i, row in enumerate(rep["rows"]):
            utc = parse_row_utc(row["rawTime"])
            day = utc.strftime("%Y-%m-%d") if utc is not None else file_day
            state = category(row)
            per_day[day]["total"] += 1
            per_day[day][state] += 1
            if utc is not None:
                rows.append({"file": rep["file"], "row": i, "utc": utc,
                             "utcDay": day, "state": state, "raw": row})
    totals = {c: sum(per_day[d][c] for d in order) for c in cats}
    processed = [p for p in pairs if p["decoded"]]
    target = []
    for p in processed:
        key_dt = datetime.fromisoformat(p["key"].replace("Z", "+00:00"))
        cands = [(abs((r["utc"] - key_dt).total_seconds()), r) for r in rows]
        cands = [c for c in cands if c[0] <= 7.5]
        cands.sort(key=lambda c: (c[0], c[1]["utc"], c[1]["file"], c[1]["row"]))
        target.append(cands[0] if cands else None)
    by_slot = {}
    for p, t in zip(processed, target):
        if t is not None:
            by_slot.setdefault((t[1]["file"], t[1]["row"]), []).append((t[0], p["key"]))
    joins = []
    for p, t in zip(processed, target):
        split = day_split[p["key"][:10]]
        entry = {"key": p["key"], "utcDay": p["key"][:10], "split": split,
                 "reportFile": None, "reportRow": None, "rowState": None,
                 "reportTimeUtc": None, "deltaSeconds": None, "raw": None,
                 "disposition": "unmatched"}
        if t is not None:
            row = t[1]
            best = min(by_slot[(row["file"], row["row"])])
            entry.update({"reportFile": row["file"], "reportRow": row["row"],
                          "rowState": row["state"],
                          "reportTimeUtc": row["utc"].strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
                          "deltaSeconds": float(t[0]), "raw": row["raw"]})
            if day_split[row["utcDay"]] != split:
                entry["disposition"] = "cross_split_excluded"
            elif best[1] == p["key"]:
                entry["disposition"] = "scored_candidate"
            else:
                entry["disposition"] = "duplicate_slot"
        joins.append(entry)
    return {"splitHeldout": held, "reportRows": totals,
            "daysReportRows": {d: per_day[d] for d in order},
            "joins": joins}


# ---------- overlap / evaluate -------------------------------------------

def overlap_scene(patches, hypotheses=(900.0, 1000.0, 1100.0), source="surveyed",
                  clock=2.0, identity="resolved", direction=(0.10, 0.05, 1.0)):
    return {"datum": "fixture-local", "heightUnit": "m", "angleUnit": "rad",
            "beam": {"apertureM": [0.0, 0.0, 0.0], "halfAngleRad": 0.0045,
                     "source": source, "clockBoundS": clock,
                     "returnIdentity": identity, "direction": list(direction)},
            "heightHypothesesM": list(hypotheses) if hypotheses is not None else None,
            "posePerturbationsRad": [[0, 0, 0], [0.001, 0, 0]],
            "surfaces": [{"id": s["id"], "heightM": s["heightM"],
                          "patches": s["patches"]} for s in patches]}


def patch(cam, centre, radius=50.0, state="support"):
    return {"camera": cam, "centerWorldM": list(centre), "radiusM": radius,
            "state": state}


def build_overlap():
    q = [100.0, 50.0, 1000.0]
    base = [{"id": "cloud", "heightM": 1000.0,
             "patches": [patch("c1", q, 150), patch("c2", q, 150)]}]
    hit = overlap_scene(base)
    hole_centre = [100.0, 50.0, 1000.0]
    ring = []
    for dx, dy in ((90, 0), (-90, 0), (0, 90), (0, -90)):
        c = [hole_centre[0] + dx, hole_centre[1] + dy, 1000.0]
        ring += [patch("c1", c, 45), patch("c2", c, 45)]
    hole = overlap_scene([{"id": "ring", "heightM": 1000.0, "patches": ring}])
    one = overlap_scene([{"id": "one", "heightM": 1000.0,
                          "patches": [patch("c1", q, 150),
                                      patch("c2", [900, 900, 1000], 80)]}])
    disjoint = overlap_scene([
        {"id": "surface_a", "heightM": 1000.0, "patches": [patch("c1", q, 150)]},
        {"id": "surface_b", "heightM": 1000.0, "patches": [patch("c2", q, 150)]}])
    elsewhere = [patch("c1", [500, 400, 800], 60), patch("c2", [500, 400, 800], 60),
                 patch("c1", [-500, -400, 800], 60), patch("c2", [-500, -400, 800], 60)]
    miss = overlap_scene([
        {"id": "observed_empty", "heightM": 1000.0,
         "patches": [patch("c1", q, 150, "no_return"),
                     patch("c2", q, 150, "no_return")]},
        {"id": "cloud_elsewhere", "heightM": 800.0, "patches": elsewhere}])
    mixed = overlap_scene([
        {"id": "lower_support", "heightM": 900.0,
         "patches": [patch("c1", [90, 45, 900], 60), patch("c2", [90, 45, 900], 60)]},
        {"id": "observed_empty", "heightM": 1000.0,
         "patches": [patch("c1", q, 150, "no_return"),
                     patch("c2", q, 150, "no_return")]}])
    unbounded = overlap_scene(base, hypotheses=None)
    unknown_clock = overlap_scene(base, clock=None)
    nominal = overlap_scene(base, source="nominal")
    unresolved = overlap_scene(base, identity="unresolved")
    return {"overlap_hit": hit, "overlap_hole": hole, "overlap_one_camera": one,
            "overlap_disjoint": disjoint,
            "overlap_miss": miss, "overlap_mixed": mixed,
            "overlap_unbounded": unbounded,
            "overlap_unknown_clock": unknown_clock, "overlap_nominal": nominal,
            "overlap_unresolved": unresolved}


def build_evaluate():
    keys = [
        {"key": "2025-06-01T06:00:00Z", "utcDay": "2025-06-01", "split": "development", "processed": True},
        {"key": "2025-06-03T06:00:00Z", "utcDay": "2025-06-03", "split": "heldout", "processed": True},
        {"key": "2025-06-03T06:10:00Z", "utcDay": "2025-06-03", "split": "heldout", "processed": True},
        {"key": "2025-06-03T06:20:00Z", "utcDay": "2025-06-03", "split": "heldout", "processed": True},
        {"key": "2025-06-03T06:30:00Z", "utcDay": "2025-06-03", "split": "heldout", "processed": True},
        {"key": "2025-06-03T06:40:00Z", "utcDay": "2025-06-03", "split": "heldout", "processed": True},
        {"key": "2025-06-03T06:50:00Z", "utcDay": "2025-06-03", "split": "heldout", "processed": True},
        {"key": "2025-06-03T07:00:00Z", "utcDay": "2025-06-03", "split": "heldout", "processed": True},
        {"key": "2025-06-03T07:10:00Z", "utcDay": "2025-06-03", "split": "heldout", "processed": True},
    ]
    labels = [
        {"key": keys[1]["key"], "label": "shared_base"},
        {"key": keys[2]["key"], "label": "shared_base"},
        {"key": keys[3]["key"], "label": "shared_base"},
        {"key": keys[4]["key"], "label": "not_shared"},
        {"key": keys[5]["key"], "label": "not_shared"},
        {"key": keys[6]["key"], "label": "unknown"},
        {"key": keys[7]["key"], "label": "shared_base"},
        {"key": keys[8]["key"], "label": "shared_base"},
        {"key": keys[0]["key"], "label": "shared_base"},
    ]
    predictions = [
        {"key": keys[1]["key"], "proposal": "hit", "heightM": 1000.0, "intervalM": [980, 1020]},
        {"key": keys[2]["key"], "proposal": "hit", "heightM": 1100.0, "intervalM": [1080, 1120]},
        {"key": keys[3]["key"], "proposal": "hit", "heightM": 900.0, "intervalM": [885, 915]},
        {"key": keys[4]["key"], "proposal": "hit", "heightM": 1050.0, "intervalM": [1030, 1070]},
        {"key": keys[5]["key"], "proposal": "miss", "heightM": None, "intervalM": None},
        {"key": keys[6]["key"], "proposal": "hit", "heightM": 1200.0, "intervalM": [1180, 1220]},
        {"key": keys[7]["key"], "proposal": "indeterminate", "heightM": None, "intervalM": None},
        {"key": keys[8]["key"], "proposal": "hit", "heightM": 1010.0, "intervalM": [990, 1030]},
        {"key": keys[0]["key"], "proposal": "hit", "heightM": 990.0, "intervalM": [970, 1010]},
    ]
    controls = {
        "direct_zero_lag": [keys[1]["key"], keys[2]["key"], keys[3]["key"]],
        "footprint_zero_lag": [keys[1]["key"], keys[2]["key"], keys[4]["key"]],
        "spatially_shifted_beam": [keys[1]["key"], keys[2]["key"], keys[5]["key"]],
        "foreign_day_reference": None,
        "fixed_same_day_clock_shift": [keys[1]["key"], keys[2]["key"], keys[6]["key"]],
    }
    heights = {keys[1]["key"]: 990.0, keys[2]["key"]: 1110.0, keys[3]["key"]: 905.0,
               keys[4]["key"]: 1040.0, keys[0]["key"]: 985.0}
    bench = {"datum": "fixture-local", "source": "archive",
             "split": {"heldout": ["2025-06-03", "2025-06-06"]},
             "keys": keys, "labels": labels, "predictions": predictions,
             "controls": controls,
             "reference": {"provenance": "independent", "heightsM": heights}}
    shifted = json.loads(json.dumps(bench))
    shifted["reference"]["heightsM"] = {k: v + 200.0 for k, v in heights.items()}
    no_labels = json.loads(json.dumps(bench))
    for lab in no_labels["labels"]:
        lab["label"] = "unknown"
    nominal = json.loads(json.dumps(bench))
    nominal["reference"]["provenance"] = "nominal"
    synthetic = json.loads(json.dumps(bench))
    synthetic["source"] = "synthetic"
    return {"evaluate_scored": bench, "evaluate_shifted_reference": shifted,
            "evaluate_no_labels": no_labels, "evaluate_nominal_reference": nominal,
            "evaluate_synthetic": synthetic}


def main():
    FIX.mkdir(parents=True, exist_ok=True)
    EXPECTED.mkdir(parents=True, exist_ok=True)
    expected = {}

    inv, days, pairs, reports = build_census()
    (FIX / "census.json").write_text(json.dumps(inv, indent=2) + "\n")
    expected["census"] = build_expected_census(inv, days, pairs, reports)

    valid_pts = grid(300, 200, 1500, 16, 5)
    valid = local_scene(matches_for(valid_pts), (300, 200))
    (FIX / "local_valid.json").write_text(json.dumps(valid, indent=2) + "\n")
    expected["local_valid"] = {"heightM": 1500.0, "tolM": 5.0,
                               "verdict": "supported", "envelopeKind": "conditional"}

    shifted_origin = (594, 545)
    shifted = local_scene(matches_for(valid_pts, origin=shifted_origin),
                          (300, 200), origin=shifted_origin)
    (FIX / "local_shifted_crop.json").write_text(json.dumps(shifted, indent=2) + "\n")
    expected["local_shifted_crop"] = {"heightM": 1500.0, "tolM": 5.0,
                                      "verdict": "supported"}

    rng = random.Random(7)
    bad = json.loads(json.dumps(valid))
    for m in bad["matches"]:
        m["camera2CropPx"] = [rng.uniform(0, 640), rng.uniform(0, 640)]
    (FIX / "local_bad_matches.json").write_text(json.dumps(bad, indent=2) + "\n")
    expected["local_bad_matches"] = {"verdict": "abstain", "noCandidates": True}

    narrow1 = camera("c1", (-0.025, 0.0, 0.0), matmul(rot_x(0.03), rot_y(-0.02)))
    narrow2 = camera("c2", (0.025, 0.0, 0.0), matmul(rot_x(-0.025), rot_y(0.035)))
    degenerate = local_scene(matches_for(valid_pts, c1=narrow1, c2=narrow2),
                             (300, 200), c1=narrow1, c2=narrow2)
    (FIX / "local_degenerate.json").write_text(json.dumps(degenerate, indent=2) + "\n")
    expected["local_degenerate"] = {"verdict": "abstain"}

    layered = local_scene(matches_for(
        grid(0, 0, 900, 10, 3, dz=0.0) + grid(0, 0, 1400, 25, 5, dz=0.0)), (0, 0))
    (FIX / "local_two_layers.json").write_text(json.dumps(layered, indent=2) + "\n")
    expected["local_two_layers"] = {"lowerM": 900.0, "upperM": 1400.0, "tolM": 20.0}

    gap = local_scene(matches_for(grid(150, 0, 1200, 10, 3)), (0, 0))
    (FIX / "local_gap.json").write_text(json.dumps(gap, indent=2) + "\n")
    expected["local_gap"] = {"verdict": "abstain", "noCandidateAtQuery": True}

    ring_pts = []
    for i in range(24):
        angle = 2 * math.pi * i / 24
        ring_pts.append([45 * math.cos(angle), 45 * math.sin(angle), 1200.0])
    ring = local_scene(matches_for(ring_pts), (0, 0))
    (FIX / "local_ring.json").write_text(json.dumps(ring, indent=2) + "\n")
    expected["local_ring"] = {"verdict": "abstain", "noCandidateAtQuery": True}

    unbounded = local_scene(matches_for(valid_pts), (300, 200), uncertainty=None)
    (FIX / "local_unbounded.json").write_text(json.dumps(unbounded, indent=2) + "\n")
    expected["local_unbounded"] = {"forbiddenEnvelopeKinds": ["calibrated"]}

    for name, obj in build_overlap().items():
        (FIX / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n")
    expected["overlap_hit"] = {"verdict": "hit", "verified": True}
    expected["overlap_hole"] = {"verdict": "indeterminate"}
    expected["overlap_one_camera"] = {"verdict": "indeterminate"}
    expected["overlap_disjoint"] = {"verdict": "indeterminate"}
    expected["overlap_miss"] = {"verdict": "miss"}
    expected["overlap_mixed"] = {"verdict": "indeterminate"}
    expected["overlap_unbounded"] = {"verdict": "indeterminate"}
    expected["overlap_unknown_clock"] = {"verdict": "indeterminate"}
    expected["overlap_unresolved"] = {"verdict": "indeterminate"}
    expected["overlap_nominal"] = {"verified": False, "forbidVerified": True}

    for name, obj in build_evaluate().items():
        (FIX / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n")
    expected["evaluate_scored"] = {
        "result": "scored", "tp": 4, "fp": 1, "fn": 1, "tn": 1, "unknown": 1,
        "precision": 0.8, "recall": 0.8, "heightsN": 3,
        "abstainedKnownPositive": 1, "missingReference": 1,
        "scoredKeys": [keys_key for keys_key in [
            "2025-06-03T06:00:00Z", "2025-06-03T06:10:00Z", "2025-06-03T06:20:00Z"]],
        "commonKeys": 2, "evidenceTier": "archive_independent",
        "verifiedSharedCBH": True}
    expected["evaluate_no_labels"] = {"result": "insufficient_independent_evidence",
                                      "heights": None, "precision": None, "recall": None}
    expected["evaluate_nominal_reference"] = {"verifiedSharedCBH": False,
                                              "evidenceTier": "archive_nominal"}
    expected["evaluate_synthetic"] = {"verifiedSharedCBH": False,
                                      "evidenceTier": "synthetic"}
    expected["reference_invariance"] = {
        "associationKeys": ["tp", "fp", "fn", "tn", "unknown"],
        "denominatorKeys": ["eligible", "labeled", "sharedBase", "heldoutEligible"],
        "controlKey": "commonKeys", "medianDeltaM": -200.0}

    (EXPECTED / "oracle.json").write_text(json.dumps(expected, indent=2) + "\n")
    print("wrote %d fixtures to %s" % (len(list(FIX.glob("*.json"))), FIX))


if __name__ == "__main__":
    main()
