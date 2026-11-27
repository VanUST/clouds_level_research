"""A plausible WRONG product used only as the acceptance red.

This is not product code and is never imported by the repository tree. It makes
the classic mistakes the protocol names: flatten DOL-2 H1/H2, shift every time
by +3 h (including raw UTC), join outside the ±7.5 s window, recover height
with the paraxial formula and crop pixels (no origin lift), average two coherent
layers, call a ring/one-camera/unbounded case a hit, and report accuracy with
zero independently labelled shared bases. The acceptance driver must fail
against it; see tools/build_wrong_tree.sh.
"""


def _utc_add3(raw):
    from datetime import datetime, timedelta
    if raw.endswith("Z"):
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    else:
        try:
            dt = datetime.strptime(raw, "%Y-%m-%d %H:%M:%S.%f")
        except ValueError:
            dt = datetime.strptime(raw, "%Y-%m-%d %H:%M:%S")
        dt = dt.replace(tzinfo=__import__("datetime").timezone.utc)
    return (dt + timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def run_census(inventory):
    rows = []
    for report in inventory["reports"]:
        if report.get("missing"):
            continue
        for index, row in enumerate(report["rows"]):
            try:
                utc = _utc_add3(row["rawTime"])
            except ValueError:
                continue
            rows.append({"file": report["file"], "row": index, "utc": utc})
    total = sum(len(r["rows"]) for r in inventory["reports"] if not r.get("missing"))
    report_rows = {"total": total, "noReturn": 0, "h1Only": 0, "h2Only": 0,
                   "both": total, "invalidQuality": 0, "malformed": 0,
                   "absentFile": sum(1 for r in inventory["reports"] if r.get("missing"))}
    days = []
    order = [d["utcDay"] for d in inventory["days"]]
    for d in inventory["days"]:
        days.append({"utcDay": d["utcDay"],
                     "split": "heldout" if (order.index(d["utcDay"]) + 1) % 3 == 0 else "development",
                     "archives": len(d.get("archives", [])),
                     "listedPairs": len(d.get("listedPairs", [])),
                     "decodedImages": len(d.get("listedPairs", [])),
                     "decodeFailures": len(d.get("decodeFailures", [])),
                     "processedPairs": len(d.get("listedPairs", [])),
                     "cachedPairs": len(d.get("cache", [])),
                     "unavailable": 0, "reportRows": dict(report_rows)})
    joins = []
    for pair in inventory["pairs"]:
        if not pair["decoded"]:
            continue
        key_dt = pair["key"].replace("Z", "")
        nearest = None
        for row in rows:
            delta = abs(__import__("datetime").datetime.fromisoformat(row["utc"].replace("Z", ""))
                        - __import__("datetime").datetime.fromisoformat(key_dt)).total_seconds()
            if nearest is None or delta < nearest[0]:
                nearest = (delta, row)
        delta, row = nearest
        joins.append({"key": pair["key"], "utcDay": pair["key"][:10],
                      "split": "heldout" if (order.index(pair["key"][:10]) + 1) % 3 == 0 else "development",
                      "disposition": "scored_candidate",
                      "reportFile": row["file"], "reportRow": row["row"],
                      "reportTimeUtc": row["utc"], "deltaSeconds": float(delta)})
    return {"schemaVersion": 1, "stage": "census", "split": {"order": order,
            "heldout": [d for i, d in enumerate(order) if (i + 1) % 3 == 0]},
            "days": days, "joins": joins,
            "counts": {"archives": len(inventory["days"]), "listedPairs": len(inventory["pairs"]),
                       "decodedImages": sum(1 for p in inventory["pairs"] if p["decoded"]),
                       "processedPairs": sum(1 for p in inventory["pairs"] if p["decoded"]),
                       "reportRows": report_rows},
            "assumptions": inventory.get("assumptions", []), "ledgerChecksum": "sha256:wrong"}


def run_local(scene):
    fx = scene["cameras"][0]["focalScalesPx"][0]
    baseline = abs(scene["cameras"][0]["apertureM"][0] - scene["cameras"][1]["apertureM"][0])
    heights = []
    for match in scene["matches"]:
        du = match["camera2CropPx"][0] - match["camera1CropPx"][0]
        if abs(du) < 1e-6:
            continue
        heights.append(fx * baseline / du)
    height = sum(heights) / len(heights) if heights else 0.0
    return {"schemaVersion": 1, "stage": "local", "points": [],
            "candidates": [{"heightM": height, "supportRadiusM": 999.0,
                            "spanM": [height - 50, height + 50], "nPoints": len(heights),
                            "cameras": ["c1", "c2"], "reason": None}],
            "verdict": "supported" if heights else "abstain", "reasons": [],
            "envelope": {"kind": "calibrated", "lowM": height - 50,
                         "highM": height + 50, "widthM": 100.0}}


def run_overlap(scene):
    surfaces = scene.get("surfaces", [])
    hypotheses = scene.get("heightHypothesesM")
    if hypotheses is None:
        verdict = "hit"
    else:
        found = [s for s in surfaces if any(abs(s.get("heightM", -1) - h) < 500
                                            for h in hypotheses)]
        verdict = "hit" if found else "miss"
    return {"schemaVersion": 1, "stage": "overlap", "verdict": verdict,
            "hypotheses": [{"heightM": h, "hit": verdict == "hit", "reason": None}
                           for h in (hypotheses or [])],
            "reasons": [], "verified": True}


def run_evaluate(benchmark, reference=None):
    ref = reference if reference is not None else benchmark.get("reference", {})
    heights = {row["key"]: row["heightM"] for row in benchmark["predictions"]
               if row.get("heightM") is not None}
    refs = ref.get("heightsM", {})
    errors = [heights[k] - refs[k] for k in heights if k in refs]
    n = len(errors)
    if n:
        mean = sum(errors) / n
        rmse = (sum(e * e for e in errors) / n) ** 0.5
        mae = sum(abs(e) for e in errors) / n
        metrics = {"n": n, "medianSignedErrorM": mean, "maeM": mae, "rmseM": rmse,
                   "intervalCoverage": 1.0}
    else:
        metrics = None
    return {"schemaVersion": 1, "stage": "evaluate", "result": "scored",
            "denominators": {"eligible": len(benchmark["keys"]),
                             "labeled": len(benchmark["labels"]),
                             "sharedBase": sum(1 for row in benchmark["labels"]
                                               if row["label"] == "shared_base"),
                             "heldoutEligible": 0, "scoredKeys": []},
            "association": {"tp": len(errors), "fp": 0, "fn": 0, "tn": 0, "unknown": 0,
                            "precision": 1.0, "recall": 1.0, "proposalRate": 1.0},
            "heights": metrics, "controls": {"commonKeys": 0},
            "verifiedSharedCBH": True, "evidenceTier": "archive_independent"}
