#!/usr/bin/env python3
"""Acceptance driver for CONTRACT.md v2 (schemaVersion 2).

PROOF:
Behavior: The v2 public surface keeps a checksummed census ledger with separate
denominators and raw row fields, refuses malformed/duplicate/contradictory
input, decides a finite tilted/masked footprint on two explicit cameras and the
same observed disc, and evaluates only a locked, independently labelled
benchmark with per-day, per-proposal and per-control accounting.
Fails when: a product flattens denominators, accepts a bad ledger/lock checksum
or duplicate identity, calls a partial/one-view/disjoint/touching-window overlap
a hit, verifies CBH in the overlap stage, or scores heights without the selected
return's comparable independent evidence.
Production path: cbh.archive_benchmark and `python -m cbh.archive_benchmark`
(see docs/cases/cbh-acceptance/CONTRACT.md#v2-decisions).

Run: python docs/cases/cbh-acceptance/v2/test_cbh_acceptance_v2.py --case AC-1
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
CONTROL = os.environ.get("CASE_NEGATIVE_CONTROL", "")

try:
    from cbh import archive_benchmark as product
    IMPORT_ERROR = None
except Exception as exc:  # noqa: BLE001
    product = None
    IMPORT_ERROR = "%s: %s" % (type(exc).__name__, exc)


def canon(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def digest(value):
    return "sha256:" + hashlib.sha256(canon(value).encode()).hexdigest()


def relock(bench):
    bench = json.loads(json.dumps(bench))
    bench.pop("lockChecksum", None)
    bench["lockChecksum"] = digest(bench)
    return bench


def load(name):
    return json.loads((HERE / "fixtures" / name).read_text())


CASES = []


def case(cid, name, fn):
    checks = []
    try:
        if product is None:
            raise AssertionError("product import failed: " + str(IMPORT_ERROR))
        fn(checks)
    except Exception as exc:  # noqa: BLE001
        checks.append((False, "%s: %s" % (type(exc).__name__, exc)))
    if CONTROL:
        checks.append((False, "negative control active: " + CONTROL))
    CASES.append({"id": cid, "name": name, "checks": len(checks),
                  "ok": all(c[0] for c in checks),
                  "failures": [m for ok, m in checks if not ok]})


def check(checks, cond, msg):
    checks.append((bool(cond), msg))


def refuses(fn):
    try:
        fn()
    except Exception:
        return True
    return False


def parse_report_time(raw):
    if raw.endswith("Z"):
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    try:
        dt = datetime.strptime(raw, "%Y-%m-%d %H:%M:%S.%f")
    except ValueError:
        dt = datetime.strptime(raw, "%Y-%m-%d %H:%M:%S")
    return (dt.replace(tzinfo=timezone.utc) - timedelta(hours=3)).astimezone(timezone.utc)


def raw_rows(inv):
    rows = []
    for report in inv["reports"]:
        for i, row in enumerate(report.get("rows", [])):
            try:
                utc = parse_report_time(row["rawTime"])
            except ValueError:
                utc = None
            rows.append((report["file"], i, utc, row))
    return rows


# ---------------- AC-1 / AC-2 ----------------

def run_ac1(checks):
    inv = load("census.json")
    out = product.run_census(inv)
    check(checks, out.get("schemaVersion") == 2, "schemaVersion 2")
    check(checks, out.get("stage") == "census", "stage census")
    check(checks, out.get("split", {}).get("order") == sorted({d["utcDay"] for d in inv["days"]}),
          "split order is sorted unique UTC days before any dedup of keys")
    day_rows = out.get("days") or []
    check(checks, [d.get("utcDay") for d in day_rows].count("2025-06-01") == 1,
          "duplicate day entries with disjoint keys collapse to one day")
    june1 = [d for d in day_rows if d.get("utcDay") == "2025-06-01"]
    check(checks, june1 and june1[0].get("listedPairs") == 6,
          "collapsed day unions the disjoint native keys")
    published = out.get("reportRows") or []
    source_rows = raw_rows(inv)
    check(checks, len(published) == len(source_rows), "one published row per raw report row")
    fields = {"file", "row", "rawTime", "reportTimeUtc", "rowStatus",
              "h1Present", "h2Present", "qualityStatus", "raw"}
    check(checks, published and fields <= set(published[0]),
          "published row keeps status/presence/quality/raw separately")
    # independent conflict count: same normalized UTC instance, disagreeing content
    slots = {}
    for _, _, utc, row in source_rows:
        if utc is None:
            continue
        slots.setdefault(utc, []).append(row)
    conflicts = 0
    for group in slots.values():
        contents = {(r.get("h1M"), r.get("h2M"), r.get("quality")) for r in group}
        if len(group) > 1 and len(contents) > 1:
            conflicts += len(group)
    check(checks, len([r for r in published if r.get("rowStatus") == "conflicting_slot"]) == conflicts,
          "conflicting_slot count follows independent normalization (%d)" % conflicts)
    raw_q = [r for r in published if (r.get("raw") or {}).get("q") == 9
             and (r.get("raw") or {}).get("lM") == 9999]
    check(checks, raw_q and raw_q[0].get("h1Present") in (True, False),
          "raw Q/L preserved and return presence is a separate boolean")
    check(checks, len(out.get("missingFiles") or []) == 1,
          "declared missing file kept separate from absent slots")
    ledger = out.get("ledger") or {}
    check(checks, out.get("ledgerChecksum") == digest(ledger),
          "ledgerChecksum is canonical JSON of the published ledger")
    check(checks, "labels" not in canon(ledger) and "predictions" not in canon(ledger),
          "no labels or predictions in the ledger")
    joins = {j.get("key"): j for j in out.get("joins", [])}
    cross = joins.get("2025-06-03T00:00:00Z") or {}
    check(checks, cross.get("disposition") not in (None, "scored_candidate")
          and cross.get("reportTimeUtc") == "2025-06-02T23:59:58.000Z",
          "UTC-midnight cross-split join retained and excluded, not bypassed")
    conflict_key = joins.get("2025-06-01T06:00:00Z") or {}
    check(checks, conflict_key.get("disposition") not in (None, "scored_candidate")
          and conflict_key.get("reason"),
          "a conflicting slot is not bypassed for a valid-looking member")

    # Dedup proof: recompute the candidate joins from raw report rows; do not
    # read the builder's exclusion list. Two held-out targets join one slot.
    heldout = set((out.get("split") or {}).get("heldout") or [])
    candidate = {}
    for key in [k["key"] for k in inv["ledger"]["keys"]
                if k["key"][:10] in heldout]:
        kd = datetime.fromisoformat(key.replace("Z", "+00:00"))
        best = None
        for report in inv["reports"]:
            for row in report.get("rows", []):
                try:
                    rd = parse_report_time(row["rawTime"])
                except ValueError:
                    continue
                delta = abs((rd - kd).total_seconds())
                if delta <= 7.5 and (best is None or delta < best[0]
                                     or (delta == best[0] and kd < best[1])):
                    best = (delta, kd, rd)
        if best is not None:
            slot = best[2]
            prev = candidate.get(slot)
            if prev is None or best[0] < prev[0] or (best[0] == prev[0]
                                                    and kd < prev[1]):
                candidate[slot] = (best[0], kd, key)
    winner = candidate.get(datetime(2025, 6, 3, 6, 0, tzinfo=timezone.utc))
    check(checks, winner is not None
          and winner[2] == "2025-06-03T06:00:00Z",
          "dedup winner is the smallest |delta|, then earlier stereo instant")
    loser = joins.get("2025-06-03T06:00:07.500Z") or {}
    check(checks, loser.get("disposition") == "duplicate_slot"
          and loser.get("reportTimeUtc") == "2025-06-03T06:00:00.000Z"
          and loser.get("reason"),
          "loser keeps its own duplicate_slot disposition and reason")
    check(checks, loser.get("disposition") != "scored_candidate"
          and "2025-06-03T06:00:07.500Z"
          not in [k["key"] for k in out["ledger"]["keys"]
                  if k.get("disposition") == "target"],
          "loser is absent from the height-scoring ledger set")
    ref_rows = [r for report in inv["reports"]
                for r in report.get("rows", [])
                if r.get("rawTime") == "2025-06-03 09:00:00"]
    check(checks, ref_rows and ref_rows[0].get("h1M") == 1500
          and ref_rows[0].get("h2M") == 1490,
          "the shared slot has a numeric reference, so scoring the loser would add a height row")


def run_ac2(checks):
    inv = load("census.json")
    out = product.run_census(inv)
    counts = out.get("denominators") or {}
    expected = {"listedPairs": 20, "cacheMembers": 1, "testedDecodes": 38,
                "decodeFailures": 0, "processedPairs": 19, "decodedImages": 38}
    for key, value in expected.items():
        check(checks, counts.get(key) == value,
              "denominators.%s == %r (got %r)" % (key, value, counts.get(key)))
    days = out.get("days") or []
    for key in ("listedPairs", "cacheMembers", "testedDecodes", "decodeFailures",
                "processedPairs"):
        check(checks, sum(d.get(key, 0) for d in days) == expected[key],
              "day %s sums to the total" % key)
    check(checks, refuses(lambda: product.run_census(load("census_bad_duplicate.json"))),
          "duplicate decoded-image identity is invalid input")
    check(checks, counts.get("testedDecodes") != counts.get("cacheMembers"),
          "a cache entry is not counted as a decode")


# ---------------- AC-3 / AC-4 ----------------

def run_ac3(checks):
    scene = load("local_complete.json")
    out = product.run_local(scene)
    check(checks, out.get("schemaVersion") == 2, "schemaVersion 2")
    ids = [p.get("id") for p in out.get("points", [])]
    all_ids = {m["id"] for m in scene["matches"]}
    check(checks, ids and set(ids) <= all_ids, "point ids are actual input match identities")
    check(checks, not (set(ids) & set(scene["rejectedMatchIds"])),
          "rejected matches do not survive as 3D points")
    est = out.get("estimateM")
    check(checks, est is not None and abs(est - scene["expectedHeightM"]) <= scene["tolM"],
          "independent off-axis height recovered within %.1f m" % scene["tolM"])
    check(checks, out.get("envelope", {}).get("incomplete") is False,
          "complete perturbation set gives a complete envelope")
    check(checks, out.get("envelope", {}).get("widthM", 0) > 0,
          "declared perturbation gives a positive width")


def run_ac4(checks):
    incomplete = load("local_incomplete.json")
    out = product.run_local(incomplete)
    check(checks, out.get("envelope", {}).get("incomplete") is True,
          "a lost pose makes the envelope incomplete, not narrower")
    sens = {p.get("id"): p for p in out.get("sensitivity", [])}
    check(checks, sens.get("pose_lost", {}).get("complete") is False,
          "pose-lost perturbation is exposed as incomplete")
    complete = load("local_complete.json")
    out2 = product.run_local(complete)
    s2 = {p.get("id"): p for p in out2.get("sensitivity", [])}
    nominal, wide = s2.get("nominal", {}), s2.get("wide", {})
    check(checks, nominal.get("widthM") is not None and wide.get("widthM") is not None,
          "nominal and widened envelopes are measured separately")
    if nominal.get("widthM") is not None and wide.get("widthM") is not None:
        check(checks, wide["widthM"] >= nominal["widthM"],
              "widening perturbation cannot narrow the envelope")
    layers = product.run_local(load("local_two_layers.json"))
    heights = [c.get("heightM") for c in layers.get("candidates", [])
               if c.get("heightM") is not None]
    for want in load("local_two_layers.json")["expectedLayersM"]:
        check(checks, any(abs(h - want) <= 20.0 for h in heights),
              "locally distinct layer %.0f m retained" % want)
    hole = product.run_local(load("local_hole.json"))
    check(checks, hole.get("verdict") == "abstain",
          "sampled ring around an empty centre abstains")


# ---------------- AC-5 / AC-6 ----------------

def run_ac5(checks):
    verdicts = {"overlap_hit": "hit", "overlap_tilted_hit": "hit",
                "overlap_partial_empty": "indeterminate",
                "overlap_full_empty": "miss", "overlap_disjoint": "indeterminate",
                "overlap_mask_edge": "indeterminate",
                "overlap_mixed_window": "indeterminate",
                "overlap_touching_window": "indeterminate",
                "overlap_common_window": "hit"}
    for name, want in verdicts.items():
        out = product.run_overlap(load(name + ".json"))
        check(checks, out.get("verdict") == want,
              "%s verdict %r == %r" % (name, out.get("verdict"), want))
    hit = product.run_overlap(load("overlap_hit.json"))
    tilted = product.run_overlap(load("overlap_tilted_hit.json"))
    h = (hit.get("hypotheses") or [{}])[0].get("footprintRadiusM")
    t = (tilted.get("hypotheses") or [{}])[0].get("footprintRadiusM")
    check(checks, h and t and t > 1.15 * h,
          "tilted cone section is wider than the untilted footprint (got %r vs %r)" % (h, t))
    check(checks, (hit.get("hypotheses") or [{}])[0].get("views", {}).get("c1", {}).get("support") is True
          and (hit.get("hypotheses") or [{}])[0].get("views", {}).get("c2", {}).get("support") is True,
          "per-camera support on the same observed disc")


def run_ac6(checks):
    out = product.run_overlap(load("overlap_unknown_window.json"))
    check(checks, out.get("geometricVerdict") == "hit",
          "geometry is tabulated under map assumptions")
    check(checks, out.get("verdict") == "indeterminate",
          "unknown acquisition window gates the acquisition verdict")
    check(checks, out.get("verified") is False, "overlap never verifies CBH")
    one_view = {"schemaVersion": 2, "datum": "fixture-local",
                "cameras": [load("overlap_hit.json")["cameras"][0]],
                "beam": load("overlap_hit.json")["beam"],
                "hypotheses": load("overlap_hit.json")["hypotheses"],
                "surfaces": load("overlap_hit.json")["surfaces"]}
    check(checks, refuses(lambda: product.run_overlap(one_view)),
          "exactly two explicit cameras are required")


# ---------------- AC-7 / AC-8 ----------------

def run_ac7(checks):
    bench, ref = load("benchmark.json"), load("reference.json")
    out = product.run_evaluate(bench, ref)
    check(checks, out.get("inferenceUnit") == "day", "inference unit is day")
    check(checks, out.get("perDay")
          and any(d.get("utcDay") == "2025-06-03" for d in out["perDay"]),
          "per-day counts include the held-out day")
    props = out.get("association", {}).get("proposals") or {}
    check(checks, (props.get("hit"), props.get("miss"), props.get("indeterminate"),
                   props.get("missing")) == (8, 1, 2, 3),
          "proposal counts including missing predictions (got %r)" % (props,))
    check(checks, refuses(lambda: product.run_evaluate(load("benchmark_bad_checksum.json"), ref)),
          "bad lockChecksum refused")
    check(checks, refuses(lambda: product.run_evaluate(
        load("benchmark_archive_inline_reference.json"), ref)),
        "archive benchmark with inline reference refused")
    check(checks, refuses(lambda: product.run_evaluate(
        load("benchmark_duplicate_label.json"), ref)),
        "duplicate label identity refused")
    zero = load("benchmark_zero_evidence.json")
    ins = product.run_evaluate(zero, ref)
    check(checks, ins.get("result") == "insufficient_independent_evidence",
          "zero shared bases give an explicit insufficiency")
    check(checks, ins.get("heights") is None and ins.get("verifiedSharedCBH") is False,
          "no height metric and no verification without evidence")
    # CLI read order: bad lock with an absent reference must fail on the lock first
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    bad = subprocess.run([sys.executable, "-m", "cbh.archive_benchmark", "evaluate",
                          "--input", str(HERE / "fixtures" / "benchmark_bad_checksum.json"),
                          "--reference", "/nonexistent/reference.json"],
                         cwd=str(ROOT), env=env, text=True, capture_output=True)
    msg = ((bad.stdout or "") + (bad.stderr or "")).lower()
    check(checks, bad.returncode == 2 and ("lock" in msg or "integrity" in msg
                                           or "checksum" in msg)
          and "reference file" not in msg and "does not exist" not in msg,
          "bad lock message names the integrity check, not the absent reference path")
    good = subprocess.run([sys.executable, "-m", "cbh.archive_benchmark", "evaluate",
                           "--input", str(HERE / "fixtures" / "benchmark.json"),
                           "--reference", "/nonexistent/reference.json"],
                          cwd=str(ROOT), env=env, text=True, capture_output=True)
    gmsg = ((good.stdout or "") + (good.stderr or "")).lower()
    check(checks, good.returncode == 2 and ("reference" in gmsg or "no such file" in gmsg),
          "a valid lock then fails on the missing reference")


def enumerate_association(bench):
    labels = {row["key"]: row for row in bench["labels"]}
    preds = {row["key"]: row for row in bench["predictions"]}
    tp = fp = fn = tn = unknown = pos_abs = neg_abs = missing = 0
    held = set(bench["ledger"]["split"]["heldout"])
    for row in bench["ledger"]["keys"]:
        key = row["key"]
        if row["utcDay"] not in held:
            continue
        label = labels.get(key, {}).get("label", "unknown")
        pred = preds.get(key)
        if pred is None:
            missing += 1
            if label == "shared_base":
                fn += 1
                pos_abs += 1
            elif label != "unknown":
                neg_abs += 1
            else:
                unknown += 1
            continue
        hit = pred.get("proposal") == "hit"
        if label == "unknown":
            unknown += 1
        elif label == "shared_base":
            if hit and pred.get("surfaceId") == labels[key]["evidence"].get("surfaceId"):
                tp += 1
            elif hit:
                # wrong surface: one false proposal AND one missed positive,
                # counted once in the key denominator
                fp += 1
                fn += 1
            else:
                fn += 1
                if pred.get("proposal") == "indeterminate":
                    pos_abs += 1
        else:
            if hit:
                fp += 1
            else:
                if pred.get("proposal") == "indeterminate":
                    neg_abs += 1
                else:
                    tn += 1
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "unknown": unknown,
            "positiveAbstentions": pos_abs, "negativeAbstentions": neg_abs,
            "missing": missing}


def run_ac8(checks):
    bench, ref = load("benchmark.json"), load("reference.json")
    out = product.run_evaluate(bench, ref)
    exp = enumerate_association(bench)
    a = out.get("association") or {}
    for key in ("tp", "fp", "fn", "tn", "unknown"):
        check(checks, a.get(key) == exp[key],
              "association.%s == %r (got %r)" % (key, exp[key], a.get(key)))
    check(checks, a.get("positiveAbstentions") == exp["positiveAbstentions"],
          "positive abstention counted against recall")
    check(checks, a.get("negativeAbstentions") == exp["negativeAbstentions"],
          "negative abstention is not a true negative")
    precision = exp["tp"] / (exp["tp"] + exp["fp"])
    recall = exp["tp"] / (exp["tp"] + exp["fn"])
    check(checks, abs((a.get("precision") or 0) - precision) < 1e-9,
          "precision independently enumerated")
    check(checks, abs((a.get("recall") or 0) - recall) < 1e-9,
          "recall independently enumerated")
    heights = out.get("heights") or {}
    check(checks, heights.get("n") == 2,
          "only correct comparable hits enter heights (selected H2 null when H1 is valid)")
    check(checks, abs((heights.get("medianSignedErrorM") or 0)) < 1e-6,
          "median signed error is stereo minus reference (zero-error base)")
    check(checks, abs((heights.get("maeM") or 0)) < 1e-9
          and abs((heights.get("rmseM") or 0)) < 1e-9,
          "zero-error base has exact MAE and RMSE of zero")
    check(checks, abs((heights.get("intervalCoverage") or 0) - 1.0) < 1e-9,
          "every selected reference lies inside its conditional interval")
    check(checks, heights.get("intervalCount") == 2
          and heights.get("intervalCoverageMeaning"),
          "interval count and meaning published")
    # fixture-level donor checks: previous day, world XY shift, no midnight crossing
    arms = bench["controls"]
    foreign = arms["foreign_day_reference"]
    donor_day = foreign["definition"].get("donorUtcDay")
    check(checks, donor_day == "2025-06-02", "foreign donor is the actual previous UTC day")
    check(checks, all(row.get("reportTimeUtc") is None
                      or row["reportTimeUtc"].startswith(donor_day)
                      or row.get("reason") == "donor_crosses_midnight"
                      for row in foreign["rows"]),
          "foreign rows use the donor day or are explicit missing/unusable")
    check(checks, any(row.get("reason") == "no_return" for row in foreign["rows"]),
          "explicit no-return donor recorded")
    shift = arms["spatially_shifted_beam"]["definition"].get("shiftWorldM")
    check(checks, isinstance(shift, list) and len(shift) == 3,
          "shifted beam uses a fixed world-frame XY/Z vector, not a scalar")
    clock = arms["fixed_same_day_clock_shift"]
    check(checks, clock["definition"].get("offsetS") == 10.0,
          "same-day clock arm has the fixed signed offsetS")
    check(checks, any(row.get("reason") == "invalid_cross_midnight" for row in clock["rows"]),
          "cross-midnight clock donor recorded as invalid")
    # independently vary binding: a misbound evidence slot cannot be a known label
    misbound = product.run_evaluate(load("benchmark_misbound_label.json"), ref)
    mb = misbound.get("association") or {}
    check(checks, mb.get("tp") == exp["tp"],
          "misbound evidence does not change TP: the wrong-surface hit was never TP")
    check(checks, mb.get("fp") == exp["fp"] - 1 and mb.get("fn") == exp["fn"] - 1
          and mb.get("unknown") == exp["unknown"] + 1,
          "misbound key/slot evidence becomes unknown and leaves FP/FN")
    # frozen report slots and schedule-recomputed donors
    catalog = load("report_slots.json")
    slot_state = {s["reportTimeUtc"]: s["state"] for s in catalog["slots"]}
    ledger_by_key = {row["key"]: row for row in bench["ledger"]["keys"]}
    check(checks, [row["key"] for row in bench["ledger"]["keys"]]
          == sorted(row["key"] for row in bench["ledger"]["keys"]),
          "ledger keys are sorted")
    for row in bench["ledger"]["keys"]:
        if row["key"] == "2025-06-03T06:55:00Z":
            check(checks, row["reportTimeUtc"] is None,
                  "independent clock-only key has no nominal slot")
        else:
            check(checks, row["reportTimeUtc"] in slot_state,
                  "ledger slot %s exists in the frozen report catalog"
                  % row["reportTimeUtc"])
    key4 = ledger_by_key["2025-06-03T06:40:00Z"]
    check(checks, key4["reportTimeUtc"] == "2025-06-03T06:39:58.000Z"
          and slot_state.get(key4["reportTimeUtc"]) == "no_return",
          "the designated unusable nearest slot is retained, not bypassed")

    def key_dt(key):
        return datetime.strptime(key, "%Y-%m-%dT%H:%M:%SZ")

    def expected_donor(key, kind, offset_s=0, donor_day=None):
        base = key_dt(key)
        if kind == "clock_shift":
            return (base + timedelta(seconds=offset_s))
        if kind in ("direct", "footprint", "shifted_beam"):
            return (base + timedelta(seconds=2))
        if kind == "foreign_day":
            day = datetime.strptime(donor_day, "%Y-%m-%d").date()
            return (base.replace(year=day.year, month=day.month, day=day.day)
                    + timedelta(seconds=2))
        raise AssertionError(kind)

    def fmt(value):
        return value.strftime("%Y-%m-%dT%H:%M:%S.000Z")

    def parse_stamp(value):
        for pattern in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S.000Z",
                        "%Y-%m-%dT%H:%M:%S.%fZ"):
            try:
                return datetime.strptime(value, pattern)
            except ValueError:
                pass
        raise ValueError(value)

    def nearest_slot(query):
        q = parse_stamp(query)
        best = None
        for slot in catalog["slots"]:
            st = parse_stamp(slot["reportTimeUtc"])
            delta = abs((st - q).total_seconds())
            if delta <= 7.5 and (best is None or delta < best[0]
                                 or (delta == best[0] and st < best[1])):
                best = (delta, st, slot["reportTimeUtc"])
        return best[2] if best else None

    arms = bench["controls"]
    direct_pred = {p["key"]: p for p in bench["predictions"]}
    heldout_keys = [row["key"] for row in bench["ledger"]["keys"]
                    if row["utcDay"] in bench["ledger"]["split"]["heldout"]]
    for arm_name, arm in arms.items():
        definition = arm.get("definition", {})
        kind = definition.get("kind")
        check(checks, len(arm["rows"]) == len(bench["ledger"]["keys"]),
              "%s has one row per target including development" % arm_name)
        for row in arm["rows"]:
            key = row["key"]
            if kind in ("direct", "footprint", "shifted_beam"):
                selected = nearest_slot(key)
                check(checks, ledger_by_key[key]["reportTimeUtc"] == selected,
                      "%s ledger slot is the nearest catalog slot: %s"
                      % (arm_name, key))
                state = slot_state.get(selected)
                check(checks, row["reportTimeUtc"] == selected,
                      "%s zero-lag row retains the selected slot timestamp: %s"
                      % (arm_name, key))
                if selected is None:
                    check(checks, row.get("reason") == "missing_slot"
                          and row["reportTimeUtc"] is None,
                          "%s zero-lag row keeps the missing-slot state: %s"
                          % (arm_name, key))
                elif state != "valid":
                    check(checks, row.get("reason") == state
                          and row.get("proposal") == "indeterminate",
                          "%s zero-lag row keeps the unusable state: %s"
                          % (arm_name, key))
                continue
            if kind == "clock_shift":
                query = fmt(expected_donor(key, kind, definition.get("offsetS", 0)))
                if query[:10] != key[:10]:
                    check(checks, row["reportTimeUtc"] is None
                          and row.get("reason") == "invalid_cross_midnight"
                          and row.get("proposal") == "indeterminate",
                          "midnight-crossing clock donor is null and not looked up: %s"
                          % key)
                else:
                    check(checks, row["reportTimeUtc"] == nearest_slot(query),
                          "clock donor recomputed from stereo key and query: %s" % key)
                continue
            donor_day = definition.get("donorUtcDay")
            donor = fmt(expected_donor(key, kind, 0, donor_day))
            if donor[:10] != donor_day:
                check(checks, row["reportTimeUtc"] is None
                      and row.get("reason") == "donor_crosses_midnight",
                      "foreign donor outside the donor cohort is null: %s" % key)
                continue
            donor = nearest_slot(donor)
            state = slot_state.get(donor)
            if state is None:
                check(checks, row["reportTimeUtc"] is None
                      and row.get("reason") == "missing_donor",
                      "foreign missing donor is null: %s" % key)
            elif state != "valid":
                check(checks, row["reportTimeUtc"] == donor
                      and row.get("reason") == state,
                      "foreign unusable donor retains timestamp and state: %s" % key)
            else:
                check(checks, row["reportTimeUtc"] == donor,
                      "foreign donor recomputed from key and schedule: %s" % key)
    for row in arms["direct_zero_lag"]["rows"]:
        if row["key"] == "2025-06-03T06:55:00Z":
            check(checks, row["proposal"] == "indeterminate"
                  and row["reportTimeUtc"] is None
                  and row.get("reason") == "missing_slot",
                  "a row without a donor slot is indeterminate, not a hit")
            continue
        pred = direct_pred.get(row["key"])
        if pred is not None:
            check(checks, (row["proposal"], row["surfaceId"], row["heightM"],
                           row["intervalM"])
                  == (pred["proposal"], pred["surfaceId"], pred["heightM"],
                      pred["intervalM"]),
                  "direct arm row equals the locked prediction including interval")
    # per-arm availability and usability are independent of the direct arm
    slot_state = {s["reportTimeUtc"]: s["state"] for s in catalog["slots"]}
    heldout_keys = [row["key"] for row in bench["ledger"]["keys"]
                    if row["utcDay"] in bench["ledger"]["split"]["heldout"]]
    available_sets, usable_sets = {}, {}
    for arm_name, arm in arms.items():
        rows = [row for row in arm["rows"] if row["key"] in heldout_keys]
        available_sets[arm_name] = {row["key"] for row in rows
                                    if row.get("reportTimeUtc") is not None}
        usable_sets[arm_name] = {row["key"] for row in rows
                                 if row.get("reportTimeUtc") is not None
                                 and slot_state.get(row["reportTimeUtc"]) == "valid"
                                 and row.get("proposal") in ("hit", "miss")}
    expected_available = {"direct_zero_lag": 13, "footprint_zero_lag": 13,
                           "spatially_shifted_beam": 13,
                           "fixed_same_day_clock_shift": 12,
                           "foreign_day_reference": 12}
    expected_usable = {"direct_zero_lag": 8, "footprint_zero_lag": 9,
                        "spatially_shifted_beam": 8,
                        "fixed_same_day_clock_shift": 9,
                        "foreign_day_reference": 7}
    product_availability = (out.get("controls") or {}).get("availability") or {}
    for arm_name in arms:
        check(checks, len(available_sets[arm_name]) == expected_available[arm_name],
              "%s available == %d (got %d)"
              % (arm_name, expected_available[arm_name],
                 len(available_sets[arm_name])))
        check(checks, len(usable_sets[arm_name]) == expected_usable[arm_name],
              "%s usable == %d (got %d)"
              % (arm_name, expected_usable[arm_name],
                 len(usable_sets[arm_name])))
        published = product_availability.get(arm_name) or {}
        check(checks, published.get("available") == expected_available[arm_name]
              and published.get("usable") == expected_usable[arm_name],
              "%s publishes availability %d/%d (got %r)"
              % (arm_name, expected_available[arm_name],
                 expected_usable[arm_name], published))
        day = (published.get("perDay") or {}).get("2025-06-03") or {}
        check(checks, day.get("available") == expected_available[arm_name]
              and day.get("usable") == expected_usable[arm_name],
              "%s per-day availability matches" % arm_name)
    common = set.intersection(*usable_sets.values())
    got = out.get("controls", {}).get("commonKeys")
    got_set = set(got if isinstance(got, list) else
                  [row.get("key") for row in (got or []) if isinstance(row, dict)])
    check(checks, got_set == common,
          "all-arm common keys independently intersected from frozen slots (%r)" % sorted(common))
    dev = ledger_by_key.get("2025-06-01T06:00:00Z")
    check(checks, dev is not None and dev["utcDay"] not in bench["ledger"]["split"]["heldout"],
          "a genuine development decoy is in the ledger")
    check(checks, out.get("association", {}).get("tp") == 4,
          "the development decoy is not scored when the split is respected")
    check(checks, heights.get("n") == 2
          and (a.get("tp") or 0) - (heights.get("n") or 0) == 2,
          "association TP and comparable heights differ by the no-reference hits")
    # independently vary binding: a misbound evidence slot cannot be a known label
    misbound = product.run_evaluate(load("benchmark_misbound_label.json"), ref)
    mb = misbound.get("association") or {}
    check(checks, mb.get("tp") == exp["tp"],
          "misbound evidence does not change TP: the wrong-surface hit was never TP")
    check(checks, mb.get("fp") == exp["fp"] - 1 and mb.get("fn") == exp["fn"] - 1
          and mb.get("unknown") == exp["unknown"] + 1,
          "misbound key/slot evidence becomes unknown and leaves FP/FN")
    nominal = product.run_evaluate(load("benchmark_nominal_evidence.json"), ref)
    check(checks, nominal.get("verifiedSharedCBH") is False,
          "nominal evidence never verifies")
    synth = product.run_evaluate(load("benchmark_synthetic.json"), ref)
    check(checks, synth.get("verifiedSharedCBH") is False,
          "synthetic evidence never verifies archive CBH")
    # +100 m bias: association unchanged, height error shifts by 100 m
    b = product.run_evaluate(load("benchmark_bias.json"), ref)
    bh = b.get("heights") or {}
    check(checks, abs((bh.get("medianSignedErrorM") or 0) - 100.0) < 1e-6
          and abs((bh.get("maeM") or 0) - 100.0) < 1e-6
          and abs((bh.get("rmseM") or 0) - 100.0) < 1e-6,
          "exact +100 m bias on the zero-error base")
    check(checks, (b.get("association") or {}).get("tp") == a.get("tp"),
          "bias leaves locked association unchanged")
    # symmetric jitter: median unchanged, absolute/RMSE up, association unchanged
    jitter = product.run_evaluate(load("benchmark_jitter.json"), ref)
    jh = jitter.get("heights") or {}
    check(checks, abs((jh.get("medianSignedErrorM") or 0)
                      - (heights.get("medianSignedErrorM") or 0)) < 1e-6,
          "balanced jitter leaves the median signed error unchanged")
    check(checks, abs((jh.get("maeM") or 0) - 5.0) < 1e-6
          and abs((jh.get("rmseM") or 0) - 5.0) < 1e-6,
          "balanced jitter gives exact MAE 5 m and RMSE 5 m")
    check(checks, (jitter.get("association") or {}).get("tp") == a.get("tp"),
          "jitter leaves association unchanged")
    # selective attrition: fewer scored keys can improve the height metric
    att_base = (product.run_evaluate(load("benchmark_attrition_base.json"), ref)
                .get("heights") or {})
    att = product.run_evaluate(load("benchmark_attrition.json"), ref)
    ah = att.get("heights") or {}
    check(checks, abs((att_base.get("maeM") or 0) - 25.0) < 1e-6
          and abs((att_base.get("medianSignedErrorM") or 0) - (-15.0)) < 1e-6,
          "attrition base has exact MAE 25 m and median -15 m")
    check(checks, ah.get("n") == 1 and abs((ah.get("maeM") or 0) - 10.0) < 1e-6,
          "selective attrition scores one key with MAE 10 m")
    sparse = load("benchmark_sparse_control.json")
    check(checks, len(sparse["controls"]["footprint_zero_lag"]["rows"]) == 2,
          "sparse control is a separate mutation, not the nominal arm")
    sparse_out = product.run_evaluate(sparse, ref)
    sparse_common = set(sparse_out.get("controls", {}).get("commonKeys") or [])
    check(checks, sparse_common < got_set,
          "sparse control shrinks the product's common set")
    invalid = load("benchmark_invalid_control.json")
    check(checks, any(r.get("reason") == "missing_donor"
                      for r in invalid["controls"]["fixed_same_day_clock_shift"]["rows"]),
          "invalid control is a separate mutation with an explicit missing donor")
    invalid_out = product.run_evaluate(invalid, ref)
    invalid_common = set(invalid_out.get("controls", {}).get("commonKeys") or [])
    check(checks, invalid_common < got_set,
          "invalid control shrinks the product's common set")
    # a false hit on a known negative lowers precision; removing it raises precision
    neg = product.run_evaluate(load("benchmark_negative_miss.json"), ref)
    check(checks, (neg.get("association") or {}).get("precision")
          > (a.get("precision") or 0),
          "removing the false hit on a known negative raises precision")


SPECS = [("AC-1", "census v2 keeps rows, conflicts and the ledger", run_ac1),
         ("AC-2", "census v2 keeps denominators separate and refuses duplicates", run_ac2),
         ("AC-3", "local v2 keeps real identities and a complete envelope", run_ac3),
         ("AC-4", "local v2 exposes incomplete perturbations and distinct layers", run_ac4),
         ("AC-5", "finite tilted/masked footprint separates hit, exclusion and indeterminate", run_ac5),
         ("AC-6", "overlap gates on acquisition and never verifies", run_ac6),
         ("AC-7", "locked evaluation refuses bad input and isolates the reference", run_ac7),
         ("AC-8", "locked evaluation enumerates association before height error", run_ac8)]


def main():
    selected = ""
    if "--case" in sys.argv:
        selected = sys.argv[sys.argv.index("--case") + 1].upper()
    chosen = [s for s in SPECS if not selected or s[0] == selected]
    if not chosen:
        print("no such case: " + selected)
        return 2
    for cid, name, fn in chosen:
        case(cid, name, fn)
    failures = sum(1 for c in CASES if not c["ok"])
    for c in CASES:
        print("%s %s: %s (%d checks)" % ("PASS" if c["ok"] else "FAIL",
                                         c["id"], c["name"], c["checks"]))
        for message in c["failures"]:
            print("    - " + message)
    path = os.environ.get("CASE_SUMMARY")
    if path:
        Path(path).write_text(json.dumps({"metrics": {
            "failures": failures, "passed": len(CASES) - failures,
            "total": len(CASES)}}) + "\n")
    print("CASE_SUMMARY " + json.dumps({"suite": "cbh-acceptance-v2",
                                        "total": len(CASES),
                                        "passed": len(CASES) - failures,
                                        "failures": failures}))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
