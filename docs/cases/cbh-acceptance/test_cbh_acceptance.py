#!/usr/bin/env python3
"""Independent acceptance driver for the CBH archive benchmark (AC-1..AC-8).

PROOF:
Behavior: The public archive-benchmark surface (run_census, run_local,
run_overlap, run_evaluate) keeps DOL-2 row states and exact bounded joins,
recovers a constructed off-axis height with the archived crop transform,
refuses degenerate or unsupported geometry, separates beam hit/miss/
indeterminate, scores only held-out independently labelled shared bases, and
keeps correspondence independent of reference heights.
Fails when: a product flattens H1/H2 or fills join gaps, applies the paraxial
formula or forgets the crop-origin lift, averages two coherent layers or
extrapolates a distant plane, treats a ring hole/one camera as a hit, tunes
correspondence on reference heights, or reports an accuracy metric with zero
shared bases.
Production path: cbh.archive_benchmark and `python -m cbh.archive_benchmark`
(see docs/cases/cbh-acceptance/CONTRACT.md).

Run from the repository root:
    python docs/cases/cbh-acceptance/test_cbh_acceptance.py

It imports the public product surface only and compares the result with
fixtures/*.json and expected/oracle.json. The oracle is built from the protocol
and the fixture construction, never from the product implementation.
CASE_SUMMARY is the last stdout line.

CASE_NEGATIVE_CONTROL=<name> poisons the oracle so the driver must fail: that is
the driver's own self-check, not acceptance evidence. The wrong-product red runs
this same command in a tree whose src/cbh/archive_benchmark is a plausible but
incorrect implementation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CONTROL = os.environ.get("CASE_NEGATIVE_CONTROL", "")
sys.path.insert(0, str(ROOT / "src"))


def load(name):
    return json.loads((HERE / "fixtures" / name).read_text())


ORACLE = json.loads((HERE / "expected" / "oracle.json").read_text())
if CONTROL:
    ORACLE["local_valid"]["heightM"] += 500.0
    ORACLE["census"]["reportRows"]["noReturn"] += 1
    ORACLE["evaluate_scored"]["precision"] = 1.0

try:
    from cbh import archive_benchmark as product
    IMPORT_ERROR = None
except Exception as exc:  # noqa: BLE001 - the message is the evidence
    product = None
    IMPORT_ERROR = "%s: %s" % (type(exc).__name__, exc)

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
    ok = all(c[0] for c in checks)
    CASES.append({"id": cid, "name": name, "ok": ok,
                  "checks": len(checks),
                  "failures": [m for good, m in checks if not good]})


def check(checks, condition, message):
    checks.append((bool(condition), message))


def close(a, b, tol=1e-6):
    if a is None and b is None:
        return True
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def width(envelope):
    return float(envelope.get("widthM") or 0.0)


def run_case_1(checks):
    out = product.run_census(load("census.json"))
    exp = ORACLE["census"]
    check(checks, out.get("stage") == "census", "stage is census")
    got_rows = out.get("counts", {}).get("reportRows", {})
    for key, value in exp["reportRows"].items():
        check(checks, got_rows.get(key) == value,
              "counts.reportRows[%s] == %r (got %r)" % (key, value, got_rows.get(key)))
    joins = {j["key"]: j for j in out.get("joins", [])}
    for e in exp["joins"]:
        g = joins.get(e["key"])
        check(checks, g is not None, "join present for %s" % e["key"])
        if g is None:
            continue
        check(checks, g.get("disposition") == e["disposition"],
              "%s disposition %r == %r" % (e["key"], g.get("disposition"), e["disposition"]))
        check(checks, g.get("reportRow") == e["reportRow"],
              "%s reportRow %r == %r" % (e["key"], g.get("reportRow"), e["reportRow"]))
        check(checks, close(g.get("deltaSeconds"), e["deltaSeconds"], 1e-9),
              "%s delta %r == %r" % (e["key"], g.get("deltaSeconds"), e["deltaSeconds"]))
        check(checks, g.get("reportTimeUtc") == e["reportTimeUtc"],
              "%s reportTimeUtc %r == %r" % (e["key"], g.get("reportTimeUtc"), e["reportTimeUtc"]))
    # The Z row must not be shifted by +3 h, the cross-midnight row must join,
    # the 7.5 s edge must be inclusive and 8 s must not interpolate.
    check(checks, joins.get("2025-06-01T09:00:00Z", {}).get("reportTimeUtc")
          == "2025-06-01T09:00:00.000Z", "a raw Z time stays UTC")
    check(checks, joins.get("2025-06-01T20:59:57Z", {}).get("disposition")
          == "scored_candidate", "join crosses UTC midnight")
    check(checks, joins.get("2025-06-01T06:05:07.500Z", {}).get("disposition")
          == "scored_candidate", "7.5 s edge is inclusive")
    check(checks, joins.get("2025-06-01T06:05:08Z", {}).get("disposition")
          == "unmatched", "8 s is not filled by interpolation")
    check(checks, len(out.get("joins", [])) == 15, "one join per processed pair")
    near = joins.get("2025-06-01T06:03:01Z", {})
    check(checks, near.get("reportRow") == 13 and near.get("rowState") == "noReturn",
          "the nearest no-return row is kept, not replaced by a nearby valid row")
    check(checks, (near.get("raw") or {}).get("lM") == 3
          and (near.get("raw") or {}).get("q") == 2,
          "raw L and Q of the chosen row are preserved")
    check(checks, joins.get("2025-06-03T00:00:00Z", {}).get("disposition")
          == "cross_split_excluded", "a true UTC-midnight report day crossing is excluded")
    check(checks, joins.get("2025-06-02T20:59:58Z", {}).get("disposition")
          == "scored_candidate", "an MSK-midnight row inside the same UTC day still scores")


def run_case_2(checks):
    inv = load("census.json")
    out = product.run_census(inv)
    exp = ORACLE["census"]
    split = out.get("split", {})
    check(checks, split.get("order") == [d["utcDay"] for d in inv["days"]],
          "split order is the listed day order")
    check(checks, split.get("heldout") == exp["splitHeldout"],
          "heldout is every third listed day: %r" % exp["splitHeldout"])
    for d in out.get("days", []):
        if d.get("utcDay") == "2025-06-04":
            check(checks, d.get("reportRows", {}).get("absentFile") == 1,
                  "declared but absent report file is counted")
    totals = out.get("counts", {})
    decoded_pairs = [p for p in inv["pairs"] if p["decoded"]]
    decoded_images = {(p["devID1"], p["devID2"]) for p in decoded_pairs}
    decoded_images = {img for pair in decoded_images for img in pair}
    expected_counts = {"archives": len(inv["days"]),
                       "listedPairs": sum(len(d["listedPairs"]) for d in inv["days"]),
                       "decodedImages": len(decoded_images),
                       "processedPairs": len(decoded_pairs)}
    for key, expected in expected_counts.items():
        check(checks, totals.get(key) == expected,
              "counts.%s == %r (got %r)" % (key, expected, totals.get(key)))
    day_sum = {k: sum(d["reportRows"].get(k, 0) for d in out.get("days", []))
               for k in exp["reportRows"]}
    check(checks, day_sum == totals.get("reportRows"), "counts reproduce from days")
    sum_unavailable = sum(d.get("unavailable", 0) for d in out.get("days", []))
    check(checks, sum_unavailable == 1,
          "the undecoded listed pair is reported as unavailable, not processed")
    canon = json.dumps({"days": sorted(d["utcDay"] for d in inv["days"]),
                        "keys": sorted(p["key"] for p in inv["pairs"] if p["decoded"])},
                       sort_keys=True, separators=(",", ":"))
    expected_checksum = "sha256:" + hashlib.sha256(canon.encode()).hexdigest()
    check(checks, out.get("ledgerChecksum") == expected_checksum,
          "ledgerChecksum is the frozen day/key ledger digest")


def local(scene, checks, label):
    out = product.run_local(scene)
    check(checks, out.get("stage") == "local", "%s stage is local" % label)
    return out


def candidate_near(out, height, tol):
    return [c for c in out.get("candidates", [])
            if c.get("heightM") is not None and abs(c["heightM"] - height) <= tol]


def run_case_3(checks):
    exp = ORACLE["local_valid"]
    out = local(load("local_valid.json"), checks, "valid")
    check(checks, out.get("verdict") == "supported", "off-axis camera pair is supported")
    near = candidate_near(out, exp["heightM"], exp["tolM"])
    check(checks, bool(near), "recovers the constructed height %.1f m +-%.1f"
          % (exp["heightM"], exp["tolM"]))
    check(checks, out.get("envelope", {}).get("kind") == "conditional",
          "declared uncertainty gives a conditional envelope")
    check(checks, all(p.get("cameraDepthsM") and min(p["cameraDepthsM"]) > 0
                      for p in out.get("points", [])), "all ray depths are forward")
    shifted = local(load("local_shifted_crop.json"), checks, "shifted crop")
    check(checks, candidate_near(shifted, exp["heightM"], exp["tolM"]),
          "crop-origin lift keeps the same height")
    bad = local(load("local_bad_matches.json"), checks, "bad matches")
    check(checks, bad.get("verdict") == "abstain", "incoherent matches abstain")
    check(checks, not [c for c in bad.get("candidates", []) if (c.get("nPoints") or 0) >= 3],
          "incoherent matches produce no supported candidate")
    deg = local(load("local_degenerate.json"), checks, "degenerate")
    check(checks, deg.get("verdict") == "abstain", "near-parallel rays abstain")
    layers = local(load("local_two_layers.json"), checks, "two layers")
    check(checks, bool(candidate_near(layers, 900.0, 20.0)),
          "coherent lower layer is retained")
    check(checks, bool(candidate_near(layers, 1400.0, 20.0)),
          "upper layer is retained separately, not averaged")
    unb = local(load("local_unbounded.json"), checks, "unbounded")
    kind = unb.get("envelope", {}).get("kind")
    check(checks, kind != "calibrated", "unbounded calibration is not called calibrated")
    check(checks, kind in ("uncalibrated", "none"), "unbounded calibration envelope kind")


def run_case_4(checks):
    gap = local(load("local_gap.json"), checks, "gap")
    check(checks, gap.get("verdict") == "abstain", "no support at the query abstains")
    check(checks, not candidate_near(gap, 1200.0, 20.0),
          "a layer 150 m away is not extrapolated to the query")
    ring = local(load("local_ring.json"), checks, "ring")
    check(checks, ring.get("verdict") == "abstain",
          "a dense ring enclosing a hole is not observed at the centre")
    check(checks, not candidate_near(ring, 1200.0, 20.0),
          "the ring does not produce a centre candidate")
    base = load("local_valid.json")
    wide = json.loads(json.dumps(base))
    wide["calibrationUncertainty"] = {
        "focalRelative": 0.02, "rotationRad": 0.002, "apertureM": 0.2}
    a = local(base, checks, "narrow uncertainty")
    b = local(wide, checks, "wide uncertainty")
    check(checks, width(a.get("envelope")) > 0.0,
          "declared perturbation gives a positive-width envelope")
    check(checks, width(b.get("envelope")) >= width(a.get("envelope")) - 1e-9,
          "widening the declared uncertainty cannot narrow the envelope")
    dense = json.loads(json.dumps(base))
    dense["matches"] = [dict(m, id=m["id"] + "-r%d" % r)
                        for r in range(4) for m in base["matches"]]
    d = local(dense, checks, "duplicated density")
    check(checks, width(d.get("envelope")) >= width(a.get("envelope")) - 1e-9,
          "duplicating matches cannot divide the shared camera error and narrow the envelope")


def run_case_5(checks):
    for name, verdict in (("overlap_hit", "hit"), ("overlap_miss", "miss"),
                          ("overlap_mixed", "indeterminate"),
                          ("overlap_hole", "indeterminate"),
                          ("overlap_one_camera", "indeterminate"),
                          ("overlap_disjoint", "indeterminate"),
                          ("overlap_unbounded", "indeterminate")):
        out = product.run_overlap(load(name + ".json"))
        check(checks, out.get("stage") == "overlap", "%s stage is overlap" % name)
        check(checks, out.get("verdict") == verdict,
              "%s verdict %r == %r" % (name, out.get("verdict"), verdict))
    out = product.run_overlap(load("overlap_hit.json"))
    check(checks, all(h.get("hit") is True for h in out.get("hypotheses", [])),
          "hit requires every declared height/pose hypothesis to hit")
    check(checks, out.get("verified") is False,
          "a geometric overlap hit is observability, not verified shared CBH")


def assoc(out):
    return out.get("association", {})


def run_case_6(checks):
    clock = product.run_overlap(load("overlap_unknown_clock.json"))
    check(checks, clock.get("verdict") == "indeterminate",
          "unknown clock cannot yield a hit")
    nominal = product.run_overlap(load("overlap_nominal.json"))
    check(checks, nominal.get("verified") is False,
          "nominal beam is not verified shared CBH")
    unresolved = product.run_overlap(load("overlap_unresolved.json"))
    check(checks, unresolved.get("verdict") == "indeterminate",
          "an unresolved return identity cannot yield a hit")
    bench = load("evaluate_scored.json")
    shifted = load("evaluate_shifted_reference.json")
    a = product.run_evaluate(bench, bench["reference"])
    b = product.run_evaluate(shifted, shifted["reference"])
    for key in ("tp", "fp", "fn", "tn", "unknown", "precision", "recall", "proposalRate"):
        check(checks, assoc(a).get(key) == assoc(b).get(key),
              "association.%s does not depend on reference heights" % key)
    for key in ("eligible", "labeled", "sharedBase", "heldoutEligible"):
        check(checks, a.get("denominators", {}).get(key) == b.get("denominators", {}).get(key),
              "denominators.%s does not depend on reference heights" % key)
    check(checks, a.get("controls", {}).get("commonKeys")
          == b.get("controls", {}).get("commonKeys"),
          "control common subset does not depend on reference heights")
    if a.get("heights") and b.get("heights"):
        delta = (b["heights"].get("medianSignedErrorM", 0)
                 - a["heights"].get("medianSignedErrorM", 0))
        check(checks, close(delta, -200.0, 1e-6),
              "raising reference by 200 m lowers signed error by 200 m")
    nominal_bench = load("evaluate_nominal_reference.json")
    nom = product.run_evaluate(nominal_bench, nominal_bench["reference"])
    check(checks, nom.get("verifiedSharedCBH") is False,
          "nominal reference never verifies shared CBH")
    check(checks, nom.get("evidenceTier") == "archive_nominal",
          "evidence tier keeps nominal provenance separate")


def run_case_7(checks):
    bench = load("evaluate_scored.json")
    out = product.run_evaluate(bench, bench["reference"])
    exp = ORACLE["evaluate_scored"]
    den = out.get("denominators", {})
    check(checks, out.get("result") == "scored", "known-scene labels score")
    check(checks, set(den.get("scoredKeys") or []) == set(exp["scoredKeys"]),
          "only held-out shared bases are scored")
    check(checks, out.get("heights", {}).get("n") == exp["heightsN"],
          "height population is the held-out shared bases")
    check(checks, out.get("evidenceTier") == "archive_independent",
          "independent archive evidence is labelled")
    check(checks, out.get("controls", {}).get("commonKeys") == exp["commonKeys"],
          "controls compare on the explicit common subset")
    foreign = out.get("controls", {}).get("foreign_day_reference")
    check(checks, isinstance(foreign, dict) and foreign.get("abstained", 0) > 0,
          "a missing control is an abstention")
    again = product.run_evaluate(bench, bench["reference"])
    check(checks, again == out, "identical input gives identical output")
    empty = load("evaluate_no_labels.json")
    ins = product.run_evaluate(empty, empty["reference"])
    check(checks, ins.get("result") == "insufficient_independent_evidence",
          "zero shared bases yield an explicit insufficiency")
    check(checks, ins.get("heights") is None, "zero shared bases yield no height metric")
    check(checks, assoc(ins).get("precision") is None, "no precision without labels")
    check(checks, assoc(ins).get("recall") is None, "no recall without labels")
    check(checks, all(ins.get("denominators", {}).get(k) is not None
                      for k in ("eligible", "labeled", "sharedBase")),
          "denominators are still emitted")


def run_case_8(checks):
    bench = load("evaluate_scored.json")
    out = product.run_evaluate(bench, bench["reference"])
    exp = ORACLE["evaluate_scored"]
    a = assoc(out)
    for key in ("tp", "fp", "fn", "tn", "unknown"):
        check(checks, a.get(key) == exp[key],
              "association.%s == %r (got %r)" % (key, exp[key], a.get(key)))
    check(checks, close(a.get("precision"), exp["precision"]),
          "precision counts a fabricated hit as a false association")
    check(checks, close(a.get("recall"), exp["recall"]), "recall over labelled bases")
    check(checks, a.get("proposalRate") is not None, "proposal rate is reported")
    check(checks, a.get("abstainedKnownPositive") == exp["abstainedKnownPositive"],
          "a known-positive abstention is counted against recall")
    check(checks, out.get("denominators", {}).get("missingReference")
          == exp["missingReference"],
          "a labelled base with no reference is counted and excluded from height error")
    check(checks, out.get("controls", {}).get("commonKeysAll") == 0,
          "the all-control common set differs from the present-control subset")
    preds = {p["key"]: p for p in bench["predictions"]}
    labels = {lab["key"]: lab["label"] for lab in bench["labels"]}
    refs = bench["reference"]["heightsM"]
    scored = [k for k, lab in labels.items()
              if lab == "shared_base" and k in refs and preds[k]["proposal"] != "indeterminate"
              and any(key["key"] == k and key["split"] == "heldout" for key in bench["keys"])]
    errors = [preds[k]["heightM"] - refs[k] for k in scored]
    heights = out.get("heights") or {}
    check(checks, heights.get("n") == len(errors), "height n matches the labelled hits")
    check(checks, close(heights.get("medianSignedErrorM"), statistics_median(errors)),
          "median signed error is stereo minus reference")
    check(checks, close(heights.get("maeM"), sum(abs(e) for e in errors) / len(errors)),
          "mean absolute error")
    rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
    check(checks, close(heights.get("rmseM"), rmse), "RMSE")
    check(checks, close(heights.get("intervalCoverage"), 1.0),
          "interval coverage is the empirical fraction covered")
    synth = load("evaluate_synthetic.json")
    s = product.run_evaluate(synth, synth["reference"])
    check(checks, s.get("verifiedSharedCBH") is False,
          "synthetic evidence cannot verify archive CBH")
    check(checks, s.get("evidenceTier") == "synthetic", "synthetic evidence tier")


def statistics_median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n % 2:
        return ordered[n // 2]
    return 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])


SPECS = [
    ("AC-1", "census keeps DOL-2 row states, converts MSK once and joins exactly",
     run_case_1),
    ("AC-2", "census reports provenance, split and frozen ledger reproducibly",
     run_case_2),
    ("AC-3", "local heights recover off-axis geometry and refuse bad or degenerate input",
     run_case_3),
    ("AC-4", "local support does not extrapolate, keeps the lower layer and widens with uncertainty",
     run_case_4),
    ("AC-5", "beam overlap separates hit, robust miss and indeterminate",
     run_case_5),
    ("AC-6", "correspondence needs bounded provenance and is independent of reference heights",
     run_case_6),
    ("AC-7", "held-out benchmark freezes keys, controls and insufficiency",
     run_case_7),
    ("AC-8", "benchmark measures association before height error and separates evidence tiers",
     run_case_8),
]


def main():
    selected = ""
    if "--case" in sys.argv:
        selected = sys.argv[sys.argv.index("--case") + 1].upper()
    chosen = [spec for spec in SPECS if not selected or spec[0] == selected]
    for cid, name, fn in chosen:
        case(cid, name, fn)
    shown = CASES
    if not shown:
        print("no such case: %s" % selected)
        return 2
    failures = sum(1 for c in shown if not c["ok"])
    for c in shown:
        print("%s %s: %s (%d checks)" % ("PASS" if c["ok"] else "FAIL",
                                         c["id"], c["name"], c["checks"]))
        for message in c["failures"]:
            print("    - " + message)
    if CONTROL:
        print("negative control active: %s" % CONTROL)
    summary = {"suite": "cbh-acceptance", "total": len(shown),
               "passed": len(shown) - failures, "failures": failures,
               "cases": [{"id": c["id"], "ok": c["ok"], "checks": c["checks"]}
                         for c in shown],
               "negativeControl": CONTROL or None, "selected": selected or "all"}
    # The case runner reads the metrics from the file named by CASE_SUMMARY.
    summary_path = os.environ.get("CASE_SUMMARY")
    if summary_path:
        Path(summary_path).write_text(json.dumps({
            "metrics": {"failures": failures,
                        "passed": len(shown) - failures,
                        "total": len(shown)},
            "notes": "cbh-acceptance; case=%s negativeControl=%s"
                     % (selected or "all", CONTROL or "none"),
            "artifacts": []}) + "\n")
    print("CASE_SUMMARY " + json.dumps(summary))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
