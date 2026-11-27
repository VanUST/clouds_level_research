# PURPOSE: Stage 4 of the v2 archive benchmark: the locked evaluation. The benchmark is
#          validated as a lock (schema, ledger digest, lock digest, duplicate identities,
#          archive inline reference) BEFORE the reference mapping is examined; association is
#          reported before height error; heights are scored only on correct locked hits with
#          independently bound labels and the selected return's comparable reference value.
#
#          v2 rules (CONTRACT.md#v2-decisions, locked evaluation):
#          - benchmark {schemaVersion, datum, source, ledger, ledgerChecksum, labels,
#            predictions, controls, lockChecksum}. lockChecksum is the canonical digest of the
#            benchmark minus lockChecksum; ledgerChecksum is the canonical digest of ledger.
#            Both are integrity checks. Duplicate label/prediction identities and archive
#            inline references are invalid input. The reference is validated only after the
#            lock is validated.
#          - reference {datum, heightsM{reportTimeUtc: {H1,H2}}}; the label's
#            evidence.returnIdentity selects exactly one return and never falls back to the
#            other. Absence and explicit null both mean no value.
#          - archive labels need independent evidence bound to the key's report slot and
#            datum: reportTimeUtc, returnIdentity, surfaceId, rigRecord, beamRecord,
#            timingRecord, surfaceRecord; shared_base needs lowestSharedBase, not_shared
#            needs excludesSharedBase. Missing/nominal/misbound evidence is unknown.
#            Synthetic evidence is known-scene and never verifies archive CBH.
#          - Association is over held-out target keys: proposals hit/miss/indeterminate/
#            missing; a positive abstention counts against recall but stays distinct; a
#            negative abstention is not a true negative; a wrong-surface hit on a positive is
#            a missed positive (not a true positive). Unknown labels are not negatives.
#            Precision and recall are null when their denominators do not exist.
#          - Heights use held-out shared_base keys with a correct hit, finite prediction and a
#            comparable selected-return reference. Publish median signed error, mean and
#            median absolute error, RMSE, intervalCount and the empirical interval coverage
#            of available intervals; absent intervals are counted separately and are not
#            misses. No eligible key yields insufficient_independent_evidence with heights
#            null and verifiedSharedCBH false.
#          - Controls echo all five arms {definition, rows[]}; commonKeys is the explicit
#            intersection of the arms on held-out keys with usable predictions and reports.
# INPUTS: benchmark and optional reference; nothing else is read.
# OUTPUTS: {schemaVersion:2, stage:"evaluate", datum, source, result, verifiedSharedCBH,
#          inferenceUnit:"day", perDay[], association, heights, controls, reasons}.
# KEYWORDS: evaluate, v2, lock, checksum, association, proposals, interval_coverage
from __future__ import annotations

import hashlib
import json
import math

from ._common import (InvalidInput, finite_number, median, require_list, require_mapping)

SCHEMA_VERSION = 2
SOURCES = ("archive", "synthetic")
LABELS = ("shared_base", "not_shared", "unknown")
PROPOSALS = ("hit", "miss", "indeterminate")
CONTROL_NAMES = ("direct_zero_lag", "footprint_zero_lag", "spatially_shifted_beam",
                 "foreign_day_reference", "fixed_same_day_clock_shift")
RETURNS = ("H1", "H2")
INTERVAL_MEANING = ("empirical fraction of scored reference heights inside the available "
                    "conditional intervals; not a calibrated 95% interval and absent "
                    "intervals are counted separately")


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def _digest(value):
    return "sha256:" + hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _text(value, what):
    if not isinstance(value, str) or not value:
        raise InvalidInput("%s must be a non-empty string" % what)
    return value


def _ledger(bench):
    ledger = require_mapping(bench.get("ledger"), "ledger")
    split = require_mapping(ledger.get("split"), "ledger.split")
    order = require_list(split.get("order"), "ledger.split.order")
    heldout = require_list(split.get("heldout"), "ledger.split.heldout")
    if any(not isinstance(day, str) for day in order + heldout):
        raise InvalidInput("ledger.split days must be strings")
    if set(heldout) - set(order):
        raise InvalidInput("ledger.split.heldout contains a day outside the order")
    keys = []
    seen = set()
    for index, value in enumerate(require_list(ledger.get("keys"), "ledger.keys")):
        record = require_mapping(value, "ledger.keys[%d]" % index)
        key = _text(record.get("key"), "ledger.keys[%d].key" % index)
        if key in seen:
            raise InvalidInput("ledger key %s appears twice; a duplicate identity would "
                               "overwrite evidence" % key)
        seen.add(key)
        day = _text(record.get("utcDay"), "ledger.keys[%d].utcDay" % index)
        if day not in order:
            raise InvalidInput("ledger key %s names day %s outside the ledger order"
                               % (key, day))
        report_time = record.get("reportTimeUtc")
        if report_time is not None:
            _text(report_time, "ledger.keys[%d].reportTimeUtc" % index)
        keys.append({"key": key, "utcDay": day,
                     "disposition": record.get("disposition", "target"),
                     "reportTimeUtc": report_time})
    exclusions = ledger.get("exclusions", [])
    require_list(exclusions, "ledger.exclusions")
    return {"split": {"order": list(order), "heldout": list(heldout)},
            "keys": keys, "exclusions": exclusions}


def validate_benchmark(benchmark):
    """Validate the v2 lock and ledger integrity. Safe to call before opening a reference."""
    bench = require_mapping(benchmark, "benchmark")
    if bench.get("schemaVersion") != SCHEMA_VERSION:
        raise InvalidInput("benchmark schemaVersion must be %d" % SCHEMA_VERSION)
    _text(bench.get("datum"), "benchmark.datum")
    if bench.get("source") not in SOURCES:
        raise InvalidInput("benchmark.source must be archive or synthetic")
    if bench.get("source") == "archive" and "reference" in bench:
        raise InvalidInput("an archive benchmark must not carry an inline reference; the "
                           "reference artifact is a separate integrity input")
    ledger = _ledger(bench)
    ledger_checksum = bench.get("ledgerChecksum")
    if ledger_checksum != _digest(bench.get("ledger")):
        raise InvalidInput("census ledger checksum does not match the published ledger; the "
                           "ledger integrity check failed")
    without_lock = {key: value for key, value in bench.items() if key != "lockChecksum"}
    lock_checksum = bench.get("lockChecksum")
    if lock_checksum != _digest(without_lock):
        raise InvalidInput("benchmark lock checksum does not match the locked content; the "
                           "lock/integrity check failed before any reference was read")
    labels = {}
    for index, value in enumerate(require_list(bench.get("labels", []), "labels")):
        row = require_mapping(value, "labels[%d]" % index)
        key = _text(row.get("key"), "labels[%d].key" % index)
        if key in labels:
            raise InvalidInput("label for key %s appears twice; a duplicate identity would "
                               "overwrite evidence" % key)
        label = row.get("label")
        if label not in LABELS:
            raise InvalidInput("labels[%d].label must be one of %s" % (index, LABELS))
        evidence = row.get("evidence")
        if evidence is not None:
            require_mapping(evidence, "labels[%d].evidence" % index)
        labels[key] = {"key": key, "label": label, "evidence": evidence}
    predictions = {}
    for index, value in enumerate(require_list(bench.get("predictions", []),
                                               "predictions")):
        row = require_mapping(value, "predictions[%d]" % index)
        key = _text(row.get("key"), "predictions[%d].key" % index)
        if key in predictions:
            raise InvalidInput("prediction for key %s appears twice" % key)
        proposal = row.get("proposal")
        if proposal not in PROPOSALS:
            raise InvalidInput("predictions[%d].proposal must be one of %s"
                               % (index, PROPOSALS))
        height = row.get("heightM")
        if height is not None:
            finite_number(height, "predictions[%d].heightM" % index)
        interval = row.get("intervalM")
        if interval is not None:
            bounds = require_list(interval, "predictions[%d].intervalM" % index)
            if len(bounds) != 2:
                raise InvalidInput("predictions[%d].intervalM must have two bounds" % index)
            low = finite_number(bounds[0], "predictions[%d].intervalM" % index)
            high = finite_number(bounds[1], "predictions[%d].intervalM" % index)
            if low > high:
                raise InvalidInput("predictions[%d].intervalM low bound exceeds high" % index)
            interval = (low, high)
        surface_id = row.get("surfaceId")
        if surface_id is not None:
            _text(surface_id, "predictions[%d].surfaceId" % index)
        predictions[key] = {"key": key, "proposal": proposal, "surfaceId": surface_id,
                            "heightM": height, "intervalM": interval,
                            "reason": row.get("reason")}
    controls = require_mapping(bench.get("controls"), "controls")
    control_arms = {}
    for name in CONTROL_NAMES:
        arm = require_mapping(controls.get(name), "controls.%s" % name)
        definition = require_mapping(arm.get("definition"), "controls.%s.definition" % name)
        rows = []
        for index, value in enumerate(require_list(arm.get("rows"), "controls.%s.rows"
                                                   % name)):
            row = require_mapping(value, "controls.%s.rows[%d]" % (name, index))
            key = _text(row.get("key"), "controls.%s.rows[%d].key" % (name, index))
            proposal = row.get("proposal")
            if proposal is not None and proposal not in PROPOSALS:
                raise InvalidInput("controls.%s row proposal must be hit/miss/indeterminate"
                                   % name)
            rows.append({"key": key, "reportTimeUtc": row.get("reportTimeUtc"),
                         "proposal": proposal, "surfaceId": row.get("surfaceId"),
                         "heightM": row.get("heightM"), "intervalM": row.get("intervalM"),
                         "reason": row.get("reason")})
        control_arms[name] = {"definition": definition, "rows": rows}
    for name in CONTROL_NAMES:
        if name not in control_arms:
            raise InvalidInput("controls must map all five named arms")
    return {"benchmark": bench, "ledger": ledger, "labels": labels,
            "predictions": predictions, "controls": control_arms}


def _independent_evidence(evidence, ledger_key, datum, label):
    """Resolve one archive label from bound independent evidence, or an unknown reason."""
    if not isinstance(evidence, dict):
        return "unknown", "no evidence record"
    if evidence.get("source") != "independent":
        return "unknown", "evidence source is %r, not independent" % evidence.get("source")
    if evidence.get("datum") != datum:
        return "unknown", "evidence datum does not match the benchmark datum"
    if ledger_key.get("reportTimeUtc") is None:
        return "unknown", "the target key has no report slot"
    if evidence.get("reportTimeUtc") != ledger_key["reportTimeUtc"]:
        return "unknown", "the evidence report slot is not bound to this key"
    if evidence.get("returnIdentity") not in RETURNS:
        return "unknown", "the evidence return identity is not H1/H2"
    for field in ("surfaceId", "rigRecord", "beamRecord", "timingRecord", "surfaceRecord"):
        if not isinstance(evidence.get(field), str) or not evidence.get(field):
            return "unknown", "the evidence lacks %s" % field
    if label == "shared_base" and evidence.get("lowestSharedBase") is not True:
        return "unknown", "shared_base evidence does not identify the lowest shared base"
    if label == "not_shared" and evidence.get("excludesSharedBase") is not True:
        return "unknown", "not_shared evidence does not establish exclusion"
    return label, None


def run_evaluate(benchmark, reference=None):
    """Association audit, then height metrics on correct, independently bound hits."""
    validated = validate_benchmark(benchmark)
    ledger = validated["ledger"]
    labels = validated["labels"]
    predictions = validated["predictions"]
    heldout = set(ledger["split"]["heldout"])
    ordered = sorted(ledger["keys"], key=lambda item: item["key"])
    resolved = {}
    reasons = []
    for record in ordered:
        label_row = labels.get(record["key"])
        if label_row is None or label_row["label"] == "unknown":
            resolved[record["key"]] = ("unknown", "no label record")
            continue
        if validated["benchmark"]["source"] == "archive":
            resolution, why = _independent_evidence(label_row["evidence"], record,
                                                    validated["benchmark"]["datum"],
                                                    label_row["label"])
        else:
            evidence = label_row["evidence"] or {}
            if not isinstance(evidence, dict) or evidence.get("source") not in (
                    "independent", "synthetic"):
                resolution, why = "unknown", "synthetic labels need a known-scene source"
            else:
                resolution, why = label_row["label"], None
        resolved[record["key"]] = (resolution, why)

    proposals = {"hit": 0, "miss": 0, "indeterminate": 0, "missing": 0}
    association = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "unknown": 0,
                   "positiveAbstentions": 0, "negativeAbstentions": 0,
                   "precision": None, "recall": None}
    per_day = {}
    target_records = [record for record in ordered if record["utcDay"] in heldout]
    for record in target_records:
        key = record["key"]
        label, _why = resolved[key]
        prediction = predictions.get(key)
        if prediction is None:
            proposals["missing"] += 1
        else:
            proposals[prediction["proposal"]] += 1
        day_row = per_day.setdefault(record["utcDay"], {
            "utcDay": record["utcDay"], "targets": 0, "labeled": 0, "unknownLabels": 0,
            "proposals": {"hit": 0, "miss": 0, "indeterminate": 0, "missing": 0},
            "tp": 0, "fp": 0, "fn": 0, "tn": 0, "unknown": 0,
            "positiveAbstentions": 0, "negativeAbstentions": 0})
        day_row["targets"] += 1
        if prediction is None:
            day_row["proposals"]["missing"] += 1
        else:
            day_row["proposals"][prediction["proposal"]] += 1
        if label == "unknown":
            association["unknown"] += 1
            day_row["unknown"] += 1
            day_row["unknownLabels"] += 1
            continue
        day_row["labeled"] += 1
        if prediction is None:
            if label == "shared_base":
                association["fn"] += 1
                association["positiveAbstentions"] += 1
                day_row["fn"] += 1
                day_row["positiveAbstentions"] += 1
            else:
                association["negativeAbstentions"] += 1
                day_row["negativeAbstentions"] += 1
            continue
        surface_id = (labels[key]["evidence"] or {}).get("surfaceId")
        proposal = prediction["proposal"]
        if label == "shared_base":
            if proposal == "hit" and prediction["surfaceId"] == surface_id:
                association["tp"] += 1
                day_row["tp"] += 1
            elif proposal == "hit":
                # a wrong-surface hit is one false proposal AND one missed positive,
                # counted once in the positive denominator
                association["fp"] += 1
                association["fn"] += 1
                day_row["fp"] += 1
                day_row["fn"] += 1
            else:
                association["fn"] += 1
                day_row["fn"] += 1
                if proposal == "indeterminate":
                    association["positiveAbstentions"] += 1
                    day_row["positiveAbstentions"] += 1
        else:
            if proposal == "hit":
                association["fp"] += 1
                day_row["fp"] += 1
            elif proposal == "miss":
                association["tn"] += 1
                day_row["tn"] += 1
            else:
                association["negativeAbstentions"] += 1
                day_row["negativeAbstentions"] += 1
    positives = association["tp"] + association["fp"]
    actual = association["tp"] + association["fn"]
    if positives:
        association["precision"] = round(association["tp"] / positives, 12)
    if actual:
        association["recall"] = round(association["tp"] / actual, 12)
    association["proposals"] = proposals

    # ---- heights: only after the lock and the association audit ---------------------
    heights = None
    reference_missing = 0
    if reference is not None:
        reference = require_mapping(reference, "reference")
        _text(reference.get("datum"), "reference.datum")
        if reference.get("datum") != validated["benchmark"]["datum"]:
            raise InvalidInput("reference datum does not match the benchmark datum; no "
                               "datum conversion record is supplied")
        heights_m = require_mapping(reference.get("heightsM", {}), "reference.heightsM")
    else:
        heights_m = {}
    signed = []
    intervals = []
    absent = 0
    scored = []
    for record in target_records:
        key = record["key"]
        label, _why = resolved[key]
        if label != "shared_base":
            continue
        prediction = predictions.get(key)
        surface_id = (labels[key]["evidence"] or {}).get("surfaceId")
        if prediction is None or prediction["proposal"] != "hit" \
                or prediction["surfaceId"] != surface_id \
                or prediction["heightM"] is None:
            continue
        identity = labels[key]["evidence"].get("returnIdentity")
        slot = heights_m.get(record["reportTimeUtc"])
        selected = None
        if isinstance(slot, dict) and identity in RETURNS:
            selected = slot.get(identity)
        if selected is None or not isinstance(selected, (int, float)) \
                or isinstance(selected, bool) or not math.isfinite(float(selected)):
            reference_missing += 1
            continue
        signed.append(float(prediction["heightM"]) - float(selected))
        scored.append(key)
        if prediction["intervalM"] is None:
            absent += 1
        else:
            low, high = prediction["intervalM"]
            intervals.append(1.0 if low <= float(selected) <= high else 0.0)
    if signed:
        n = len(signed)
        heights = {
            "n": n,
            "medianSignedErrorM": round(median(signed), 12),
            "maeM": round(sum(abs(value) for value in signed) / n, 12),
            "medianAbsoluteErrorM": round(median([abs(value) for value in signed]), 12),
            "rmseM": round(math.sqrt(sum(value * value for value in signed) / n), 12),
            "intervalCount": len(intervals),
            "intervalCoverage": round(sum(intervals) / len(intervals), 12) if intervals
            else None,
            "absentIntervals": absent,
            "intervalCoverageMeaning": INTERVAL_MEANING,
            "referenceMissing": reference_missing,
            "scoredKeys": sorted(scored),
        }
    result = "scored" if heights is not None else "insufficient_independent_evidence"
    # Only archive evidence can verify a shared CBH; synthetic scenes never do.
    verified = (result == "scored"
                and validated["benchmark"]["source"] == "archive")
    if result != "scored":
        reasons.append("no held-out shared base has a correct locked hit with a comparable "
                       "independent reference; insufficient_independent_evidence")

    # ---- controls ---------------------------------------------------------------------
    # Each arm reports its own availability on held-out keys with a usable report slot;
    # the explicit all-five intersection additionally needs a usable direct prediction.
    # Gating every arm on the direct arm would hide a shifted/foreign/clock donor that is
    # available even when the direct arm abstains.
    usable_predictions = {row["key"] for row in predictions.values()
                          if row["proposal"] in ("hit", "miss")}
    report_usable = {record["key"] for record in target_records
                     if record["reportTimeUtc"] is not None}
    availability = {}
    arm_sets = []
    for name in CONTROL_NAMES:
        arm = validated["controls"][name]
        rows_by_key = {row["key"]: row for row in arm["rows"]
                       if row["key"] in report_usable and row["reportTimeUtc"] is not None}
        usable = {key for key, row in rows_by_key.items()
                  if row["proposal"] in ("hit", "miss")}
        arm_sets.append(usable)
        per_day_counts = {}
        missing_reasons = {}
        for record in target_records:
            day = record["utcDay"]
            bucket = per_day_counts.setdefault(day, {"targets": 0,
                                                     "available": 0, "usable": 0})
            bucket["targets"] += 1
            if record["key"] in rows_by_key:
                bucket["available"] += 1
                if record["key"] in usable:
                    bucket["usable"] += 1
            elif record["key"] not in report_usable:
                missing_reasons[record["key"]] = "no usable report slot for this key"
            else:
                missing_reasons[record["key"]] = "the arm has no row for this key"
        availability[name] = {"available": len(rows_by_key), "usable": len(usable),
                              "perDay": per_day_counts, "missing": missing_reasons}
    common = (set.intersection(*arm_sets) if arm_sets else set()) & usable_predictions
    controls_output = {
        "commonKeys": sorted(common),
        "availability": availability,
        "arms": {name: validated["controls"][name] for name in CONTROL_NAMES},
    }
    return {
        "schemaVersion": SCHEMA_VERSION,
        "stage": "evaluate",
        "datum": validated["benchmark"]["datum"],
        "source": validated["benchmark"]["source"],
        "inferenceUnit": "day",
        "result": result,
        "verifiedSharedCBH": bool(verified),
        "perDay": [per_day[day] for day in sorted(per_day)],
        "association": association,
        "heights": heights,
        "controls": controls_output,
        "reasons": reasons,
    }
