# PURPOSE: Stage 4 of the archive benchmark: the evaluation gate. It reports the association
#          audit FIRST, then height error only on the intersection of held-out keys that carry
#          an independent shared-base label and a non-abstaining height prediction. Reference
#          heights are read only after the association and denominator denominators exist, and
#          changing those heights cannot change association, denominators or controls.
#
#          Denominators:
#            eligible         processed keys in the benchmark
#            labeled          eligible keys with a label other than unknown
#            sharedBase       eligible keys labeled shared_base
#            heldoutEligible  eligible held-out keys
#            scoredKeys       held-out shared_base keys with a reference height and a
#                             non-abstaining prediction (hit with a finite height)
#          Association is counted on held-out eligible keys: an unknown label, a missing or
#          indeterminate proposal is unknown, never a miss. Precision/recall are null when
#          their denominators do not exist.
#
#          Heights are reported only when the reference provenance is independent; a nominal
#          reference yields result insufficient_independent_evidence with null metrics, and a
#          nominal or synthetic tier never yields verifiedSharedCBH. Controls are compared on
#          the explicit common subset (the intersection of the declared control key lists); a
#          missing control is an abstention, never an interpolation.
# INPUTS: benchmark {datum, source, split, keys[], labels[], predictions[], controls,
#          reference?} and an optional reference override. Nothing is read from disk.
# OUTPUTS: {schemaVersion, stage, result, denominators, association, heights, controls,
#          verifiedSharedCBH, evidenceTier}. Raises InvalidInput for an unreadable benchmark.
# KEYWORDS: evaluate, association, precision, recall, height_error, interval_coverage,
#           controls, insufficient_independent_evidence
from __future__ import annotations

import math

from ._common import (InvalidInput, finite_number, median, number_or_null, require_list,
                      require_mapping)

SCHEMA_VERSION = 1
SOURCE_VALUES = ("synthetic", "archive")
LABELS = ("shared_base", "not_shared", "unknown")
PROPOSALS = ("hit", "miss", "indeterminate")
CONTROL_NAMES = ("direct_zero_lag", "footprint_zero_lag", "spatially_shifted_beam",
                 "foreign_day_reference", "fixed_same_day_clock_shift")
PROVENANCE = ("independent", "nominal")


def _key_entry(value, index):
    key = require_mapping(value, "keys[%d]" % index)
    identifier = key.get("key")
    if not isinstance(identifier, str) or not identifier:
        raise InvalidInput("keys[%d].key must be a non-empty string" % index)
    return identifier


def _split_of(key, split_heldout):
    declared = key.get("split")
    if declared in ("heldout", "development"):
        return declared
    return "heldout" if key.get("utcDay") in split_heldout else "development"


def run_evaluate(benchmark, reference=None):
    """Association audit, then height metrics on independently labeled shared bases."""
    bench = require_mapping(benchmark, "benchmark")
    datum = bench.get("datum")
    if not isinstance(datum, str) or not datum:
        raise InvalidInput("datum must be a non-empty string")
    source = bench.get("source")
    if source not in SOURCE_VALUES:
        raise InvalidInput("source must be one of %s" % (SOURCE_VALUES,))
    split = require_mapping(bench.get("split", {}), "split")
    split_heldout = set(require_list(split.get("heldout", []), "split.heldout"))

    keys = []
    for index, item in enumerate(require_list(bench.get("keys"), "keys")):
        identifier = _key_entry(item, index)
        keys.append({"key": identifier,
                     "utcDay": item.get("utcDay"),
                     "split": _split_of(item, split_heldout),
                     "processed": bool(item.get("processed", True))})
    seen = set()
    unique_keys = []
    for item in keys:
        if item["key"] in seen:
            raise InvalidInput("key %s appears twice in keys[]" % item["key"])
        seen.add(item["key"])
        unique_keys.append(item)
    keys = unique_keys

    labels = {}
    for index, item in enumerate(require_list(bench.get("labels", []), "labels")):
        label_value = require_mapping(item, "labels[%d]" % index)
        key = label_value.get("key")
        label = label_value.get("label")
        if label not in LABELS:
            raise InvalidInput("labels[%d].label must be one of %s" % (index, LABELS))
        labels[key] = label
    predictions = {}
    for index, item in enumerate(require_list(bench.get("predictions", []),
                                               "predictions")):
        prediction = require_mapping(item, "predictions[%d]" % index)
        key = prediction.get("key")
        proposal = prediction.get("proposal")
        if proposal not in PROPOSALS:
            raise InvalidInput("predictions[%d].proposal must be one of %s"
                               % (index, PROPOSALS))
        height = number_or_null(prediction.get("heightM"),
                                "predictions[%d].heightM" % index)
        interval = prediction.get("intervalM")
        bounds = None
        if interval is not None:
            bounds = require_list(interval, "predictions[%d].intervalM" % index)
            if len(bounds) != 2:
                raise InvalidInput("predictions[%d].intervalM must have two bounds" % index)
            low = finite_number(bounds[0], "predictions[%d].intervalM" % index)
            high = finite_number(bounds[1], "predictions[%d].intervalM" % index)
            if low > high:
                raise InvalidInput("predictions[%d].intervalM low bound exceeds high" % index)
            bounds = (low, high)
        predictions[key] = {"proposal": proposal, "heightM": height, "intervalM": bounds}

    controls_value = bench.get("controls", {})
    controls_value = require_mapping(controls_value, "controls")
    controls = {}
    for name in CONTROL_NAMES:
        value = controls_value.get(name)
        if value is None:
            controls[name] = None
            continue
        control_keys = []
        for index, item in enumerate(require_list(value, "controls.%s" % name)):
            if not isinstance(item, str):
                raise InvalidInput("controls.%s[%d] must be a key" % (name, index))
            control_keys.append(item)
        controls[name] = control_keys

    ref_value = reference if reference is not None else bench.get("reference")
    provenance = None
    heights = {}
    if ref_value is not None:
        ref = require_mapping(ref_value, "reference")
        provenance = ref.get("provenance")
        if provenance not in PROVENANCE:
            raise InvalidInput("reference.provenance must be one of %s" % (PROVENANCE,))
        raw = require_mapping(ref.get("heightsM", {}), "reference.heightsM")
        for key, value in raw.items():
            heights[key] = number_or_null(value, "reference.heightsM[%r]" % (key,))

    # ---- association: labels and proposals only, before any height is read -----------
    eligible = [item for item in keys if item["processed"]]
    heldout = [item for item in eligible if item["split"] == "heldout"]
    association = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "unknown": 0,
                   "precision": None, "recall": None, "proposalRate": None}
    proposed = 0
    for item in eligible:
        prediction = predictions.get(item["key"])
        if prediction is not None and prediction["proposal"] in ("hit", "miss"):
            proposed += 1
    abstained_positive = 0
    for item in heldout:
        label = labels.get(item["key"], "unknown")
        prediction = predictions.get(item["key"])
        proposal = None if prediction is None else prediction["proposal"]
        if label == "unknown":
            association["unknown"] += 1
        elif proposal == "hit":
            association["tp" if label == "shared_base" else "fp"] += 1
        elif proposal == "miss":
            association["fn" if label == "shared_base" else "tn"] += 1
        elif label == "shared_base":
            # A known positive that abstains is counted against recall, not hidden as unknown.
            association["fn"] += 1
            abstained_positive += 1
        else:
            association["tn"] += 1
    association["abstainedKnownPositive"] = abstained_positive
    positives = association["tp"] + association["fp"]
    actual = association["tp"] + association["fn"]
    if positives:
        association["precision"] = round(association["tp"] / positives, 12)
    if actual:
        association["recall"] = round(association["tp"] / actual, 12)
    if eligible:
        association["proposalRate"] = round(proposed / len(eligible), 12)

    # ---- denominators and scored keys (reference presence, never its value) ----------
    labeled = [item for item in eligible if labels.get(item["key"], "unknown") != "unknown"]
    shared = [item for item in eligible if labels.get(item["key"]) == "shared_base"]
    scored_keys = []
    missing_reference = 0
    for item in heldout:
        if labels.get(item["key"]) != "shared_base":
            continue
        prediction = predictions.get(item["key"])
        if prediction is None or prediction["proposal"] != "hit" \
                or prediction["heightM"] is None \
                or not math.isfinite(prediction["heightM"]):
            continue
        if item["key"] not in heights:
            missing_reference += 1
            continue
        scored_keys.append(item["key"])

    # ---- heights: only with an independent reference --------------------------------
    summary = None
    if provenance == "independent" and scored_keys:
        signed = []
        covered = 0
        for key in scored_keys:
            prediction = predictions[key]
            reference_height = heights[key]
            signed.append(prediction["heightM"] - reference_height)
            bounds = prediction["intervalM"]
            if bounds is not None and bounds[0] <= reference_height <= bounds[1]:
                covered += 1
        n = len(signed)
        summary = {
            "n": n,
            "medianSignedErrorM": round(median(signed), 12),
            "maeM": round(sum(abs(value) for value in signed) / n, 12),
            "rmseM": round(math.sqrt(sum(value * value for value in signed) / n), 12),
            "intervalCoverage": round(covered / n, 12),
        }

    # ---- controls: explicit common subset, abstentions keep their counts -------------
    eligible_keys = set(item["key"] for item in eligible)
    present = [controls[name] for name in CONTROL_NAMES if controls[name] is not None]

    def intersection(lists):
        keys = None
        for control_keys in lists:
            current = set(key for key in control_keys if key in eligible_keys)
            keys = current if keys is None else (keys & current)
        return keys or set()

    common = intersection(present)
    ordered_common = [item["key"] for item in eligible if item["key"] in common]
    # The all-control set includes the missing controls: a missing control contributes no
    # keys, so with any declared null control the all-control common subset is empty. The
    # present-control subset is what the per-control comparisons can actually use.
    if any(controls[name] is None for name in CONTROL_NAMES):
        common_all = set()
    else:
        common_all = intersection([controls[name] for name in CONTROL_NAMES])
    control_rows = {}
    for name in CONTROL_NAMES:
        declared = controls[name]
        if declared is None:
            control_rows[name] = {"compared": 0, "abstained": len(ordered_common)}
            continue
        within = [key for key in declared if key in eligible_keys]
        compared = len([key for key in within if key in common])
        control_rows[name] = {"compared": compared,
                              "abstained": len(within) - compared}
    control_rows["commonKeys"] = len(ordered_common)
    control_rows["commonKeysAll"] = len([item for item in eligible
                                         if item["key"] in common_all])

    if source == "synthetic":
        tier = "synthetic"
    elif provenance == "independent":
        tier = "archive_independent"
    else:
        tier = "archive_nominal"
    verified = (source == "archive" and tier == "archive_independent"
                and summary is not None and summary["n"] > 0)
    return {
        "schemaVersion": SCHEMA_VERSION,
        "stage": "evaluate",
        "result": "scored" if summary is not None else "insufficient_independent_evidence",
        "denominators": {
            "eligible": len(eligible),
            "labeled": len(labeled),
            "sharedBase": len(shared),
            "heldoutEligible": len(heldout),
            "missingReference": missing_reference,
            "scoredKeys": scored_keys,
        },
        "association": association,
        "heights": summary,
        "controls": control_rows,
        "verifiedSharedCBH": bool(verified),
        "evidenceTier": tier,
    }
