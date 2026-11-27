# PURPOSE: Stage 1 of the v2 archive benchmark: the input census. It keeps the raw report-row
#          accounting separate from the join slots, publishes a checksummed ledger of the
#          native target keys, and reports the decode/cache/match denominators separately.
#
#          v2 rules (CONTRACT.md#v2-decisions, census):
#          - Days are sorted and deduplicated independently of spans, cache and returns.
#            Duplicate day entries carrying DISJOINT native keys collapse to one day and union
#            their keys; a key that would land on two days, or twice on one day, is invalid
#            input (it would overwrite evidence).
#          - days[].listedPairs carries the native keys; pairs[] is supplemental provenance
#            and never the native denominator. decodedImages[] records what a decoder read:
#            distinct (camera, imageId) identities, each belonging to exactly one listed UTC
#            day. A cache entry establishes match availability but contributes no decode.
#          - reportRows[] publishes one row per raw report line with
#            {file,row,rawTime,reportTimeUtc,rowStatus,h1Present,h2Present,qualityStatus,raw}.
#            rowStatus is parsed / malformed / conflicting_slot; presence and quality are
#            separate fields. Identical copies collapse for JOINING, not for raw accounting.
#            A same-slot disagreement exposes every member row and no member is chosen.
#          - missingFiles[] is declared separately from absent slots in present files.
#          - One native join row per listed key; joins use the nearest timestamped slot
#            within +-7.5 s (earlier slot on a tie, adjacent UTC days included), with no
#            quality/conflict/sentinel bypass and no interpolation. A slot outside the cohort
#            is not eligible; a conflicting slot is not eligible; a slot in the other split is
#            cross-split excluded; among joinable keys of one split only the smallest |delta|
#            (earlier stereo instant on a tie) is scored_candidate and the rest are
#            duplicate_slot. Unmatched and excluded keys keep their reason.
#          - ledger {split, keys, exclusions} and its canonical digest; no H values, labels or
#            predictions in the ledger.
# INPUTS: the inventory {schemaVersion:2, datum, days[], pairs[], decodedImages[],
#         reports[], assumptions[]}; nothing is read from disk.
# OUTPUTS: {schemaVersion:2, stage:"census", datum, split, days, reportRows, missingFiles,
#          joins, ledger, ledgerChecksum, denominators, counts, assumptions}.
# KEYWORDS: census, v2, report_rows, conflicting_slot, ledger, checksum, denominators
from __future__ import annotations

import bisect
import datetime as dt

from ._common import (InvalidInput, day_of, iso_z, parse_key_utc, parse_row_utc,
                      require_list, require_mapping, sha256_canonical, split_map)

SCHEMA_VERSION = 2
JOIN_WINDOW_S = 7.5
NO_RETURN = 9999


def _digest(value):
    return sha256_canonical(value)


def _present(value, what):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidInput("%s must be a number, 9999 or null" % what)
    return int(value) != NO_RETURN


def _quality(row, what):
    status = row.get("quality", "unknown")
    if status not in ("ok", "invalid", "unknown"):
        raise InvalidInput("%s.quality must be ok/invalid/unknown" % what)
    return status


def _content(row):
    return (row.get("h1M"), row.get("h2M"), row.get("quality"))


def _report_row(report_file, row_index, row):
    """One published report row; a declared malformed row keeps its timed slot state."""
    what = "%s row %d" % (report_file, row_index)
    require_mapping(row, what)
    malformed = row.get("malformed") is True
    parsed = parse_row_utc(row.get("rawTime"))
    status = "malformed" if malformed or parsed is None else "parsed"
    return {"file": report_file, "row": row_index,
            "rawTime": row.get("rawTime"),
            "reportTimeUtc": iso_z(parsed) if parsed is not None else None,
            "rowStatus": status,
            "h1Present": None if malformed else _present(row.get("h1M"), what + ".h1M"),
            "h2Present": None if malformed else _present(row.get("h2M"), what + ".h2M"),
            "qualityStatus": "unknown" if malformed else _quality(row, what),
            "raw": dict(row),
            "_utc": parsed,
            "_malformed": malformed}


def _day_entries(days_in):
    """Collapse duplicate day entries with disjoint keys; refuse contradictory keys."""
    order = []
    listed_by_day = {}
    cache_by_day = {}
    archives_by_day = {}
    key_day = {}
    for index, value in enumerate(days_in):
        day = require_mapping(value, "days[%d]" % index)
        utc_day = day.get("utcDay")
        if not isinstance(utc_day, str) or not utc_day:
            raise InvalidInput("days[%d].utcDay must be a non-empty string" % index)
        if utc_day not in listed_by_day:
            order.append(utc_day)
            listed_by_day[utc_day] = []
            cache_by_day[utc_day] = []
            archives_by_day[utc_day] = []
        for key in require_list(day.get("listedPairs", []), utc_day + ".listedPairs"):
            if not isinstance(key, str) or not key:
                raise InvalidInput("%s.listedPairs must contain keys" % utc_day)
            if key in key_day and key_day[key] != utc_day:
                raise InvalidInput("listed key %s appears on %s and %s: contradictory days"
                                   % (key, key_day[key], utc_day))
            if key in key_day:
                raise InvalidInput("listed key %s appears twice on %s" % (key, utc_day))
            key_day[key] = utc_day
            listed_by_day[utc_day].append(key)
        for key in require_list(day.get("cache", []), utc_day + ".cache"):
            if not isinstance(key, str) or not key:
                raise InvalidInput("%s.cache must contain keys" % utc_day)
            if key in cache_by_day[utc_day]:
                raise InvalidInput("cache key %s appears twice on %s" % (key, utc_day))
            cache_by_day[utc_day].append(key)
        for archive in require_list(day.get("archives", []), utc_day + ".archives"):
            if not isinstance(archive, str) or not archive:
                raise InvalidInput("%s.archives must contain names" % utc_day)
            if archive not in archives_by_day[utc_day]:
                archives_by_day[utc_day].append(archive)
    return order, listed_by_day, cache_by_day, archives_by_day, key_day


def _decoded_images(decoded_in, split_of):
    """Distinct (camera, imageId) identities, each on one listed UTC day."""
    identities = {}
    per_day = {}
    for index, value in enumerate(decoded_in):
        image = require_mapping(value, "decodedImages[%d]" % index)
        camera = image.get("camera")
        image_id = image.get("imageId")
        utc_day = image.get("utcDay")
        if not isinstance(camera, str) or not camera:
            raise InvalidInput("decodedImages[%d].camera must be a non-empty string" % index)
        if not isinstance(image_id, str) or not image_id:
            raise InvalidInput("decodedImages[%d].imageId must be a non-empty string" % index)
        if not isinstance(utc_day, str) or utc_day not in split_of:
            raise InvalidInput("decodedImages[%d].utcDay %r is not a listed UTC day"
                               % (index, utc_day))
        identity = (camera, image_id)
        if identity in identities:
            raise InvalidInput("decoded image identity (%s, %s) appears twice; a duplicate "
                               "identity would overwrite evidence" % identity)
        identities[identity] = utc_day
        per_day[utc_day] = per_day.get(utc_day, 0) + 1
    return identities, per_day


def _failures(failures_in, split_of):
    per_day = {}
    for index, value in enumerate(failures_in):
        failure = require_mapping(value, "decodeFailures[%d]" % index)
        utc_day = failure.get("utcDay")
        if not isinstance(utc_day, str) or utc_day not in split_of:
            raise InvalidInput("decodeFailures[%d].utcDay %r is not a listed UTC day"
                               % (index, utc_day))
        per_day[utc_day] = per_day.get(utc_day, 0) + 1
    return per_day


def run_census(inventory):
    """Count the campaign inputs, publish the raw rows and freeze the key ledger."""
    inv = require_mapping(inventory, "inventory")
    if inv.get("schemaVersion") != SCHEMA_VERSION:
        raise InvalidInput("census input schemaVersion must be %d" % SCHEMA_VERSION)
    datum = inv.get("datum")
    if not isinstance(datum, str) or not datum:
        raise InvalidInput("datum must be a non-empty string")
    days_in = require_list(inv.get("days"), "days")
    pairs_in = require_list(inv.get("pairs", []), "pairs")
    decoded_in = require_list(inv.get("decodedImages", []), "decodedImages")
    reports_in = require_list(inv.get("reports", []), "reports")
    assumptions = require_list(inv.get("assumptions", []), "assumptions")

    order, listed_by_day, cache_by_day, archives_by_day, key_day = _day_entries(days_in)
    sorts, heldout, split_of = split_map(sorted(order))
    _, per_day_archive = _decoded_images(decoded_in, split_of)
    failures_by_day = _failures(inv.get("decodeFailures", []), split_of)

    # ---- pairs: supplemental provenance, never the native denominator ----------------
    pairs = {}
    for index, value in enumerate(pairs_in):
        pair = require_mapping(value, "pairs[%d]" % index)
        key = pair.get("key")
        if not isinstance(key, str) or not key:
            raise InvalidInput("pairs[%d].key must be a non-empty string" % index)
        if key in pairs:
            raise InvalidInput("pair key %s appears twice; a duplicate identity would "
                               "overwrite evidence" % key)
        parse_key_utc(key)
        if pair.get("decoded") and day_of(parse_key_utc(key)) not in split_of:
            raise InvalidInput("decoded pair %s is not on a listed UTC day" % key)
        pairs[key] = {"decoded": bool(pair.get("decoded")),
                      "cached": bool(pair.get("cached"))}
    processed_keys = sorted(key for key, value in pairs.items() if value["decoded"])
    processed_by_day = {}
    cached_pairs_by_day = {}
    for key in processed_keys:
        day = key[:10]
        processed_by_day[day] = processed_by_day.get(day, 0) + 1
    for key, value in pairs.items():
        if value["cached"]:
            day = key[:10]
            cached_pairs_by_day[day] = cached_pairs_by_day.get(day, 0) + 1

    # ---- raw report rows and slots ---------------------------------------------------
    report_rows = []
    slots = {}                        # normalized UTC instant -> slot record
    missing_files = []
    for index, value in enumerate(reports_in):
        report = require_mapping(value, "reports[%d]" % index)
        file_name = report.get("file")
        if not isinstance(file_name, str) or not file_name:
            raise InvalidInput("reports[%d].file must be a non-empty string" % index)
        if report.get("missing"):
            missing_files.append({"file": file_name,
                                  "reason": report.get("reason", "declared missing")})
            continue
        rows = require_list(report.get("rows", []), "reports[%d].rows" % index)
        for row_index, row in enumerate(rows):
            published = _report_row(file_name, row_index, row)
            report_rows.append(published)
            parsed = published["_utc"]
            if parsed is None:
                continue
            slot = slots.get(parsed)
            if slot is None:
                slot = {"utc": parsed, "utcDay": day_of(parsed), "rows": [],
                        "contents": set()}
                slots[parsed] = slot
            slot["rows"].append({"file": file_name, "row": row_index,
                                 "published": published,
                                 "malformed": published["_malformed"]})
            slot["contents"].add(_content(row))
    for slot in slots.values():
        malformed_kinds = {member["malformed"] for member in slot["rows"]}
        slot["conflicting"] = len(slot["contents"]) > 1 or len(malformed_kinds) > 1
        slot["malformed"] = malformed_kinds == {True}
        if slot["conflicting"]:
            for member in slot["rows"]:
                member["published"]["rowStatus"] = "conflicting_slot"
    # The slot members are the same published objects, so a conflict status is already set.
    for row in report_rows:
        row.pop("_utc", None)
        row.pop("_malformed", None)

    ordered_slots = sorted(slots.values(), key=lambda slot: slot["utc"])
    slot_times = [slot["utc"] for slot in ordered_slots]
    window = dt.timedelta(seconds=JOIN_WINDOW_S)

    # ---- one join row per native listed key ------------------------------------------
    target_keys = sorted(key for keys in listed_by_day.values() for key in keys)
    target_keys = sorted(set(target_keys))
    joins = []
    for key in target_keys:
        parsed = parse_key_utc(key)
        key_day = day_of(parsed)
        split = split_of[key_day]
        entry = {"key": key, "utcDay": key_day, "split": split, "disposition": "unmatched",
                 "reportFile": None, "reportRow": None, "reportTimeUtc": None,
                 "deltaSeconds": None, "rowStatus": None, "reason": "no timestamped slot "
                 "within +-7.5 s"}
        lo = bisect.bisect_left(slot_times, parsed - window)
        hi = bisect.bisect_right(slot_times, parsed + window)
        candidates = []
        for slot in ordered_slots[lo:hi]:
            delta = abs((slot["utc"] - parsed).total_seconds())
            if delta <= JOIN_WINDOW_S:
                candidates.append((delta, slot))
        if candidates:
            candidates.sort(key=lambda item: (item[0], item[1]["utc"]))
            delta, slot = candidates[0]
            entry.update({"reportFile": slot["rows"][0]["file"],
                          "reportRow": slot["rows"][0]["row"],
                          "reportTimeUtc": iso_z(slot["utc"]),
                          "deltaSeconds": round(float(delta), 6),
                          "rowStatus": ("conflicting_slot" if slot["conflicting"]
                                        else "parsed"),
                          "reason": None})
            if slot["utcDay"] not in split_of:
                entry["disposition"] = "outside_cohort"
                entry["reason"] = ("the joined report UTC day %s is outside the cohort"
                                   % slot["utcDay"])
            elif slot["conflicting"]:
                entry["disposition"] = "conflicting_slot"
                entry["reason"] = ("the report instant has %d member rows with disagreeing "
                                   "content; no member is chosen" % len(slot["rows"]))
            elif slot["malformed"]:
                entry["disposition"] = "malformed_slot"
                entry["reason"] = "the nearest report slot is a timed malformed row"
            elif split_of[slot["utcDay"]] != split:
                entry["disposition"] = "cross_split_excluded"
                entry["reason"] = ("the joined report UTC day %s is in the %s split"
                                   % (slot["utcDay"], split_of[slot["utcDay"]]))
            else:
                entry["_slot"] = slot
        joins.append(entry)
    # deduplicate joinable keys per normalized report instant within one split
    by_slot = {}
    for entry in joins:
        slot = entry.pop("_slot", None)
        entry["_slot"] = slot
        if entry["disposition"] == "unmatched" and slot is not None:
            pass
        if slot is not None:
            by_slot.setdefault(id(slot), []).append(entry)
    for entries in by_slot.values():
        entries.sort(key=lambda item: (item["deltaSeconds"], item["key"]))
        entries[0]["disposition"] = "scored_candidate"
        entries[0]["reason"] = None
        for other in entries[1:]:
            other["disposition"] = "duplicate_slot"
            other["reason"] = ("another key targets the same report instant with a smaller "
                               "or equal |delta|")
    for entry in joins:
        entry.pop("_slot", None)

    # ---- ledger ----------------------------------------------------------------------
    ledger_keys = []
    exclusions = []
    for entry in sorted(joins, key=lambda item: item["key"]):
        ledger_keys.append({"key": entry["key"], "utcDay": entry["utcDay"],
                            "disposition": ("target" if entry["disposition"]
                                            == "scored_candidate" else entry["disposition"]),
                            "reportTimeUtc": entry["reportTimeUtc"]})
        if entry["disposition"] != "scored_candidate":
            exclusions.append({"key": entry["key"], "utcDay": entry["utcDay"],
                               "disposition": entry["disposition"],
                               "reportFile": entry["reportFile"],
                               "reportRow": entry["reportRow"],
                               "reportTimeUtc": entry["reportTimeUtc"],
                               "reason": entry["reason"]})
    ledger = {"split": {"order": sorts, "heldout": heldout},
              "keys": ledger_keys, "exclusions": exclusions}
    ledger_checksum = _digest(ledger)

    # ---- per-day and total counters --------------------------------------------------
    listed_total = 0
    cache_members = 0
    cache_only_total = 0
    day_rows = []
    for day in sorts:
        listed = listed_by_day.get(day, [])
        cached = cache_by_day.get(day, [])
        listed_set = set(listed)
        cache_only = [key for key in cached if key not in listed_set]
        cached_by_day_pairs = [key for key in cached if key in pairs]
        cache_member = sum(1 for key in cached
                           if pairs.get(key, {}).get("cached")
                           and not pairs.get(key, {}).get("decoded"))
        listed_total += len(listed)
        cache_members += cache_member
        cache_only_total += len(cache_only)
        day_rows.append({
            "utcDay": day,
            "split": split_of[day],
            "archives": len(archives_by_day.get(day, [])),
            "listedPairs": len(listed),
            "cacheMembers": cache_member,
            "testedDecodes": per_day_archive.get(day, 0),
            "decodeFailures": failures_by_day.get(day, 0),
            "processedPairs": processed_by_day.get(day, 0),
            "decodedImages": per_day_archive.get(day, 0),
            "cacheOnly": len(cache_only),
            "cachedPairs": len(cached_by_day_pairs),
        })
    denominators = {
        "listedPairs": listed_total,
        "cacheMembers": cache_members,
        "testedDecodes": sum(per_day_archive.values()),
        "decodeFailures": sum(failures_by_day.values()),
        "processedPairs": len(processed_keys),
        "decodedImages": sum(per_day_archive.values()),
    }
    counts = dict(denominators)
    counts["reportRows"] = len(report_rows)
    counts["missingFiles"] = len(missing_files)
    counts["joins"] = len(joins)
    counts["cacheOnly"] = cache_only_total
    return {
        "schemaVersion": SCHEMA_VERSION,
        "stage": "census",
        "datum": datum,
        "assumptions": assumptions,
        "split": {"order": sorts, "heldout": heldout},
        "days": day_rows,
        "reportRows": report_rows,
        "missingFiles": missing_files,
        "joins": joins,
        "ledger": ledger,
        "ledgerChecksum": ledger_checksum,
        "denominators": denominators,
        "counts": counts,
    }
