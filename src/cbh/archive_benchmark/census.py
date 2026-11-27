# PURPOSE: Stage 1 of the archive benchmark: the input census. It accounts for the
#          archive members, listed stereo-pair keys, tested/decoded pairs, historical
#          cache membership, DOL-2 report-row states and the frozen day/key ledger
#          BEFORE any reference height is opened.
#
#          Each report row is counted exactly once, first matching:
#          malformed > invalidQuality > noReturn > h1Only > h2Only > both.
#          absentFile counts report FILES, not rows. A pair is a join key only when it
#          was processed (decoded); unmatched camera keys are preserved with a reason.
#
#          The join uses the nearest existing report row within inclusive +-7.5 s, the
#          earlier row on an exact tie, across UTC midnight, with NO interpolation. If
#          several pair keys target one row, only the smallest |delta| (earlier key on a
#          tie) is scored_candidate; the others stay in the ledger as duplicate_slot. A
#          join whose report-file day belongs to the other split is cross_split_excluded.
#
#          Counts:
#            archives       members listed for the day (the snapshot files)
#            listedPairs    the day's listed stereo-pair keys
#            decodedImages  images read by a decoder = 2 x processed pairs
#            processedPairs pairs whose two frames decoded; these are the join keys
#            cachedPairs    pairs with an entry in the historical cache
#            unavailable    listed pair keys with no processed frames (explicit, not 0)
#            decodeFailures declared failures to decode a pair
#          A pair key is one unique stereo timestamp: YYYY-MM-DDTHH:MM:SS[.fff]Z.
#
#          ledgerChecksum = "sha256:" + sha256(canonical {"days": sorted utcDays,
#          "keys": sorted processed keys}) is computed here, before a scorer sees heights.
# INPUTS: an inventory value {datum, days[], pairs[], reports[], assumptions[]}; no file
#         or clock is read by this function.
# OUTPUTS: the census object: schemaVersion, stage, assumptions, split, days, joins,
#          counts, ledgerChecksum. Raises InvalidInput for a value that cannot be read.
# KEYWORDS: census, join, nearest_row, report_states, split, ledger_checksum, provenance
from __future__ import annotations

import bisect
import datetime as dt

from ._common import (InvalidInput, day_of, iso_z, parse_key_utc,
                      parse_row_utc, report_file_day, require_list, require_mapping,
                      sha256_canonical, split_map)

SCHEMA_VERSION = 1
JOIN_WINDOW_S = 7.5
ROW_CATEGORIES = ("total", "noReturn", "h1Only", "h2Only", "both", "invalidQuality",
                  "malformed", "absentFile")
NO_RETURN = 9999


def _empty_row_counts():
    return {category: 0 for category in ROW_CATEGORIES}


def _no_return(height):
    return height is None or height == NO_RETURN


def _category(row, what):
    require_mapping(row, what)
    if parse_row_utc(row.get("rawTime")) is None:
        return "malformed"
    quality = row.get("quality")
    if quality in ("invalid", "unknown"):
        return "invalidQuality"
    h1 = _no_return(row.get("h1M"))
    h2 = _no_return(row.get("h2M"))
    if h1 and h2:
        return "noReturn"
    if h2:
        return "h1Only"
    if h1:
        return "h2Only"
    return "both"


def run_census(inventory):
    """Count the campaign inputs and freeze the split/key ledger. Pure, deterministic."""
    inv = require_mapping(inventory, "inventory")
    days_in = require_list(inv.get("days"), "days")
    pairs_in = inv.get("pairs", [])
    reports_in = inv.get("reports", [])
    assumptions = inv.get("assumptions", [])
    require_list(pairs_in, "pairs")
    require_list(reports_in, "reports")
    require_list(assumptions, "assumptions")

    day_values = [require_mapping(day, "days[%d]" % index) for index, day in enumerate(days_in)]
    order, heldout, split_of = split_map([day.get("utcDay") for day in day_values])

    # ---- report rows, counted once per row under the ROW's UTC day -------------------
    # A printed MSK time is converted once: a row printed at 00:00-02:59 MSK belongs to the
    # previous UTC day, so the per-day census follows the converted row, not the file name.
    # A malformed row has no UTC instant and is counted under its report file's own day.
    per_day = {day: _empty_row_counts() for day in order}
    row_slots = []                      # every parseable row: file, row index, UTC time
    for index, report in enumerate(reports_in):
        require_mapping(report, "reports[%d]" % index)
        file_name = report.get("file")
        if not isinstance(file_name, str) or not file_name:
            raise InvalidInput("reports[%d].file must be a non-empty string" % index)
        file_day = report_file_day(file_name)
        if file_day is None:
            raise InvalidInput(
                "report file %r is not labelled with a calendar day; absent-file and "
                "malformed-row counts cannot be assigned" % file_name)
        if report.get("missing"):
            if file_day not in per_day:
                raise InvalidInput(
                    "report file %r is absent and its day %s is not listed; the missing "
                    "file cannot be counted in the cohort" % (file_name, file_day))
            per_day[file_day]["absentFile"] += 1
            continue
        if file_day not in per_day:
            # A report file may be labelled with a day just outside the listed UTC cohort
            # (the instrument's own day around midnight); its rows are counted where their
            # converted UTC time falls, and every one of them must fall in a listed day.
            pass
        rows = require_list(report.get("rows", []), "reports[%d].rows" % index)
        for row_index, row in enumerate(rows):
            what = "reports[%d].rows[%d]" % (index, row_index)
            category = _category(row, what)
            parsed = parse_row_utc(row.get("rawTime"))
            if parsed is None:
                day = file_day
            else:
                day = day_of(parsed)
                if day not in per_day:
                    raise InvalidInput(
                        "%s is printed on %s, which is not a listed UTC day; the inventory "
                        "must scope its rows to the listed cohort instead of silently "
                        "dropping this row" % (what, day))
            per_day[day]["total"] += 1
            per_day[day][category] += 1
            if parsed is not None:
                # The raw row travels with the join so a reader can recheck the state and
                # the heights without the census reinterpreting them.
                row_slots.append({"file": file_name, "row": row_index, "utc": parsed,
                                  "utcDay": day, "state": category, "raw": row})

    # ---- pair keys: unique, processed ones are the join keys --------------------------
    seen = set()
    processed = []                       # (key, utc datetime), input order, unique
    pair_index = {}
    for index, pair in enumerate(pairs_in):
        require_mapping(pair, "pairs[%d]" % index)
        key = pair.get("key")
        if not isinstance(key, str) or not key:
            raise InvalidInput("pairs[%d].key must be a non-empty string" % index)
        if key in seen:
            continue
        seen.add(key)
        parsed = parse_key_utc(key)
        pair_index[key] = {"decoded": bool(pair.get("decoded")),
                           "cached": bool(pair.get("cached"))}
        if parsed is not None and pair.get("decoded"):
            processed.append((key, parsed))

    processed_keys = [key for key, _ in processed]
    for key, parsed in processed:
        if day_of(parsed) not in per_day:
            raise InvalidInput(
                "processed pair key %s belongs to %s, which is not a listed UTC day"
                % (key, day_of(parsed)))

    # ---- nearest existing row per processed key --------------------------------------
    # Sorted row times plus a window scan: the same nearest rule as a full scan, without
    # comparing every key against every row on a 23-day native-cadence inventory.
    ordered_rows = sorted(row_slots, key=lambda slot: (slot["utc"], slot["file"], slot["row"]))
    row_times = [slot["utc"] for slot in ordered_rows]
    window = dt.timedelta(seconds=JOIN_WINDOW_S)
    targets = []
    for key, parsed in processed:
        lo = bisect.bisect_left(row_times, parsed - window)
        hi = bisect.bisect_right(row_times, parsed + window)
        candidates = []
        for slot in ordered_rows[lo:hi]:
            delta = abs((slot["utc"] - parsed).total_seconds())
            if delta <= JOIN_WINDOW_S:
                candidates.append((delta, slot))
        if not candidates:
            targets.append(None)
            continue
        candidates.sort(key=lambda item: (item[0], item[1]["utc"], item[1]["file"],
                                          item[1]["row"]))
        delta, slot = candidates[0]
        targets.append({"file": slot["file"], "row": slot["row"], "utc": slot["utc"],
                        "utcDay": slot["utcDay"], "delta": delta, "state": slot["state"],
                        "raw": slot["raw"]})

    by_slot = {}
    for (key, _), target in zip(processed, targets):
        if target is not None:
            by_slot.setdefault((target["file"], target["row"]), []).append(
                (target["delta"], key))

    joins = []
    for (key, parsed), target in zip(processed, targets):
        key_day = day_of(parsed)
        split = split_of[key_day]
        entry = {"key": key, "utcDay": key_day, "split": split,
                 "disposition": "unmatched", "reportFile": None, "reportRow": None,
                 "rowState": None, "reportTimeUtc": None, "deltaSeconds": None,
                 "raw": None}
        if target is not None:
            winner = min(by_slot[(target["file"], target["row"])])
            file_day = report_file_day(target["file"])
            entry.update({"reportFile": target["file"], "reportRow": target["row"],
                          "rowState": target["state"],
                          "reportTimeUtc": iso_z(target["utc"]),
                          "deltaSeconds": round(float(target["delta"]), 6),
                          "raw": target["raw"]})
            if split_of[target["utcDay"]] != split:
                entry["disposition"] = "cross_split_excluded"
            elif winner[1] == key:
                entry["disposition"] = "scored_candidate"
            else:
                entry["disposition"] = "duplicate_slot"
        joins.append(entry)

    # ---- per-day and total counters ---------------------------------------------------
    decoded_by_day = {}
    cached_by_day = {}
    for key in processed_keys:
        day = key[:10]
        decoded_by_day[day] = decoded_by_day.get(day, 0) + 1
    for key, flags in pair_index.items():
        if flags["cached"]:
            cached_by_day[key[:10]] = cached_by_day.get(key[:10], 0) + 1

    day_rows = []
    for day in day_values:
        label = day["utcDay"]
        archives = require_list(day.get("archives", []), label + ".archives")
        listed = require_list(day.get("listedPairs", []), label + ".listedPairs")
        failures = require_list(day.get("decodeFailures", []), label + ".decodeFailures")
        listed_keys = []
        for index, key in enumerate(listed):
            if not isinstance(key, str):
                raise InvalidInput("%s.listedPairs[%d] must be a string" % (label, index))
            listed_keys.append(key)
        processed_count = decoded_by_day.get(label, 0)
        processed_here = set(key for key, parsed in processed if day_of(parsed) == label)
        unavailable = len([key for key in listed_keys if key not in processed_here])
        day_rows.append({
            "utcDay": label,
            "split": split_of[label],
            "archives": len(archives),
            "listedPairs": len(listed_keys),
            "decodedImages": 2 * processed_count,
            "decodeFailures": len(failures),
            "processedPairs": processed_count,
            "cachedPairs": cached_by_day.get(label, 0),
            "unavailable": unavailable,
            "reportRows": per_day[label],
        })

    totals = _empty_row_counts()
    for day in day_rows:
        for category in ROW_CATEGORIES:
            totals[category] += day["reportRows"][category]
    counts = {
        "archives": sum(day["archives"] for day in day_rows),
        "listedPairs": sum(day["listedPairs"] for day in day_rows),
        "decodedImages": sum(day["decodedImages"] for day in day_rows),
        "decodeFailures": sum(day["decodeFailures"] for day in day_rows),
        "processedPairs": sum(day["processedPairs"] for day in day_rows),
        "cachedPairs": sum(day["cachedPairs"] for day in day_rows),
        "unavailable": sum(day["unavailable"] for day in day_rows),
        "reportRows": totals,
    }

    ledger = sha256_canonical({"days": sorted(order), "keys": sorted(processed_keys)})
    return {
        "schemaVersion": SCHEMA_VERSION,
        "stage": "census",
        "assumptions": assumptions,
        "split": {"order": order, "heldout": heldout},
        "days": day_rows,
        "joins": joins,
        "counts": counts,
        "ledgerChecksum": ledger,
    }
