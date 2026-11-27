# PURPOSE: The small set of conventions the four archive-benchmark stages share, so that
#          each rule (time conversion, split order, report-file day, canonical hashing,
#          invalid-input refusal) has ONE owner and a stage cannot silently invent a second:
#
#          (1) TIME. A DOL-2 printed time is MSK (UTC+03:00) and is converted exactly once;
#              a time ending in Z is already UTC. The accepted raw dialects are the frozen
#              fixture form "YYYY-MM-DD HH:MM:SS[.ffffff]", an ISO form with an explicit
#              offset or Z, and the campaign's compact 12-digit "YYMMDDHHMMSS" MSK stamp.
#              An unparsable time is MALFORMED (a reported state), never a silent zero.
#          (2) SPLIT. Listed UTC days in listed order, one-indexed, every third day held out.
#              A day with no returns or no cache keeps its assigned split.
#          (3) REPORT-FILE DAY. A report file is labelled with the calendar day in its name
#              (the instrument's own day); that label is the day its rows belong to for the
#              per-day census and for the cross-split exclusion of a midnight join.
#          (4) CANONICAL JSON. The ledger checksum and any later digest use sorted keys and
#              the compact separators, so the same value hashes the same everywhere.
# INPUTS: raw strings from an inventory, numbers from a scene; nothing is read from disk.
# OUTPUTS: InvalidInput (the one refusal a stage raises), parsed UTC datetimes, ISO-Z
#          strings with milliseconds, canonical JSON and its sha256.
# KEYWORDS: conventions, refusal, msk_utc, split, canonical_json, checksum
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timedelta, timezone

MSK = timezone(timedelta(hours=3))
DOL2_PRINTED_ZONE = "UTC+03:00"

# A day label in a report file name: either an ISO date or the instrument's 6-digit YYMMDD.
_ISO_DAY = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_COMPACT_DAY = re.compile(r"(?<!\d)(\d{2})(\d{2})(\d{2})(?!\d)")
_COMPACT_TIME = re.compile(r"^(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})$")


class InvalidInput(ValueError):
    """The stage was given an input it cannot interpret; the caller exits 2, not 0."""


def require_mapping(value, what):
    if not isinstance(value, dict):
        raise InvalidInput("%s must be an object" % what)
    return value


def require_list(value, what):
    if not isinstance(value, list):
        raise InvalidInput("%s must be a list" % what)
    return value


def finite_number(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidInput("%s must be a number" % what)
    number = float(value)
    if not math.isfinite(number):
        raise InvalidInput("%s must be finite" % what)
    return number


def number_or_null(value, what):
    if value is None:
        return None
    return finite_number(value, what)


def text(value, what):
    if not isinstance(value, str) or not value:
        raise InvalidInput("%s must be a non-empty string" % what)
    return value


def triple(value, what):
    require_list(value, what)
    if len(value) != 3:
        raise InvalidInput("%s must have three components" % what)
    return [finite_number(v, what) for v in value]


def parse_row_utc(raw):
    """A DOL-2 printed row time as an aware UTC datetime, or None when malformed.

    MSK is applied exactly once. Z/offset strings are already absolute and are only parsed.
    """
    if not isinstance(raw, str):
        return None
    value = raw.strip()
    if not value:
        return None
    try:
        if value.endswith("Z"):
            parsed = datetime.fromisoformat(value[:-1] + "+00:00")
        elif "T" in value and ("+" in value[10:] or "-" in value[10:]):
            parsed = datetime.fromisoformat(value)
        elif "T" in value and " " not in value:
            parsed = datetime.fromisoformat(value).replace(tzinfo=MSK)
        else:
            parsed = None
            for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
                try:
                    parsed = datetime.strptime(value, fmt)
                    break
                except ValueError:
                    continue
            if parsed is None:
                compact = _COMPACT_TIME.match(value)
                if compact is None:
                    return None
                parts = [int(group) for group in compact.groups()]
                parsed = datetime(2000 + parts[0], parts[1], parts[2],
                                  parts[3], parts[4], parts[5])
            parsed = parsed.replace(tzinfo=MSK)
    except ValueError:
        return None
    return parsed.astimezone(timezone.utc)


def parse_key_utc(key):
    """A frozen stereo-pair key as an aware UTC datetime; the Z form is checked."""
    if not isinstance(key, str) or not key.endswith("Z"):
        raise InvalidInput("pair key %r must be a UTC timestamp ending in Z" % (key,))
    parsed = parse_row_utc(key)
    if parsed is None:
        raise InvalidInput("pair key %r is not a UTC timestamp" % (key,))
    return parsed


def iso_z(parsed):
    """The census form of an instant: UTC, exactly three fractional digits, trailing Z."""
    return parsed.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def day_of(parsed):
    return parsed.strftime("%Y-%m-%d")


def split_map(days):
    """Ordered one-indexed every-third-day split; a day appears once and keeps its slot."""
    order = []
    for index, day in enumerate(days):
        label = text(day, "days[%d].utcDay" % index)
        if label in order:
            raise InvalidInput("day %s is listed twice; order the listed UTC days once" % label)
        order.append(label)
    heldout = [day for index, day in enumerate(order) if (index + 1) % 3 == 0]
    held = set(heldout)
    return order, heldout, {day: ("heldout" if day in held else "development") for day in order}


def report_file_day(file_name):
    """The calendar day a report file is labelled with, or None when it carries none."""
    if not isinstance(file_name, str):
        return None
    base = file_name.replace("\\", "/").split("/")[-1]
    match = _ISO_DAY.search(base)
    if match is not None:
        year, month, day = (int(group) for group in match.groups())
        try:
            return datetime(year, month, day).strftime("%Y-%m-%d")
        except ValueError:
            return None
    match = _COMPACT_DAY.search(base)
    if match is not None:
        year, month, day = (int(group) for group in match.groups())
        try:
            return datetime(2000 + year, month, day).strftime("%Y-%m-%d")
        except ValueError:
            return None
    return None


def canonical_json(value):
    """One byte form for a value: sorted keys, compact separators, no NaN/Infinity."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      ensure_ascii=False)


def sha256_canonical(value):
    return "sha256:" + hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return None
    middle = n // 2
    if n % 2:
        return float(ordered[middle])
    return 0.5 * (ordered[middle - 1] + ordered[middle])
