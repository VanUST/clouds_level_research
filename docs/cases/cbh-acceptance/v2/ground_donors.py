#!/usr/bin/env python3
"""Independent grounding for the v2 report-slot and donor map.

Recomputes every declared donor from the stereo key and the frozen schedule and
checks the frozen report-slot sidecar. Exit 0 only when all relations hold.
Run: python docs/cases/cbh-acceptance/v2/ground_donors.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures"


def load(name):
    return json.loads((FIX / name).read_text())


def key_dt(key):
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S.%fZ"):
        try:
            return datetime.strptime(key, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    raise ValueError(key)


def fmt(value):
    return value.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def expected_donor(key, kind, offset_s=0.0, donor_day=None):
    base = key_dt(key)
    if kind == "clock_shift":
        return fmt(base + timedelta(seconds=offset_s))
    if kind in ("direct", "footprint", "shifted_beam"):
        return fmt(base + timedelta(seconds=2))
    if kind == "foreign_day":
        day = datetime.strptime(donor_day, "%Y-%m-%d").date()
        return fmt(base.replace(year=day.year, month=day.month, day=day.day))
    raise AssertionError("unknown arm kind: " + kind)


def nearest_catalog(query, state):
    q = key_dt(query)
    best = None
    for stamp in state:
        delta = abs((key_dt(stamp) - q).total_seconds())
        if delta <= 7.5 and (best is None or delta < best[0]
                             or (delta == best[0] and key_dt(stamp) < key_dt(best[1]))):
            best = (delta, stamp)
    return best[1] if best else None


def main():
    catalog = load("report_slots.json")
    bench = load("benchmark.json")
    state = {s["reportTimeUtc"]: s["state"] for s in catalog["slots"]}
    errors = []
    checked = 0
    keys = [row["key"] for row in bench["ledger"]["keys"]]
    if keys != sorted(keys):
        errors.append("ledger keys are not sorted")
    for row in bench["ledger"]["keys"]:
        selected = nearest_catalog(row["key"], state)
        if row["reportTimeUtc"] != selected:
            errors.append("ledger slot %s != nearest %s"
                          % (row["key"], selected))
    if state.get("2025-06-03T06:39:58.000Z") != "no_return":
        errors.append("the designated no_return slot is absent")
    key4 = [r for r in bench["ledger"]["keys"]
            if r["key"] == "2025-06-03T06:40:00Z"]
    if not key4 or key4[0]["reportTimeUtc"] != "2025-06-03T06:39:58.000Z":
        errors.append("the nearer no_return slot is bypassed for 06:40:00Z")
    heldout = set(bench["ledger"]["split"]["heldout"])
    ledger_slot = {row["key"]: row["reportTimeUtc"] for row in bench["ledger"]["keys"]}
    for name, arm in bench["controls"].items():
        definition = arm["definition"]
        kind = definition["kind"]
        offset = definition.get("offsetS", 0)
        donor_day = definition.get("donorUtcDay")
        rows = [r for r in arm["rows"]
                if r["key"][:10] == "2025-06-03" and r["key"] in ledger_slot]
        for row in rows:
            checked += 1
            key = row["key"]
            if kind in ("direct", "footprint", "shifted_beam"):
                selected = nearest_catalog(key, state)
                if ledger_slot[key] != selected:
                    errors.append("%s %s ledger slot %s != nearest %s"
                                  % (name, key, ledger_slot[key], selected))
                if selected is None:
                    if row["reportTimeUtc"] is not None or row.get("reason") != "missing_slot":
                        errors.append("%s %s missing nominal slot not kept" % (name, key))
                    continue
                slot_state_now = state.get(selected)
                if row["reportTimeUtc"] != selected:
                    errors.append("%s %s zero-lag slot %s != selected %s"
                                  % (name, key, row["reportTimeUtc"], selected))
                if slot_state_now != "valid" and (row.get("reason") != slot_state_now
                                                  or row.get("proposal") != "indeterminate"):
                    errors.append("%s %s unusable selected slot state not kept (%s)"
                                  % (name, key, slot_state_now))
                continue
            want = expected_donor(key, kind, offset, donor_day)
            if kind == "clock_shift":
                if want[:10] != key[:10]:
                    if row["reportTimeUtc"] is not None or row.get("reason") != "invalid_cross_midnight":
                        errors.append("%s %s crossing clock donor must be null with reason"
                                      % (name, key))
                    continue
                matched = nearest_catalog(want, state)
                if matched is None:
                    if row["reportTimeUtc"] is not None or row.get("reason") != "missing_donor":
                        errors.append("%s %s missing clock donor not explicit" % (name, key))
                    continue
                want = matched
            else:
                if want[:10] != donor_day:
                    if row["reportTimeUtc"] is not None or row.get("reason") != "donor_crosses_midnight":
                        errors.append("%s %s out-of-cohort donor must be null with reason"
                                      % (name, key))
                    continue
                matched = nearest_catalog(want, state)
                if matched is None:
                    if row["reportTimeUtc"] is not None or row.get("reason") != "missing_donor":
                        errors.append("%s %s missing foreign donor not explicit" % (name, key))
                    continue
                want = matched
            state_now = state.get(want)
            if state_now is None:
                if row["reportTimeUtc"] is not None or row.get("reason") != "missing_donor":
                    errors.append("%s %s missing donor must be null with reason" % (name, key))
            elif state_now != "valid":
                if row["reportTimeUtc"] != want or row.get("reason") != state_now:
                    errors.append("%s %s unusable donor must retain timestamp and state"
                                  % (name, key))
            elif row["reportTimeUtc"] != want:
                errors.append("%s %s donor %s != %s"
                              % (name, key, row["reportTimeUtc"], want))
    print("donor rows checked: %d" % checked)
    print("catalog slots: %d" % len(catalog["slots"]))
    if errors:
        for line in errors:
            print("ERROR " + line)
        return 1
    print("donor map OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
