#!/usr/bin/env python3
"""Independent native stereo/DOL-2 availability census under the v2 ordering.

Order (docs/cases/cbh-acceptance/CONTRACT.md:210-215): join nearest existing slot
(+-7.5 s inclusive, earlier on exact tie, adjacent UTC days), classify cross-split /
out-of-cohort, then dedup only joinable same-split keys (smallest |delta|, earlier key).
The half-open [08:00,16:00) UTC window filters stereo keys, never report slots.
Refuses a cohort join whose nearest slot is timed-malformed or conflicting.

Standalone: python3 stdlib + 7z on PATH; reads archive headers and DOL-2 logs; no decode.
"""
import argparse, bisect, collections, csv, datetime as dt, hashlib, json, os, re, subprocess

MEMBER_RE = re.compile(r"^snapshots-(?P<day>\d{4}-\d{2}-\d{2})/img-(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})devID(?P<dev>[12])\.jpg$")
ROW_RE = re.compile(r"^(?P<ts>\d{12})\s+MSK\s+H1\s*=\s*(?:b')?(?P<h1>\d+)(?:')?\s+H2\s*=\s*(?:b')?(?P<h2>\d+)(?:')?\s+L\s*=\s*(?:b')?(?P<l>\d+)(?:')?\s+Q\s*=\s*(?:b')?(?P<q>\d+)(?:')?")
TS_SEARCH = re.compile(r"(\d{12})\s+MSK")
TOL_PAIR, TOL_JOIN, TOL_CELL = dt.timedelta(seconds=2), dt.timedelta(seconds=7.5), dt.timedelta(seconds=7.5)
SHIFT, NO_RETURN = dt.timedelta(hours=3), 9999
WIN = (dt.time(8, 0, 0), dt.time(16, 0, 0))    # half-open [start, end)


def _utc(ts):
    return dt.datetime(int(ts[0:2]) + 2000, int(ts[2:4]), int(ts[4:6]),
                       int(ts[6:8]), int(ts[8:10]), int(ts[10:12])) - SHIFT


def seven_zip():
    for name in ("7z", "7zz", "7za", "7zr"):
        p = subprocess.run(["which", name], capture_output=True, text=True).stdout.strip()
        if p:
            return p
    raise SystemExit("no 7z binary on PATH")


def list_members(archive):
    out = subprocess.run([seven_zip(), "l", "-slt", str(archive)], capture_output=True, text=True, timeout=600)
    if out.returncode != 0:
        raise SystemExit("7z l failed for %s rc=%d" % (archive, out.returncode))
    entries, cur, started = [], {}, False
    for line in out.stdout.splitlines():
        if line.strip() == "----------":
            started = True; continue
        if not started:
            continue
        if not line.strip():
            if cur:
                entries.append(cur); cur = {}
            continue
        if " = " in line:
            k, v = line.split(" = ", 1); cur[k] = v
    if cur:
        entries.append(cur)
    members = []
    for e in entries:
        m = MEMBER_RE.match(e.get("Path", ""))
        if m and not e.get("Attributes", "").startswith("D"):
            members.append((int(m.group("dev")), dt.datetime.strptime(m.group("ts"), "%Y-%m-%dT%H-%M-%S")))
    return members


def pair_keys(members):
    d1 = sorted(t for d, t in members if d == 1)
    d2 = sorted(t for d, t in members if d == 2)
    used, keys, unpaired = set(), [], 0
    for t in d1:
        i = bisect.bisect_left(d2, t)
        cand = [x for x in (d2[i - 1] if i > 0 else None, d2[i] if i < len(d2) else None)
                if x is not None and x not in used]
        if not cand:
            unpaired += 1; continue
        best = min(cand, key=lambda x: abs(x - t))
        if abs(best - t) <= TOL_PAIR:
            used.add(best); keys.append(t)
        else:
            unpaired += 1
    return keys, unpaired, len(d1), len(d2)


class SlotStore:
    """Report slots, expected 15 s grid and gap accounting."""

    def __init__(self):
        self.rows = []                  # every parsed or timed-malformed row
        self.slots = {}                 # utc -> {"state":..., "members":[row,...]}
        self.cells = set()              # accepted expected 15 s grid instants
        self.gap_cells = set()          # expected instants with no report (gaps)
        self.cell_fill = {}             # cell -> [observed utc,...]
        self.off_grid = []
        self.counters = collections.Counter()

    def add_file(self, name, lines):
        parsed = []
        local = collections.Counter()
        for lineno, line in enumerate(lines, 1):
            self.counters["lines"] += 1
            m = ROW_RE.match(line)
            if m:
                row = dict(utc=_utc(m.group("ts")), h1=int(m.group("h1")), h2=int(m.group("h2")),
                           l=int(m.group("l")), q=int(m.group("q")), file=name, line=lineno,
                           kind="parsed", raw=line.rstrip("\n"))
                local["parsed"] += 1
            else:
                mm = TS_SEARCH.search(line)
                local["malformed"] += 1
                self.counters["malformed_rows"] += 1
                if mm:
                    local["malformed_timed"] += 1
                    self.counters["malformed_timed"] += 1
                    row = dict(utc=_utc(mm.group(1)), h1=None, h2=None, l=None, q=None,
                               file=name, line=lineno, kind="malformed", raw=line.rstrip("\n"))
                else:
                    local["malformed_untimed"] += 1
                    self.counters["malformed_untimed"] += 1
                    self.counters.setdefault("malformed_untimed_samples", []).append([name, lineno])
                    continue
            parsed.append(row)
        self._build_grid(parsed)
        for row in parsed:
            self.rows.append(row)
            self.slots.setdefault(row["utc"], {"state": "parsed", "members": []})["members"].append(row)
        self.counters["files"] += 1
        self.counters["parsed_rows"] += local["parsed"]
        # classify slots whose members disagree or are malformed
        for t, slot in self.slots.items():
            kinds = set(m["kind"] for m in slot["members"])
            contents = set((m["h1"], m["h2"], m["l"], m["q"]) for m in slot["members"])
            if len(slot["members"]) > 1 and len(contents) > 1:
                slot["state"] = "conflicting"
                self.counters["conflicting_slots"] += 1
                self.counters["identical_duplicate_rows"] += 0
            elif kinds == {"parsed"}:
                slot["state"] = "parsed"
                if len(slot["members"]) > 1:
                    self.counters["identical_duplicate_rows"] += len(slot["members"]) - 1
            elif kinds == {"malformed"}:
                slot["state"] = "malformed"
            else:
                slot["state"] = "conflicting"
                self.counters["conflicting_slots"] += 1

    def _build_grid(self, rows):
        """Chain the expected 15 s grid from the file's own report instants.

        A subsequent instant is on-grid when its distance from the last accepted cell is
        within 2 s of a positive multiple of 15 s; skipped multiples become gap cells.
        A near-zero step is a duplicate, anything else is off-grid and fills no cell.
        """
        if not rows:
            return
        instants = sorted(set(r["utc"] for r in rows))
        last = instants[0]
        self.cells.add(last)
        for t in instants[1:]:
            delta = (t - last).total_seconds()
            k = int(round(delta / 15.0))
            tol = 2.0 if k == 1 else 2.0 + 2.0 * k
            if k >= 1 and abs(delta - 15.0 * k) <= tol:
                for j in range(1, k):
                    self.gap_cells.add(last + dt.timedelta(seconds=15 * j))
                last = t
                self.cells.add(t)
            elif abs(delta) <= 2.0:
                self.counters["duplicate_close_instants"] += 1
            else:
                self.off_grid.append(t)

    def finalise_grid(self):
        # gap cells are already the expected instants with no report
        pass

    def gaps_by_day(self, days):
        gaps, expected = {}, {}
        for d in days:
            gaps[d] = sum(1 for c in self.gap_cells if c.date().isoformat() == d)
            expected[d] = sum(1 for c in self.cells if c.date().isoformat() == d) + gaps[d]
        return gaps, expected

    def slot_times(self):
        if getattr(self, "_times", None) is None:
            self._times = sorted(self.slots)
        return self._times

    def nearest(self, t):
        times = self.slot_times()
        i = bisect.bisect_left(times, t)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(times):
                t2 = times[j]
                key = (abs(t2 - t), t2)
                if best is None or key < best[0]:
                    best = (key, t2)
        if best is not None and best[0][0] <= TOL_JOIN:
            return best
        return None


def row_state(slot):
    rep = slot["members"][0]
    if rep["kind"] != "parsed":
        return "malformed"
    h1 = rep["h1"] != NO_RETURN
    h2 = rep["h2"] != NO_RETURN
    if h1 and h2:
        return "both"
    if h1:
        return "h1_only"
    if h2:
        return "h2_only"
    return "no_return"


def row_quality(slot):
    rep = slot["members"][0]
    if rep["kind"] != "parsed":
        return "unknown"
    if rep["h1"] == NO_RETURN and rep["h2"] == NO_RETURN:
        return "ok"
    return "ok" if rep["q"] >= 1 else "invalid"


def census(population, store, split, windowed):
    entries, per = [], {}
    for d in population:
        per[d] = collections.Counter(keys=0, unmatched=0, rejected_malformed_slot=0,
                                     rejected_conflicting_slot=0, cross_split=0, out_of_cohort=0,
                                     joinable=0, deduplicated=0, eligible=0, h1_only=0, h2_only=0,
                                     both=0, no_return=0, quality_ok=0, quality_invalid=0,
                                     quality_unknown=0, selected_slot_out_of_window=0)
    for d, keys in population.items():
        for t in keys:
            e = dict(day=d, split=split[d], key=t.isoformat() + "Z",
                     window=int(WIN[0] <= t.time() < WIN[1]), disposition="",
                     report_time_utc="", delta_s="", row_state="", quality="", reason="")
            hit = store.nearest(t)
            rec = per[d]; rec["keys"] += 1
            if hit is None:
                rec["unmatched"] += 1
                e.update(disposition="unmatched", reason="no report within +-7.5 s")
                entries.append(e); continue
            _, slot_utc = hit
            slot = store.slots[slot_utc]
            delta = slot_utc - t
            e.update(report_time_utc=slot_utc.isoformat() + "Z", delta_s="%.3f" % delta.total_seconds())
            if slot["state"] == "malformed":
                rec["rejected_malformed_slot"] += 1
                e.update(disposition="rejected_malformed_slot", reason="nearest slot is timed-malformed")
            elif slot["state"] == "conflicting":
                rec["rejected_conflicting_slot"] += 1
                e.update(disposition="rejected_conflicting_slot", reason="nearest slot has conflicting copies")
            else:
                rday = slot_utc.date().isoformat()
                if rday not in split:
                    rec["out_of_cohort"] += 1
                    e.update(disposition="out_of_cohort", reason="report day " + rday)
                elif split[rday] != split[d]:
                    rec["cross_split"] += 1
                    e.update(disposition="cross_split", reason="report split " + split[rday])
                else:
                    rec["joinable"] += 1
                    e.update(disposition="joinable", row_state=row_state(slot), quality=row_quality(slot))
            entries.append(e)
    groups = collections.defaultdict(list)
    for e in entries:
        if e["disposition"] == "joinable":
            groups[e["report_time_utc"]].append(e)
    for slot, grp in groups.items():
        grp.sort(key=lambda x: (abs(float(x["delta_s"])), x["key"]))
        grp[0]["disposition"] = "eligible"
        for x in grp[1:]:
            x["disposition"] = "deduplicated"
            x["reason"] = "another key is closer to the same report instant"
    for e in entries:
        rec = per[e["day"]]
        if e["disposition"] == "eligible":
            rec["eligible"] += 1
            rec[e["row_state"]] += 1
            rec["quality_" + e["quality"]] += 1
            if windowed:
                slot_hour = dt.datetime.fromisoformat(e["report_time_utc"].rstrip("Z")).time()
                if not (WIN[0] <= slot_hour < WIN[1]):
                    rec["selected_slot_out_of_window"] += 1
        elif e["disposition"] == "deduplicated":
            rec["deduplicated"] += 1
    return per, entries


def totals(per):
    c = collections.Counter()
    for v in per.values():
        c.update(v)
    return c


def validate(name, T):
    assert T["keys"] == (T["unmatched"] + T["rejected_malformed_slot"] + T["rejected_conflicting_slot"]
                         + T["cross_split"] + T["out_of_cohort"] + T["joinable"]), name
    assert T["joinable"] == T["eligible"] + T["deduplicated"], name
    assert T["eligible"] == T["h1_only"] + T["h2_only"] + T["both"] + T["no_return"], name
    assert T["eligible"] == T["quality_ok"] + T["quality_invalid"] + T["quality_unknown"], name


def selftest():
    def L(ts, h1, h2, q=99, l=9999):
        return "%s MSK H1 = b'%d' H2 = b'%d' L = b'%d' Q = b'%02d'" % (ts, h1, h2, l, q)
    lines = [
        L("250515030003", 1200, 9999),               # 00:00:03Z parsed (cell 00:00:03)
        "\x00\x00" + L("250515030018", 1300, 9999),  # timed malformed at 00:00:18Z (cell kept)
        L("250515030033", 1400, 9999),               # conflicting pair at 00:00:33Z
        L("250515030033", 1500, 9999),
        L("250515030048", 1600, 9999),               # identical duplicate at 00:00:48Z
        L("250515030048", 1600, 9999),
        "garbage without time",                      # untimed malformed, no slot
        L("250515030107", 1700, 9999),               # off-grid 00:01:07Z (cell 00:01:03 missing)
        L("250515030118", 1800, 9999),               # 00:01:18Z fills its own cell
    ]
    store = SlotStore()
    store.add_file("Zve_Sci_250515.txt", lines)
    store.finalise_grid()
    assert store.slots[dt.datetime(2025, 5, 15, 0, 0, 18)]["state"] == "malformed"
    assert store.slots[dt.datetime(2025, 5, 15, 0, 0, 33)]["state"] == "conflicting"
    assert store.slots[dt.datetime(2025, 5, 15, 0, 0, 48)]["state"] == "parsed"
    assert store.counters["identical_duplicate_rows"] == 1
    assert store.counters["malformed_untimed"] == 1 and store.counters["malformed_timed"] == 1
    gap_cell = dt.datetime(2025, 5, 15, 0, 1, 3)
    assert store.gap_cells == {gap_cell}
    assert store.off_grid == [dt.datetime(2025, 5, 15, 0, 1, 7)]
    assert dt.datetime(2025, 5, 15, 0, 0, 18) in store.cells      # malformed still occupies a cell
    assert len(store.cells) == 5 and len(store.gap_cells) == 1
    split = {"2025-05-15": "dev"}
    keys = {"2025-05-15": [dt.datetime(2025, 5, 15, 0, 0, 3), dt.datetime(2025, 5, 15, 0, 0, 18),
                           dt.datetime(2025, 5, 15, 0, 0, 33), dt.datetime(2025, 5, 15, 0, 0, 48),
                           dt.datetime(2025, 5, 15, 0, 1, 7), dt.datetime(2025, 5, 15, 0, 1, 18)]}
    per, entries = census(keys, store, split, windowed=True)
    T = totals(per); validate("selftest", T)
    by_key = {e["key"]: e for e in entries}
    assert by_key["2025-05-15T00:00:18Z"]["disposition"] == "rejected_malformed_slot"
    assert by_key["2025-05-15T00:00:33Z"]["disposition"] == "rejected_conflicting_slot"
    assert by_key["2025-05-15T00:00:48Z"]["disposition"] == "eligible"
    assert by_key["2025-05-15T00:01:07Z"]["disposition"] == "eligible"   # off-grid slot exists
    assert by_key["2025-05-15T00:01:18Z"]["disposition"] == "eligible"
    gaps, expected = store.gaps_by_day(["2025-05-15"])
    assert gaps["2025-05-15"] == 1 and expected["2025-05-15"] == 6
    # nearest selection is not bypassed: key 00:00:18Z refuses, it does not join 00:00:33Z or 00:00:03Z
    assert abs(float(by_key["2025-05-15T00:00:18Z"]["delta_s"])) == 0.0
    print("SELFTEST OK: malformed/conflicting nearest slots refused (no fallback); duplicate collapsed; "
          "off-grid 00:01:07Z kept as a slot but cell 00:01:03Z stays a gap; untimed malformed is not a slot; "
          "expected cells %d, gaps %d; partition keys=%d eligible=%d rejected_malformed=%d rejected_conflicting=%d"
          % (expected["2025-05-15"], gaps["2025-05-15"], T["keys"], T["eligible"],
             T["rejected_malformed_slot"], T["rejected_conflicting_slot"]))
    return 0


def run(data_root, out_dir, ledger_path):
    arch = {}
    for name in sorted(os.listdir(data_root)):
        m = re.match(r"^snapshots-(\d{4}-\d{2}-\d{2})-\d+\.7z$", name)
        if m:
            arch[m.group(1)] = os.path.join(data_root, name)
    days = sorted(arch)
    split = {d: ("heldout" if i % 3 == 0 else "dev") for i, d in enumerate(days, 1)}

    day_keys, member_counts = {}, {}
    for d in days:
        members = list_members(arch[d])
        keys, unpaired, n1, n2 = pair_keys(members)
        day_keys[d] = keys
        member_counts[d] = dict(members=len(members), dev1=n1, dev2=n2, unpaired_dev1=unpaired)

    sc = os.path.join(data_root, "Звенигород", "scilometer")
    store = SlotStore()
    dd = dt.date(2025, 5, 14)
    while dd <= dt.date(2025, 6, 10):
        name = "Zve_Sci_%02d%02d%02d.txt" % (dd.year % 100, dd.month, dd.day)
        p = os.path.join(sc, name)
        if os.path.isfile(p):
            store.add_file(name, list(open(p, encoding="utf-8", errors="replace")))
        else:
            store.counters["absent_files"] += 1
            store.counters.setdefault("absent_file_days", []).append(dd.isoformat())
        dd += dt.timedelta(days=1)
    store.finalise_grid()
    gaps, expected_cells = store.gaps_by_day(days)

    window_pop = {d: [t for t in day_keys[d] if WIN[0] <= t.time() < WIN[1]] for d in days}
    all_per, all_entries = census(day_keys, store, split, windowed=False)
    win_per, win_entries = census(window_pop, store, split, windowed=True)
    TA, TW = totals(all_per), totals(win_per)
    validate("allDay", TA); validate("window", TW)

    # selected report slots outside the half-open window (window population only)
    outside = collections.Counter()
    outside_samples = []
    for e in win_entries:
        if e["disposition"] == "eligible" and e["report_time_utc"]:
            slot_utc = dt.datetime.fromisoformat(e["report_time_utc"].rstrip("Z"))
            if not (WIN[0] <= slot_utc.time() < WIN[1]):
                outside[e["day"]] += 1
                if len(outside_samples) < 20:
                    outside_samples.append([e["key"], e["report_time_utc"], e["delta_s"]])

    # grid accounting per UTC day
    slots_by_day = collections.Counter(t.date().isoformat() for t in store.slots)
    off_by_day = collections.Counter(t.date().isoformat() for t in store.off_grid)
    mal_timed_days = collections.Counter(r["utc"].date().isoformat() for r in store.rows if r["kind"] == "malformed")
    grid = {}
    for d in days:
        observed = slots_by_day.get(d, 0)
        grid[d] = dict(nominalCells=5760, expectedCells=expected_cells[d], observedSlots=observed,
                       nominalMissing=5760 - observed, offGridSlots=off_by_day.get(d, 0),
                       interiorGaps=gaps[d], gridFilled=expected_cells[d] - gaps[d])

    def ledger_obj(entries, name):
        obj = {"split": {"order": days, "heldout": [d for d in days if split[d] == "heldout"]},
               "population": name,
               "keys": [{"key": e["key"], "utcDay": e["day"], "disposition": e["disposition"],
                         "reportTimeUtc": e["report_time_utc"] or None}
                        for e in sorted(entries, key=lambda x: x["key"])]}
        enc = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        return obj, "sha256:" + hashlib.sha256(enc.encode("utf-8")).hexdigest()

    split_totals = {}
    for name, per in (("allDay", all_per), ("window", win_per)):
        for sp in ("dev", "heldout"):
            c = collections.Counter()
            for d in days:
                if split[d] == sp:
                    c.update(per[d])
            split_totals[name + ":" + sp] = dict(c, days=[d for d in days if split[d] == sp])

    exc = []
    for pop, entries in (("allDay", all_entries), ("window", win_entries)):
        for e in entries:
            if e["disposition"] not in ("eligible", "deduplicated"):
                exc.append({"population": pop, "key": e["key"], "utcDay": e["day"], "split": e["split"],
                            "disposition": e["disposition"], "reportTimeUtc": e["report_time_utc"],
                            "deltaSeconds": e["delta_s"], "reason": e["reason"]})
    with open(os.path.join(out_dir, "exclusions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(exc[0]) if exc else ["population"])
        w.writeheader(); w.writerows(exc)

    max_abs = {}
    for name, entries in (("allDay", all_entries), ("window", win_entries)):
        vals = [abs(float(e["delta_s"])) for e in entries if e["delta_s"]]
        max_abs[name] = max(vals) if vals else 0.0

    day_out = [{"utcDay": d, "split": split[d], "allDay": dict(all_per[d]), "window": dict(win_per[d]),
                "grid": grid[d], "listedMembers": member_counts[d]} for d in days]
    cols = ["utcDay", "split"]
    for pop in ("allDay", "window"):
        cols += [pop + "_" + k for k in all_per[days[0]].keys()]
    cols += ["grid_" + k for k in sorted(grid[days[0]].keys())]
    rows_out = []
    for item in day_out:
        r = {"utcDay": item["utcDay"], "split": item["split"]}
        for pop in ("allDay", "window"):
            for k, v in item[pop].items():
                r[pop + "_" + k] = v
        for k, v in item["grid"].items():
            r["grid_" + k] = v
        rows_out.append(r)
    with open(os.path.join(out_dir, "per_day.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows_out)

    _, all_ck = ledger_obj(all_entries, "all-listed-keys")
    _, win_ck = ledger_obj(win_entries, "campaign-window-keys")
    summary = {
        "schemaVersion": "native-census/2",
        "stage": "native_census",
        "assumptions": [
            "pair key = devID1 UTC filename timestamp, +-2 s one-to-one devID2 at native cadence",
            "join = nearest existing slot within inclusive +-7.5 s, earlier on exact tie, adjacent UTC days included",
            "nearest slot is taken first; malformed or conflicting nearest slots are refused, no fallback to a good adjacent row",
            "campaign window = [08:00,16:00) UTC filters stereo keys only, never report slots",
            "split = sorted unique listed UTC days, one-indexed, every third held out",
            "dedup only joinable same-split keys; one key per normalized report instant, smallest |delta| then earlier key",
            "MSK printed time converted once as UTC+03:00; 9999 = no return; null is not a sentinel",
            "gap grid is CHAINED from each report file's own accepted instants: a step is one cell when within 2 s of 15 s, a skip of k cells when within 2+2k s of 15k; skipped cells are interiorGaps",
            "nominalCells is the ideal 5760 cells per 24 h; nominalMissing = nominalCells - observedSlots includes day-edge cells and is not an interior gap",
            "archive availability is header listing only; no decode is attempted in this census",
        ],
        "dataRoot": data_root, "listedDays": days, "split": split,
        "reportRows": dict(store.counters),
        "reportGrid": grid,
        "gridDefinition": {
            "chained": "cells chained from each file's accepted report instants; duplicates fill one cell, off-grid instants fill none",
            "interiorGaps": sum(g["interiorGaps"] for g in grid.values()),
            "nominalCellsPerUtcDay": 5760,
            "nominalMissing": sum(g["nominalMissing"] for g in grid.values()),
            "note": "nominalMissing counts the ideal 5760-cell day against distinct observed slots (day-edge cells included); it is not the interior gap count",
        },
        "selectedWindowSlotsOutsideWindow": {"count": sum(outside.values()),
                                             "byDay": dict(outside), "samples": outside_samples},
        "maxAbsDeltaSeconds": max_abs,
        "perDay": day_out,
        "totals": {"allDay": dict(TA), "window": dict(TW)},
        "splitTotals": split_totals,
        "ledgerChecksum": {"allDay": all_ck, "window": win_ck,
                           "rule": "sha256 of UTF-8 JSON, sorted keys, separators (, :), ensure_ascii=False, allow_nan=False"},
    }
    summary["checksums"] = {
        "runner": "sha256:" + hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
        "per_day.csv": "sha256:" + hashlib.sha256(open(os.path.join(out_dir, "per_day.csv"), "rb").read()).hexdigest(),
        "exclusions.csv": "sha256:" + hashlib.sha256(open(os.path.join(out_dir, "exclusions.csv"), "rb").read()).hexdigest(),
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    if ledger_path:
        _ld = os.path.dirname(ledger_path)
        if _ld:
            os.makedirs(_ld, exist_ok=True)
        with open(ledger_path, "w") as f:
            json.dump({"allDay": ledger_obj(all_entries, "all-listed-keys")[0],
                       "window": ledger_obj(win_entries, "campaign-window-keys")[0]},
                      f, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        with open(ledger_path, "rb") as f:
            summary["ledgerDocumentation"] = {
                "note": "full per-key ledger stays outside the publication bundle (--ledger); canonical population digests are the published identity; the ledger file digest is reported with the run evidence",
                "canonicalAllDay": all_ck, "canonicalWindow": win_ck}
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
    return summary, rows_out, TA, TW, (all_ck, win_ck)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser("~/clouds_data"))
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--ledger", default="/tmp/rev-census-4/ledger.json")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())
    os.makedirs(a.out, exist_ok=True)
    summary, rows, TA, TW, ck = run(a.data_root, a.out, a.ledger)
    print("day        split   allDayKeys/winKeys winEligible H1only both noRet rejMal rejConf offGrid gaps selOutWin")
    for r in rows:
        print("%s %-6s %6d/%-6d %11d %6d %4d %5d %6d %7d %7d %4d %9d" % (
            r["utcDay"], r["split"], r["allDay_keys"], r["window_keys"], r["window_eligible"],
            r["window_h1_only"], r["window_both"], r["window_no_return"],
            r["window_rejected_malformed_slot"], r["window_rejected_conflicting_slot"],
            r["grid_offGridSlots"], r["grid_interiorGaps"], r["window_selected_slot_out_of_window"]))
    for name, T, c in (("ALL-DAY", TA, ck[0]), ("WINDOW 08-16", TW, ck[1])):
        print("%-13s keys=%d unmatched=%d rej_malformed=%d rej_conflicting=%d cross=%d outcohort=%d "
              "joinable=%d dedup=%d eligible=%d h1_only=%d h2_only=%d both=%d no_return=%d invalidQ=%d off_win_slots=%d"
              % (name, T["keys"], T["unmatched"], T["rejected_malformed_slot"], T["rejected_conflicting_slot"],
                 T["cross_split"], T["out_of_cohort"], T["joinable"], T["deduplicated"], T["eligible"],
                 T["h1_only"], T["h2_only"], T["both"], T["no_return"], T["quality_invalid"],
                 T["selected_slot_out_of_window"]))
        print("  ledger %s" % c)
    print("max|delta| allDay=%s window=%s" % (summary["maxAbsDeltaSeconds"]["allDay"], summary["maxAbsDeltaSeconds"]["window"]))
    print("grid:", json.dumps(summary["reportGrid"]) if len(summary["reportGrid"]) < 3 else
          "expected=%d observed=%d offgrid=%d gaps=%d" % (
              sum(g["expectedCells"] for g in summary["reportGrid"].values()),
              sum(g["observedSlots"] for g in summary["reportGrid"].values()),
              sum(g["offGridSlots"] for g in summary["reportGrid"].values()),
              sum(g["interiorGaps"] for g in summary["reportGrid"].values())))
    print("selected window slots outside [08:00,16:00):", json.dumps(summary["selectedWindowSlotsOutsideWindow"]["count"]))


if __name__ == "__main__":
    main()

