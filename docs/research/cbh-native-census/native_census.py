#!/usr/bin/env python3
"""Independent native stereo/DOL-2 availability census under the v2 ordering.

Order (docs/cases/cbh-acceptance/CONTRACT.md:210-215):
  1. join: nearest existing DOL-2 slot within inclusive +-7.5 s, earlier on exact tie,
     over all timestamped slots (adjacent UTC days included);
  2. classify: report UTC day outside the cohort -> out_of_cohort; split(report day) !=
     split(key day) -> cross_split; otherwise joinable;
  3. dedup only joinable same-split keys: one key per normalized report instant,
     smallest |deltaSeconds| then earlier stereo UTC instant.
Campaign window is half-open [08:00,16:00) UTC.  Pairs are the project's +-2 s
one-to-one devID2 rule at native cadence; keys are devID1 UTC filename timestamps.

Standalone: needs only python3 (stdlib) and 7z on PATH; reads archive headers and
DOL-2 raw logs; writes nothing outside --out and --ledger.  No decode is attempted.
Dependencies: DATA_ROOT/snapshots-*.7z, DATA_ROOT/Звенигород/scilometer/Zve_Sci_YYMMDD.txt
"""
import argparse, bisect, collections, csv, datetime as dt, hashlib, json, os, re, subprocess, sys

MEMBER_RE = re.compile(r"^snapshots-(?P<day>\d{4}-\d{2}-\d{2})/img-(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})devID(?P<dev>[12])\.jpg$")
ROW_RE = re.compile(r"^(?P<ts>\d{12})\s+MSK\s+H1\s*=\s*(?:b')?(?P<h1>\d+)(?:')?\s+H2\s*=\s*(?:b')?(?P<h2>\d+)(?:')?\s+L\s*=\s*(?:b')?(?P<l>\d+)(?:')?\s+Q\s*=\s*(?:b')?(?P<q>\d+)(?:')?")
TOL_PAIR, TOL_JOIN = dt.timedelta(seconds=2), dt.timedelta(seconds=7.5)
SHIFT, NO_RETURN = dt.timedelta(hours=3), 9999
WIN = (dt.time(8, 0, 0), dt.time(16, 0, 0))    # half-open [start, end)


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
    rows, cur, started = [], {}, False
    for line in out.stdout.splitlines():
        if line.strip() == "----------":
            started = True
            continue
        if not started:
            continue
        if not line.strip():
            if cur:
                rows.append(cur); cur = {}
            continue
        if " = " in line:
            k, v = line.split(" = ", 1); cur[k] = v
    if cur:
        rows.append(cur)
    members = []
    for e in rows:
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


def load_reports(files):
    slots, rows, counters, seen = [], [], collections.Counter(), {}
    for path in files:
        name = os.path.basename(path)
        if not os.path.isfile(path):
            counters["absent_files"] += 1
            continue
        counters["files"] += 1
        for lineno, line in enumerate(open(path, encoding="utf-8", errors="replace"), 1):
            counters["lines"] += 1
            m = ROW_RE.match(line)
            if not m:
                counters["malformed_lines"] += 1
                counters.setdefault("malformed_samples", []).append([name, lineno])
                continue
            utc = dt.datetime.strptime(m.group("ts"), "%y%m%d%H%M%S") - SHIFT
            row = dict(utc=utc, h1=int(m.group("h1")), h2=int(m.group("h2")), l=int(m.group("l")),
                       q=int(m.group("q")), file=name, line=lineno)
            rows.append(row)
            if utc in seen:
                prev = seen[utc]
                if (prev["h1"], prev["h2"], prev["l"], prev["q"]) != (row["h1"], row["h2"], row["l"], row["q"]):
                    counters["conflicting_slots"] += 1
                else:
                    counters["identical_duplicates"] += 1
                continue
            seen[utc] = row
            slots.append(row)
    slots.sort(key=lambda r: r["utc"])
    return slots, rows, counters


def state_of(row):
    h1 = row["h1"] != NO_RETURN
    h2 = row["h2"] != NO_RETURN
    if h1 and h2:
        return "both"
    if h1:
        return "h1_only"
    if h2:
        return "h2_only"
    return "no_return"


def quality_of(row):
    # explicit input policy: no-return rows are ok; a reported return with Q < 1 is invalid
    if row["h1"] == NO_RETURN and row["h2"] == NO_RETURN:
        return "ok"
    if row["q"] >= 1:
        return "ok"
    return "invalid"


def run(data_root, out_dir, ledger_path):
    arch = {}
    for name in sorted(os.listdir(data_root)):
        m = re.match(r"^snapshots-(\d{4}-\d{2}-\d{2})-\d+\.7z$", name)
        if m:
            arch[m.group(1)] = os.path.join(data_root, name)
    days = sorted(arch)
    split = {d: ("heldout" if i % 3 == 0 else "dev") for i, d in enumerate(days, 1)}

    day_keys, unpaired_by_day = {}, {}
    for d in days:
        members = list_members(arch[d])
        keys, unpaired, n1, n2 = pair_keys(members)
        day_keys[d] = keys
        unpaired_by_day[d] = dict(unpaired=unpaired, dev1=n1, dev2=n2)

    sc = os.path.join(data_root, "Звенигород", "scilometer")
    files = []
    dd = dt.date(2025, 5, 14)
    while dd <= dt.date(2025, 6, 10):          # one guard day each side of the cohort
        files.append(os.path.join(sc, "Zve_Sci_%02d%02d%02d.txt" % (dd.year % 100, dd.month, dd.day)))
        dd += dt.timedelta(days=1)
    slots, all_rows, counters = load_reports(files)
    slot_times = [s["utc"] for s in slots]

    def join(t):
        i = bisect.bisect_left(slot_times, t)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(slot_times):
                cand = slots[j]
                k = (abs(cand["utc"] - t), cand["utc"])
                if best is None or k < best[0]:
                    best = (k, cand, cand["utc"] - t)
        if best is not None and best[0][0] <= TOL_JOIN:
            return best
        return None

    def census(population):
        """population: dict day -> [datetime]; returns per-day counters, ledger rows."""
        entries, per = [], {}
        for d in days:
            per[d] = collections.Counter(keys=0, unmatched=0, joined=0, cross_split=0,
                                         out_of_cohort=0, joinable=0, deduplicated=0, eligible=0,
                                         h1_only=0, h2_only=0, both=0, no_return=0,
                                         invalid_quality=0, quality_ok=0, quality_invalid=0,
                                         quality_unknown=0, at_1600=0, absent_slots=0)
        for d in days:
            for t in population.get(d, []):
                rec = per[d]
                rec["keys"] += 1
                if t.time() == WIN[1]:
                    rec["at_1600"] += 1
                e = dict(day=d, split=split[d], key=t.isoformat() + "Z", window=int(WIN[0] <= t.time() < WIN[1]),
                         disposition="", report_time_utc="", delta_s="", row_state="", quality="", reason="")
                hit = join(t)
                if hit is None:
                    rec["unmatched"] += 1
                    e["disposition"] = "unmatched"; e["reason"] = "no report within +-7.5 s"
                    entries.append(e); continue
                _, row, delta = hit
                rec["joined"] += 1
                rday = row["utc"].date().isoformat()
                e["report_time_utc"] = row["utc"].isoformat() + "Z"
                e["delta_s"] = "%.3f" % delta.total_seconds()
                e["row_state"] = state_of(row); e["quality"] = quality_of(row)
                if rday not in split:
                    rec["out_of_cohort"] += 1; e["disposition"] = "out_of_cohort"; e["reason"] = "report day " + rday
                elif split[rday] != split[d]:
                    rec["cross_split"] += 1; e["disposition"] = "cross_split"; e["reason"] = "report split " + split[rday]
                else:
                    rec["joinable"] += 1; e["disposition"] = "joinable"
                entries.append(e)
        # dedup only joinable same-split keys, per normalized report instant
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
                if e["quality"] == "ok":
                    rec["quality_ok"] += 1
                elif e["quality"] == "invalid":
                    rec["quality_invalid"] += 1
                else:
                    rec["quality_unknown"] += 1
            elif e["disposition"] == "deduplicated":
                rec["deduplicated"] += 1
        return per, entries

    window_pop = {d: [t for t in day_keys[d] if WIN[0] <= t.time() < WIN[1]] for d in days}
    all_per, all_entries = census(day_keys)
    win_per, win_entries = census(window_pop)

    # ---- checks
    def totals(per):
        c = collections.Counter()
        for v in per.values():
            c.update(v)
        return c
    TA, TW = totals(all_per), totals(win_per)
    assert TA["joined"] + TA["unmatched"] == TA["keys"]
    assert TA["joinable"] == TA["eligible"] + TA["deduplicated"]
    assert TA["eligible"] == TA["h1_only"] + TA["h2_only"] + TA["both"] + TA["no_return"]
    assert TW["eligible"] == TW["h1_only"] + TW["h2_only"] + TW["both"] + TW["no_return"]
    assert TA["eligible"] == TA["quality_ok"] + TA["quality_invalid"] + TA["quality_unknown"]

    # report-slot presence per UTC day
    present = collections.Counter(r["utc"].date().isoformat() for r in all_rows)
    gaps = {d: 5760 - present.get(d, 0) for d in days}

    def ledger_obj(per, entries, name):
        keys = [{"key": e["key"], "utcDay": e["day"], "disposition": e["disposition"],
                 "reportTimeUtc": e["report_time_utc"] or None} for e in sorted(entries, key=lambda x: x["key"])]
        obj = {"split": {"order": days, "heldout": [d for d in days if split[d] == "heldout"]},
               "population": name, "keys": keys}
        enc = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        return obj, "sha256:" + hashlib.sha256(enc.encode("utf-8")).hexdigest()

    day_out = []
    for d in days:
        a, w = all_per[d], win_per[d]
        day_out.append({
            "utcDay": d, "split": split[d],
            "allDay": dict(a, reportSlotGaps=gaps[d]),
            "window": dict(w),
        })

    summary = {
        "schemaVersion": "native-census/1",
        "stage": "native_census",
        "assumptions": [
            "pair key = devID1 UTC filename timestamp, +-2 s one-to-one devID2 at native cadence",
            "join = nearest existing slot within inclusive +-7.5 s, earlier on exact tie, adjacent UTC days included",
            "campaign window = [08:00,16:00) UTC (half-open)",
            "split = sorted unique listed UTC days, one-indexed, every third held out",
            "dedup only joinable same-split keys; one key per normalized report instant, smallest |delta| then earlier key",
            "MSK printed time converted once as UTC+03:00; 9999 = no return; null is not a sentinel",
            "archive availability is header listing only; no decode is attempted in this census",
        ],
        "dataRoot": data_root,
        "listedDays": days, "split": split,
        "reportFiles": dict(counters),
        "perDay": day_out,
        "totals": {"allDay": dict(TA), "window": dict(TW)},
        "maxAbsDeltaSeconds": {
            "allDay": max((abs(float(e["delta_s"])) for e in all_entries if e["delta_s"]), default=0.0),
            "window": max((abs(float(e["delta_s"])) for e in win_entries if e["delta_s"]), default=0.0),
        },
    }
    os.makedirs(out_dir, exist_ok=True)
    per_rows = []
    for d in days:
        r = {"utcDay": d, "split": split[d], "reportSlotGaps": gaps[d]}
        for pop, per in (("allDay", all_per), ("window", win_per)):
            for k, v in per[d].items():
                r[pop + "_" + k] = v
        per_rows.append(r)
    cols = list(per_rows[0])
    with open(os.path.join(out_dir, "per_day.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(per_rows)
    _, all_ck = ledger_obj(all_per, all_entries, "all-listed-keys")
    _, win_ck = ledger_obj(win_per, win_entries, "campaign-window-keys")
    summary["ledgerChecksum"] = {"allDay": all_ck, "window": win_ck,
                                 "rule": "sha256 of UTF-8 JSON, sorted keys, separators (, :), ensure_ascii=False, allow_nan=False"}
    split_totals = {}
    for name, per in (("allDay", all_per), ("window", win_per)):
        for sp in ("dev", "heldout"):
            c = collections.Counter()
            for d in days:
                if split[d] == sp:
                    c.update(per[d])
            split_totals[name + ":" + sp] = dict(c, days=[d for d in days if split[d] == sp])
    summary["splitTotals"] = split_totals
    exc = []
    for pop, entries in (("allDay", all_entries), ("window", win_entries)):
        for e in entries:
            if e["disposition"] in ("unmatched", "cross_split", "out_of_cohort"):
                exc.append({"population": pop, "key": e["key"], "utcDay": e["day"], "split": e["split"],
                            "disposition": e["disposition"], "reportTimeUtc": e["report_time_utc"],
                            "deltaSeconds": e["delta_s"], "reason": e["reason"]})
    with open(os.path.join(out_dir, "exclusions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(exc[0]) if exc else ["population"])
        w.writeheader(); w.writerows(exc)
    summary["exclusions"] = {k: sum(1 for e in exc if e["population"] == "allDay" and e["disposition"] == k)
                             for k in ("unmatched", "cross_split", "out_of_cohort")}
    summary["exclusions"]["window"] = {k: sum(1 for e in exc if e["population"] == "window" and e["disposition"] == k)
                                       for k in ("unmatched", "cross_split", "out_of_cohort")}
    summary["checksums"] = {
        "per_day.csv": "sha256:" + hashlib.sha256(open(os.path.join(out_dir, "per_day.csv"), "rb").read()).hexdigest(),
        "exclusions.csv": "sha256:" + hashlib.sha256(open(os.path.join(out_dir, "exclusions.csv"), "rb").read()).hexdigest(),
        "runner": "sha256:" + hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    if ledger_path:
        os.makedirs(os.path.dirname(ledger_path), exist_ok=True)
        with open(ledger_path, "w") as f:
            json.dump({"allDay": ledger_obj(all_per, all_entries, "all-listed-keys")[0],
                       "window": ledger_obj(win_per, win_entries, "campaign-window-keys")[0]}, f,
                      sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return summary, day_out, (TA, TW), per_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser("~/clouds_data"))
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--ledger", default="/tmp/rev-census-3/ledger.json")
    a = ap.parse_args()
    summary, day_out, (TA, TW), per_rows = run(a.data_root, a.out, a.ledger)
    print("day        split   keys(all/win) joined unmatched cross outcoh eligible(win) H1only H2only both noRet gap")
    for row in per_rows:
        print("%s %-6s %6d/%-6d %6d %6d %5d %6d %6d %6d %6d %5d %5d %3d" % (
            row["utcDay"], row["split"], row["allDay_keys"], row["window_keys"],
            row["allDay_joined"], row["allDay_unmatched"], row["allDay_cross_split"],
            row["allDay_out_of_cohort"], row["window_eligible"], row["window_h1_only"],
            row["window_h2_only"], row["window_both"], row["window_no_return"], row["reportSlotGaps"]))
    for name, T in (("ALL-DAY", TA), ("WINDOW 08-16", TW)):
        print("%-12s keys=%d joined=%d unmatched=%d cross=%d outcohort=%d eligible=%d h1_only=%d h2_only=%d both=%d no_return=%d invalidQ=%d" % (
            name, T["keys"], T["joined"], T["unmatched"], T["cross_split"], T["out_of_cohort"],
            T["eligible"], T["h1_only"], T["h2_only"], T["both"], T["no_return"], T["quality_invalid"]))
    print("max|delta| allDay=%s window=%s" % (summary["maxAbsDeltaSeconds"]["allDay"], summary["maxAbsDeltaSeconds"]["window"]))
    print("ledgerChecksum allDay=%s" % summary["ledgerChecksum"]["allDay"])
    print("ledgerChecksum window=%s" % summary["ledgerChecksum"]["window"])


if __name__ == "__main__":
    main()

