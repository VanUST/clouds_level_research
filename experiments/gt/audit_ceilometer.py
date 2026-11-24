
# PURPOSE: Audit the DOL-2 ceilometer as the reference for the stereo cloud-base
#          comparison. Answers three questions over the whole 2025 series and in
#          detail over the 26-day window: (1) when the instrument can be trusted
#          (field semantics, the 9999 sentinel, the 7010 m exceedance against the
#          stated 10-3000 m range, 15 s jumps, usable fraction); (2) which number
#          is the cloud base when the reported layer identity changes; (3) what the
#          unknown horizontal offset between rig and ceilometer costs at 1.5 and
#          3 km. Ground truth is characterised only: no estimator is touched and no
#          record is repaired or dropped.
# INPUTS: the daily Zve_Sci_25*.txt logs (both on-disk dialects), and, for the
#         per-cell height field, experiments/w32/w32_decomposition.json (read-only).
# OUTPUTS: experiments/gt/ceilometer-audit.json (every number in the document) and,
#          with --table, the per-day Markdown rows for docs/data/ceilometer-gt-audit.md.
# KEYWORDS: ceilometer, DOL-2, ground_truth, audit, H1_H2_switching, footprint
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics as st
import sys
from collections import Counter
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(os.path.dirname(HERE)), "archive", "v1")
DATA_DIR = "/home/iustimov/clouds_data/Звенигород/scilometer"
OUT_JSON = os.path.join(HERE, "ceilometer-audit.json")
W32_JSON = os.path.join(REPO, "experiments", "w32", "w32_decomposition.json")

NO_DETECTION = 9999
WINDOW = ("2025-05-15", "2025-06-09")
# The rig constants the spatial section converts into image displacement (R-4).
F_PX_PER_RAD = 654.0
BASELINE_M = 45.0
CROP_PX = 640
# Layer-identity test: H1 jumped this far while the previous slot's H2 was already
# near the new H1 -> the upper layer was promoted to base because the low one went.
PROMOTION_JUMP_M = 1000.0
PROMOTION_MATCH_M = 150.0
# A 500 m step in one 15 s slot is the trust threshold used throughout.
JUMP_M = 500.0

_LINE_RE = re.compile(
    r"^(?P<ts>\d{12})\s+MSK\s+"
    r"H1\s*=\s*(?:b')?(?P<h1>\d+)(?:')?\s+"
    r"H2\s*=\s*(?:b')?(?P<h2>\d+)(?:')?\s+"
    r"L\s*=\s*(?:b')?(?P<l>\d+)(?:')?\s+"
    r"Q\s*=\s*(?:b')?(?P<q>\d+)(?:')?"
)


# PURPOSE: Parse one log into raw records, keeping every slot (including 9999).
# INPUTS: path to a Zve_Sci_*.txt file.
# OUTPUTS: (dialect, records, lines_total, lines_unmatched, unmatched_examples).
# KEYWORDS: parse, dialect, DOL-2
def parse_file(path):
    records, total, unmatched, dialect = [], 0, 0, None
    examples = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            total += 1
            match = _LINE_RE.match(line.strip())
            if not match:
                unmatched += 1
                if len(examples) < 3:
                    examples.append(repr(line[:80]))
                continue
            if dialect is None:
                dialect = "raw" if "b'" in line else "plain"
            try:
                ts = datetime.strptime(match.group("ts"), "%y%m%d%H%M%S")
            except ValueError:
                unmatched += 1
                continue
            records.append({"ts": ts, "h1": int(match.group("h1")), "h2": int(match.group("h2")),
                            "l": int(match.group("l")), "q": int(match.group("q")), "raw": line.strip()})
    return dialect or "empty", records, total, unmatched, examples


# PURPOSE: Count one day's trust indicators.
# INPUTS: records for that day.
# OUTPUTS: dict with the trust-table columns, maxima and quality codes.
# KEYWORDS: trust, quality, jumps, runs
def day_stats(records):
    h1 = [r["h1"] for r in records if r["h1"] != NO_DETECTION]
    h2 = [r["h2"] for r in records if r["h2"] != NO_DETECTION]
    jumps = 0
    for prev, cur in zip(records, records[1:]):
        if (prev["h1"] != NO_DETECTION and cur["h1"] != NO_DETECTION
                and (cur["ts"] - prev["ts"]).total_seconds() == 15.0
                and abs(cur["h1"] - prev["h1"]) > JUMP_M):
            jumps += 1
    longest = run = 0
    for index, cur in enumerate(records):
        if cur["h1"] == NO_DETECTION:
            run = 0
        elif index and (cur["ts"] - records[index - 1]["ts"]).total_seconds() == 15.0 and run:
            run += 1
        else:
            run = 1
        longest = max(longest, run)
    codes = {str(k): v for k, v in sorted(Counter(r["q"] for r in records).items())}
    return {
        "lines": len(records),
        "valid_h1": len(h1),
        "valid_h2": len(h2),
        "both_layers": sum(1 for r in records if r["h1"] != NO_DETECTION and r["h2"] != NO_DETECTION),
        "no_layer": sum(1 for r in records if r["h1"] == NO_DETECTION and r["h2"] == NO_DETECTION),
        "l_populated": sum(1 for r in records if r["l"] != NO_DETECTION),
        "q_codes": codes,
        "q_distinct": len(codes),
        "jumps_gt_500m": jumps,
        "h1_gt_3000": sum(1 for v in h1 if v > 3000),
        "h1_gt_7000": sum(1 for v in h1 if v > 7000),
        "h1_max": max(h1) if h1 else None,
        "h1_min": min(h1) if h1 else None,
        "h1_median": st.median(h1) if h1 else None,
        "longest_valid_run": longest,
        "in_stated_range": sum(1 for v in h1 if 10 <= v <= 3000),
    }


# PURPOSE: Quantify the layer-identity problem and the effect of two reconstruction
#          rules: a 30 s min-of-valid window and a 3-slot (45 s) hysteresis rule.
# INPUTS: records for the whole series (chronological, per day).
# OUTPUTS: dict of counts, examples and the rules' effect on the series and on the
#          500 m jumps.
# KEYWORDS: layers, reconstruction, hysteresis, switching
def layer_stats(records):
    both = [r for r in records if r["h1"] != NO_DETECTION and r["h2"] != NO_DETECTION]
    h1_is_low = sum(1 for r in both if r["h1"] < r["h2"])
    promoted, examples = 0, []
    for prev, cur in zip(records, records[1:]):
        if (prev["h1"] == NO_DETECTION or prev["h2"] == NO_DETECTION
                or cur["h1"] == NO_DETECTION):
            continue
        if (cur["ts"] - prev["ts"]).total_seconds() != 15.0:
            continue
        if (abs(cur["h1"] - prev["h1"]) > PROMOTION_JUMP_M
                and abs(cur["h1"] - prev["h2"]) <= PROMOTION_MATCH_M):
            promoted += 1
            if len(examples) < 3:
                examples.append({"prev": [prev["ts"].isoformat(), prev["h1"], prev["h2"]],
                                 "cur": [cur["ts"].isoformat(), cur["h1"], cur["h2"]]})

    def rule_min_window(recs, span=2):
        out = []
        for index, rec in enumerate(recs):
            window = [r["h1"] for r in recs[max(0, index - span):index + span + 1]
                      if r["h1"] != NO_DETECTION]
            out.append(min(window) if window else None)
        return out

    def rule_hysteresis(recs, hold=3):
        out, candidate, streak = [], None, 0
        for rec in recs:
            if rec["h1"] == NO_DETECTION:
                out.append(None)
                candidate, streak = None, 0
                continue
            if candidate is None or abs(rec["h1"] - candidate) <= JUMP_M:
                candidate, streak = rec["h1"], 0
                out.append(candidate)
                continue
            streak += 1
            if streak >= hold:
                candidate, streak = rec["h1"], 0
            out.append(candidate)
        return out

    def compare(rule, name):
        changed, deltas = 0, []
        base_series = []
        for rec, value in zip(records, rule(records)):
            if value is None or rec["h1"] == NO_DETECTION:
                base_series.append(None)
                continue
            if value != rec["h1"]:
                changed += 1
                deltas.append(value - rec["h1"])
            base_series.append(value)
        jumps_before = jumps_after = 0
        for prev, cur, prev_b, cur_b in zip(records, records[1:], base_series, base_series[1:]):
            if (cur["ts"] - prev["ts"]).total_seconds() != 15.0:
                continue
            if prev["h1"] != NO_DETECTION and cur["h1"] != NO_DETECTION and abs(cur["h1"] - prev["h1"]) > JUMP_M:
                jumps_before += 1
            if prev_b is not None and cur_b is not None and abs(cur_b - prev_b) > JUMP_M:
                jumps_after += 1
        return {"rule": name, "slots_changed": changed,
                "slots_changed_frac": round(changed / max(1, sum(1 for r in records if r["h1"] != NO_DETECTION)), 4),
                "delta_median_m": st.median(deltas) if deltas else None,
                "delta_max_m": max(deltas) if deltas else None,
                "jumps_gt_500_before": jumps_before, "jumps_gt_500_after": jumps_after}

    return {
        "both_layers": len(both),
        "h1_is_lower_strictly": h1_is_low,
        "h1_is_upper_or_equal": len(both) - h1_is_low,
        "h1_is_lower_frac": round(h1_is_low / len(both), 4) if both else None,
        "h1_promoted_from_h2": promoted,
        "promotion_examples": examples,
        "rules": [compare(rule_hysteresis, "hysteresis 3 slots (45 s)"),
                  compare(rule_min_window, "min-of-valid +-30 s")],
    }


# PURPOSE: Aggregate the series: field ranges, sentinels, quality codes and the
#          extreme values that exceed the manual's stated range.
# INPUTS: {date: [records]} for the whole 2025 series.
# OUTPUTS: dict of series-level facts including example over-range lines.
# KEYWORDS: series, quality, range, sentinels
def series_stats(days):
    records = [r for recs in days.values() for r in recs]
    h1 = [r["h1"] for r in records if r["h1"] != NO_DETECTION]
    h2 = [r["h2"] for r in records if r["h2"] != NO_DETECTION]
    l_vals = [r["l"] for r in records if r["l"] != NO_DETECTION]
    over = [r for r in records if r["h1"] != NO_DETECTION and r["h1"] > 7000]
    gcd = 0
    for value in h1:
        gcd = math.gcd(gcd, value)
    q_codes = {str(k): v for k, v in sorted(Counter(r["q"] for r in records).items())}
    l_presence = Counter(r["q"] for r in records if r["l"] != NO_DETECTION)
    return {
        "slots": len(records),
        "valid_h1": len(h1),
        "valid_h2": len(h2),
        "usable_fraction_h1": round(len(h1) / len(records), 4) if records else 0.0,
        "usable_fraction_in_range": round(sum(1 for v in h1 if 10 <= v <= 3000) / len(records), 4) if records else 0.0,
        "h1_min": min(h1), "h1_max": max(h1), "h1_median": st.median(h1),
        "h1_quantiles": {str(q): st.quantiles(h1, n=20)[q - 1] for q in (1, 5, 10, 19)},
        "h1_gt_3000": sum(1 for v in h1 if v > 3000),
        "h1_gt_3000_frac": round(sum(1 for v in h1 if v > 3000) / len(h1), 4),
        "h1_gt_7000": sum(1 for v in h1 if v > 7000),
        "h1_below_10": sum(1 for v in h1 if v < 10),
        "h1_gcd_m": gcd,
        "h1_multiple_of_7_5_frac": round(sum(1 for v in h1 if v % 7.5 == 0) / len(h1), 4),
        "l_populated": len(l_vals),
        "l_quantiles": {str(q): st.quantiles(l_vals, n=20)[q - 1] for q in (1, 10, 19)} | {"min": min(l_vals), "max": max(l_vals)},
        "l_q_codes": {str(k): v for k, v in sorted(l_presence.items())},
        "q_codes": q_codes,
        "q0_slots": sum(1 for r in records if r["q"] == 0),
        "q0_with_no_layer": sum(1 for r in records if r["q"] == 0 and r["h1"] == NO_DETECTION and r["h2"] == NO_DETECTION),
        "over_7000_examples": [r["raw"] for r in over[:3]],
        "l_examples": [r["raw"] for r in records if r["l"] != NO_DETECTION][:3],
        "switch_examples": [r["raw"] for r in records
                            if r["h1"] != NO_DETECTION and r["h2"] != NO_DETECTION][:2],
        "days_with_over_7000": sorted({r["ts"].date().isoformat() for r in over}),
    }


# PURPOSE: Convert the unknown rig-to-ceilometer offset into image displacement and
#          height, and read the measured per-cell field from W32.
# INPUTS: none (reads W32_JSON when present).
# OUTPUTS: dict with the displacement table, field-derived height differences and
#          the footprint mismatch that no restriction can remove.
# KEYWORDS: spatial, offset, footprint, per_cell_field
def spatial_stats():
    field = {}
    if os.path.isfile(W32_JSON):
        with open(W32_JSON) as handle:
            w32 = json.load(handle)
        for pop in w32.get("populations", []):
            if pop.get("population", "").startswith("clustered"):
                field = pop
    equiv = field.get("height_equivalent_m", {})
    static_sd_m = equiv.get("static_sd")
    u_span_m = equiv.get("static_u_span_across_crop")
    m_per_image_px = (u_span_m / CROP_PX) if u_span_m else None
    rows = []
    for distance in (1500.0, 3000.0):
        disparity = F_PX_PER_RAD * BASELINE_M / distance
        for offset in (10.0, 25.0, 50.0):
            theta = offset / distance
            px = F_PX_PER_RAD * theta
            rows.append({
                "distance_m": distance, "offset_m": offset,
                "angle_deg": round(math.degrees(theta), 3),
                "image_px": round(px, 2), "disparity_px": round(disparity, 2),
                "px_over_disparity": round(px / disparity, 3),
                "height_smooth_m": round(px * m_per_image_px, 1) if m_per_image_px else None,
                "height_slope_10pct_m": round(offset * 0.10, 1),
                "height_slope_50pct_m": round(offset * 0.50, 1),
            })
    return {
        "f_px_per_rad": F_PX_PER_RAD, "baseline_m": BASELINE_M, "crop_px": CROP_PX,
        "rows": rows,
        "field_source": os.path.relpath(W32_JSON, REPO) if field else None,
        "field_population": field.get("population"),
        "field_static_sd_m": static_sd_m, "field_u_span_m": u_span_m,
        "field_m_per_image_px": round(m_per_image_px, 4) if m_per_image_px else None,
        "field_white_bound_m": round(math.sqrt(2) * static_sd_m, 1) if static_sd_m else None,
        "footprint": {"camera_at_1837m_m": 1956, "ceilometer_column_m": 10, "ratio": 200,
                      "source": "docs/plan/temporal-alignment.md:215-231"},
        "camera_disparity_1500m_px": round(F_PX_PER_RAD * BASELINE_M / 1500.0, 2),
        "camera_disparity_3000m_px": round(F_PX_PER_RAD * BASELINE_M / 3000.0, 2),
    }


# PURPOSE: Prove this parser agrees with the shipped reader on the two measured days.
# INPUTS: paths for 2025-05-22 and 2025-05-23; my counts for the same days.
# OUTPUTS: dict comparing shipped parse_ceilometer_log length with my valid-H1 and
#          valid-any-layer counts.
# KEYWORDS: parser, equivalence, shipped_reader
def parser_equivalence(day_table):
    sys.path.insert(0, os.path.join(REPO, "src"))
    from clouds.sources.ceilometer import parse_ceilometer_log
    out = {}
    for date in ("2025-05-22", "2025-05-23"):
        path = os.path.join(DATA_DIR, "Zve_Sci_" + date.replace("-", "")[2:] + ".txt")
        shipped = parse_ceilometer_log(path, quality_min=1)
        mine = day_table[date]
        out[date] = {"shipped_samples": len(shipped),
                     "my_valid_h1": mine["valid_h1"],
                     "my_valid_h2": mine["valid_h2"],
                     "my_both_layers": mine["both_layers"]}
    return out


# PURPOSE: Emit the per-day trust table as Markdown rows.
# INPUTS: day_table dict.
# OUTPUTS: Markdown on stdout.
# KEYWORDS: markdown, table, report
def markdown_table(day_table):
    print("| date | lines | valid H1 | valid H2 | L | Q codes | jumps>500 m | H1>3000 | H1>7000 | max H1 | longest run |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for date in sorted(day_table):
        s = day_table[date]
        codes = sorted(s["q_codes"], key=int)
        qs = ",".join(codes) if len(codes) <= 5 else f"{codes[0]}-{codes[-1]} ({len(codes)})"
        print(f"| {date} | {s['lines']} | {s['valid_h1']} | {s['valid_h2']} | {s['l_populated']} | "
              f"{qs} | {s['jumps_gt_500m']} | {s['h1_gt_3000']} | {s['h1_gt_7000']} | "
              f"{s['h1_max'] or '-'} | {s['longest_valid_run']} |")


# PURPOSE: Entry point.
# INPUTS: argv.
# OUTPUTS: JSON written; summary printed or, with --table, Markdown rows.
# KEYWORDS: main, audit
def main(argv=None):
    ap = argparse.ArgumentParser(description="Audit the DOL-2 ceilometer reference.")
    ap.add_argument("--table", action="store_true", help="print the per-day Markdown table")
    args = ap.parse_args(argv)

    files = sorted(f for f in os.listdir(DATA_DIR) if f.startswith("Zve_Sci_25") and f.endswith(".txt"))
    days, dialects, unmatched_total, lines_total = {}, {}, 0, 0
    unmatched_examples, all_records = [], []
    for name in files:
        date = f"20{name[8:10]}-{name[10:12]}-{name[12:14]}"
        dialect, records, total, unmatched, examples = parse_file(os.path.join(DATA_DIR, name))
        dialects[dialect] = dialects.get(dialect, 0) + 1
        lines_total += total
        unmatched_total += unmatched
        unmatched_examples += examples
        days[date] = records
        all_records += records

    day_table = {d: day_stats(r) for d, r in days.items()}
    window_days = {d: day_table[d] for d in sorted(day_table) if WINDOW[0] <= d <= WINDOW[1]}
    result = {
        "files": len(files), "dialects": dialects,
        "lines_total": lines_total, "lines_unmatched": unmatched_total,
        "unmatched_examples": unmatched_examples[:5],
        "series": series_stats(days),
        "layers": layer_stats(all_records),
        "parser_equivalence": parser_equivalence(day_table),
        "window": {"from": WINDOW[0], "to": WINDOW[1], "days": len(window_days)},
        "window_totals": {
            "lines": sum(s["lines"] for s in window_days.values()),
            "valid_h1": sum(s["valid_h1"] for s in window_days.values()),
            "valid_h2": sum(s["valid_h2"] for s in window_days.values()),
            "jumps_gt_500m": sum(s["jumps_gt_500m"] for s in window_days.values()),
            "h1_gt_7000": sum(s["h1_gt_7000"] for s in window_days.values()),
        },
        "days": day_table,
        "spatial": spatial_stats(),
        "w32_source": "experiments/w32/w32_decomposition.json",
    }
    with open(OUT_JSON, "w") as handle:
        json.dump(result, handle, indent=1, sort_keys=True, default=str)
        handle.write("\n")
    if args.table:
        markdown_table(day_table)
    else:
        s = result["series"]
        print(f"files={len(files)} dialects={dialects} lines={lines_total} unmatched={unmatched_total}")
        print(f"slots={s['slots']} valid_h1={s['valid_h1']} usable={s['usable_fraction_h1']} h1_max={s['h1_max']}")
        print(f"window={WINDOW} days={result['window']['days']} lines={result['window_totals']['lines']} "
              f"valid_h1={result['window_totals']['valid_h1']} jumps={result['window_totals']['jumps_gt_500m']}")
        print(f"json: {os.path.relpath(OUT_JSON, REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
