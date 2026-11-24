
# PURPOSE: Command-line entry point that turns daily 7z archives into a sampled,
#          analysis-ready frame directory: one stereo pair per cadence grid stamp
#          over a UTC window, never a whole day. Prints one line per day, every
#          skipped grid stamp with its reason, and a summary; the frames keep
#          their archive basenames, so the existing pairing consumes the output
#          unchanged (verified with --verify).
# INPUTS: --dates or --all, --out, --window-start/--window-end, --cadence,
#         --tolerance, --max-bytes, --force, --list, --verify, --json,
#         --data-root.
# OUTPUTS: flat JPEGs plus manifest.json in --out; a per-day and a summary line on
#          stdout. Exit 0 on success, 2 when some requested date has no archive.
# KEYWORDS: cli, archive, sampling, pairs, manifest
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from clouds.sources.archive import (  # noqa: E402
    ArchiveError, discover_archives, list_members, materialize, select_pairs,
)

DEFAULT_DATA_ROOT = "/home/iustimov/clouds_data"


# PURPOSE: Build the argument parser.
# INPUTS: none.
# OUTPUTS: argparse.ArgumentParser.
# KEYWORDS: cli, arguments
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="sample_archives.py",
        description=("Sample snapshots-<date>-NNN.7z archives at one stereo pair per "
                     "cadence grid stamp over a UTC filename-clock window, writing "
                     "only the selected frames (flat, archive basenames) plus manifest.json."),
    )
    sel = ap.add_argument_group("selection")
    sel.add_argument("--dates", nargs="+", metavar="YYYY-MM-DD",
                     help="calendar days to sample (e.g. 2025-05-22 2025-05-23)")
    sel.add_argument("--all", action="store_true",
                     help="sample every day that has an archive under --data-root")
    sel.add_argument("--window-start", default="08:00:00", metavar="HH:MM:SS",
                     help="window start in the image filename clock, UTC (default 08:00:00)")
    sel.add_argument("--window-end", default="16:00:00", metavar="HH:MM:SS",
                     help="window end, inclusive, filename clock (default 16:00:00)")
    sel.add_argument("--cadence", type=float, default=60.0, metavar="SECONDS",
                     help="one pair per this many seconds of the window (default 60)")
    sel.add_argument("--tolerance", type=float, default=2.0, metavar="SECONDS",
                     help="pair the nearest devID2 frame within this many seconds (default 2.0)")
    out = ap.add_argument_group("output")
    out.add_argument("--out", required=True, metavar="DIR",
                     help="output directory for the sampled frames and manifest.json")
    out.add_argument("--max-bytes", type=int, default=1024 ** 3, metavar="N",
                     help="refuse a day whose sampled subset exceeds N bytes (default 1 GiB)")
    out.add_argument("--force", action="store_true",
                     help="overwrite frames already present in --out")
    out.add_argument("--data-root", default=DEFAULT_DATA_ROOT, metavar="DIR",
                     help=f"where snapshots-*.7z live (default {DEFAULT_DATA_ROOT})")
    misc = ap.add_argument_group("inspection")
    misc.add_argument("--list", action="store_true",
                      help="list archive members for the requested days and exit")
    misc.add_argument("--verify", action="store_true",
                      help="re-pair the written directory with sources.images.find_pairs_in_window "
                           "and compare its count with the reported pairs")
    misc.add_argument("--json", action="store_true", help="also print the day records as JSON")
    return ap


# PURPOSE: Resolve the requested dates against the archives present under data root.
# INPUTS: args.
# OUTPUTS: (list of (date, archive path), list of missing dates). Raises ArchiveError
#          on a malformed date.
# KEYWORDS: discovery, dates, validation
def resolve_dates(args) -> tuple[list, list]:
    available = discover_archives(args.data_root)
    if args.all:
        if not available:
            raise ArchiveError(f"no snapshots-*.7z under {args.data_root}")
        return sorted(available.items()), []
    if not args.dates:
        raise ArchiveError("pass --dates YYYY-MM-DD [...] or --all")
    selected, missing = [], []
    for raw in args.dates:
        try:
            date = dt.date.fromisoformat(raw).isoformat()
        except ValueError as exc:
            raise ArchiveError(f"bad date {raw!r}: {exc}") from exc
        if date in available:
            selected.append((date, available[date]))
        else:
            missing.append(date)
    return selected, missing


# PURPOSE: Print the member summary of one archive (the --list mode).
# INPUTS: archive path, listing.
# OUTPUTS: None (stdout).
# KEYWORDS: list, members, inspection
def print_listing(path: Path, listing) -> None:
    stamps = [m.timestamp for m in listing.members if m.timestamp]
    dev1 = sum(1 for m in listing.members if m.dev_id == 1)
    dev2 = sum(1 for m in listing.members if m.dev_id == 2)
    print(f"  {path.name}: {len(listing.members)} members "
          f"({dev1} devID1, {dev2} devID2), {listing.size_bytes} bytes in header, "
          f"{stamps[0]:%H:%M:%S}..{stamps[-1]:%H:%M:%S} on {stamps[0]:%Y-%m-%d}, "
          f"ignored={len(listing.ignored)}")


# PURPOSE: Run the sampling for one day and print its line.
# INPUTS: date, archive path, args.
# OUTPUTS: (record dict, verify string or None).
# KEYWORDS: sample, report
def run_day(date: str, archive: Path, args) -> dict:
    record = materialize(
        archive, date, args.out,
        window_start=args.window_start, window_end=args.window_end,
        cadence_s=args.cadence, tolerance_s=args.tolerance,
        max_bytes=args.max_bytes, force=args.force,
    )
    realised = record["pairs"]
    grid = record["grid_stamps"]
    print(f"[{date}] pairs={realised}/{grid} grid stamps "
          f"({100.0 * realised / grid if grid else 0:.1f}%) files={record['files']} "
          f"bytes={record['bytes']} wall={record['wall_s']:.1f}s archive={Path(record['archive']).name}")
    for skip in record["skipped"]:
        print(f"    skip {skip['stamp']}: {skip['reason']}")
    verify = None
    if args.verify:
        from clouds.sources.images import find_pairs_in_window
        out_dir = Path(args.out)
        start = args.window_start.replace(":", "-")
        end = args.window_end.replace(":", "-")
        found = find_pairs_in_window(out_dir, start, end, date, args.tolerance)
        verify = f"{date} find_pairs_in_window={len(found)} cli_pairs={realised} " \
                 + ("ok" if len(found) == realised else "MISMATCH")
        print(f"[{date}] VERIFY {verify}")
    return record, verify


# PURPOSE: Entry point.
# INPUTS: argv (None = sys.argv[1:]).
# OUTPUTS: process exit code (0 ok, 2 some date has no archive).
# KEYWORDS: cli, main
def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        selected, missing = resolve_dates(args)
    except ArchiveError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    out = Path(args.out)
    if not args.list:
        out.mkdir(parents=True, exist_ok=True)
    print(f"[sample] data_root={args.data_root} out={out} window={args.window_start}-{args.window_end} "
          f"UTC cadence={args.cadence:g}s tolerance={args.tolerance:g}s days={len(selected)}")
    for date in missing:
        print(f"[{date}] SKIP: no archive under {args.data_root}")
    if args.list:
        for date, archive in selected:
            print_listing(archive, list_members(archive))
        return 2 if missing else 0
    records, verifies, failed = [], [], []
    for date, archive in selected:
        try:
            record, verify = run_day(date, archive, args)
        except ArchiveError as exc:
            print(f"[{date}] FAILED: {exc}", file=sys.stderr)
            failed.append(date)
            continue
        records.append(record)
        if verify:
            verifies.append(verify)
    total_files = sum(r["files"] for r in records)
    total_bytes = sum(r["bytes"] for r in records)
    total_s = sum(r["wall_s"] for r in records)
    pairs = sum(r["pairs"] for r in records)
    skipped = sum(len(r["skipped"]) for r in records)
    print(f"SUMMARY days={len(records)} pairs={pairs} files={total_files} bytes={total_bytes} "
          f"wall={total_s:.1f}s skipped_stamps={skipped} out={out} manifest={out / 'manifest.json'}")
    if args.json:
        print(json.dumps(records, indent=2, default=str))
    if failed:
        print(f"FAILED days={failed}", file=sys.stderr)
        return 1
    return 2 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
