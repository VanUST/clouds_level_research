# PURPOSE: Vendored copy of the v1 implementation for the new pipeline (cbh).
# SOURCE: archive/v1/src/clouds/sources/archive.py at tag v1-frozen-2026-11-24
#         (git show v1-frozen-2026-11-24:src/clouds/sources/archive.py is the byte-identical original).
# CHANGES AT COPY: Body unchanged (no clouds.* imports in this module).
#         This 6-line header is the only other addition.
# KEYWORDS: vendored, cbh, provenance

# PURPOSE: Give the pipeline sampled access to the daily image archives without
#          ever unpacking a whole day. A day archive holds one directory of
#          17k JPEGs; an analysis window only needs a coarse grid of stereo
#          pairs, so this module lists the archive header, picks one devID1
#          frame per grid stamp and its nearest devID2 partner (the same
#          nearest-timestamp rule as sources.images.find_pairs_in_window),
#          extracts only those members, and records every decision in a
#          manifest. Nothing is written to the data root: files land flat in
#          the caller's --out directory under their archive basenames, so the
#          existing pairing consumes them unchanged.
# INPUTS: path to a snapshots-<YYYY-MM-DD>-NNN.7z archive; a calendar date; a
#         UTC filename-clock window; a cadence in seconds; a pair tolerance.
# OUTPUTS: ArchiveListing (members), SampledDay (pairs + skipped stamps),
#          extracted files and a manifest.json keyed by date.
# KEYWORDS: archive, 7z, sampling, pairing, nearest_timestamp, manifest, disk
from __future__ import annotations

import bisect
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

# Member layout of the delivery: one day directory, one JPEG per camera per stamp.
_MEMBER_RE = re.compile(
    r"^snapshots-(?P<day>\d{4}-\d{2}-\d{2})/img-(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})"
    r"devID(?P<dev>[12])\.jpg$"
)
_ARCHIVE_GLOB = "snapshots-*-*.7z"
_TS_FORMAT = "%Y-%m-%dT%H-%M-%S"


class ArchiveError(Exception):
    """Raised when an archive cannot be listed, sampled or extracted."""


# PURPOSE: Locate the 7z binary (p7zip ships it under several names).
# INPUTS: none.
# OUTPUTS: absolute path or bare name; raises ArchiveError when none is found.
# KEYWORDS: 7z, dependency, lookup
def seven_zip() -> str:
    for name in ("7z", "7zz", "7za", "7zr"):
        found = shutil.which(name)
        if found:
            return found
    raise ArchiveError("no 7z binary on PATH (p7zip is required for archive access)")


# PURPOSE: One file member of a day archive.
# INPUTS: none (constructed by list_members).
# OUTPUTS: immutable record with both the in-archive path and the basename.
# KEYWORDS: archive, member, jpeg
@dataclass(frozen=True)
class Member:
    member: str                      # path inside the archive
    name: str                        # basename written to --out
    size: int                        # uncompressed bytes
    crc: str
    dev_id: int | None               # 1 or 2, None if the name does not conform
    timestamp: dt.datetime | None    # filename clock (UTC)


# PURPOSE: The full member listing of one archive.
# INPUTS: none (constructed by list_members).
# OUTPUTS: archive path, header-declared size, conforming members, ignored entries.
# KEYWORDS: archive, listing
@dataclass(frozen=True)
class ArchiveListing:
    path: Path
    size_bytes: int
    members: tuple[Member, ...]
    ignored: tuple[str, ...]         # directories and non-conforming entries


# PURPOSE: The sampled selection for one day, before extraction.
# INPUTS: none (constructed by select_pairs).
# OUTPUTS: pairs, skip reasons per grid stamp, counts and window metadata.
# KEYWORDS: sampling, pairing, grid, skip
@dataclass
class SampledDay:
    date: str
    window_start: str
    window_end: str
    cadence_s: float
    tolerance_s: float
    grid_stamps: int
    dev1_in_window: int
    pairs: list = field(default_factory=list)          # list[tuple[Member, Member]]
    skipped: list = field(default_factory=list)        # list[tuple[str, str]] = (stamp, reason)

    # PURPOSE: Number of frames the selection will write (2 per pair).
    # INPUTS: none.
    # OUTPUTS: int.
    # KEYWORDS: count, sampling
    @property
    def file_count(self) -> int:
        return 2 * len(self.pairs)

    # PURPOSE: Bytes the selection will write, from the archive header sizes.
    # INPUTS: none.
    # OUTPUTS: int.
    # KEYWORDS: size, disk, sampling
    @property
    def byte_count(self) -> int:
        return sum(m.size for pair in self.pairs for m in pair)


# PURPOSE: Parse the technical listing printed by "7z l -slt".
# INPUTS: stdout of that command.
# OUTPUTS: (physical size or None, list of {field: value} entry blocks).
# KEYWORDS: 7z, parsing, listing
def _parse_slt(text: str) -> tuple[int | None, list[dict]]:
    physical = None
    entries: list[dict] = []
    current: dict = {}
    started = False
    for line in text.splitlines():
        if not started:
            if line.startswith("Physical Size = "):
                try:
                    physical = int(line.split(" = ", 1)[1])
                except ValueError:
                    physical = None
            if line.strip() == "----------":
                started = True
            continue
        if not line.strip():
            if current:
                entries.append(current)
                current = {}
            continue
        if " = " in line:
            key, value = line.split(" = ", 1)
            current[key] = value
    if current:
        entries.append(current)
    return physical, entries


# PURPOSE: List one day archive from its header, without decompressing anything.
# INPUTS: archive_path (str | Path).
# OUTPUTS: ArchiveListing. Raises ArchiveError when 7z fails or the path is absent.
# KEYWORDS: archive, listing, members
def list_members(archive_path) -> ArchiveListing:
    """List the JPEG members of a snapshots-*.7z archive."""
    path = Path(archive_path)
    if not path.is_file():
        raise ArchiveError(f"archive not found: {path}")
    try:
        proc = subprocess.run(
            [seven_zip(), "l", "-slt", str(path)],
            capture_output=True, text=True, timeout=600,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ArchiveError(f"7z l failed for {path.name}: {exc}") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        raise ArchiveError(f"7z l failed for {path.name} (rc={proc.returncode}): {' | '.join(tail)}")
    physical, entries = _parse_slt(proc.stdout)
    members: list[Member] = []
    ignored: list[str] = []
    for entry in entries:
        member = entry.get("Path")
        if not member:
            continue
        if entry.get("Attributes", "").startswith("D"):
            ignored.append(member + "/")
            continue
        match = _MEMBER_RE.match(member)
        if not match:
            ignored.append(member)
            continue
        members.append(Member(
            member=member,
            name=os.path.basename(member),
            size=int(entry.get("Size") or 0),
            crc=entry.get("CRC", ""),
            dev_id=int(match.group("dev")),
            timestamp=dt.datetime.strptime(match.group("ts"), _TS_FORMAT),
        ))
    members.sort(key=lambda m: (m.timestamp, m.dev_id))
    return ArchiveListing(path=path, size_bytes=physical or path.stat().st_size,
                          members=tuple(members), ignored=tuple(ignored))


# PURPOSE: Choose one stereo pair per grid stamp, by the nearest-timestamp rule of
#          sources.images.find_pairs_in_window: each devID1 frame matches the
#          closest unused devID2 frame within pair_tolerance_s, never by exact name.
# INPUTS: listing (ArchiveListing); date "YYYY-MM-DD"; window_start/window_end
#         "HH:MM:SS" in the FILENAME clock (UTC); cadence_s; tolerance_s.
# OUTPUTS: SampledDay with the pairs and one skip reason per unusable grid stamp.
# KEYWORDS: sampling, nearest_timestamp, grid, pairing
def select_pairs(listing: ArchiveListing, date: str, window_start: str = "08:00:00",
                 window_end: str = "16:00:00", cadence_s: float = 60.0,
                 tolerance_s: float = 2.0) -> SampledDay:
    """Pick one pair per cadence grid stamp inside the window."""
    if cadence_s <= 0:
        raise ArchiveError(f"cadence must be positive, got {cadence_s}")
    try:
        day = dt.date.fromisoformat(str(date))
        t_start = dt.time.fromisoformat(window_start)
        t_end = dt.time.fromisoformat(window_end)
    except ValueError as exc:
        raise ArchiveError(f"bad date or window ({date!r}, {window_start!r}, {window_end!r}): {exc}") from exc
    if t_end < t_start:
        raise ArchiveError(f"window end {window_end} is before start {window_start}")

    begin = dt.datetime.combine(day, t_start)
    end = dt.datetime.combine(day, t_end)
    step = dt.timedelta(seconds=cadence_s)
    stamps = []
    stamp = begin
    while stamp <= end:
        stamps.append(stamp)
        stamp += step

    dev1: dict[dt.datetime, Member] = {}
    dev2: dict[dt.datetime, Member] = {}
    for member in listing.members:
        if member.timestamp is None or member.timestamp.date() != day:
            continue
        if not (begin <= member.timestamp <= end):
            continue
        (dev1 if member.dev_id == 1 else dev2)[member.timestamp] = member

    dev1_times = sorted(dev1)
    dev2_times = sorted(dev2)
    tolerance = dt.timedelta(seconds=float(tolerance_s))
    # A grid stamp stands for the frames within half a cadence of it, so at
    # 60 s every stamp has exactly one candidate frame and no frame is used twice.
    half = dt.timedelta(seconds=float(cadence_s) / 2.0)
    used_dev1: set = set()
    used_dev2: set = set()
    sample = SampledDay(date=day.isoformat(), window_start=window_start,
                        window_end=window_end, cadence_s=float(cadence_s),
                        tolerance_s=float(tolerance_s), grid_stamps=len(stamps),
                        dev1_in_window=len(dev1))

    for stamp in stamps:
        idx = bisect.bisect_left(dev1_times, stamp)
        candidates = [dev1_times[i] for i in (idx - 1, idx) if 0 <= i < len(dev1_times)]
        candidates = [c for c in candidates if c not in used_dev1]
        label = stamp.strftime("%H:%M:%S")
        if not candidates:
            sample.skipped.append((label, "no devID1 frame at all in the day window"))
            continue
        best1 = min(candidates, key=lambda c: abs(c - stamp))
        if abs(best1 - stamp) > half:
            sample.skipped.append(
                (label, f"no devID1 within +-{float(cadence_s) / 2.0:.1f} s "
                        f"(nearest is {best1.strftime('%H:%M:%S')})"))
            continue
        frame1 = dev1[best1]
        idx2 = bisect.bisect_left(dev2_times, best1)
        cand2 = [dev2_times[i] for i in (idx2 - 1, idx2) if 0 <= i < len(dev2_times)]
        cand2 = [c for c in cand2 if c not in used_dev2]
        if not cand2:
            sample.skipped.append((label, f"no devID2 frame within +-{float(tolerance_s):.1f} s of {frame1.name}"))
            continue
        best2 = min(cand2, key=lambda c: abs(c - best1))
        if abs(best2 - best1) > tolerance:
            sample.skipped.append(
                (label, f"no devID2 within +-{float(tolerance_s):.1f} s of {frame1.name} "
                        f"(nearest is {abs(best2 - best1).total_seconds():.0f} s away)"))
            continue
        used_dev1.add(best1)
        used_dev2.add(best2)
        sample.pairs.append((frame1, dev2[best2]))
    return sample


# PURPOSE: Extract exactly the sampled members, flat, under their archive basenames.
# INPUTS: archive_path; members (iterable of Member); out_dir; timeout_s.
# OUTPUTS: dict with command, returncode, files, bytes, wall_s. Raises ArchiveError
#          when 7z fails or a member is missing/missized afterwards.
# KEYWORDS: extraction, 7z, selective, disk
def extract(archive_path, members, out_dir, timeout_s: float = 900.0) -> dict:
    """Extract only these members, keeping the archive basenames."""
    path = Path(archive_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    selected = list(members)
    if not selected:
        return {"command": [], "returncode": 0, "files": 0, "bytes": 0, "wall_s": 0.0}
    command = [seven_zip(), "e", "-y", f"-o{out}", str(path), *[m.member for m in selected]]
    started = time.monotonic()
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout_s)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ArchiveError(f"7z e failed for {path.name}: {exc}") from exc
    wall = time.monotonic() - started
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        raise ArchiveError(f"7z e failed for {path.name} (rc={proc.returncode}): {' | '.join(tail)}")
    written = 0
    for member in selected:
        target = out / member.name
        if not target.is_file():
            raise ArchiveError(f"7z e did not write {member.name} (rc={proc.returncode})")
        actual = target.stat().st_size
        if actual != member.size:
            raise ArchiveError(f"{member.name}: {actual} bytes on disk, {member.size} in the archive header")
        written += actual
    return {"command": command, "returncode": proc.returncode,
            "files": len(selected), "bytes": written, "wall_s": round(wall, 3)}


# PURPOSE: Merge one day's sampling record into <out>/manifest.json.
# INPUTS: out_dir; day record dict (must carry "date").
# OUTPUTS: manifest path. Written atomically so a killed run leaves no half JSON.
# KEYWORDS: manifest, provenance, json
def write_manifest(out_dir, record: dict) -> Path:
    """Write or update manifest.json, keyed by date."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "manifest.json"
    manifest = {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "tool": "tools/sample_archives.py", "days": {}}
    if target.is_file():
        try:
            existing = json.loads(target.read_text())
            if isinstance(existing, dict) and isinstance(existing.get("days"), dict):
                manifest["days"] = existing["days"]
        except (OSError, ValueError):
            pass  # a corrupt manifest must not block a re-run
    manifest["days"][record["date"]] = record
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    tmp.replace(target)
    return target


# PURPOSE: Sample one day end to end: list, select, extract, manifest.
# INPUTS: archive_path; date; out_dir; window_start/window_end; cadence_s;
#         tolerance_s; max_bytes (refuse a selection larger than this); force
#         (overwrite already extracted frames); write_manifest_file.
# OUTPUTS: the day record dict also stored in manifest.json.
# KEYWORDS: materialize, sampling, extraction, manifest
def materialize(archive_path, date, out_dir, window_start: str = "08:00:00",
                window_end: str = "16:00:00", cadence_s: float = 60.0,
                tolerance_s: float = 2.0, max_bytes: int = 1024 ** 3,
                force: bool = False, write_manifest_file: bool = True) -> dict:
    """List, select, extract and record one sampled day."""
    listing = list_members(archive_path)
    sample = select_pairs(listing, date, window_start, window_end, cadence_s, tolerance_s)
    out = Path(out_dir)
    if sample.byte_count > max_bytes:
        raise ArchiveError(
            f"{date}: sampled subset is {sample.byte_count} bytes, over the {max_bytes} byte "
            f"ceiling; raise --cadence or narrow --window")
    if not force:
        clash = [m.name for pair in sample.pairs for m in pair if (out / m.name).is_file()]
        if clash:
            raise ArchiveError(f"{date}: {len(clash)} target files already exist in {out} "
                               f"(first: {clash[0]}); pass --force to overwrite")
    members = [m for pair in sample.pairs for m in pair]
    extracted = extract(listing.path, members, out)
    record = {
        "date": sample.date,
        "archive": str(listing.path),
        "archive_bytes": listing.size_bytes,
        "archive_members": len(listing.members),
        "archive_ignored": list(listing.ignored),
        "window": {"start": sample.window_start, "end": sample.window_end, "clock": "UTC (filename)"},
        "cadence_s": sample.cadence_s,
        "pair_tolerance_s": sample.tolerance_s,
        "grid_stamps": sample.grid_stamps,
        "dev1_frames_in_window": sample.dev1_in_window,
        "pairs": len(sample.pairs),
        "skipped": [{"stamp": s, "reason": r} for s, r in sample.skipped],
        "files": extracted["files"],
        "bytes": extracted["bytes"],
        "wall_s": extracted["wall_s"],
        "extraction_command": extracted["command"],
        "members": [{"member": m.member, "name": m.name, "size": m.size, "crc": m.crc}
                    for m in members],
    }
    if write_manifest_file:
        record["manifest"] = str(write_manifest(out, record))
    return record


# PURPOSE: Map the archive dates available in a data root.
# INPUTS: data_root (str | Path).
# OUTPUTS: {date: archive path}, sorted by date. Days whose archive is missing are
#          simply absent; the 2025-05-27 archive lives inside a zip and is not found.
# KEYWORDS: discovery, data_root, dates
def discover_archives(data_root) -> dict:
    """Return {YYYY-MM-DD: archive path} for snapshots-*.7z under data_root."""
    found = {}
    for path in sorted(Path(data_root).glob(_ARCHIVE_GLOB)):
        match = re.match(r"^snapshots-(\d{4}-\d{2}-\d{2})-\d+\.7z$", path.name)
        if match:
            found[match.group(1)] = path
    return dict(sorted(found.items()))
