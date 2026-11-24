# PURPOSE: Sample one day of the archive into stereo pairs at a fixed cadence. The heavy
#          lifting (listing, cadence grid, selective 7z extraction) is the vendored
#          archive module; this layer adds the pairing and the cleanup contract: the frames
#          of a day are deleted once its matches are dumped, so peak disk is one day.
# INPUTS: ~/clouds_data/snapshots-<date>-NNN.7z (read-only); workdir; window; cadence.
# OUTPUTS: per-day record with pairs (devID1, devID2), bytes and the extraction manifest.
# KEYWORDS: sample, pairs, cadence, cleanup, layer_1
from __future__ import annotations

import shutil
from pathlib import Path


def day_pairs(archive_path, date, workdir, window_start="08:00:00", window_end="16:00:00",
              cadence_s=60.0, tolerance_s=2.0, force=True):
    """Materialize the day's cadence grid and pair the extracted frames."""
    from cbh.sources.archive import materialize
    from cbh.sources.images import find_pairs_in_window

    out = Path(workdir) / date
    record = materialize(archive_path, date, out, window_start, window_end, cadence_s,
                         tolerance_s, force=force)
    pairs = find_pairs_in_window(str(out), window_start.replace(":", "-"),
                                 window_end.replace(":", "-"), date, tolerance_s)
    return {"date": date, "directory": str(out), "pairs": pairs,
            "frames": len(pairs) * 2, "bytes": int(record.get("bytes", 0)),
            "archive": str(archive_path), "manifest": record}


def cleanup(workdir, date):
    """Delete the day's frames; peak disk stays at one day (the contract of layer 1)."""
    out = Path(workdir) / date
    if out.is_dir():
        shutil.rmtree(out)
        return True
    return False
