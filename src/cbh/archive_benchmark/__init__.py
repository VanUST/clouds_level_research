# PURPOSE: The additive archive-benchmark package: four pure stages (census, local, overlap,
#          evaluate) over the frozen protocol in docs/research/cbh-archive-benchmark-protocol.md.
#          Stage order matters: the census freezes the split and key ledger before any reference
#          height is read, overlap judges shared-surface observability before a height is
#          compared, and evaluation reports association before error.
# INPUTS: plain JSON-shaped values per stage; no stage reads a file or the clock.
# OUTPUTS: the run_* functions and the CLI in cbh.archive_benchmark.__main__.
# KEYWORDS: archive_benchmark, census, local_height, overlap, evaluate, protocol
from __future__ import annotations

from .census import run_census
from .evaluate import run_evaluate
from .local import run_local
from .overlap import run_overlap

__all__ = ["run_census", "run_local", "run_overlap", "run_evaluate"]
