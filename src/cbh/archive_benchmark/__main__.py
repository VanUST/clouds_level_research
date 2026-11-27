# PURPOSE: The command line of the v2 archive benchmark, reachable as
#          "python -m cbh.archive_benchmark <stage> --input F [--reference R] [--out DIR]".
#          Each stage prints ONE JSON object to stdout and writes DIR/<stage>.json when --out
#          is given. The evaluate stage validates the lock and ledger integrity BEFORE it
#          opens the --reference artifact, so an integrity failure cannot be reported as a
#          missing reference. Exit 0 for a valid run (even an abstention or an insufficient
#          result); exit 2 with an explicit error for invalid input or a failed integrity
#          check.
# INPUTS: a stage name; --input; --reference for evaluate; --out directory.
# OUTPUTS: the stage JSON on stdout, an optional stage file, exit status.
# KEYWORDS: cli, archive_benchmark, v2, lock_order, exit_codes
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ._common import InvalidInput
from .census import run_census
from .evaluate import run_evaluate, validate_benchmark
from .local import run_local
from .overlap import run_overlap

STAGES = ("census", "local", "overlap", "evaluate")


def _read_json(path, what):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        raise InvalidInput("%s file %s does not exist" % (what, path))
    except OSError as exc:
        raise InvalidInput("%s file %s cannot be read: %s" % (what, path, exc))
    except json.JSONDecodeError as exc:
        raise InvalidInput("%s file %s is not JSON: %s" % (what, path, exc))


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m cbh.archive_benchmark")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--input", required=True)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--out", default=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        payload = _read_json(args.input, "input")
        if args.stage == "census":
            result = run_census(payload)
        elif args.stage == "local":
            result = run_local(payload)
        elif args.stage == "overlap":
            result = run_overlap(payload)
        else:
            validate_benchmark(payload)
            reference = _read_json(args.reference, "reference") if args.reference else None
            result = run_evaluate(payload, reference)
    except InvalidInput as exc:
        print(json.dumps({"stage": args.stage, "error": str(exc)}), file=sys.stderr)
        return 2
    text = json.dumps(result, allow_nan=False, ensure_ascii=False)
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / (args.stage + ".json")).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
