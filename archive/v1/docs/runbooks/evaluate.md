# Runbook — evaluating cloud base height

Runs the honest path: stereo pairs → LoFTR → HDBSCAN → cluster selection →
spatial filter → Kalman filter → comparison against the DOL-2 ceilometer. No
cluster is ever chosen by looking at the ceilometer. Doing so inflates the
agreement substantially; the measured effect is in
[`repro/dlcp2026.md`](../repro/dlcp2026.md).

## Before you start

```bash
conda activate clouds
```

Check what a run would do — configuration, calibration identity, dataset
identity — without loading a model or touching an image:

```bash
python tools/run_info.py --config configs/paper_dlcp2026.yaml
```

Read the output. Two fields decide whether a result means anything:

- `calibration` — which matrix, **when it was calibrated**, and whether that date
  is verified. If it says `verified=False`, the calibration's own date is
  inferred, and applying it to another session is an unquantified error source.
- `applies to this session` — whether the registry claims that calibration covers
  the session you are about to process.

## Run

```bash
# Full evaluation
python tools/evaluate.py --config configs/paper_dlcp2026.yaml

# Cheap smoke test first (a few frames; enough to prove the path works,
# far too few for any correlation to mean anything)
python tools/evaluate.py --config configs/paper_dlcp2026.yaml --limit 30
```

Useful options:

| Option | Effect |
|---|---|
| `--stride N` | every Nth pair; spans the whole window, so it screens parameters cheaply |
| `--strategy {lowest,lowest_reliable,largest}` | cluster selection rule |
| `--no-spatial` | disable the spatial coherence filter (ablation) |
| `--shift-scan` | also locate the best global time offset between the instruments |
| `--dump-clusters` | write every per-frame cluster to `clusters.jsonl` for offline analysis |
| `--out DIR` | write to a chosen directory instead of a timestamped run directory |

The dispatcher in `main.py` reaches the same code:

```bash
python main.py --config configs/paper_dlcp2026.yaml            # task from the config
python main.py --config configs/paper_dlcp2026.yaml --limit 30
```

## Reading the result

Everything lands in one run directory:

```
run_manifest.json   code revision, config hash, calibration identity, dataset hash, counts, results
run.log             JSON-lines events
series.json         raw and filtered series, and the ceilometer series, in the ceilometer clock
metrics.json        every metric
clusters.jsonl      only with --dump-clusters
```

## Pitfalls that have already cost time

- **A high correlation on few frames is noise.** The per-window shift search will
  happily find a shift that fits a handful of points. Check `n_scored` in
  `metrics.json`; the shift scan exists precisely to expose this.
- **`--stride` invalidates correlation numbers.** It is a screening tool. On this
  dataset a stride-4 run reported mean r ≈ 0.60 where the full run gave 0.20.
- **The ceilometer reports an optical cloud base; the stereo measures the
  geometric one.** A constant vertical offset is expected and is not an error.
- **`lowest` is not the pure minimum.** It prefers clusters at or above
  `min_cluster_size_for_tracking` and falls back to the full set, preserving the
  historical behaviour. `lowest_reliable` is the strict form.
## RoMa weights

The shipped default backend is `roma` (`configs/default.yaml`, `matching.backend`). RoMa
needs **two** checkpoints in `~/.cache/torch/hub/checkpoints/`, and a failed fetch leaves
a partial file behind that the next attempt may reuse:

| file | bytes | sha256 |
|---|---|---|
| `roma_outdoor.pth` | **445,647,516** | `c7a45c80d41ad788a63c641d1b686d7cb3f297f40097c6f4e75039889e5cc8ba` |
| `dinov2_vitl14_pretrain.pth` (encoder) | **1,217,586,395** | `d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428` |

**Failure mode seen (2026-11-23).** A pipeline run died with
`urllib.error.URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] ...>` while
fetching `roma_outdoor.pth` and left a 445,647,516-byte file in the cache. That size is
**not** a truncation — it is the complete release asset (the GitHub release metadata
reports `roma_outdoor.pth 445647516`, and a fresh download of it hashes to the value
above). The transfer had finished and the TLS connection closed without `close_notify`;
the real missing piece was the **second** checkpoint, `dinov2_vitl14_pretrain.pth`, which
was not in the cache at all. So the observable symptom ("RoMa cannot load after an SSL
EOF") points at the file that *is* present; check both.

**Fix.** Delete the cached file first — never let a download resume from a file of
unknown completeness — then fetch to `.part` with retries and verify before moving it
into place. `--http1.1` matters here: over HTTP/2 the 1.2 GB encoder download stalled at
254,873,600 B and failed repeatedly, and the same URL completed in 24 s at 47 MB/s over
HTTP/1.1.

```
C=~/.cache/torch/hub/checkpoints
rm -v $C/roma_outdoor.pth $C/dinov2_vitl14_pretrain.pth      # drop whatever is cached
for U in https://github.com/Parskatt/storage/releases/download/roma/roma_outdoor.pth \
         https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth; do
  N=$(basename "$U"); rm -f "$C/$N.part"
  curl -fL --http1.1 --retry 10 --retry-all-errors --retry-delay 3 --connect-timeout 20 \
       -o "$C/$N.part" "$U" && mv -f "$C/$N.part" "$C/$N"
done
ls -l $C/roma_outdoor.pth $C/dinov2_vitl14_pretrain.pth
sha256sum $C/roma_outdoor.pth $C/dinov2_vitl14_pretrain.pth
```

**Proof the matcher works** — this loads the model on the GPU and matches real frames, and
it is the fastest way to tell a weight problem from a code problem:

```
$ /home/iustimov/miniconda3/envs/clouds/bin/python tools/matchers.py check roma --n 2
backend roma  params {}  device cuda
frames 2
                               16548           14.40            3.68
                               19651           14.66            3.61
median over frames: matches 18100, disparity 14.53 px, |dv| 3.65 px
```

