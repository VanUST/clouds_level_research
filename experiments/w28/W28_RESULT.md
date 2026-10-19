# W28 result — Pivot 3: extending the window strengthens the inversion, not the dynamics

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md) (+ Addenda A1, A2). Reproduce:
`python experiments/w28/w28_finalize_ckpt.py` then `python experiments/w28/w28_detection_floor.py`
(and re-run the dump when the GPU is free: `python experiments/w28/w28_dump_full.py`).

## 0. What was actually run — and why it is not the full 8 h

The pre-registered window was **08:00–16:00 UTC (8 h)**. The dump was interrupted at frame ~1950
by a co-tenant process taking 14 GiB of the shared GPU (`torch.OutOfMemoryError`, free memory
1015 MiB). The checkpoint holds every frame matched before the failure: **1544 frames,
08:00:00–12:26:42 UTC = 4.42 h**, which is what is analysed here. The sidecar JSON marks the dump
`partial: true`, and the checkpoint is retained so the dump can be extended. A CPU fallback was
measured and rejected: RoMa on this CPU is **52.7 s/pair**, i.e. 19.5 h for the remaining 1334
frames.

This does not weaken the result below — it *is* 2.0× the paper's 2.22 h, which is the comparison
the pivot asks for — but the pre-registered 8 h is not yet met and is reported as unmet.

## 1. Verdict

**The extension does NOT produce a dynamic signal, and it does not raise `n_eff` as the paper's
power calculation assumed. What it does produce is a large, stable *level* inversion whose
significance depends on the window and on the effective-sample-size rule.**

## 2. The three arms

`|ρ|_crit` from `n_eff`; `p_eff` is the p-value at the effective sample size (Addendum A2);
Bonferroni threshold 0.00227. Sign rule fixed in the pre-registration: the statistics are on
**disparity** and the reference is a **height**, so a **positive** `ρ` is the inversion.

| statistic | 2.17 h (shipped 386 stamps) | **4.42 h (full)** | 3.42 h (09:00–12:26) |
|---|---|---|---|
| median `du`, level ρ | +0.542 | **+0.741** | **+0.791** |
| median `du`, p / p_eff | 0.0063 / 0.441 | 0.00003 / **0.0075** | 0.00003 / **0.0005** |
| mean `du`, level ρ | +0.308 | +0.541 | +0.614 |
| p25 `du`, level ρ | +0.522 | +0.644 | +0.642 |
| skew, level ρ | −0.518 | −0.551 | −0.474 |
| n_eff | 18.0 | **16.1** | **13.3** |
| `|ρ|_crit` | 0.468 | 0.496 | 0.546 |
| dynamics: any | none | none | none |
| verdict (n_eff-adjusted) | below the floor | **below the floor** | **INVERSION CONFIRMED in `median`** |

Full per-statistic tables and the level/dynamics p-values are in
[`w28_detection_floor.json`](w28_detection_floor.json).

## 3. What the extension established

**(a) `n_eff` does not grow with duration — the paper's power model is falsified by measurement.**
The paper's §11 extrapolates from `n_eff = 18` over 2.22 h to "~7.5 h for a decisive session".
Measured, the longer window is **more** autocorrelated (lag-1 of the binned reference 0.14 → 0.50),
so `n_eff` **falls**: 18.0 (2.17 h) → 16.1 (4.42 h) → 13.3 (3.42 h subset), even as the bin count
rises 24 → 48. Duration is not the currency; independent excursions of the reference are, and this
reference spends the extra hours on one slow rise. That is a correction to the paper's boundary
statement, not a confirmation of it.

**(b) The dynamics remain absent in every arm.** No statistic reaches the Bonferroni threshold on
either the level or the first-difference ("dynamics") test in any arm; the largest dynamics
correlations are the mode (+0.25, p=0.09) and kurtosis (−0.27, p=0.06), with no consistent sign
across arms. This is the honest answer to the pivot's hope: the extension did not reveal the
dynamic signal.

**(c) The level inversion is large and stable in sign, and it is significant once the effective
sample size is accounted for** — in the declared-window arm (`median` ρ = +0.791, p_eff = 0.0005).
The full arm misses the Bonferroni threshold at `n_eff` (p_eff = 0.0075) while its effect size is
larger than the 2.22 h value by 37 %. The effect is not marginal in magnitude; it is marginal in
independent samples.

**(d) The verdict depends on the window, and the pre-registration makes the full window primary.**
The 08:00–09:00 hour (the low overcast regime) dilutes the correlation, so the primary arm is
below the threshold and the declared-window subset is not. Both are reported; the primary reading
is `STILL BELOW THE FLOOR` at `n_eff`, with the secondary arm as a positive, large-effect
detection of the inversion.

**(e) The stride-1 basis reproduces the shipped stride-2 result.** On the intersection with the
shipped 386 stamps, the level statistics match W10 closely (median +0.542 vs W10's +0.542). The
stride-2 selection the whole W-series rests on is therefore not distorting the level result
(reconnaissance gap 11, partially closed).

## 4. The solar-aureole mask (Addendum A1)

Measured, not assumed: the Sun is **never inside** the 640×640 analysis crop at any sampled time
in 08:00–16:00 UTC. Its zenith angle ranges 35.0°–77.1°, the crop subtends ≈28°, and the minimum
distance to the crop centre is **442 px against a 320 px half-width**. The proposed 50 px mask
would be a no-op and none was run.

## 5. Limit

The 8 h window is unmet (§0). The result is over 4.42 h, contiguous, single-session, single-day —
the same limitation the paper records, reduced in degree but not removed. The remaining frames
can be matched when the GPU frees.

## Artefacts

| item | file |
|---|---|
| pre-registration (+ A1, A2) | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| dump script | [`w28_dump_full.py`](w28_dump_full.py) |
| checkpoint finaliser | [`w28_finalize_ckpt.py`](w28_finalize_ckpt.py) |
| dump sidecar (marks the partial window) | [`w28_dump_full.json`](w28_dump_full.json) |
| detection-floor analysis | [`w28_detection_floor.py`](w28_detection_floor.py) |
| result | [`w28_detection_floor.json`](w28_detection_floor.json) |
| figure | `docs/report/w28_detection_floor.png` |
