# W29 result — Pivot 2: the corridor is real but does not help; the lower envelope strengthens the inversion

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md). Data: the extended W28 dump,
**1544 frames, 08:00–12:26 UTC (4.42 h)**, 48 bins of 300 s. Reproduce:
`python experiments/w29/w29_corridor_envelope.py`.

## Verdict

**REFUTED on both arms.** The zenith corridor *is* a real spatial selection — so the review's
instinct that colocation matters is not empty — but it does **not** track the reference better,
and a lower-envelope (p10 / minimum) reference correlates with the stereo **more strongly
inverted**, not less. The proposal's stated mechanism, "the ceilometer median gap-shoots to the
upper deck while its own low quantile stays with the lower cloud", holds in only **13 %** of the
divergent bins.

## 0. Control: the corridor is placed in the right frame

The cloud-motion direction was measured independently, by phase correlation between consecutive
*rectified* camera-1 crops (60 pairs): **124.1°**. q2's independently measured 213.3° in the raw
devID1 frame, rotated by the affine's 89.92° linear part, is **123.2°**. Delta **0.9°** — the two
independent measurements agree, so the corridor is not misplaced. Median shift 10.6 px per 10 s.

## 1. The corridor is a real selection — and it makes tracking worse

Sign rule: the statistics are on **disparity** and the reference is a **height**, so a **positive**
`ρ` for `du` is the inversion; a **positive** `ρ` for a height statistic would be the correct sign.
`|du|` shift is corridor minus whole field.

| ref (300 s) | statistic | whole field | corridor 10 px | corridor 20 px | corridor 40 px |
|---|---|---|---|---|---|
| median `H1` | median height ρ | **−0.631** | −0.600 | −0.600 | −0.607 |
| median `H1` | median `du` ρ | **+0.742** | +0.598 | +0.594 | +0.597 |
| p10 `H1` | median height ρ | **−0.697** | −0.653 | −0.655 | −0.664 |
| p10 `H1` | median `du` ρ | **+0.810** | +0.651 | +0.649 | +0.657 |

Median |`du`| shift: **0.345 / 0.347 / 0.364 px** at 10/20/40 px widths (p90 ≈ 1.05 px), so the
corridor is **not** a no-op — it changes the population by a third of a pixel, comfortably above
the pre-registered 0.2 px "no-op" line. But in every arm and at every width the correlation is
**weaker** (further from the correct sign), by −0.15 to −0.19 in `ρ`. The pre-registered
"CORRIDOR HELPS" rule — larger in magnitude by ≥ 0.15 — is not met; the reading is **CORRIDOR DOES
NOT HELP**.

The population it selects is the *centre* of the crop, which is the axis of least static leverage
(R-16/R-45: the static field is a linear-in-`u` term), not the axis of the signal.

## 2. The lower-envelope reference makes the disagreement worse

Three reference rules over the same bins: median, 10th percentile, minimum (each built through
`assert_bin_reference` with the matching aggregate). The lower the quantile, the **more** inverted
the stereo height becomes:

| reference | median height ρ | `n_eff` of the binned reference |
|---|---|---|
| median `H1` | −0.631 | 16.1 |
| p10 `H1` | **−0.697** | 8.2 |
| min `H1` | **−0.703** | 8.3 |

The lower-envelope rules also collapse `n_eff` (16.1 → 8.2), because a running minimum is a
monotone envelope and therefore maximally autocorrelated. So the arm that the proposal expected to
*remove* the disagreement both strengthens it and destroys its own statistical power. The
pre-registered "LOWER ENVELOPE HELPS" rule required a **positive** height correlation; the measured
value is the opposite sign and larger in magnitude. **Not supported.**

## 3. Gap-shoot-through is present in 13 % of the divergent bins

A bin is divergent when the reference median is above 3500 m while the stereo's median height is
below 3000 m. Over the 48 bins: **23 divergent**.

| quantity | value |
|---|---|
| median reference `H1` in divergent bins | 3930 m |
| median reference **p10** in divergent bins | **3717 m** |
| median stereo height in divergent bins | 1894 m |
| divergent bins whose reference p10 is at the lower deck (<2750 m) | **13 %** |

The proposal's mechanism requires the reference's own lower envelope to stay with the low cloud
while its median jumps. Measured, the reference's p10 in divergent bins is **3717 m** — it is high
too. In **87 %** of divergent bins there is no lower deck in the ceilometer at all, so the
divergence is not the point sensor missing a cloud the stereo sees; it is the two instruments
reporting **different physical layers**, exactly as R-55 (H1 alternates between 2410 m and 3880 m)
and R-70 (no 3.9 km population in the camera's field) already found.

## 4. Dynamics

No arm gives a trustworthy dynamic signal. The nominal first-difference correlations only become
"significant" in the p10/min arms *because* `n_eff` has fallen to ~8, and their sign is negative
(inverted). At `n_eff = 16.1` the dynamics are +0.07 (p = 0.64) for `du` and −0.08 (p = 0.62) for
height — nothing.

## 5. Relation to the record

The 2026-10-15 response expected R-25/R-65 to pre-empt the corridor ("fixed grid", "mean `u`
differs by 0.02 px"). That was too strong: those results concern *sampling bias of the whole
field*, and they do not prevent a spatial subset from being selected — the measured 0.35 px shift
shows it is selected. The correct statement, now measured, is that the subset is real but **not
better**. The lower-envelope half was genuinely untested and is now refuted, and the
gap-shoot-through mechanism — the one part of the pivot with a concrete physical prediction — is
falsified on its own numbers.

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| experiment | [`w29_corridor_envelope.py`](w29_corridor_envelope.py) |
| result | [`w29_corridor_envelope.json`](w29_corridor_envelope.json) |
| figure | `docs/report/w29_corridor_envelope.png` |
