# W29 result — Pivot 2: the corridor is real but does not help; the lower envelope strengthens the inversion

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md). Data: the completed W28 dump,
**2799 frames, 08:00–15:59 UTC (7.92 h)**, 85 bins of 300 s. Reproduce:
`python experiments/w29/w29_corridor_envelope.py`.

## Verdict

**REFUTED on both arms.** The zenith corridor *is* a real spatial selection — so the review's
instinct that colocation matters is not empty — but it does **not** track the reference better, and
a lower-envelope (p10 / minimum) reference correlates with the stereo **more strongly inverted**,
not less, while cutting `n_eff` almost in half. The proposal's stated mechanism, "the ceilometer
median gap-shoots to the upper deck while its own low quantile stays with the lower cloud", holds in
only **10.5 %** of the divergent bins.

## 0. Control: the corridor is placed in the right frame

The cloud-motion direction was measured independently, by phase correlation between consecutive
*rectified* camera-1 crops (59 pairs): **119.4°**. q2's independently measured 213.3° in the raw
devID1 frame, rotated by the affine's 89.92° linear part, is **123.2°** — a **3.8°** agreement, so
the corridor is not misplaced. Median shift 10.9 px per 10 s.

## 1. The corridor is a real selection — and it makes tracking worse

Sign rule: the statistics are on **disparity** and the reference is a **height**, so a **positive**
`ρ` for `du` is the inversion; a **positive** `ρ` for a height statistic would be the correct sign.
`|du|` shift is corridor minus whole field.

| reference (300 s) | statistic | whole field | corridor 10 px | corridor 20 px | corridor 40 px |
|---|---|---|---|---|---|
| median `H1` | median height ρ | **−0.581** | −0.519 | −0.519 | −0.531 |
| median `H1` | median `du` ρ | **+0.674** | +0.536 | +0.537 | +0.554 |
| p10 `H1` | median height ρ | **−0.638** | −0.569 | −0.568 | −0.580 |
| p10 `H1` | median `du` ρ | **+0.729** | +0.583 | +0.585 | +0.602 |

Median |`du`| shift: **0.326 px** at 20 px width (p90 1.09), so the corridor is **not** a no-op —
it changes the population by a third of a pixel, above the pre-registered 0.2 px line. But in every
arm and at every width the correlation is **weaker** (further from the correct sign), by 0.06–0.15
in `ρ`. The pre-registered "CORRIDOR HELPS" rule — magnitude larger by ≥ 0.15 — is not met; the
reading is **CORRIDOR DOES NOT HELP**.

The population it selects is the *centre* of the crop, which is the axis of least static leverage
(R-16/R-45: the static field is a linear-in-`u` term), not the axis of the signal.

## 2. The lower-envelope reference makes the disagreement worse and halves the power

Three reference rules over the same bins: median, 10th percentile, minimum (each built through
`assert_bin_reference` with the matching aggregate). The lower the quantile, the **more** inverted
the stereo height becomes, and the fewer independent samples the reference carries:

| reference | median height ρ | `n_eff` of the binned reference |
|---|---|---|
| median `H1` | −0.581 | **28.5** |
| p10 `H1` | **−0.638** | 16.3 |
| min `H1` | **−0.621** | 15.6 |

A running minimum is a monotone envelope, hence maximally autocorrelated: the arm meant to *remove*
the disagreement both enlarges it and cuts `n_eff` from 28.5 to ~16. The pre-registered "LOWER
ENVELOPE HELPS" rule required a **positive** height correlation; the measured sign is the opposite
and larger in magnitude. **Not supported.**

## 3. Gap-shoot-through is present in 10.5 % of the divergent bins

A bin is divergent when the reference median is above 3500 m while the stereo's median height is
below 3000 m. Over the 85 bins: **38 divergent**.

| quantity | value |
|---|---|
| median reference `H1` in divergent bins | 3850 m |
| median reference **p10** in divergent bins | **3685 m** |
| median stereo height in divergent bins | 1877 m |
| divergent bins whose reference p10 is at the lower deck (<2750 m) | **10.5 %** |

The proposal's mechanism requires the reference's own lower envelope to stay with the low cloud
while its median jumps. Measured, the reference's p10 in divergent bins is **3685 m** — it is high
too. In **89.5 %** of divergent bins there is no lower deck in the ceilometer at all, so the
divergence is not the point sensor missing a cloud the stereo sees; the two instruments are
reporting **different physical layers**, exactly as R-55 (H1 alternates between 2410 m and 3880 m)
and R-70 (no 3.9 km population in the camera's field) already found.

## 4. Dynamics

No arm gives a trustworthy dynamic signal. The nominal first-difference correlations do not reach
the Bonferroni threshold, and the lower-envelope arms buy their apparent significance by collapsing
`n_eff` to ~16. At `n_eff = 28.5` the whole-field dynamics are +0.07 for `du` and −0.08 for height
— nothing.

## 5. Relation to the record

The 2026-10-15 response expected R-25/R-65 to pre-empt the corridor ("fixed grid", "mean `u`
differs by 0.02 px"). That was too strong: those results concern *sampling bias of the whole field*
and do not prevent a spatial subset from being selected — the measured 0.33 px shift shows it is.
The correct statement, now measured, is that the subset is real but **not better**. The
lower-envelope half was genuinely untested and is now refuted, and the gap-shoot-through mechanism —
the one part of the pivot with a concrete physical prediction — is falsified on its own numbers.

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| experiment | [`w29_corridor_envelope.py`](w29_corridor_envelope.py) |
| result | [`w29_corridor_envelope.json`](w29_corridor_envelope.json) |
| figure | `docs/report/w29_corridor_envelope.png` |
