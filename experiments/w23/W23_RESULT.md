# W23 result — the rig does drift, but that drift does not explain the regime offset

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md). Blocked to 27 five-minute bins, which
the pre-registration fixes as authoritative (10 s cadence makes per-frame standard errors
optimistic).

## 1. The three statistics disagree

| statistic | regime-only | joint time term (over the 2.22 h session) | joint regime term | regime survives |
|---|---|---|---|---|
| **`b`** (spatial intercept of `du = a·u + b`) | +3.163 px | +0.094 px/h → **+0.209 px** | **+3.120 px** | **99 %** |
| **`median du`** | +1.346 px | **+2.205 px/h → +4.891 px** | **+0.344 px** | **26 %** |
| **`median dv`** | +0.961 px | **+0.608 px/h → +1.348 px** | +0.684 px | 71 % |

The per-frame `u`-slope is stable (median `a` = +0.00815 px/px), so `b` is a genuine offset, not
fit noise.

**The intercept says the regime effect is real and time-independent. The median says the opposite:
the time drift is 3.6× the regime difference and the regime effect collapses to 26 %.**

## 2. My pre-registered rule was ambiguous — both branches are reported

The rule reads *"on `b` (or `median du`)"*, which is non-deterministic: on `b` the session drift is
**+0.209 px, below the 1 px threshold**, so the time-drift branch **fails**; on `median du` the
drift is **+4.891 px ≥ 1 px** with the regime coefficient at **26 % < 50 %**, so it **passes**.
That is a defect in my pre-registration, not in the data, and it is recorded rather than resolved
by choosing the favourable branch after seeing the result (G3). The script's printed verdict
("REGIME EFFECT SURVIVES") reflects the `b` branch only.

## 3. What is not ambiguous

**The rig changes over time.** `median dv` drifts **+0.608 px/h** (+1.348 px over the session) —
and `dv` is insensitive to cloud height, so this cannot be cloud motion. That is independent
evidence of a **rig-level, time-dependent change**, exactly as the thermal/mechanical hypothesis
requires. The pre-committed `dv ≥ 0.3 px/h` condition is met.

**But the `dv` drift does not carry the `du` intercept.** The `du`-intercept drift is +0.209 px —
**15 %** of the `dv` drift, and **7 %** of its own regime effect. A rig change that moves `dv` by
1.35 px while leaving the `du` intercept essentially fixed is a *differential* change (a
relative pointing/principal-point change), not the uniform baseline/scale drift the hypothesis
needs.

## 4. Verdict

- **The time-axis confound is real for `median du` and absent for the `du` intercept.** The
  discrepancy is not noise; the two statistics measure different things. `median du` is a
  shape-sensitive bulk location (and W19 showed the distribution's shape changes strongly), while
  the intercept is a **spatial level of the disparity field**, which is what the near-rigid
  displacement of W21 is about. **On the statistic that matches W21's finding, the regime effect
  survives at 99 %.**
- **The thermal-drift hypothesis is partially supported:** there *is* a genuine time-dependent
  instrument change (`dv`), but it is **too small and too differential** to produce the +1.6 px
  `du` offset. The mechanism the hypothesis proposed — uniform mount expansion — is **not**
  supported by the `du` intercept.
- **Net effect on the inversion:** it is *not* fully explained by time. Between 26 % and 99 % of
  the regime effect survives depending on the statistic, and the statistic aligned with W21's rigid
  displacement keeps essentially all of it.

## 5. What this leaves, and one more testable confound it exposes

The remaining possibility is that `median du`'s time drift and its regime effect are **both**
real: a slow drift over the session *plus* a genuine regime offset, with the two confounded
because the high regime clusters later. Separating them needs either (a) a regime reversal late in
the session — the run-length sequence (28 runs, median 10 frames) suggests there is late-regime
variation to exploit, or (b) a second day.

The `dv` drift is a new, small, but genuinely unexplained instrument fact and belongs in the
paper's instrument section regardless of the inversion's fate.

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| experiment | [`w23_time_drift.py`](w23_time_drift.py) |
| result | [`w23_time_drift.json`](w23_time_drift.json) |
| figure | `docs/report/w23_time_drift.png` |

Reproduce with `python experiments/w23/w23_time_drift.py`.
