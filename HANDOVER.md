# Handover — passive stereo cloud-base-height programme

**Prepared:** 2026-10-16 · **Revised:** 2026-10-19 · **Branch:** `dev`
**Working tree:** **clean**. The W11–W30 chain, the documentation synchronisation and the paper
amendments are committed (§9.1); `git status --short` is authoritative.

Read this first. It orients you, states what is and is not established, names the traps that have
already cost time, and lists the decisions you inherit. It does **not** restate the science: the
authority for that is [`paper/main.pdf`](paper/main.pdf) (LaTeX at `paper/main.tex`) and the
evidence index [`docs/results/README.md`](docs/results/README.md). Where this document and a code
comment disagree, the code comment wins; where this document and an artefact disagree, the
artefact wins.

---

## 1. What this is, in one paragraph

Two zenith-pointing 180° fisheye cameras, 45 m apart, photograph the sky every ~10 s. The goal is
a **passive geometric cloud-base height (CBH)**: intersect the two lines of sight to the same cloud
feature. It is validated against a co-located **DOL-2 laser ceilometer**, which measures an
*optical* base, so the two are expected to differ and must not be tuned to agree. The project built
and validated the optical front end **by construction** on a gated synthetic renderer, and then
found that on real data the estimator does **not** recover cloud base height. The contribution is
the instrument's capability, a measured anomaly with a specific signature, ten pre-registered
refutations of candidate mechanisms, and an honest statistical boundary.

**Status in one line:** instrument sound and validated to 0.072 px on known ground truth;
retrieval on real data fails with a *level inversion* that is now **statistically decisive**
(confirmed over the full 7.92 h day at the effective sample size) but whose cause is unattributed;
the **dynamic** signal, if present, is at or below what the session can detect.

---

## 2. What is established

Each item is traceable to a script and a JSON; the R-numbers are the rows of
[`docs/results/README.md`](docs/results/README.md).

1. **The front end works.** On a renderer whose rig geometry is derived from the shipped
   calibration and whose gate passes exactly, RoMa + the fisheye model + exact triangulation
   recover a known cloud height with **ρ = +1.000 and median |bias| 0.072 px** (R-35, R-37).
2. **The shipped selection rule was a major defect.** `lowest` errs by 325–1471 m on synthetic
   ground truth; `lowest_mode` errs by ≤ 64 m and is now the default (R-36, R-18).
3. **The residual static field is a horizontal scale, not a radial law.** A linear-in-`u` term
   carries 42–66 % of its variance against radius's 25 %, and it largely cancels when converted to
   height (R-16, R-45, R-15).
4. **Every one of ten candidate mechanisms is refuted** with a pre-registered criterion (paper §7;
   `docs/review/refutation-audit.md` re-scores them after two observables were found defective).
5. **The surviving anomaly signature is two different effects**, not one: a skewness collapse
   carried by the **top 1 % of matches**, and a **near-rigid +0.6 px bulk displacement** of the
   whole disparity distribution (R-63, R-65). The mode/median "divergence" in earlier drafts was a
   sign-convention and unit defect (R-61, R-62).
6. **The reference changes layer identity.** Across 12:00–17:00 MSK the DOL-2's `H1` alternates
   44 times between a ~2410 m and a ~3880 m layer; the stereo's high-regime level (2016 m) is
   1774 m below anything the reference reports there. The estimator does not switch layers; the
   reference does (R-55, R-71).
7. **The level inversion is decisive over the full day.** Extending the window from 2.22 h to
   7.92 h raises `n_eff` 18.0 → 28.5 and brings the median disparity correlation to
   **ρ = +0.663 at p = 0.0019** (detrended +0.722), while **no dynamic statistic survives**
   (best p 0.25). The inversion is a *level* fact, not a dynamics fact — and the paper now says so
   (R-72, paper §11, §15).

## 3. What is **not** established — the open question

- **The cause of the inversion is unattributed.** No tested mechanism reproduces the core +1.5 px
  / tail ×2.2 / near-rigid 0.6 px + 0.31 px `dv` signature.
- **Whether the dynamic signal exists.** It is below the floor of the full 7.92 h session:
  `n_eff = 28.5` and a critical `|ρ|` of 0.370 at p = 0.05. That is a statement about the
  experiment, not the atmosphere — and the *level* inversion now clears that floor (R-72).
- **Level agreement beyond the low regime.** The low-regime level agrees to ~48–111 m; the
  dynamics *within* that regime are wrong-signed.
- **Whether the anomaly is specific to a disparity-starved rig.** Untested on a longer baseline.
- **The dominant static term's provenance.** The horizontal scale is measured but not attributed
  to (a) focal-length mismatch, (b) principal-point error, or (c) a cloud-occupancy confound.
  This is the project's own gating measurement ([`docs/plan/research-workplan.md`](docs/plan/research-workplan.md), lines 1130–1134).
- **The static term's consequence is bounded; its provenance is not (R-78).** A synthetic **0.838 %** horizontal
  scale nulls the 4.80 px `u`-ramp and collapses the 714 m height-field tilt to 17 m, but the
  out-of-fold level inversion stays at **ρ = +0.673** (baseline +0.663), the dynamics stay absent,
  and the low-regime level moves by **−0.3 m**. Doubling the gradient *weakens* the inversion
  (0.642), the opposite of the causal prediction. The gradient is a static β term; the inversion
  is a temporal α term. The 0.838 % is inside the 1.7 % focal uncertainty, so the provenance is
  still unattributed; its consequence is now bounded.
- **The site coordinates.** They cannot be recovered from the imagery: the answer is set by the
  principal point, not by the site (W31, §9.2).

---

## 4. The data, and the traps

Measurement data lives **outside the checkout**, at `~/clouds_data/` (images, DOL-2 logs, archives,
run logs). It is not versioned and must not be.

### 4.1 Facts

| item | value |
|---|---|
| Session | **2025-05-23**, imagery present 24 h at ~10 s cadence; 359–360 devID1 frames per hour |
| Clear control | **2025-05-22** (single-digit correspondences/hour; used only as a hallucination control) |
| Cameras | two 1920×1920, 180° fisheye, 45 m baseline, zenith-pointing |
| Analysis crop | central **640×640** of the rectified frame |
| Reference | DOL-2 ceilometer, 15 s, four fields per slot: `H1`, `H2`, `L`, `Q` |
| Calibration | `configs/calib/2025-05-22_affine_old.json`, frozen matrix, `f = 654 px/rad`, measured roll −1.57° (applied +1.5°), cubic `a = −0.30` |
| Meteorology | **none for 2025**; auxiliary instruments cover 2023–2024 |
| Site coordinates | **conflict** — see §9.2 |

### 4.2 Traps already paid for

- **Two clocks.** Filenames are **UTC**; the DOL-2 log is **MSK**, offset exactly **+3 h**,
  confirmed twice (brightness envelope, solar ephemeris to <0.5° over 14 h). Getting it wrong
  destroys every correlation silently.
- **Two cameras, two timestamps.** devID1/devID2 differ by ~1 s; pair by nearest timestamp, not by
  name.
- **One directory, several days.** Always filter by date.
- **Ground-truth leakage is fatal.** No selection rule, cluster choice, calibration or matcher
  parameter may consult the ceilometer (guardrail G1). The removed `parse_algorithm_logs` did, and
  inflated windowed agreement from 0.24 to 0.76.
- **Resolution.** The written work and the analysis use 640×640; an older `config.py` shipped
  320×320.
- **The analysis window was a script argument.** `experiments/w4/dump_matches.py` selects
  `names[::stride][:limit]`; `limit=400, stride=2` is exactly the 2.22 h / 386-frame basis. The
  archive is much longer. Do not assume a stated window is a data limit — check the script.
- **`.npz` object arrays re-decompress on every `__getitem__`.** Hoist them out of loops (the fix
  took a 386-frame load from 258 s to 1.4 s).
- **`n_eff` grows sub-linearly with duration, and a short window can mislead.** 2.17 h → 18.0,
  4.42 h → 16.1 (that window stopped inside a monotone segment), 7.92 h → 28.5. Never infer `n_eff`
  from hours; measure it on the series you have. See §7.
- **The epipolar residual is blind to horizontal rectification errors.** A 5.2 px yaw moves it
  0.09 %; pitch moves it 30 %. Do not use coplanarity to diagnose the static `u`-gradient. See §7.

---

## 5. How to run it

```bash
conda env create -f environment.yml      # or use the existing `clouds` env
conda activate clouds
pip install -e .
```

The `clouds` env has Python 3.12, torch with CUDA, kornia, OpenCV, scikit-learn and `romatch`.
GPU is an RTX 3090, but it is **shared** — a co-tenant can take 14 GiB and break a RoMa run; see
§9.4.

```bash
# Resolved config + provenance, without running anything
python tools/run_info.py --config configs/paper_dlcp2026.yaml

# Smoke-test first: a 30-frame correlation is noise, and --stride invalidates correlation numbers
python tools/evaluate.py --config configs/paper_dlcp2026_roll.yaml --limit 30

# Honest evaluation of the session against the ceilometer (writes a manifest + run log)
python tools/evaluate.py --config configs/paper_dlcp2026_roll.yaml

# Score against the published claims
python experiments/reproduce_paper.py --config configs/paper_dlcp2026.yaml

# Compare two calibrations on the same data
python tools/compare_calibrations.py --config configs/paper_dlcp2026_roll.yaml
```

Read [`docs/runbooks/evaluate.md`](docs/runbooks/evaluate.md) **before** a full run.

Every run writes `run_manifest.json` (git revision and dirty state, resolved config + sha256,
calibration identity, dataset sha256, argv, counts, timings) and `run.log` (JSON-lines, flushed
per event). A number without a manifest is a recollection (G11).

---

## 6. Where everything lives

```
paper/                 main.pdf + main.tex (the science), figures/
docs/
  results/README.md      paper-usable results index, R-1 … R-75, each with its artefact + command
  results/negative-results.md  every failed test, kept deliberately
  plan/                  guardrails, evaluation design, workplan, calibration, temporal alignment
  review/                answers to external review (2026-10, 2026-10-16), refutation audit
  report/                rendered reports and every figure
  repro/                 which published numbers reproduce, and which do not
  data/                  instruments, dataset notes
  runbooks/              how to run it, and what to expect
experiments/w1 … w30     one directory per pre-registered round; each has PREREGISTRATION.md,
                         the script, the JSON result, a RESULT.md, and a figure
src/clouds/              the importable package (config, provenance, geometry, matching,
                         clustering, temporal, sources, metrics, pipeline, validation, viz)
configs/                 default.yaml, the paper configs, calib/*.json
tools/                   CLI entry points
```

The evidence chain in order of usefulness to a new reader:
[`docs/results/README.md`](docs/results/README.md) → [`paper/main.pdf`](paper/main.pdf) →
[`docs/plan/guardrails.md`](docs/plan/guardrails.md) →
[`docs/plan/evaluation.md`](docs/plan/evaluation.md) → [`docs/review/`](docs/review/).

---

## 7. The current round (2026-10-16): what changed

Three supervisor pivots were pre-registered and run (`experiments/w28`, `w29`, `w30`), plus the
coordinate inversion the review proposed (`experiments/w31`); two further pivots and two
out-of-domain proposals were audited and not run. The full account is
[`docs/review/supervisor-proposals-2026-10-16.md`](docs/review/supervisor-proposals-2026-10-16.md).
The four results that matter:

- **R-72 — the full window confirms the inversion, finds no dynamics, and `n_eff` grows
  sub-linearly.** Over **7.92 h** (2799 frames) `n_eff` rose 18.0 → **28.5** (rate 8.3 → 3.6 h⁻¹),
  so the paper's "~7.5 h for `n_eff = 60`" is optimistic by >2× and ~25 h — multiple days — is
  needed. `median du` ρ = **+0.663** (p_eff 0.0019; detrended +0.722, p 6e−15) passes the
  Bonferroni threshold at `n_eff`; no first-difference statistic survives (best p_eff 0.25).
- **R-73 — the zenith corridor is a real selection but tracks worse**, and a lower-envelope (p10 /
  min) reference is *more* inverted and cuts `n_eff` from 28.5 to ~16. The "gap-shoot-through"
  mechanism holds in only 10.5 % of divergent bins.
- **R-74 — a spherical rotation fit does not beat the shipped geometry** out of sample.
- **R-75 — and it cannot, structurally**: the epipolar residual is blind to yaw and horizontal
  scale, which is what the static field is made of.
- **R-76 — the site coordinates cannot be recovered from the Sun.** The azimuth curve fits to
  0.55° but a ±20 px principal-point shift moves it by 3.5°/5.4° with a better fit; the elevation
  route is unusable (the required cubic coefficient varies by 0.15 across the field).

**The paper has been revised (2026-10-19) and rebuilt at 20 pages.** §11 now labels the 7.5 h
figure as a naive scaling and reports the measured 28.5; §15 carries R-72–R-76 and a "what the
extension settles" paragraph; §8.1 and Table 9 now give the level/static/temporal/scatter decomposition (W32);
the abstract, §14.1 and the conclusion state the decisive *level* inversion and the ~25 h
(multiple days) requirement. Two smaller corrections remain open and are
recorded here: the "27 bins of 300 s" figure (the current artefact scores 24 after the
provenance-corrected binning), and Figure 3, which spans the 5 h configured window while the scored
anomaly series was the 2.22 h of raw matches.

### 7.1 W33 (2026-10-19) — the synthetic-calibration test

**The static `u`-gradient is what a 0.838 % relative horizontal scale produces**, inside the
1.7 % focal uncertainty. Removing it by that scale flattens the height field (**714 → 17 m**
edge-to-edge) and moves the scalar level by **−13 m** out of fold (**−10 m** in the
full-session profile), but leaves the level inversion at
**ρ = +0.673** (baseline +0.663) with no dynamics; the anti-correction (doubling the gradient)
*weakens* it to 0.642. The correction is stable out of fold (five folds, k IQR 2.4 % of k*; two
half-splits give +0.606 and +0.715) and was validated on 140 re-rectified frames (static slope
0.007407 → 0.000228 px/px; level ρ +0.008). This closes the "fix the static field first" lever:
the gradient is a static β term, the failure is the temporal α term. See
`experiments/w33/W33_RESULT.md` (R-78).

---

## 8. Rules that govern the work

They are stated in [`docs/plan/guardrails.md`](docs/plan/guardrails.md) — read them, they are short
and every one has been violated once. The ones that bite:

- **G1** ground truth never participates in producing an estimate; the ceilometer is used only
  afterwards, to compare.
- **G2** pre-register: metric, period, config and failure condition in writing **before** the run.
  `experiments/*/PREREGISTRATION.md` are the record.
- **G3** no tuning on the data used to report. Tune on one period, report on another.
- **G4** baselines first, and they must be beaten.
- **G7** state the observation that would refute each claim.
- **G10** negative and null results are results; keep them.
- **G11** nothing is claimed without a run manifest.

Two conventions you will see everywhere and should keep:

- **Provenance assertions** (`src/clouds/validation/provenance.py`): `assert_bin_reference`,
  `assert_disjoint_with_embargo`, `autocorrelation_report`. They check **where a value came from**,
  not what it is worth. Nine harness defects in this project all shared that mechanism.
- **Every result is pre-registered, run, and written up as `PREREGISTRATION.md` + script + JSON +
  `RESULT.md` + figure.** Do not add a result that skips a step.

---

## 9. Decisions and contradictions you inherit

### 9.1 The baseline is committed (it was dirty at handover)

At handover the tree held 10 modified and 44 untracked paths — the W11–W30 rounds, the review
responses and the paper amendments, nothing committed since `b59d948`. They are now locked in three
commits: `5477d74` (the W11–W30 empirical chain plus figures), `a234858` (results index, negative
results, review responses, this handover), `7ff760c` (the paper's W11–W27 amendments), then the
completed-window and W31 rounds and the 2026-10-19 paper revision. `git status` is clean; start the
next round from there.

Two things to keep together if history is ever re-shaped: **`experiments/w27`** (R-71, the strongest
result, on which paper §7 and §15 depend) was omitted from an earlier draft of the commit plan, and
the 22 `docs/report/w*.png` figures belong with the experiment directories that produce them,
because every R-row's artefact link points at one.

### 9.2 Site-coordinate provenance is contradictory

`experiments/w1/sun_reference.py:38` hardcodes `SITE_LAT, SITE_LON = 55.70, 36.80` with a comment
that the ephemeris was *validated against* them. Three documents state that **no site coordinates
exist** for the session (`docs/results/README.md:105`,
`docs/plan/temporal-alignment.md:168,256-258`, `docs/plan/research-workplan.md:681`). No code fits
them, and **W31 shows the imagery cannot settle it**: a prior-free solar fit returns (56.32 N,
35.20 E) at 0.55° rms, but a ±20 px principal-point shift moves that by 3.5°/5.4° with a *better*
fit, and the elevation route is unusable because the cubic coefficient the shipped model needs
varies by 0.15 across the field. The hardcoded pair is **neither confirmed nor refuted**; the
answer is set by the principal point, not by the site. It is a one-line question to the instrument
owner and it gates ERA5, the Dolgoprudny sounding and any independent wind check. A ready-to-send
query, with the W31 numbers and the branch for each possible answer, is in
[`docs/review/instrument-owner-query.md`](docs/review/instrument-owner-query.md).

### 9.3 The 8 h dump is complete

The pre-registered 08:00–16:00 UTC dump was completed on a free GPU: **2799 frames,
08:00:00–15:59:53 UTC = 7.92 h**, 32.6 M matches, sidecar `partial: false`. The 79-frame difference
from 2878 is pairs dropped for a missing or unreadable `devID2` (logged as `skip` events), not
missing hours. `experiments/w28` and `w29` were re-run against it.

The lesson to carry: an earlier 4.42 h partial window gave `n_eff = 16.1` and a *below-the-floor*
verdict, and the completed run superseded it (`n_eff = 28.5`, inversion confirmed). **Do not close a
longer pre-registered window on a shorter run's result.**

### 9.4 The GPU is shared

A RoMa run at 640×640 costs ~0.75–1.0 s/pair on the 3090 and needs ~1–2 GiB free. When a co-tenant
holds 14 GiB, model loading itself fails (`cuDevicePrimaryCtxRetain` OOM). The dump script retries
transient per-frame OOM and checkpoints every 400 frames. **CPU is not a fallback**: 52.7 s/pair,
i.e. ~19.5 h for 1300 frames.

### 9.5 The default config does not reproduce the published analysis

`configs/default.yaml` ships `certainty_threshold: 0.05`, a hard filter that retains 19.8 % of
interior matches against 89.8 % of edge matches — the opposite of its annotation. The anomaly
analyses rest on dumps made with `certainty_threshold: 0.0`. This is recorded as a defect of the
delivered artefact in paper §4; do not "fix" it without re-running the affected numbers.

---

## 10. First day: what to do next

1. **Read** `docs/results/README.md` (the index), `paper/main.pdf` §1–§7, and
   `docs/plan/guardrails.md`. Do not start by reading the code.
2. **Read the revised paper's §11 and §15** — they now carry the measured `n_eff` growth
   (18.0 → 28.5), the decisive level inversion and R-72–R-76.
3. **Resolve the coordinates** (§9.2) — one question to the instrument owner; the imagery cannot
   settle it (W31), and it unblocks the only external check on motion and layer identity.
4. **Two small paper corrections remain** (§7): the "27 bins" figure and Figure 3's 5 h span
   against the scored series.
5. **Do not** re-run the matcher comparison, the calibration sweeps or the correction search
   without their pre-registered metrics — those are settled, and re-opening them without a new
   criterion is how the earlier inflated numbers happened.
6. **The one structural lever left** is a footprint-matched reference (scanning lidar or radar).
   No analysis on this dataset substitutes for it; the 200:1 footprint ratio is why a level
   comparison between a 10 m column and a 2 km disc is hard to interpret at all.

---

## 11. If you remember only one thing

The project's value is not the estimator — it does not work on this data. The value is that the
**instrument's capability is proven by construction**, the **failure is measured rather than
asserted**, every mechanism that was ruled out was ruled out **before** the measurement that ruled
it out, and every number carries the manifest that produced it. Keep that discipline and the
project stays useful even while the retrieval fails.
