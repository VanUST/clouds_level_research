# W16-A result — the slant-path gate fails: the radial spread growth is not regime-specific

Pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md). The gate was run on existing data
(W15 geometry cache + match dump); no renderer was built.

## The measured radial profiles

Median per-frame span of the edge stratum, by image radius (crop centre 320, 320), px:

| stratum / basis | r bin | low regime | high regime |
|---|---|---|---|
| `mag2` raw | 0–113 … 278–453 | 3.4, 4.0, 5.1, 6.2, **21.2** | 2.3, 3.1, 4.4, 6.1, **22.8** |
| `mag2` static-subtracted | 0–113 … 278–453 | 3.2, 4.6, 5.8, 6.8, **19.9** | 2.1, 3.4, 5.8, 7.7, **19.9** |
| `ap2` raw | 0–113 … 278–453 | 3.4, 4.7, 5.6, 6.8, **28.0** | 2.4, 4.2, 5.3, 6.3, **30.7** |
| `ap2` static-subtracted | 0–113 … 278–453 | 3.4, 5.1, 6.1, 7.5, **25.2** | 2.3, 4.5, 6.5, 8.8, **26.5** |

The outermost radial bin carries a span **4–10× larger** than the inner bins, and it does so in
**both regimes**; the static-field subtraction removes only a small part of it.

## The gate verdict

| stratum | `R_out/in` low | `R_out/in` high | residual high | pre-registered rule | verdict |
|---|---|---|---|---|---|
| `mag2` | **6.27** | 10.02 | 9.61 | high ≥ 1.5 **and** low ≤ 1.2 **and** residual high ≥ 1.3 | **FAIL** |
| `ap2` | **8.19** | 12.72 | 11.38 | as above | **FAIL** |

**GATE: FAIL.** The high/low ordering is in the predicted direction (10.0 > 6.3, 12.7 > 8.2), but
the low regime grows almost as much, so the specific corollary — *the high regime grows with
radius while the low regime does not* — is falsified. The pre-registered rule therefore closes
the slant-path mechanism, and **Part B2 (the τ/cos θ volumetric renderer) is not built.**

## What the radial growth actually is

Because it is present in both regimes and survives static subtraction, it is not an extinction
signature; it is a **regime-independent outer-field effect**. The most economical explanations
are geometric (the cubic distortion and the aperture/defocus at large zenith angle, plus the
falling match count at the rim), and the paper's own §3.3 already flags the crop corner as the
place where the paraxial approximation is worst (11.7 %). It is not the +16.6 % u-scale term,
which is a *linear-in-u* calibration error and is largely removed by the static control.

This is a separate, regime-independent observation and is recorded as such rather than folded
into the mechanism.

## The matcher-flag read (zero cost, as promised)

Median RoMa certainty of the `ap2` stratum by radial bin:

| regime | 0–113 | 113–160 | 160–213 | 213–278 | 278–453 |
|---|---|---|---|---|---|
| low | 0.030 | 0.044 | 0.050 | 0.064 | **0.025** |
| high | **0.297** | 0.306 | 0.258 | 0.244 | **0.034** |

Two things follow:

1. The **wide outer-bin edges are flagged, not confidently wrong** — certainty collapses to
   0.025 / 0.034 in the outermost bin in both regimes. The large outer-field spread is a
   low-confidence population.
2. The **inner high-regime edges are high-certainty** (0.24–0.31) against the low regime's
   0.03–0.06. So the W15 edge stratum's regime difference is *not* a low-confidence artefact in
   the interior; the matcher is confident there in both regimes.

## Consequence

- **Slant-path extinction is closed on existing data**, by the pre-registered gate, at a cost of
  minutes.
- **Part B1 (re-score W8's α sweep against the corrected per-frame target)** is not gated by
  Part A and remains available; it requires a re-run of `w8_superposition.py` because its JSON
  retains only summary rows. It is now lower priority, because the corollary that motivated the
  transmission family did not survive.
- The `conf` read closes the reading that the wide edges are a *confident hallucination*: in the
  interior the high-regime edges are the *most* confident population, and the wide outer field
  is flagged low-confidence in both regimes.

## Artefacts

| item | file |
|---|---|
| pre-registration | [`PREREGISTRATION.md`](PREREGISTRATION.md) |
| gate | [`w16_slant_path.py`](w16_slant_path.py) · [`w16_slant_path.json`](w16_slant_path.json) |
| figure | `docs/report/w16_slant_path.png` |

Reproduce with `python experiments/w16/w16_slant_path.py` (minutes; uses the W15 cache).
