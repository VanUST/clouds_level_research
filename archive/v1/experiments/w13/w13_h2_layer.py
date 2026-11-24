# PURPOSE: Test whether the DOL-2 reference's reported base changes layer IDENTITY across the
#          low -> high regime transition — the "reference switched layers" alternative to "the
#          stereo estimator inverts".
#
#          THIS IS THE POPULATION HALF OF WORKPLAN R6, not a new avenue. H2 is already in the
#          record: research-workplan.md:434 (R6, "present in 29 % of H1-valid samples"),
#          measured and plotted by experiments/report/ceilometer_layers.py, and H1's own layer
#          switching is recorded at research-workplan.md:804. R6 is gated on R5; this part is
#          not, because it builds no stereo estimate at all (G1-safe: the reference only).
#
#          THE DISCRIMINATOR, pre-committed in experiments/w13/PREREGISTRATION.md:
#            low-regime H2 (n = 185) is the UPPER layer detected while the base was low;
#            high-regime H1 (n = 492) is the base reported once the regime is high.
#            If the high-regime H1 median falls inside the low-regime H2 IQR, the reported
#            base may be the layer previously reported as second (a layering change); if it
#            lies above the low-regime H2 p90, the base genuinely rose.
#
#          The population is recorded as a FACT (29 % of H1-valid slots in the window; 50 % low
#          / 11 % high), not used as a blind gate, because it was already computed to answer a
#          direct question before this file was written.
# INPUTS: the DOL-2 log for 2025-05-23.
# OUTPUTS: experiments/w13/w13_h2_layer.json, docs/report/w13_h2_layer.png.
# KEYWORDS: dol2, h2, second layer, layer switching, reference ambiguity, R6, population,
#           provenance, G1
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from clouds.sources import ceilometer as C                                     # noqa: E402

LOG = "/home/iustimov/clouds_data/Звенигород/scilometer/Zve_Sci_250523.txt"
OUT_JSON = os.path.join(HERE, "w13_h2_layer.json")
FIG = os.path.join(REPO, "docs", "report", "w13_h2_layer.png")
REGIME_LOW_MAX, REGIME_HIGH_MIN = 2750.0, 3500.0
TRANSLATE = "R6 population half; reference-only, builds no stereo estimate (G1)"


# PURPOSE: Load the four-field slots that have a valid H1, keeping H2 when present.
# INPUTS: log path; window times (MSK).
# OUTPUTS: time-ordered list of dicts {t, h1, h2, q}, sorted by time.
# KEYWORDS: dol2, load, h1, h2, window
def load_slots(path, lo=dt.time(12, 0), hi=dt.time(17, 0), day=dt.date(2025, 5, 23)):
    slots = []
    for s in C.parse_ceilometer_log(path, quality_min=0):
        if s.time.date() != day or not (lo <= s.time.time() <= hi) or s.h1 is None:
            continue
        slots.append({"t": s.time, "h1": float(s.h1),
                      "h2": float(s.h2) if s.h2 is not None else None, "q": s.quality})
    return sorted(slots, key=lambda x: x["t"])


def main():
    slots = load_slots(LOG)
    h1 = np.array([s["h1"] for s in slots])
    h2 = np.array([np.nan if s["h2"] is None else s["h2"] for s in slots])
    print(f"window slots with valid H1: {len(slots)}")
    print(f"H2 present: {int(np.isfinite(h2).sum())} ({100*np.isfinite(h2).mean():.0f} %)")

    low = h1 < REGIME_LOW_MAX
    high = h1 > REGIME_HIGH_MIN
    mid = ~low & ~high
    pop = {"low": [int(low.sum()), int(np.isfinite(h2[low]).sum())],
           "mid": [int(mid.sum()), int(np.isfinite(h2[mid]).sum())],
           "high": [int(high.sum()), int(np.isfinite(h2[high]).sum())]}
    print("population by regime (n_slots, n_H2):", pop)

    low_h2 = h2[low & np.isfinite(h2)]
    high_h1 = h1[high]
    if len(low_h2) < 10 or len(high_h1) < 10:
        raise SystemExit("insufficient low-regime H2 or high-regime H1 for the discriminator")

    q = lambda x: {k: float(v) for k, v in zip(
        ("p10", "p25", "median", "p75", "p90"),
        np.percentile(x, [10, 25, 50, 75, 90]))}
    L2, H1 = q(low_h2), q(high_h1)
    print(f"\nlow-regime H2  (n {len(low_h2)}): {L2}")
    print(f"high-regime H1 (n {len(high_h1)}): {H1}")

    # pre-committed rule
    inside_iqr = L2["p25"] <= H1["median"] <= L2["p75"]
    above_p90 = H1["median"] > L2["p90"]
    if inside_iqr:
        verdict = ("LAYER-SWITCH CANDIDATE — the high-regime reported base lies inside the "
                   "low-regime upper-layer IQR, so the 'rise' may be the reference re-locking "
                   "onto the layer previously reported as H2")
    elif above_p90:
        verdict = ("GENUINE RISE — the high-regime reported base lies above the low-regime "
                   "upper-layer p90, so the base rose above the layer previously reported as H2")
    else:
        verdict = "INCONCLUSIVE — the high-regime base falls outside both pre-committed bands"
    overlap = float(np.mean((high_h1 >= L2["p10"]) & (high_h1 <= L2["p90"])))
    print(f"\noverlap of high-regime H1 within low-regime H2 [p10, p90]: {100*overlap:.1f} %")
    print(f"VERDICT: {verdict}")

    # track continuity: last low-regime H2 before the transition vs first high-regime H1 after
    order = np.arange(len(slots))
    low_idx = order[low]; high_idx = order[high]
    last_low = int(low_idx.max()); first_high = int(high_idx.min())
    h2_with = [i for i in low_idx if np.isfinite(h2[i])]
    cont = {"low_precedes_high": bool(last_low < first_high)}
    if h2_with:
        i_low = int(max(h2_with))
        nxt = [i for i in high_idx if i > i_low]
        if nxt:
            jump = float(h1[int(min(nxt))] - h2[i_low])
            cont.update({"last_low_h2_m": float(h2[i_low]), "h2_time": slots[i_low]["t"].isoformat(),
                         "first_high_h1_m": float(h1[int(min(nxt))]),
                         "jump_m": jump, "continuous": bool(abs(jump) < 250.0)})
    print(f"track: low precedes high: {cont.get('low_precedes_high')}; "
          f"last low H2 {cont.get('last_low_h2_m', float('nan')):.0f} m -> "
          f"first high H1 {cont.get('first_high_h1_m', float('nan')):.0f} m, "
          f"jump {cont.get('jump_m', float('nan')):+.0f} m, "
          f"continuous: {cont.get('continuous')}")

    out = {
        "git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip(),
        "role": TRANSLATE, "n_slots": len(slots),
        "h2_present_total": int(np.isfinite(h2).sum()),
        "population_by_regime": pop,
        "low_regime_h2": L2, "high_regime_h1": H1,
        "overlap_frac_highH1_in_lowH2_p10_p90": overlap,
        "verdict": verdict, "track_continuity": cont,
        "recording_note": ("H2 is already recorded (workplan R6, 29 %; measured by "
                           "ceilometer_layers.py); this is the population half of R6, and its "
                           "R5 dependency is not needed because no stereo estimate is built"),
    }
    json.dump(out, open(OUT_JSON, "w"), indent=1)

    # --- figure -------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    t = [s["t"] for s in slots]
    a1.plot(t, h1, ".", ms=2, color="#1f6feb", label="H1 (reported base)")
    a1.plot(t, h2, ".", ms=3, color="#c1440e", label="H2 (second layer)")
    a1.axhline(REGIME_LOW_MAX, color="k", ls=":", lw=1)
    a1.axhline(REGIME_HIGH_MIN, color="k", ls=":", lw=1)
    a1.set_ylabel("height (m)"); a1.set_title("DOL-2 layers, 12:00-17:00 MSK", fontsize=9)
    a1.legend(fontsize=8); a1.tick_params(axis="x", rotation=45)
    a2.hist(low_h2, bins=25, alpha=0.75, color="#c1440e", label=f"low-regime H2 (n={len(low_h2)})")
    a2.hist(high_h1, bins=25, alpha=0.55, color="#1f6feb", label=f"high-regime H1 (n={len(high_h1)})")
    a2.axvline(L2["median"], color="#c1440e", ls="--", lw=1)
    a2.axvline(H1["median"], color="#1f6feb", ls="--", lw=1)
    a2.set_xlabel("height (m)"); a2.set_ylabel("slots")
    a2.set_title("Pre-registered comparison", fontsize=9); a2.legend(fontsize=8)
    fig.suptitle("W13-B — does the reference change layer identity across the transition?",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {OUT_JSON} and {FIG}")


if __name__ == "__main__":
    main()
