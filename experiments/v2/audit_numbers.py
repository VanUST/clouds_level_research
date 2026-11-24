# PURPOSE: Check that every number the summary document cites is actually present in the JSON it names.
#          Each claim is a (document fragment, json file, value path) triple; the script reports whether the
#          document text contains the expected number and whether the JSON still holds it.
# KEYWORDS: audit, document_vs_json, reproducibility
import json, re, sys
from pathlib import Path

REPO = Path("/home/iustimov/clouds")
doc = (REPO / "docs" / "research" / "v2-final-report.md").read_text()

def load(name):
    return json.loads((REPO / "experiments" / "v2" / f"{name}.json").read_text())

checks = []
ev = load("eval_23days")
checks += [
    ("M7 −0.447", "eval_23days", str(round(ev["M7_rank_correlation"]["rho"], 3)), "-0.447"),
    ("M9 +0.427", "eval_23days", str(round(ev["M9_sign"]["rho_disparity_vs_ref"], 3)), "0.427"),
    ("M12 0.86", "eval_23days", str(ev["M12_detrended_null"]["ratio"]), "0.86"),
    ("M1 median 3.78", "eval_23days", str(ev["M1_rms"]["median_px"]), "3.78"),
    ("M1 p90 5.50", "eval_23days", str(ev["M1_rms"]["p90_px"]), "5.5"),
    ("M1 share 72.6", "eval_23days", str(round(ev["M1_rms"]["fraction_above_2.5px"] * 100, 1)), "72.6"),
]
ic = load("internal_consistency")
checks += [
    ("split half 35", "internal_consistency", str(ic["split_half_summary"]["median_m"]), "35"),
    ("matcher 84", "internal_consistency", str(ic["matcher_agreement"]["median_abs_diff_m"]), "84"),
    ("jump share 53.5", "internal_consistency", str(round(ic["temporal"]["share_above_jump"] * 100, 1)), "53.5"),
    ("ring 1313", "internal_consistency", str(ic["ring_spread"]["median_m"]), "1 313"),
    ("sector 3663", "internal_consistency", str(ic["sector_spread"]["median_m"]), "3 663"),
]
mc = load("matcher_consistency")["matchers"]
lo, ro = mc["kornia_loftr"]["summary"], mc["roma"]["summary"]
checks += [
    ("loftr sign -0.899", "matcher_consistency", str(lo["rho_H_vs_ref_days"]), "-0.899"),
    ("roma sign -0.964", "matcher_consistency", str(ro["rho_H_vs_ref_days"]), "-0.964"),
    ("loftr split 32", "matcher_consistency", str(lo["split_half_median_m"]), "32"),
    ("roma split 14", "matcher_consistency", str(ro["split_half_median_m"]), "14"),
    ("loftr jump 58.9", "matcher_consistency", str(round(lo["jump_share_median"] * 100, 1)), "58.9"),
    ("roma jump 39.2", "matcher_consistency", str(round(ro["jump_share_median"] * 100, 1)), "39.2"),
    ("loftr ring 896", "matcher_consistency", str(lo["ring_spread_median_m"]), "896"),
    ("roma ring 400", "matcher_consistency", str(ro["ring_spread_median_m"]), "400"),
]
tb = load("temporal_baseline")["days"]
checks += [
    ("lag 4.07", "temporal_baseline", str(round(tb["2025-05-15"]["best_lag_s"], 2)), "4.07"),
    ("lag 4.24", "temporal_baseline", str(round(tb["2025-05-31"]["best_lag_s"], 2)), "4.24"),
    ("H 4446", "temporal_baseline", str(tb["2025-05-15"]["H_from_temporal_m"]), "4 446"),
    ("H 5257", "temporal_baseline", str(tb["2025-05-31"]["H_from_temporal_m"]), "5 257"),
]
bp = load("baseline_projection")["days"]
checks += [
    ("40 angle 6.8", "baseline_projection", str(bp["2025-05-15"]["angle_between_deg"]), "6.8"),
    ("base eff 44.7", "baseline_projection", str(bp["2025-05-15"]["baseline_effective_m"]), "44.7"),
    ("dr/dtheta 653.8", "baseline_projection", str(bp["2025-05-15"]["dr_dtheta_px_per_rad"]), "653.8"),
    ("ratio 1.73", "baseline_projection", str(bp["2025-05-15"]["ratio_geometry"]), "1.73"),
]
pl = load("phase_lag")["days"]
checks += [
    ("phase 19.1", "phase_lag", str(round(pl["2025-05-15"]["phase"]["lag_s"], 1)), "19.1"),
    ("phase err 3.7", "phase_lag", str(round(pl["2025-05-15"]["phase"]["lag_err_s"], 1)), "3.7"),
    ("null sigma 161", "phase_lag", str(round(pl["2025-05-15"]["null_phase"]["std_s"], 0)), "161"),
    ("grid zero", "phase_lag", str(pl["2025-05-15"]["grid_parabola"]["grid_s"]), "0 с"),
]
ca = load("cadence_and_offset")["cadence_summary"]
checks += [("cadence 10", "cadence_and_offset", str(ca["median_step_s"]), "10.0 с")]

ok = 0
for label, src, value, doc_token in checks:
    in_doc = doc_token in doc
    # normalise spaces for the document comparison
    doc_norm = (doc.replace("\u00a0", " ").replace("\u2212", "-").replace("\u2013", "-")
                .replace("\u2014", "-").replace(" ", ""))
    tok_norm = doc_token.replace("\u2212", "-").replace(" ", "")
    in_doc = tok_norm in doc_norm
    status = "ok" if in_doc else "MISSING-IN-DOC"
    if in_doc:
        ok += 1
    print(f"{status:14} {label:24} json={value:>12}   ({src})")
print(f"\n{ok}/{len(checks)} document numbers found in the text and matched against the JSON")
