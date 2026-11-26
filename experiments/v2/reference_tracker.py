# PURPOSE: Recompute the two gates on the reference's LAYER TRACKS. C: transitions above
#          500 m within 60 s are counted inside one track (a cloud base moving) and at track
#          boundaries (a layer change) separately, because smoothing by value cannot tell them
#          apart. B (M12): the disparity-reference association is re-measured after removing
#          the within-day trend from both series (rolling median, one-hour window), with a
#          within-day permutation null on the residuals.
# INPUTS: ~/clouds_data/Звенигород/scilometer/Zve_Sci_*.txt through cbh.sources.ceilometer;
#         ~/.cache/cbh/multiday/dumps/<day>_<matcher>.npz (16 dumps, eight days).
# OUTPUTS: experiments/v2/reference_tracking.json (deterministic, seed 20261124).
# KEYWORDS: layers, tracking, detrended_null, M12, gate C
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments" / "v2" / "reference_tracking.json"
DUMPS = Path.home() / ".cache" / "cbh" / "multiday" / "dumps"
SCILO = Path("/home/iustimov/clouds_data/Звенигород/scilometer")
DAYS = ["2025-05-15", "2025-05-18", "2025-05-21", "2025-05-24",
        "2025-05-28", "2025-05-31", "2025-06-03", "2025-06-06"]
MATCHERS = ("roma", "kornia_loftr")
F_PX, B_M, ZENITH, MSK_S = 654.0, 45.0, 1.36, 3 * 3600.0

sys.path.insert(0, str(REPO / "src"))
from cbh.conventions import CROP_PX, R_MASK_PX as R_MASK  # noqa: E402  (the mask and the crop, one owner)

CROP_CENTRE = CROP_PX / 2.0     # the crop's own centre, in crop pixels of the multiday dumps
SEED = 20261124
DETREND_WINDOW = 21        # frames at the 180 s cadence: one hour, centred
N_PERM = 2000
JUMP_M, JUMP_DT_S = 500.0, 60.0


def load_day(date):
    from cbh.sources.ceilometer import parse_ceilometer_log
    p = SCILO / ("Zve_Sci_" + date.replace("-", "")[2:] + ".txt")
    return sorted(parse_ceilometer_log(p), key=lambda s: s.time)


def tracked_day(samples):
    """Working gate: physical (v_max * dt). The adaptive gate is computed as diagnostics
    only and never drives the tracker."""
    from cbh.reference.layers import jump_gate_for, physical_gate, track_day
    physical = physical_gate()
    adaptive = jump_gate_for(samples)
    slots, events = track_day(samples, physical)
    return physical, adaptive, slots, events


def tracked_series(samples):
    """The tracked first-layer series: (times, heights, track ids)."""
    gate, _adaptive, slots, _ = tracked_day(samples)
    times = np.array([s["t"] for s in slots])
    h = np.array([np.nan if s["h1"] is None else s["h1"] for s in slots], float)
    tr = np.array([-1 if s["track"] is None else s["track"] for s in slots])
    return times, h, tr


def transitions_within_tracks(slots):
    """C on the tracked series: |dH| between consecutive slots of the SAME track."""
    within = []
    for i in range(len(slots) - 1):
        a, b = slots[i], slots[i + 1]
        if a["h1"] is None or b["h1"] is None or a["track"] is None or b["track"] is None:
            continue
        if a["track"] != b["track"]:
            continue
        within.append({"dh": abs(b["h1"] - a["h1"]), "dt": b["t"] - a["t"]})
    return within


def boundary_transitions(slots):
    out = []
    for i in range(len(slots) - 1):
        a, b = slots[i], slots[i + 1]
        if a["h1"] is None or b["h1"] is None or a["track"] is None or b["track"] is None:
            continue
        if a["track"] != b["track"]:
            out.append({"dh": abs(b["h1"] - a["h1"]), "dt": b["t"] - a["t"]})
    return out


def rolling_median(x, window):
    n = len(x)
    half = window // 2
    out = np.full(n, np.nan)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        seg = x[lo:hi]
        seg = seg[np.isfinite(seg)]
        if len(seg) >= max(3, window // 3):
            out[i] = float(np.median(seg))
    return out


def rho(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 10:
        return float("nan")
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / den) if den else float("nan")


def dump_frames(path):
    with np.load(path, allow_pickle=True) as d:
        key = "kp1" if "kp1" in d.files else "uv"
        stamps = [str(s) for s in d["stamps"]]
        a_list, b_list = list(d[key]), list(d["kp2"])
    out = []
    for stamp, a, b in zip(stamps, a_list, b_list):
        a = np.asarray(a, float).reshape(-1, 2)
        b = np.asarray(b, float).reshape(-1, 2)
        if len(a) == 0 or len(a) != len(b):
            continue
        r = np.hypot(a[:, 0] - CROP_CENTRE, a[:, 1] - CROP_CENTRE)
        keep = r <= R_MASK
        if keep.sum() < 20:
            continue
        out.append({"stamp": stamp, "du": float(np.median((a[:, 0] - b[:, 0])[keep]))})
    return out


def height(du):
    return B_M / math.tan(max(abs(du) - ZENITH, 0.2) / F_PX)


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    report = {"seed": SEED, "detrend_window_frames": DETREND_WINDOW,
              "detrend_window_minutes": DETREND_WINDOW * 3, "c": {}, "b_detrended": {}}

    # ---- tracker over the eight days (and the whole 2025-05/06 span for the gate) ----
    per_day = {}
    total_switch = total_big = 0
    within_all, boundary_all = [], []
    series_by_day = {}
    for date in DAYS:
        samples = load_day(date)
        gate, adaptive, slots, events = tracked_day(samples)
        series_by_day[date] = tracked_series(samples)
        big = [e for e in events if abs(e.get("dh", 0.0)) > JUMP_M]
        within = transitions_within_tracks(slots)
        boundary = boundary_transitions(slots)
        within_all += within
        boundary_all += boundary
        per_day[date] = {"gate_m": gate["gate_m"], "gate_rule": gate["rule"],
                         "adaptive_gate_m_diagnostic": adaptive["gate_m"],
                         "gate_quantiles_drift": adaptive["quantiles_drift"],
                         "slots": len(slots), "tracks": len({s["track"] for s in slots if s["track"]}),
                         "switches": len(events), "switches_gt500m": len(big),
                         "within_track_pairs": len(within), "boundary_pairs": len(boundary)}
        total_switch += len(events); total_big += len(big)
    report["tracker"] = {"per_day": per_day, "switch_total": total_switch,
                         "switch_gt500m_total": total_big,
                         "audit_reference": "554 promotions over 2025 (audit section 4); "
                                            "R-55: 44 switches in 5 h on 2025-05-23"}
    c_within = [p for p in within_all if p["dh"] > JUMP_M and p["dt"] <= JUMP_DT_S]
    c_bound = [p for p in boundary_all if p["dh"] > JUMP_M and p["dt"] <= JUMP_DT_S]
    report["c"] = {"within_track_pairs": len(within_all), "boundary_pairs": len(boundary_all),
                   "within_track_gt500m_within_60s": len(c_within),
                   "boundary_gt500m_within_60s": len(c_bound),
                   "previous_smoothed_count": 3725,
                   "verdict": "pass" if len(c_within) == 0 else "fail",
                   "why": ("no first-layer movement above 500 m in a minute inside a track; the "
                           "large steps are all track boundaries" if not c_within else
                           "tracks still contain movements above 500 m in a minute")}

    # ---- B detrended: du and H_ref, rolling-median detrend, residual correlation ----
    for matcher in MATCHERS:
        rows = []
        for date in DAYS:
            path = DUMPS / f"{date}_{matcher}.npz"
            if not path.is_file() or date not in series_by_day:
                continue
            times, href, _ = series_by_day[date]
            for f in dump_frames(path):
                t = dt.datetime.strptime(f["stamp"], "img-%Y-%m-%dT%H-%M-%S").timestamp() + MSK_S
                if not (times[0] <= t <= times[-1]):
                    continue
                h = float(np.interp(t, times, href))
                if not np.isfinite(h):
                    continue
                rows.append({"day": date, "du": f["du"], "h_ref": h})
        if not rows:
            report["b_detrended"][matcher] = {"verdict": "inconclusive", "why": "no slots"}
            continue
        du = np.array([r["du"] for r in rows])
        ref = np.array([r["h_ref"] for r in rows])
        days_arr = np.array([r["day"] for r in rows])
        du_res = du - rolling_median(du, DETREND_WINDOW)
        ref_res = ref - rolling_median(ref, DETREND_WINDOW)
        real = rho(du_res, ref_res)
        rng = np.random.default_rng(SEED)
        # order the residuals by time within each day, as the nulls are built on sequences
        order = np.lexsort((np.arange(len(rows)), days_arr))
        du_o, ref_o, days_o = du_res[order], ref_res[order], days_arr[order]
        idx_by_day = {d: np.where(days_o == d)[0] for d in DAYS}

        def acf_lag(x):
            """Lag where the autocorrelation of the residual drops below 1/e."""
            x = x - x.mean()
            den = float((x ** 2).sum())
            if den <= 0:
                return 1
            for L in range(1, min(len(x) // 2, 200)):
                r = float((x[:-L] * x[L:]).sum()) / den
                if r < math.exp(-1.0):
                    return L
            return min(len(x) // 2, 200)

        lags = [acf_lag(ref_o[idx_by_day[d]]) for d in DAYS if len(idx_by_day[d]) > 10]
        block = int(max(1, round(float(np.median(lags))))) if lags else 1
        # simple permutation null (the one that was used before)
        null_simple = []
        for _ in range(N_PERM):
            shuffled = ref_o.copy()
            for d in DAYS:
                ix = idx_by_day[d]
                if len(ix) > 2:
                    shuffled[ix] = rng.permutation(ref_o[ix])
            null_simple.append(rho(du_o, shuffled))
        # block permutation: block order shuffled, so within-block autocorrelation survives
        null_block = []
        for _ in range(N_PERM):
            shuffled = ref_o.copy()
            for d in DAYS:
                ix = idx_by_day[d]
                if len(ix) <= block:
                    continue
                blocks = [ref_o[ix[i:i + block]] for i in range(0, len(ix), block)]
                perm = rng.permutation(len(blocks))
                cat = np.concatenate([blocks[p] for p in perm])[: len(ix)]
                shuffled[ix] = cat
            null_block.append(rho(du_o, shuffled))
        # phase randomization: same power spectrum, random phases
        null_phase = []
        for _ in range(N_PERM):
            shuffled = ref_o.copy()
            for d in DAYS:
                ix = idx_by_day[d]
                if len(ix) < 8:
                    continue
                seg = ref_o[ix] - ref_o[ix].mean()
                spec = np.fft.rfft(seg)
                ph = rng.uniform(0, 2 * np.pi, len(spec))
                ph[0] = 0.0
                if len(seg) % 2 == 0:
                    ph[-1] = 0.0
                sur = np.fft.irfft(np.abs(spec) * np.exp(1j * ph), n=len(seg))
                shuffled[ix] = sur
            null_phase.append(rho(du_o, shuffled))
        p_simple = float(np.percentile(np.abs(null_simple), 95))
        p_block = float(np.percentile(np.abs(null_block), 95))
        p_phase = float(np.percentile(np.abs(null_phase), 95))
        p95 = max(p_block, p_phase)
        ratio = abs(real) / p95 if p95 else float("nan")
        ratio_simple = abs(real) / p_simple if p_simple else float("nan")
        report.setdefault("b_nulls", {})[matcher] = {
            "acf_lag_frames": lags, "block_frames": block,
            "block_minutes": round(block * 3.0, 1),
            "null_simple_p95": p_simple, "null_block_p95": p_block,
            "null_phase_p95": p_phase,
            "block_over_simple_p95": (p_block / p_simple) if p_simple else None,
            "ratio_simple": ratio_simple, "ratio_block_phase": ratio,
            "simple_underestimates_by": (p_block / p_simple) if p_simple else None}
        report["b_detrended"][matcher] = {
            "slots": len(rows), "rho_detrended": real,
            "rho_raw_for_reference": rho(du, ref),
            "null_mean": float(np.mean(null_block)), "null_p95_abs": p95,
            "permutations": N_PERM, "ratio_to_p95": ratio, "threshold": 2.0,
            "verdict": "pass" if ratio >= 2.0 else "fail",
            "why": ("residual association exceeds the within-day permutation null by >= 2x"
                    if ratio >= 2.0 else
                    "residual association does not exceed the within-day null by 2x")}
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print("switches", total_switch, ">500m", total_big)
    print("C within-track>500m/60s:", len(c_within), "boundary:", len(c_bound),
          "->", report["c"]["verdict"])
    for m in MATCHERS:
        b = report["b_detrended"][m]
        print(f"B[{m}] rho_detr={b.get('rho_detrended')} p95={b.get('null_p95_abs')} "
              f"ratio={b.get('ratio_to_p95')} -> {b['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
