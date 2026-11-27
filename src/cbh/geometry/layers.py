# PURPOSE: The LAYER-ASSIGNMENT stage: give every match of a frame a LAYER NUMBER by assigning
#          it JOINTLY, and by the TWO-DIMENSIONAL residual, to one of the planes in the frame, with
#          an explicit outlier class; carry the number across frames; and refuse the lag between a
#          layer's height series and the reference series where the layer does not cross the
#          ceilometer's beam or where the observation is not stronger than a permutation null.
#
#          The question this stage has to separate: the measured disparity moves the wrong way
#          relative to the formula that turns it into a height (docs/research/argument-map.md §3-4),
#          and the instrument is excluded as the cause. That leaves the matcher (it pairs the wrong
#          pixels) and the reference (it reports another layer). A single disparity peak per frame
#          cannot separate them: it mixes the layers, and the number it returns is the mixture's.
#          So a match is assigned to a plane by the residual in BOTH components, du and dv, against
#          the forward model of a plane at height H (cbh.geometry.model); a match that fits no plane
#          inside GATE_PX is an OUTLIER, not a vote for the nearest plane. The layers are fitted
#          together - each match goes to the plane that explains it best, the planes are refitted on
#          their own matches, and the assignment is repeated - so the layers compete for the same
#          matches instead of each being read off a separate peak.
#
#          Layer numbers are TRACKS, not modes: the number follows the plane, so a frame in which
#          the other layer dominates does not swap the numbers (that swap is exactly the failure
#          that would make a lag meaningless). The tracking gate is the physical one of
#          cbh.reference.layers (a cloud base cannot move faster than V_MAX_M_S), reused rather
#          than restated.
#
#          The lag is refused, not forced, in two named cases: the layer has no matches inside the
#          beam's image neighbourhood (it does not cross the beam the reference measures), or the
#          best correlation over the lag range does not exceed the p95 of a permutation null of the
#          reference itself - the rule that in this project's history separated a real lag from a
#          foreign series (argument-map §3, "задержка по кривой", and the null stronger than the
#          observation).
# INPUTS: one frame's matches (u1, v1, du, dv, conf) in the dump frame, a CameraParams, the beam's
#         image neighbourhood; a per-frame layer solution; a layer's height series and the
#         reference's height series.
# OUTPUTS: predict_2d/residual_2d; fit_frame -> the planes of one frame with their match sets and
#          the outlier class; LayerTracker -> per-frame layer numbers; lag -> the lag with its
#          status and refusal reason.
# KEYWORDS: layers, joint_assignment, two_dimensional_residual, outlier_class, layer_number,
#           tracking, lag, refusal, beam
from __future__ import annotations

import numpy as np

from cbh.conventions import disparity
from cbh.geometry.fit import fit_height
from cbh.geometry.model import project_camera2, world_point
from cbh.reference.layers import FLOOR_M, V_MAX_M_S, physical_gate

GATE_PX = 3.0          # a match fits a plane if sqrt(du_res^2 + dv_res^2) <= GATE_PX. The frame
                       # residual of the real dumps is 3.78 px and 2.99 px of it survives every
                       # instrument correction (argument-map §4), so 3 px is that scale, not a
                       # thumb on the scale: a matcher that pairs the wrong pixels lands far outside.
N_LAYERS = 2           # how many planes a frame is allowed to carry
MIN_INLIERS = 25       # a plane with fewer own matches is a fluctuation, not a layer
ITERATIONS = 12        # joint assignment/refit rounds before the solution is declared stable
H_GRID = tuple(float(h) for h in np.geomspace(300.0, 20000.0, 24))   # the initial planes
MIN_SEPARATION_M = 400.0   # two initial planes closer than this are one plane
CONVERGED_M = 0.5      # a layer's height that moves less than this between rounds has converged
R_BEAM_PX = 120.0      # the ceilometer beam's image neighbourhood: the beam is vertical at the rig,
                       # so it lands near camera 2's principal point in the dump frame
BEAM_MIN_FRACTION = 0.5    # a layer crosses the beam if it has own matches there in this share of
                           # its frames
LAG_MAX_SLOTS = 8      # the lag search range, slots either side
MIN_OVERLAP_SLOTS = 4  # fewer common slots than this cannot carry a lag
N_PERM = 400           # permutations of the reference for the null
NULL_PCT = 95.0        # the null's percentile the observation must exceed
SEED = 20261126


def predict_2d(u, v, H, params, transform=None):
    """The forward model of a plane at height H, in both components: the disparity the plane
    predicts at these dump coordinates, du and dv, with the sign of cbh.conventions."""
    P = world_point(u, v, H, params, transform)
    p2 = project_camera2(P, params)
    return disparity(u, p2[:, 0]), disparity(v, p2[:, 1])


def residual_2d(u, v, du, dv, H, params, transform=None):
    """The TWO-DIMENSIONAL residual of the matches against that plane, and its length."""
    pu, pv = predict_2d(u, v, H, params, transform)
    r_u = np.asarray(du, float) - pu
    r_v = np.asarray(dv, float) - pv
    return r_u, r_v, np.hypot(r_u, r_v)


def _assign(u, v, du, dv, params, heights, gate_px, transform):
    """Every match to the plane that explains it best, or to the outlier class (label 0)."""
    norms = np.stack([residual_2d(u, v, du, dv, h, params, transform)[2] for h in heights], axis=1)
    best = np.argmin(norms, axis=1)
    label = np.where(norms[np.arange(len(best)), best] <= gate_px, best + 1, 0)
    return label, norms


def fit_frame(u, v, du, dv, conf, params, n_layers=N_LAYERS, gate_px=GATE_PX,
              min_inliers=MIN_INLIERS, iterations=ITERATIONS, transform=None,
              heights=None):
    """The planes of one frame, fitted JOINTLY: the initial planes come from the grid scored by the
    two-dimensional residual, then assignment and refit alternate until the heights stop moving."""
    u = np.asarray(u, float); v = np.asarray(v, float)
    du = np.asarray(du, float); dv = np.asarray(dv, float)
    conf = np.ones_like(du) if conf is None else np.asarray(conf, float)
    ok = np.isfinite(u) & np.isfinite(v) & np.isfinite(du) & np.isfinite(dv)
    out = {"gate_px": float(gate_px), "n_matches": int(ok.sum()), "n_layers": int(n_layers),
           "layers": [], "outliers": 0, "iterations": 0}
    if ok.sum() < 2 * min_inliers:
        out["status"] = "refused"
        out["reason"] = "only %d matches, two planes need %d" % (int(ok.sum()), 2 * min_inliers)
        return out
    u, v, du, dv, conf = u[ok], v[ok], du[ok], dv[ok], conf[ok]

    if heights is None:
        # JOINT initialisation: each new plane must explain matches the planes already chosen leave
        # over, so a second start cannot land on the same plane's tail instead of a second layer
        remaining = np.ones(len(u), bool)
        chosen = []
        while len(chosen) < n_layers:
            counts = np.array([np.sum((residual_2d(u, v, du, dv, h, params, transform)[2] <= gate_px)
                                      & remaining) for h in H_GRID], float)
            pick, best = None, -1.0
            for i in np.argsort(-counts):
                h = H_GRID[int(i)]
                if counts[i] <= best or any(abs(h - c) < MIN_SEPARATION_M for c in chosen):
                    continue
                pick, best = h, counts[i]
                break
            if pick is None:                      # the frame does not carry that many planes
                pick = float(chosen[-1] * 2.0) if chosen else H_GRID[-1]
            chosen.append(pick)
            remaining &= residual_2d(u, v, du, dv, pick, params, transform)[2] > gate_px
        heights = chosen
    heights = [float(h) for h in heights]

    label = np.zeros(len(u), int)
    for it in range(1, iterations + 1):
        label, _ = _assign(u, v, du, dv, params, heights, gate_px, transform)
        moved = 0.0
        new = []
        for k, h in enumerate(heights):
            m = label == (k + 1)
            if int(m.sum()) < min_inliers:
                new.append(h)
                continue
            fit = fit_height(u[m], v[m], du[m], conf[m], params, min_matches=min_inliers,
                             transform=transform)
            hh = float(fit["H_m"])
            moved = max(moved, abs(hh - h))
            new.append(hh)
        heights = new
        out["iterations"] = it
        if moved <= CONVERGED_M:
            break

    label, norms = _assign(u, v, du, dv, params, heights, gate_px, transform)
    for k, h in enumerate(heights):
        m = label == (k + 1)
        n = int(m.sum())
        if n == 0:
            out["layers"].append({"height_m": float(h), "matches": 0, "rms_px": None,
                                  "median_r_px": None})
            continue
        r_u, r_v, norm = residual_2d(u[m], v[m], du[m], dv[m], h, params, transform)
        out["layers"].append({
            "height_m": float(h), "matches": n,
            "share": round(float(n) / len(u), 4),
            "rms_px": round(float(np.sqrt(np.mean(norm ** 2))), 4),
            "median_r_px": float(np.median(norm)),
            "median_radius_px": round(float(np.median(np.hypot(u[m] - params.c2[0],
                                                               v[m] - params.c2[1]))), 1),
            # how many of the plane's own matches lie in the beam's image neighbourhood: this, not
            # the median radius, decides whether the reference can be measuring this plane at all
            "n_in_beam": int(np.sum(np.hypot(u[m] - params.c2[0], v[m] - params.c2[1])
                                    <= R_BEAM_PX))})
    out["outliers"] = int(np.sum(label == 0))
    out["outlier_share"] = round(float(np.mean(label == 0)), 4)
    out["status"] = "ok" if sum(1 for L in out["layers"] if L["matches"] >= min_inliers) >= n_layers         else "refused"
    if out["status"] != "ok":
        out["reason"] = "fewer than %d planes carry %d own matches" % (n_layers, min_inliers)
    return out


class LayerTracker:
    """Layer NUMBERS that follow the plane, not the mode. The gate is the physical one of
    cbh.reference.layers: a cloud base cannot move faster than V_MAX_M_S, so between two frames it
    cannot move more than V_MAX_M_S * dt, with the same floor that keeps distinct layers apart."""

    def __init__(self, dt_s, v_max=V_MAX_M_S, floor_m=FLOOR_M):
        self.dt_s = float(dt_s)
        self.gate_m = max(float(floor_m), float(physical_gate(v_max, dt_s)["gate_m"]))
        self.tracks = {}
        self.next_id = 1

    def update(self, t, layer_solutions):
        """Assign this frame's planes to the open numbers, open new ones, and report the mapping."""
        taken = {}
        pairs = []
        for L in layer_solutions:
            for num, tr in self.tracks.items():
                if num in taken:
                    continue
                d = abs(tr["height_m"] - L["height_m"])
                if d <= self.gate_m:
                    pairs.append((d, num, id(L)))
        pairs.sort()
        assign_of = {}
        for d, num, key in pairs:
            if num in taken or key in assign_of:
                continue
            taken[num] = key
            assign_of[key] = num
        rows = []
        for L in layer_solutions:
            num = assign_of.get(id(L))
            if num is None:
                num = self.next_id
                self.next_id += 1
                self.tracks[num] = {"height_m": L["height_m"], "first_t": t}
            self.tracks[num]["height_m"] = L["height_m"]
            self.tracks[num]["last_t"] = t
            rows.append({"layer": int(num), "height_m": L["height_m"],
                         "matches": L["matches"], "share": L.get("share"),
                         "median_radius_px": L.get("median_radius_px"),
                         "n_in_beam": L.get("n_in_beam")})
        rows.sort(key=lambda r: r["height_m"])
        return rows


def crosses_beam(beam_hits, min_fraction=BEAM_MIN_FRACTION):
    """Does the layer have own matches inside the beam's image neighbourhood - at least one in a
    frame - in enough of its frames? beam_hits is that count, one per frame."""
    hits = [int(h) for h in beam_hits if h is not None]
    if not hits:
        return False, 0.0
    share = float(np.mean([h > 0 for h in hits]))
    return bool(share >= min_fraction), share


def layer_lag(series, reference, series_t, reference_t, beam_hits, r_beam=R_BEAM_PX,
              min_fraction=BEAM_MIN_FRACTION, **kw):
    """The lag of ONE layer. The beam refusal comes first: a layer the beam does not pass through is
    not the layer the reference measures, so the pair is refused before any correlation is computed.
    The correlation refusal of lag() comes second."""
    ok, share = crosses_beam(beam_hits, min_fraction)
    if not ok:
        return {"status": "refused", "beam_share": round(share, 3), "r_beam_px": float(r_beam),
                "reason": ("the layer does not cross the ceilometer beam: no own matches inside "
                           "r = %g px of the beam in %.0f %% of its frames (needs %.0f %%), so the "
                           "reference is not measuring this layer and no lag is reported"
                           % (r_beam, 100.0 * share, 100.0 * min_fraction))}
    out = lag(series, reference, series_t, reference_t, **kw)
    out["beam_share"] = round(share, 3)
    return out


def lag(series, reference, series_t, reference_t, max_lag=LAG_MAX_SLOTS,
        min_overlap=MIN_OVERLAP_SLOTS, n_perm=N_PERM, seed=SEED, null_pct=NULL_PCT):
    """The lag between a layer's height series and the reference series, with its two refusals.

    lag_slots L is defined by series[t] ~ reference[t + L] (the reference leads by L slots). The
    observation must exceed the null_pct of a permutation null of the reference over the same lag
    range; otherwise the pair carries no lag and the answer is a refusal, not a number."""
    xs = np.asarray(series, float); xr = np.asarray(reference, float)
    if len(xs) != len(series_t) or len(xr) != len(reference_t):
        raise ValueError("series and their times must have the same length")
    out = {"status": "refused", "max_lag_slots": int(max_lag), "null_pct": float(null_pct),
           "n_perm": int(n_perm), "seed": int(seed)}

    def best_r(a, b):
        best = None
        for L in range(-max_lag, max_lag + 1):
            pairs = []
            for i, t in enumerate(series_t):
                j = i + L
                if 0 <= j < len(b) and np.isfinite(a[i]) and np.isfinite(b[j]):
                    pairs.append((a[i], b[j]))
            if len(pairs) < min_overlap:
                continue
            p = np.array(pairs, float)
            if p[:, 0].std() < 1e-9 or p[:, 1].std() < 1e-9:
                continue
            r = float(np.corrcoef(p[:, 0], p[:, 1])[0, 1])
            # the peak is the POSITIVE correlation: the layer and the reference rise and fall
            # together at the true lag, and a negative peak is the wrong-sign case, not a lag
            if best is None or r > best[1]:
                best = (L, r, len(pairs))
        return best

    own = best_r(xs, xr)
    if own is None:
        out["reason"] = ("no lag has %d common slots with a varying reference, so no lag is "
                         "reported" % min_overlap)
        return out
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        rb = rng.permutation(xr)
        b = best_r(xs, rb)
        if b is not None:
            null.append(b[1])
    null = np.array(null, float)
    p = float(np.percentile(null, null_pct)) if len(null) else float("nan")
    out.update({"lag_slots": int(own[0]), "r": round(own[1], 4), "overlap_slots": int(own[2]),
                "null_p95": None if not np.isfinite(p) else round(p, 4),
                "null_n": int(len(null)), "lag_s": float(own[0]) * float(np.mean(np.diff(series_t))
                                                                        if len(series_t) > 1 else 0.0)})
    if np.isfinite(p) and own[1] > p:
        out["status"] = "ok"
    else:
        out["reason"] = ("the best correlation %.3f over the lag range does not exceed the "
                         "permutation null's p%d (%.3f): this pair carries no lag"
                         % (own[1], int(null_pct), p))
    return out
