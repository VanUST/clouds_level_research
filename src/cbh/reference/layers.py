# PURPOSE: Track the identity of the reference's layers. The DOL-2's H1 is always the lowest
#          *reported* layer, so when the low layer stops being detected the upper layer is
#          promoted into H1 and the reported base jumps without the cloud moving (554 such
#          promotions over 2025, docs/data/ceilometer-gt-audit.md section 4). Smoothing by
#          value cannot separate that from a real jump; this tracker follows identity: each
#          slot's height is assigned to an active track, a new track is opened when the
#          height is outside the gate, and the first-layer change is an explicit event.
# INPUTS: samples from cbh.sources.ceilometer (time, h1, h2), sorted by time.
# OUTPUTS: per-slot track ids, layer-change events, and the gate that produced them.
# KEYWORDS: reference, layers, tracking, identity, gate, promotion
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FLOOR_M = 60.0          # below this the gate would merge distinct layers
V_MAX_M_S = 10.0        # generous upper bound on how fast a cloud base can move
NOMINAL_DT_S = 15.0     # the DOL-2 slot spacing
AGE_SLOTS = 4           # a track survives 4 slots (~60 s at 15 s cadence) unassigned
JUMP_PHYSICS_M = 500.0  # the audit's threshold above which a between-slot step is a switch
SIGMA_K = 4.0           # robust sigmas above the median


@dataclass
class Track:
    id: int
    height: float
    age: int = 0
    last_t: float = 0.0


@dataclass
class TrackerState:
    gate_m: float = FLOOR_M
    tracks: list = field(default_factory=list)
    events: list = field(default_factory=list)
    next_id: int = 1


def gate_from_jumps(jumps):
    """The gate is derived from the data: median + k robust sigmas of |dH| between
    adjacent valid slots, with a floor so distinct layers are never merged."""
    j = np.asarray([x for x in jumps if np.isfinite(x) and x > 0], float)
    if len(j) == 0:
        return {"gate_m": FLOOR_M, "median_m": None, "mad_m": None, "n": 0,
                "quantiles": {}}
    med = float(np.median(j))
    mad = float(np.median(np.abs(j - med)))
    sigma = 1.4826 * mad
    q = {str(p): float(np.percentile(j, p)) for p in (50, 90, 99, 99.9)}
    # The distribution is bimodal: the drift part sits below the audit's 500 m physics
    # threshold, the layer-switch part far above it. Only the drift part sets the gate.
    drift = j[j < JUMP_PHYSICS_M]
    q_drift = {str(p): float(np.percentile(drift, p)) for p in (50, 90, 99)} if len(drift) else {}
    # Rule, derived from the distribution rather than chosen: the drift scale is the 90th
    # percentile of the between-slot jumps (half the slots repeat a value, so the median is
    # zero and a median-based gate collapses to the floor). Four times that percentile is
    # the gate; the one-hour layer-switch tail (q99 is 10-100x larger) is excluded by
    # construction, and the floor of 60 m keeps distinct layers apart.
    gate = max(FLOOR_M, SIGMA_K * q_drift.get("90", 0.0))
    return {"gate_m": gate, "median_m": med, "mad_m": mad, "robust_sigma_m": sigma,
            "n": int(len(j)), "n_drift": int(len(drift)), "quantiles": q,
            "quantiles_drift": q_drift, "k": SIGMA_K, "floor_m": FLOOR_M,
            "rule": "gate = max(60 m, 4 x q90(|dH| among jumps < 500 m))"}


def physical_gate(v_max=V_MAX_M_S, dt_s=NOMINAL_DT_S):
    """The working gate: a cloud base cannot move faster than v_max, so between two slots
    it cannot move more than v_max * dt. 10 m/s is a generous physical bound (strong
    updraughts reach a few m/s; the base's own motion is slower), and at the 15 s slot
    spacing it gives 150 m - a third of the audit's 500 m impossibility threshold."""
    return {"gate_m": float(v_max * dt_s), "v_max_m_s": float(v_max), "dt_s": float(dt_s),
            "rule": "gate = v_max * dt with v_max = 10 m/s, dt = 15 s"}


def assign(state: TrackerState, t, height, allow_new=True):
    """Assign one height to the nearest active track inside the gate, else open a track."""
    best = None
    for tr in state.tracks:
        d = abs(tr.height - height)
        if d <= state.gate_m and (best is None or d < best[1]):
            best = (tr, d)
    if best is not None:
        tr = best[0]
        tr.height = height          # continuity of identity: the track follows the last value
        tr.age = 0
        tr.last_t = t
        return tr
    if not allow_new:
        return None
    tr = Track(state.next_id, height, 0, t)
    state.next_id += 1
    state.tracks.append(tr)
    return tr


def track_day(samples, gate_info):
    """Track one day. Returns slots with the H1 track id and the explicit layer-change
    events (a change of the track that carries H1)."""
    state = TrackerState()
    state.gate_m = gate_info["gate_m"]
    slots = []
    first_track = None
    for s in samples:
        t = s.time.timestamp()
        state.tracks = [tr for tr in state.tracks if t - tr.last_t <= AGE_SLOTS * 15.0]
        h1 = s.h1 if s.h1 is not None and s.h1 < 9990 else None
        h2 = s.h2 if s.h2 is not None and s.h2 < 9990 else None
        if h1 is None and h2 is None:
            slots.append({"t": t, "h1": None, "track": None})
            continue
        # the second layer is assigned first so it cannot steal the first layer's track
        tr2 = assign(state, t, h2, allow_new=True) if h2 is not None else None
        tr1 = assign(state, t, h1, allow_new=True) if h1 is not None else None
        if tr1 is None and tr2 is not None:
            tr1 = tr2
        # A switch is a change of the first-layer track that also moves the height by more
        # than the drift gate; track churn inside the gate is not a layer change.
        prev_h = slots[-1]["h1"] if slots else None
        if (tr1 is not None and first_track is not None and tr1.id != first_track
                and prev_h is not None and h1 is not None and abs(h1 - prev_h) > state.gate_m):
            state.events.append({"t": t, "from_id": first_track, "to_id": tr1.id,
                                 "from_h": prev_h, "to_h": h1, "dh": h1 - prev_h})
        if tr1 is not None:
            first_track = tr1.id
        slots.append({"t": t, "h1": h1, "track": None if tr1 is None else tr1.id,
                      "track_h": None if tr1 is None else tr1.height})
    return slots, state.events


def jump_gate_for(samples):
    """The gate for a day, derived from the |dH| distribution of its valid slots."""
    jumps = []
    prev = None
    for s in samples:
        h = s.h1 if s.h1 is not None and s.h1 < 9990 else None
        if h is not None and prev is not None:
            jumps.append(abs(h - prev))
        prev = h if h is not None else prev
    return gate_from_jumps(jumps)
