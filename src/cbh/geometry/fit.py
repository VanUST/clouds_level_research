# PURPOSE: Robust weighted fit of one height per frame. Per-pixel mismatches (textureless
#          cloud, sky) are unavoidable, so the fit is an IRLS Huber fit over ALL matches of
#          the frame; the only free parameter is H (the camera parameters come from the
#          calibration and are not fitted).
# INPUTS: a frame from a dump (u1, v1, u2, v2, du, conf), CameraParams.
# OUTPUTS: H, its uncertainty, the robust residual scale, the inlier count, and a refusal when H
#          sits on a range bound (within BOUND_TOL of the range) as well as when the frame cannot
#          carry a height at all.
# KEYWORDS: geometry, fit, robust, huber, height, uncertainty
from __future__ import annotations

import numpy as np

from .model import du_model


BOUND_TOL = 0.01          # a height within BOUND_TOL of a bound ITSELF counts as pinned, so the
                          # band is 1 % of each bound and not of the range: 200 m at 20 000 m,
                          # 3 m at 300 m -- a low cloud at 394 m is a measurement and stays one


def _huber_weights(r, scale, k=1.345):
    a = np.abs(r) / max(scale, 1e-9)
    return np.where(a <= k, 1.0, k / np.maximum(a, 1e-9))


def fit_height(u, v, du, conf, params, h_bounds=(300.0, 20000.0), iterations=25,
               min_matches=50, transform=None):
    """IRLS Huber fit of H on one frame. Returns a refusal when the frame cannot carry it.
    transform is the frame-transform record the matches came from (cbh.data.transform); it is
    handed to the ray construction, which refuses a record it cannot read."""
    u = np.asarray(u, float); v = np.asarray(v, float); du = np.asarray(du, float)
    conf = np.asarray(conf, float) if conf is not None else np.ones_like(du)
    keep = np.isfinite(u) & np.isfinite(v) & np.isfinite(du) & (conf > 0)
    u, v, du = u[keep], v[keep], du[keep]
    if len(u) < min_matches:
        return {"status": "refused", "reason": f"only {len(u)} usable matches",
                "n": int(len(u))}
    # the first-layer guess: du ~ f * B / H at the frame centre
    centre = np.median(du)
    H = float(np.clip(params.f_px * params.b_m / max(centre, 1e-6), *h_bounds))
    scale = 1.0
    for _ in range(iterations):
        pred = du_model(u, v, H, params, transform)
        r = du - pred
        scale = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-6
        w = _huber_weights(r, scale) * conf[keep] / max(conf[keep].mean(), 1e-9)
        # linearise the model in 1/H: du ~ C / H around the current estimate
        eps = max(1.0, H * 0.01)
        dH = (du_model(u, v, H + eps, params, transform)
              - du_model(u, v, H - eps, params, transform)) / (2 * eps)
        num = float(np.sum(w * dH * r)); den = float(np.sum(w * dH * dH))
        if den <= 0:
            break
        step = num / den
        H = float(np.clip(H + step, *h_bounds))
        if abs(step) < 0.5:
            break
    pred = du_model(u, v, H, params, transform)
    r = du - pred
    scale = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-6
    w = _huber_weights(r, scale)
    eps = max(1.0, H * 0.01)
    dH = (du_model(u, v, H + eps, params, transform)
          - du_model(u, v, H - eps, params, transform)) / (2 * eps)
    den = float(np.sum(w * dH * dH))
    sigma = scale / np.sqrt(den) if den > 0 else float("nan")
    inliers = int(np.sum(np.abs(r) <= 3 * scale))
    rms = float(np.sqrt(np.mean((r[w > 0.5]) ** 2))) if np.any(w > 0.5) else float("nan")
    # A height that sits ON the range bound is not a measurement: the clip of the first guess and
    # of every step hides an optimum that lies outside the range, and the relative-uncertainty test
    # cannot see it (sigma < 0.5 H is trivially true for H = 20 000 m). Such a frame used to come
    # back "ok" and enter the statistics as valid -- 38 of 43 frames did that under the reversed sign.
    h_lo, h_hi = float(h_bounds[0]), float(h_bounds[1])
    tol_lo, tol_hi = BOUND_TOL * h_lo, BOUND_TOL * h_hi
    at_lower = bool(H <= h_lo + tol_lo)
    at_upper = bool(H >= h_hi - tol_hi)
    bound_reason = None
    if at_lower or at_upper:
        bound_reason = ("the height is pinned at the %.0f m bound (tolerance %.0f m)"
                        % (h_lo if at_lower else h_hi, tol_lo if at_lower else tol_hi))
    ok = (inliers >= min(50, min_matches) and np.isfinite(sigma) and sigma < 0.5 * H
          and not (at_lower or at_upper))
    status = "ok" if ok else "refused"
    out = {"status": status, "H_m": H, "H_sigma_m": float(sigma), "n": int(len(u)),
           "inliers": inliers, "rms_px": rms, "robust_scale_px": scale,
           "median_du_px": float(np.median(du)),
           "at_bound": bool(at_lower or at_upper), "bound": ("lower" if at_lower else
                                                             "upper" if at_upper else None),
           "bound_tol_m": float(tol_lo if at_lower else tol_hi if at_upper else min(tol_lo, tol_hi))}
    if bound_reason is not None:
        out["reason"] = bound_reason
    return out
