# PURPOSE: Robust weighted fit of one height per frame. Per-pixel mismatches (textureless
#          cloud, sky) are unavoidable, so the fit is an IRLS Huber fit over ALL matches of
#          the frame; the only free parameter is H (the camera parameters come from the
#          calibration and are not fitted).
# INPUTS: a frame from a dump (u1, v1, u2, v2, du, conf), CameraParams.
# OUTPUTS: H, its uncertainty, the robust residual scale and the inlier count.
# KEYWORDS: geometry, fit, robust, huber, height, uncertainty
from __future__ import annotations

import numpy as np

from .model import du_model


def _huber_weights(r, scale, k=1.345):
    a = np.abs(r) / max(scale, 1e-9)
    return np.where(a <= k, 1.0, k / np.maximum(a, 1e-9))


def fit_height(u, v, du, conf, params, h_bounds=(300.0, 20000.0), iterations=25,
               min_matches=50):
    """IRLS Huber fit of H on one frame. Returns a refusal when the frame cannot carry it."""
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
        pred = du_model(u, v, H, params)
        r = du - pred
        scale = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-6
        w = _huber_weights(r, scale) * conf[keep] / max(conf[keep].mean(), 1e-9)
        # linearise the model in 1/H: du ~ C / H around the current estimate
        eps = max(1.0, H * 0.01)
        dH = (du_model(u, v, H + eps, params) - du_model(u, v, H - eps, params)) / (2 * eps)
        num = float(np.sum(w * dH * r)); den = float(np.sum(w * dH * dH))
        if den <= 0:
            break
        step = num / den
        H = float(np.clip(H + step, *h_bounds))
        if abs(step) < 0.5:
            break
    pred = du_model(u, v, H, params)
    r = du - pred
    scale = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-6
    w = _huber_weights(r, scale)
    eps = max(1.0, H * 0.01)
    dH = (du_model(u, v, H + eps, params) - du_model(u, v, H - eps, params)) / (2 * eps)
    den = float(np.sum(w * dH * dH))
    sigma = scale / np.sqrt(den) if den > 0 else float("nan")
    inliers = int(np.sum(np.abs(r) <= 3 * scale))
    rms = float(np.sqrt(np.mean((r[w > 0.5]) ** 2))) if np.any(w > 0.5) else float("nan")
    status = "ok" if (inliers >= min(50, min_matches) and np.isfinite(sigma)
                      and sigma < 0.5 * H) else "refused"
    return {"status": status, "H_m": H, "H_sigma_m": float(sigma), "n": int(len(u)),
            "inliers": inliers, "rms_px": rms, "robust_scale_px": scale,
            "median_du_px": float(np.median(du))}
