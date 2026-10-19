# PURPOSE: Test the supervisor's proposal 3 — that the residual static disparity field's
#          dominant gradient is a Sun-locked instrumental effect (lens-stress/polarisation,
#          sensor thermal gradient, or veiling glare) rather than the fixed horizontal-scale
#          error already identified in the shipped affine.
#
#          THE DISCRIMINATOR. A Sun-locked artifact rotates with the Sun in image
#          coordinates; a fixed instrument term does not. Two tests separate them:
#            (1) TEMPORAL. Per 15-min block, fit a plane to the block's mean disparity
#                field; its gradient orientation phi is compared with the Sun's image
#                azimuth psi across blocks. A fixed term holds phi constant while psi
#                sweeps; a Sun-locked term makes phi track psi.
#            (2) SPATIAL. In each block, compare the free plane's R^2 with a plane whose
#                gradient direction is FORCED to psi. For a Sun-locked field the forced
#                model fits as well as the free one (dR^2 ~ 0); for a fixed field dR^2
#                grows as psi moves away from phi.
#
#          POWER, STATED BEFORE THE RESULT. The available clear-day dump spans only
#          08:00-09:26 UTC. The solar azimuth sweep over that window bounds the test: a
#          partial solar dependence is not detectable at this lever arm, so a null here is
#          "not detectable at this sweep", not "absent".
#
#          GROUND TRUTH. The ceilometer is not used at all. The Sun position is an
#          ephemeris (experiments/w1/sun_reference.py), independent of the images.
# INPUTS: experiments/w4/matches_roma_20250522.npz, the affine/focal/distortion from
#         configs/paper_dlcp2026_roll.yaml, the solar ephemeris.
# OUTPUTS: experiments/w11/w11_clear_sun.json, docs/report/w11_clear_sun.png.
# KEYWORDS: clear_sky, static_field, u-gradient, solar_azimuth, polarisation, thermal,
#           circular_correlation, fixed_artifact, supervisor proposal 3, provenance
from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "experiments", "w1"))
from clouds.config import load_config                                          # noqa: E402
from sun_reference import AZIMUTH_OFFSET, sun_position                         # noqa: E402

DUMP = os.path.join(REPO, "experiments", "w4", "matches_roma_20250522.npz")
OUT_JSON = os.path.join(HERE, "w11_clear_sun.json")
FIG = os.path.join(REPO, "docs", "report", "w11_clear_sun.png")

BLOCK_MIN = 15
GRID = 16                 # 16 x 16 cells over the 640 crop (cell = 40 px)
MIN_CELL_MATCHES = 20
N_NULL = 4000
STAMP = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


# PURPOSE: Parse an image filename stamp as a UTC datetime.
# INPUTS: stamp (str).
# OUTPUTS: datetime, or None when unparsable.
# KEYWORDS: timestamp, parse, utc
def parse_utc(s):
    m = STAMP.search(str(s))
    if not m:
        return None
    return dt.datetime(int(m.group(1)[:4]), int(m.group(1)[5:7]), int(m.group(1)[8:10]),
                       int(m.group(2)), int(m.group(3)), int(m.group(4)))


# PURPOSE: Solve the equidistant-plus-cubic lens law theta = x(1 + a x^2) for x = r/f.
# INPUTS: theta (rad, zenith angle); a (cubic coefficient).
# OUTPUTS: x (float); the ideal-law value theta when a == 0.
# KEYWORDS: lens_model, invert, newton, fisheye
def invert_theta(theta, a):
    x = theta
    for _ in range(40):
        f = a * x ** 3 + x - theta
        fp = 3 * a * x ** 2 + 1.0
        if fp == 0:
            break
        x -= f / fp
    return x


# PURPOSE: The Sun's direction in the warped, cropped camera-1 frame.
# INPUTS: when (datetime UTC); M (2x3 affine); f_px_per_rad; distortion_a; crop/centre.
# OUTPUTS: dict with the raw and warped image positions and the azimuth psi (deg) measured
#          from the warped principal point, in the same frame as the match coordinates.
# KEYWORDS: sun_image_position, azimuth, affine, principal_point
def sun_in_crop(when, M, f, a, orig_px=1920.0, crop=640.0):
    zen, az = sun_position(when)
    r = f * invert_theta(math.radians(zen), a)
    az_img = math.radians((az - AZIMUTH_OFFSET) % 360.0)
    c = orig_px / 2.0
    raw = np.array([c + r * math.cos(az_img), c + r * math.sin(az_img), 1.0])
    warped = M @ raw
    off = (orig_px - crop) / 2.0
    pp_crop = M @ np.array([c, c, 1.0]) - off       # principal point in the crop
    sun_crop = warped - off                          # Sun position in the same crop frame
    psi = math.degrees(math.atan2(sun_crop[1] - pp_crop[1],
                                  sun_crop[0] - pp_crop[0])) % 360.0
    return {"zenith_deg": float(zen), "azimuth_deg": float(az), "radius_raw_px": float(r),
            "raw_uv": [float(raw[0]), float(raw[1])],
            "warped_crop_uv": [float(sun_crop[0]), float(sun_crop[1])],
            "principal_in_crop": [float(pp_crop[0]), float(pp_crop[1])], "psi_deg": float(psi)}


# PURPOSE: Fit a plane du = a*u + b*v + c, optionally with the gradient direction forced to a
#          given angle, and return the gradient and fit quality.
# INPUTS: u, v, du (1-D, equal length); weights; forced_psi_deg (None = free plane).
# OUTPUTS: dict with a, b, c, magnitude, phi_deg, r2; NaNs when the fit is underdetermined.
# KEYWORDS: plane_fit, gradient, forced_direction, r2
def plane_fit(u, v, du, w=None, forced_psi_deg=None):
    if w is None:
        w = np.ones_like(u)
    if forced_psi_deg is None:
        A = np.column_stack([u, v, np.ones_like(u)])
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(A * sw[:, None], du * sw, rcond=None)
        a, b, c = coef
        pred = A @ coef
        phi = math.degrees(math.atan2(b, a)) % 360.0
    else:
        p = math.radians(forced_psi_deg)
        A = np.column_stack([u * math.cos(p) + v * math.sin(p), np.ones_like(u)])
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(A * sw[:, None], du * sw, rcond=None)
        g, c = coef
        pred = A @ coef
        a, b = g * math.cos(p), g * math.sin(p)
        phi = float(forced_psi_deg)
    wsum = w.sum()
    ss_res = float(np.sum(w * (du - pred) ** 2))
    ss_tot = float(np.sum(w * (du - np.average(du, weights=w)) ** 2))
    return {"a": float(a), "b": float(b), "c": float(c),
            "magnitude": float(math.hypot(a, b)), "phi_deg": float(phi),
            "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")}


# PURPOSE: Jammalamadaka-SenGupta circular correlation between two angle samples.
# INPUTS: alpha, beta (deg arrays).
# OUTPUTS: rho in [-1, 1]; NaN when either sample has no angular dispersion.
# KEYWORDS: circular_correlation, angles, directional_statistics
def circular_corr(alpha, beta):
    a = np.radians(np.asarray(alpha, float))
    b = np.radians(np.asarray(beta, float))
    am, bm = math.atan2(np.sin(a).mean(), np.cos(a).mean()), math.atan2(np.sin(b).mean(), np.cos(b).mean())
    num = np.sum(np.sin(a - am) * np.sin(b - bm))
    den = math.sqrt(np.sum(np.sin(a - am) ** 2) * np.sum(np.sin(b - bm) ** 2))
    return float(num / den) if den > 0 else float("nan")


# PURPOSE: Circular standard deviation of an angle sample.
# INPUTS: alpha (deg).
# OUTPUTS: degrees; NaN for an empty sample.
# KEYWORDS: circular_std, dispersion
def circular_std(alpha):
    a = np.radians(np.asarray(alpha, float))
    R = math.hypot(np.sin(a).mean(), np.cos(a).mean())
    return float(math.degrees(math.sqrt(max(0.0, -2.0 * math.log(max(R, 1e-12)))))) if a.size else float("nan")


def main():
    cfg = load_config(os.path.join(REPO, "configs", "paper_dlcp2026_roll.yaml"))
    M = np.array(cfg.calibration_record.matrix_2x3)
    f = float(cfg.camera.f_px_per_rad)
    a_cub = float(cfg.camera.distortion_a)
    crop = cfg.camera.target_size[0]
    print(f"config affine={cfg.calibration_record.id} f={f} a={a_cub} crop={crop}")

    d = np.load(DUMP, allow_pickle=True)
    stamps, uv, kp2 = list(d["stamps"]), list(d["uv"]), list(d["kp2"])
    print(f"dump: {len(stamps)} frames, {os.path.relpath(DUMP, REPO)}")

    # --- per-block plane fits ----------------------------------------------------------
    rows = []
    for i in range(len(stamps)):
        t = parse_utc(stamps[i])
        if t is None:
            continue
        a = np.asarray(uv[i], float); b = np.asarray(kp2[i], float)
        if len(a) < MIN_CELL_MATCHES or len(b) != len(a):
            continue
        du = a[:, 0] - b[:, 0]
        ok = np.isfinite(du)
        rows.append({"t": t, "uv": a[ok], "du": du[ok]})
    if not rows:
        raise SystemExit("no usable frames in the clear-day dump")

    # group frames into 15-min blocks
    t0 = min(r["t"] for r in rows)
    blocks = {}
    for r in rows:
        k = int((r["t"] - t0).total_seconds() // (BLOCK_MIN * 60))
        blocks.setdefault(k, []).append(r)
    print(f"{len(rows)} frames, {len(blocks)} blocks of {BLOCK_MIN} min, "
          f"{t0.strftime('%H:%M')} to {max(r['t'] for r in rows).strftime('%H:%M')} UTC")

    cell = crop / GRID
    pp = M @ np.array([960.0, 960.0, 1.0]) - (1920.0 - crop) / 2.0

    per_block = []
    for k in sorted(blocks):
        uv = np.concatenate([r["uv"] for r in blocks[k]])
        du = np.concatenate([r["du"] for r in blocks[k]])
        tmid = t0 + dt.timedelta(seconds=(k + 0.5) * BLOCK_MIN * 60)
        gi = np.clip((uv[:, 0] / cell).astype(int), 0, GRID - 1)
        gj = np.clip((uv[:, 1] / cell).astype(int), 0, GRID - 1)
        flat = gj * GRID + gi
        cnt = np.bincount(flat, minlength=GRID * GRID)
        s = np.bincount(flat, weights=du, minlength=GRID * GRID)
        good = cnt >= MIN_CELL_MATCHES
        cu = ((np.arange(GRID * GRID) % GRID) + 0.5) * cell
        cv = ((np.arange(GRID * GRID) // GRID) + 0.5) * cell
        free = plane_fit(cu[good], cv[good], (s / np.maximum(cnt, 1))[good], w=cnt[good])
        sun = sun_in_crop(tmid, M, f, a_cub, 1920.0, crop)
        forced = plane_fit(cu[good], cv[good], (s / np.maximum(cnt, 1))[good],
                           w=cnt[good], forced_psi_deg=sun["psi_deg"])
        per_block.append({"block": k, "t": tmid.isoformat(), "n_matches": int(du.size),
                          "n_cells": int(good.sum()), "sun_psi_deg": sun["psi_deg"],
                          "sun_zenith_deg": sun["zenith_deg"],
                          "phi_deg": free["phi_deg"], "magnitude_px_per_px": free["magnitude"],
                          "r2_free": free["r2"], "r2_sunforced": forced["r2"],
                          "dphi_minus_psi_deg": float((free["phi_deg"] - sun["psi_deg"] + 180) % 360 - 180),
                          "dr2_free_minus_sun": float(free["r2"] - forced["r2"]), **sun})
        p = per_block[-1]
        print(f"  block {k} {tmid.strftime('%H:%M')}UTC n={p['n_matches']:,} cells={p['n_cells']:3d} "
              f"psi={p['sun_psi_deg']:6.1f} zen={p['sun_zenith_deg']:4.1f} "
              f"phi={p['phi_deg']:6.1f} |g|={p['magnitude_px_per_px']:.4f} "
              f"R2free={p['r2_free']:.3f} R2sun={p['r2_sunforced']:.3f} dR2={p['dr2_free_minus_sun']:.3f}")

    phi = np.array([p["phi_deg"] for p in per_block])
    psi = np.array([p["sun_psi_deg"] for p in per_block])
    corr = circular_corr(phi, psi)
    rng = np.random.default_rng(20261015)
    null = np.array([circular_corr(phi, psi + rng.uniform(0, 360, psi.size)) for _ in range(N_NULL)])
    p_corr = float(np.mean(np.abs(null) >= abs(corr))) if np.isfinite(corr) else float("nan")
    psi_sweep = float(np.ptp(psi)) if psi.size else float("nan")
    phi_cstd = circular_std(phi)
    dr2 = float(np.median([p["dr2_free_minus_sun"] for p in per_block]))
    r2_free = float(np.median([p["r2_free"] for p in per_block]))

    dphi = np.array([p["dphi_minus_psi_deg"] for p in per_block])
    med_abs_dphi = float(np.median(np.abs(dphi))) if dphi.size else float("nan")
    # Axis test: a gradient direction and its opposite are the same axis, so the physically
    # meaningful quantity is the doubled-angle correlation (2*phi vs 2*psi).
    axis_corr = circular_corr(2 * phi, 2 * psi)
    axis_null = np.array([circular_corr(2 * phi, 2 * (psi + rng.uniform(0, 360, psi.size)))
                          for _ in range(N_NULL)])
    axis_p = float(np.mean(np.abs(axis_null) >= abs(axis_corr)))
    axis_diff = np.abs(((phi - psi + 90) % 180) - 90)
    # Time collinearity: over 1.4 h the Sun's azimuth is monotonic, so any slow drift
    # correlates with it. Report both series against the block index.
    from scipy.stats import spearmanr
    bi = np.arange(len(per_block))
    rho_phi_t = float(spearmanr(bi, phi).statistic)
    rho_psi_t = float(spearmanr(bi, psi).statistic)
    du_all = np.concatenate([r["du"] for r in rows])
    print(f"\ndu of the clear-day field: p1={np.percentile(du_all,1):.1f} "
          f"median={np.median(du_all):.1f} p99={np.percentile(du_all,99):.1f} px "
          f"(physical cloud signal at this height is ~10-20 px)")
    print(f"phi: {np.round(phi,1).tolist()}")
    print(f"psi: {np.round(psi,1).tolist()}   sweep={psi_sweep:.1f} deg")
    print(f"|phi - psi| median = {med_abs_dphi:.1f} deg   axis difference median = "
          f"{np.median(axis_diff):.1f} deg")
    print(f"circular corr(phi,psi) = {corr:+.3f}  null95 {np.percentile(np.abs(null),95):.3f}  p={p_corr:.4f}")
    print(f"axis corr(2phi,2psi)   = {axis_corr:+.3f}  null95 {np.percentile(np.abs(axis_null),95):.3f}  p={axis_p:.4f}")
    print(f"circular std(phi) = {phi_cstd:.1f} deg")
    print(f"median R2 free = {r2_free:.3f}, median dR2 (free - sun-forced) = {dr2:+.3f}")
    print(f"time collinearity: rho(block, phi)={rho_phi_t:+.2f}  rho(block, psi)={rho_psi_t:+.2f}")

    # --- outcome -----------------------------------------------------------------------
    # SIGN CORRECTED vs the pre-registration: a Sun-locked field's free gradient IS the
    # Sun's azimuth (or its opposite, since only the axis matters), so forcing it costs
    # little and dR2 ~ 0. See the addendum in PREREGISTRATION.md.
    if r2_free < 0.10:
        verdict = ("NOT TESTABLE — the clear-day field is not planar (median free-plane "
                   "R2 < 0.10)")
    elif med_abs_dphi < 20.0 and axis_p < 0.05:
        verdict = (f"SUPPORTED at this sweep — the gradient axis is aligned with the Sun's "
                   f"image azimuth (median axis difference {np.median(axis_diff):.0f} deg) "
                   f"and co-varies significantly (axis r = {axis_corr:+.3f}, p = {axis_p:.3f})")
    elif dr2 > 0.05:
        verdict = (f"REFUTED at this sweep — forcing the gradient to the Sun's azimuth costs "
                   f"dR2 = {dr2:+.3f}, and the gradient sits a median {med_abs_dphi:.0f} deg "
                   f"from the Sun")
    else:
        verdict = (f"INCONCLUSIVE / suggestive, NOT significant — the block-mean clear-day "
                   f"field is strongly planar (median R2 {r2_free:.2f}) and its gradient axis "
                   f"sits a median {np.median(axis_diff):.0f} deg from the Sun's image azimuth, "
                   f"co-varying over the window (axis r = {axis_corr:+.3f}) but not "
                   f"significantly (p = {axis_p:.3f}, {len(per_block)} blocks, "
                   f"{psi_sweep:.0f} deg sweep). The window is too short and the Sun's azimuth "
                   f"is collinear with time (rho = {rho_psi_t:+.2f}), so a slow drift is not "
                   f"separable from a solar dependence. Extending the clear-day dump to "
                   f"08:00-12:00 UTC would break the collinearity and raise the sweep to ~90 deg.")
    print(f"\nVERDICT: {verdict}")

    out = {
        "git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip(),
        "dump": os.path.relpath(DUMP, REPO), "n_frames": len(rows), "n_blocks": len(per_block),
        "block_min": BLOCK_MIN, "n_null": N_NULL, "f_px_per_rad": f, "distortion_a": a_cub,
        "affine": cfg.calibration_record.id,
        "clear_field_du_px": {"p1": float(np.percentile(du_all, 1)),
                              "median": float(np.median(du_all)),
                              "p99": float(np.percentile(du_all, 99))},
        "circular_corr_phi_psi": corr, "circular_corr_p": p_corr,
        "axis_corr_2phi_2psi": axis_corr, "axis_corr_p": axis_p,
        "median_axis_diff_deg": float(np.median(axis_diff)),
        "null_95_abs_r": float(np.percentile(np.abs(null), 95)),
        "circular_std_phi_deg": phi_cstd, "psi_sweep_deg": psi_sweep,
        "median_abs_phi_minus_psi_deg": med_abs_dphi,
        "median_r2_free": r2_free, "median_dr2_free_minus_sun": dr2,
        "rho_block_phi": rho_phi_t, "rho_block_psi": rho_psi_t,
        "dr2_sign_note": ("a Sun-locked field predicts dR2 ~ 0; forcing the gradient to the "
                          "Sun's azimuth costs nothing. The pre-registration stated this test "
                          "with the wrong sign; corrected in the addendum."),
        "per_block": per_block, "verdict": verdict,
        "power_limit": ("the dump spans 08:00-09:26 UTC; the solar azimuth sweep over it "
                        "bounds the test, so a null is 'not detectable at this sweep', not "
                        "'absent'"),
    }
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    print(f"wrote {OUT_JSON}")

    # --- figure -------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    tt = [dt.datetime.fromisoformat(p["t"]).strftime("%H:%M") for p in per_block]
    ax1.plot(tt, psi, "o-", color="#c1440e", label="Sun image azimuth psi")
    ax1.plot(tt, phi, "s-", color="#1f6feb", label="field gradient phi")
    ax1.set_ylabel("angle (deg, image frame)")
    ax1.set_title(f"Gradient vs Sun azimuth\ncircular r = {corr:+.3f}, p = {p_corr:.3f}", fontsize=9)
    ax1.legend(fontsize=8); ax1.tick_params(axis="x", rotation=45)
    ax2.bar(range(len(per_block)), [p["r2_free"] for p in per_block], color="#1f6feb",
            label="free plane R2")
    ax2.bar(range(len(per_block)), [p["r2_sunforced"] for p in per_block], color="#5c6672",
            width=0.4, label="Sun-forced R2")
    ax2.set_xticks(range(len(per_block))); ax2.set_xticklabels(tt, rotation=45, fontsize=8)
    ax2.set_ylim(0, 1.05); ax2.set_ylabel("R2 of the block-mean field")
    ax2.set_title(f"Spatial test: median dR2 = {dr2:+.3f}", fontsize=9)
    ax2.legend(fontsize=8)
    fig.suptitle("W11 — is the static gradient Sun-locked?  clear day 2025-05-22", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"wrote {FIG}")


if __name__ == "__main__":
    main()
