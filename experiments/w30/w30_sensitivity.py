# PURPOSE: Pivot 4's discriminating measurement — is the objective the proposal minimises
#          (the 3D epipolar / coplanarity residual b . (d1 x R d2)) even SENSITIVE to the
#          parameters whose variation would remove the linear-in-u static field?
#
#          The proposal fits R(alpha,beta,gamma) and the baseline azimuth phi_B to minimise
#          that residual and claims the fit "will simultaneously eliminate the linear
#          u-gradient (66 % of static variance) and the +1.69 px vertical disparity offset".
#          A horizontal rectification error (a yaw, or the +16.6 % u-scale R-16 measured)
#          moves d2 nearly WITHIN the epipolar plane, and the coplanarity residual measures
#          only the OUT-OF-PLANE miss. If the residual is blind to those parameters, the
#          proposed fit cannot identify or remove them, whatever it converges to.
#
#          This is a one-sided finite-difference sensitivity of the residual to each
#          parameter, on the shipped 386-frame dump with the production geometry.
# INPUTS: experiments/w4/matches_roma_20250523.npz.
# OUTPUTS: experiments/w30/w30_sensitivity.json.
# KEYWORDS: pivot4, epipolar_residual, sensitivity, yaw, scale, pitch, identifiability,
#           coplanarity, static_field
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from clouds.geometry.triangulation import pixels_to_rays                     # noqa: E402

DUMP = os.path.join(REPO, "experiments", "w4", "matches_roma_20250523.npz")
OUT = os.path.join(HERE, "w30_sensitivity.json")
F_PX, B_M, CENTRE, DIST_A = 654.0, 45.0, (320.0, 320.0), -0.30
NSUB, SEED = 800, 0


def load():
    d = np.load(DUMP, allow_pickle=True)
    uv, kp2 = list(d["uv"]), list(d["kp2"])
    rng = np.random.default_rng(SEED)
    D1, K = [], []
    for i in range(len(uv)):
        a = np.asarray(uv[i], float); b = np.asarray(kp2[i], float)
        if len(a) < 200:
            continue
        s = rng.choice(len(a), min(NSUB, len(a)), replace=False)
        D1.append(pixels_to_rays(a[s], F_PX, CENTRE, DIST_A)); K.append(b[s])
    return np.concatenate(D1), np.concatenate(K)


def rms(D1, K, R=np.eye(3), scale=1.0, phi=0.0):
    kp = np.asarray(CENTRE) + (K - np.asarray(CENTRE)) * np.array([scale, 1.0])
    d2 = pixels_to_rays(kp, F_PX, CENTRE, DIST_A)
    c = np.cross(D1, d2 @ R.T)
    b = np.array([np.cos(phi), np.sin(phi), 0.0])
    return float(np.sqrt(np.mean((B_M * (c @ b)) ** 2)))


def main():
    D1, K = load()
    base = rms(D1, K)
    cases = {
        # a yaw of 0.008 rad shifts u by f*0.008 = 5.2 px - far larger than the 0.6 px
        # regime step the whole paper is about, and than R-16's ~2 px ramp
        "yaw_0.008rad_5.2px": dict(R=Rotation.from_rotvec([0, 0.008, 0]).as_matrix()),
        "yaw_0.002rad_1.3px": dict(R=Rotation.from_rotvec([0, 0.002, 0]).as_matrix()),
        "pitch_0.008rad": dict(R=Rotation.from_rotvec([0.008, 0, 0]).as_matrix()),
        "roll_0.008rad": dict(R=Rotation.from_rotvec([0, 0, 0.008]).as_matrix()),
        "scale_1.006_R16": dict(scale=1.006),
        "scale_1.02": dict(scale=1.02),
        "azimuth_0.05rad": dict(phi=0.05),
        "baseline_azimuth_0.5rad": dict(phi=0.5),
    }
    out = {"baseline_rms_m": base, "n_residuals": int(len(D1)), "nsub": NSUB, "seed": SEED,
           "note": ("one-sided perturbation of each parameter with all others at the shipped "
                    "value; a parameter the objective is blind to leaves the RMS unchanged"),
           "cases": {}}
    print(f"baseline M0 epipolar RMS: {base:.5f} m over {len(D1):,} residuals")
    for name, kw in cases.items():
        r = rms(D1, K, **kw)
        out["cases"][name] = {"rms_m": r, "delta_pct": 100.0 * (r - base) / base}
        print(f"  {name:28s} rms {r:.5f} m  ({100.0*(r-base)/base:+6.2f} %)")
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
