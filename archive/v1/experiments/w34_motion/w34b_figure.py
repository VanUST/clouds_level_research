#!/usr/bin/env python
# PURPOSE: Draw the W34B figure from the JSON (the main script's internal figure had a
#          KeyError on the exact-geometry profile, which stores `rss` rather than
#          `rss_norm`; this script reads the delivered JSON and plots the four panels).
# INPUTS: w34b_motion.json.
# OUTPUTS: docs/report/w34b_motion.png.
# KEYWORDS: W34B, figure, profile, identifiability, static cancellation
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DATA = json.load(open(os.path.join(HERE, "w34b_motion.json")))
OUT = os.path.join(REPO, "docs", "report", "w34b_motion.png")
COL = {1500.0: "#1f6feb", 2000.0: "#1a7f37", 3000.0: "#c1440e"}
rows = [r for r in DATA["cells"] if "error" not in r]
sig = [r for r in rows if r["W_baseline_true"] > 0]

fig, ax = plt.subplots(1, 4, figsize=(16.6, 4.0))

# (a) first-order free profile: flat by construction
for H in (1500.0, 2000.0, 3000.0):
    sel = [r for r in sig if r["H_true"] == H and r["direction"] == "y"
           and r["speed"] == 10.0 and not r["static_error"]]
    if not sel:
        continue
    p = sel[0]["profiles"]["gt"]["first_order_free"]
    ax[0].plot(p["H"], p["rss_norm"], color=COL[H], lw=1.6, label=f"H={H:.0f} m")
    ax[0].axvline(H, color=COL[H], ls=":", lw=1.0)
ax[0].set_ylim(0.999, 1.001)
ax[0].set_xlabel("candidate H (m)")
ax[0].set_ylabel("RSS / RSS$_{min}$")
ax[0].set_title("(a) free first-order profile\nflat: the level is absorbed by s", fontsize=9)
ax[0].legend(fontsize=7)

# (b) what the data determine: the fitted slope is f*W/H, not H
for H in (1500.0, 2000.0, 3000.0):
    xs, ys = [], []
    for r in sig:
        if r["H_true"] == H:
            xs.append(r["W_baseline_true"] / H)
            ys.append(r["fit_gt"]["b"])
    ax[1].plot(xs, ys, "o", ms=4, color=COL[H], label=f"H={H:.0f} m")
xx = np.linspace(0, 0.008, 50)
ax[1].plot(xx, 654.0 * xx, "k--", lw=1.0, label="b = f W/H")
ax[1].set_xlabel("W / H (s$^{-1}$)")
ax[1].set_ylabel("fitted slope b (px/s)")
ax[1].set_title("(b) what the data determine\nb = f W/H, not H", fontsize=9)
ax[1].legend(fontsize=7)

# (c) conditional recovery: fixed W -> H, fixed H -> W
Htrue, Herr, Wtrue, Werr = [], [], [], []
for r in sig:
    if r["direction"] == "y" and not r["static_error"]:
        Htrue.append(r["H_true"]); Herr.append(r["h_fixed_w_err_pct_gt"])
        Wtrue.append(r["W_baseline_true"]); Werr.append(r["w_fixed_h_err_pct_gt"])
x = np.arange(len(Htrue))
ax[2].bar(x - 0.2, Herr, 0.4, color="#1f6feb", label="fixed-W H error")
ax[2].bar(x + 0.2, Werr, 0.4, color="#c1440e", label="fixed-H W error")
ax[2].axhline(0, color="k", lw=0.8)
ax[2].set_xticks(x)
ax[2].set_xticklabels([f"{h:.0f}/{w:.0f}" for h, w in zip(Htrue, Wtrue)], fontsize=6)
ax[2].set_xlabel("H (m) / W (m/s)")
ax[2].set_ylabel("error (%)")
ax[2].set_title("(c) conditional recovery\n<1 % when the other is known", fontsize=9)
ax[2].legend(fontsize=7)

# (d) static cancellation
per = DATA["static_cancellation"]["summary"]["per_height"]
labels = [k.replace("_", "\n") for k in per]
vals = [per[k]["median_abs_diff_px"] * 1000 for k in per]
ax[3].bar(np.arange(len(labels)), vals, color="#5b3a99")
ax[3].set_xticks(np.arange(len(labels)))
ax[3].set_xticklabels(labels, fontsize=6)
ax[3].set_ylabel("median |diff| (mpx)")
ax[3].set_title("(d) static cancellation\nd(tau=10)-d(tau=0), on vs off", fontsize=9)
ax[3].text(0.03, 0.9,
           f"median {DATA['static_cancellation']['summary']['median_abs_diff_px']*1000:.1f} mpx\n"
           f"rms {DATA['static_cancellation']['summary']['rms_diff_px']*1000:.1f} mpx",
           transform=ax[3].transAxes, fontsize=7, va="top")

fig.suptitle(f"W34B — time-lag stereo identifiability: {DATA['gate']['verdict']}", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print(f"wrote {OUT}")
