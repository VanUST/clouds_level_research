# PURPOSE: Put the cleaned stereo height series and the ceilometer reference on the same time axis
#          so their shape, their gaps and the rejected stereo fits can be compared by eye.
#          Nothing is recomputed: the stereo heights are the stored H_m, the reference is the stored
#          h_ref, and the cloud flag is exactly the one declared in cloudy_series.json.
# INPUTS: experiments/v2/series_23days.json (per-frame H_m, h_ref, stamps, days.clear_day) and
#         experiments/v2/cloudy_series.json (declared cloud flag, per-day counts).
# OUTPUTS: docs/research/figures/stereo_ceilometer_overview.png,
#          docs/research/figures/stereo_ceilometer_<day>.png, a per-day count/range table on stdout.
# KEYWORDS: figures, stereo, ceilometer, reference, gaps, rejected_points, clear_day, cloud_flag
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SERIES = REPO / "experiments" / "v2" / "series_23days.json"
CLOUDY = REPO / "experiments" / "v2" / "cloudy_series.json"
FIGS = REPO / "docs" / "research" / "figures"

# days shown in full resolution: both clear days plus four cloudy ones
DETAIL_DAYS = ("2025-05-18", "2025-05-19", "2025-05-22", "2025-05-23", "2025-05-24", "2025-05-28")
UTC = dt.timezone.utc
CLEAR_COLOUR = "#f4c542"
CLOUDY_COLOUR = "#d9dde3"
STEREO_COLOUR = "#1f6feb"
REF_COLOUR = "#c1440e"
REJECT_COLOUR = "#6b7280"

# y axis of the daily panels: the accepted heights end at 10 km, the fit bound sits at 20 km,
# and a rejected fit is shown at the height it was stored with, not clipped away.
H_ACCEPTED_M = 10000.0
H_FIT_BOUND_M = 20000.0
Y_MAX_M = 20800.0


def frame_time(frame):
    """Epoch seconds of a frame; refused frames carry no t, only the stamp (UTC)."""
    if "t" in frame:
        return float(frame["t"])
    stamp = str(frame["stamp"]).replace("img-", "")
    return dt.datetime.strptime(stamp, "%Y-%m-%dT%H-%M-%S").replace(tzinfo=UTC).timestamp()


def day_start(day):
    return dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=UTC).timestamp()


def main() -> int:
    series = json.loads(SERIES.read_text())
    cloudy = json.loads(CLOUDY.read_text())
    declared = cloudy["declared"]
    min_matches = int(declared["min_matches"])
    h_min, h_max = (float(x) for x in declared["h_range_m"])
    counts = cloudy["counts"]

    frames = []
    for frame in series["frames"]:
        rec = dict(frame)
        rec["t"] = frame_time(frame)
        frames.append(rec)
    days = sorted(series["days"])
    clear_days = [d for d in days if series["days"][d].get("clear_day")]
    by_day = {d: sorted((f for f in frames if f["day"] == d), key=lambda f: f["t"]) for d in days}

    def cloud_flagged(frame):
        return (frame.get("n", 0) >= min_matches
                and isinstance(frame.get("H_m"), (int, float))
                and h_min <= frame["H_m"] <= h_max)

    # the filter is the one already applied: compare against cloudy_series.json before plotting
    bad = []
    for day in days:
        rows = by_day[day]
        got = {"frames": len(rows), "cloudy": sum(1 for f in rows if cloud_flagged(f))}
        want = {"frames": counts[day]["frames"], "cloudy": counts[day]["cloudy"]}
        if got != want:
            bad.append((day, got, want))
    if bad:
        for day, got, want in bad:
            print(f"mismatch {day}: computed {got}, cloudy_series.json {want}", file=sys.stderr)
        return 2

    clean = [f for f in frames if cloud_flagged(f) and f.get("h_ref") is not None]
    reference = [f for f in frames if f.get("h_ref") is not None]
    rejected = [f for f in frames if isinstance(f.get("H_m"), (int, float)) and not cloud_flagged(f)]
    refused = [f for f in frames if not isinstance(f.get("H_m"), (int, float))]
    print(f"frames {len(frames)}; stereo clean {len(clean)}; reference {len(reference)}; "
          f"rejected fits {len(rejected)}; refused frames {len(refused)}")
    print(f"clear days from series_23days.json days.clear_day: {', '.join(clear_days)}")

    print()
    print(f"{'day':11s} {'kind':6s} {'frames':>6s} {'stereo':>6s} {'ref':>5s} "
          f"{'reject':>6s} {'refuse':>6s} {'stereo range, m':>19s} {'ref range, m':>19s}")
    for day in days:
        rows = by_day[day]
        st = [f["H_m"] for f in rows if cloud_flagged(f) and f.get("h_ref") is not None]
        rf = [f["h_ref"] for f in rows if f.get("h_ref") is not None]
        rj = [f for f in rows if isinstance(f.get("H_m"), (int, float)) and not cloud_flagged(f)]
        rs = [f for f in rows if not isinstance(f.get("H_m"), (int, float))]
        kind = "clear" if day in clear_days else "cloudy"
        st_range = f"{min(st):.0f} - {max(st):.0f}" if st else "-"
        rf_range = f"{min(rf):.0f} - {max(rf):.0f}" if rf else "-"
        print(f"{day:11s} {kind:6s} {len(rows):6d} {len(st):6d} {len(rf):5d} "
              f"{len(rj):6d} {len(rs):6d} {st_range:>19s} {rf_range:>19s}")
    st_all = [f["H_m"] for f in clean]
    rf_all = [f["h_ref"] for f in reference]
    print()
    print(f"stereo clean: n={len(st_all)} range {min(st_all):.1f}-{max(st_all):.1f} m "
          f"median {np.median(st_all):.1f} m")
    print(f"reference:    n={len(rf_all)} range {min(rf_all):.1f}-{max(rf_all):.1f} m "
          f"median {np.median(rf_all):.1f} m")
    print(f"rejected fits: n={len(rejected)} range {min(f['H_m'] for f in rejected):.1f}-"
          f"{max(f['H_m'] for f in rejected):.1f} m")

    FIGS.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    # ---------------------------------------------------------------- overview
    fig, ax = plt.subplots(figsize=(13.0, 5.6))
    dates = [dt.date.fromisoformat(d) for d in days]
    # matplotlib date units: datetime.date + timedelta(hours=12) drops the hours, so the
    # day band is one data unit wide around the date itself.
    dnum = [mdates.date2num(d) for d in dates]
    for x, day in zip(dnum, days):
        clear = day in clear_days
        ax.axvspan(x - 0.5, x + 0.5, color=CLEAR_COLOUR if clear else CLOUDY_COLOUR,
                   alpha=0.35, lw=0)
        if clear:
            ax.text(x, 4780, "clear", ha="center", va="top", fontsize=8, color="#7a5b00")

    med_st = []
    med_rf = []
    for day in days:
        st = [f["H_m"] for f in clean if f["day"] == day]
        rf = [f["h_ref"] for f in reference if f["day"] == day]
        med_st.append(float(np.median(st)) if st else np.nan)
        med_rf.append(float(np.median(rf)) if rf else np.nan)
    plot_x, plot_st, plot_rf = [], [], []
    for i, x in enumerate(dnum):
        if i and (dates[i] - dates[i - 1]).days > 1:
            plot_x.append(dnum[i - 1] + 0.5)
            plot_st.append(np.nan)
            plot_rf.append(np.nan)
        plot_x.append(x)
        plot_st.append(med_st[i])
        plot_rf.append(med_rf[i])
    ax.plot(plot_x, plot_rf, color=REF_COLOUR, lw=1.0, marker="s", ms=5,
            label="ceilometer H1, daily median")
    ax.plot(plot_x, plot_st, color=STEREO_COLOUR, lw=1.0, marker="o", ms=5,
            label="stereo height, daily median")
    for x, v in zip(dnum, med_st):
        if not np.isfinite(v):
            ax.annotate("no data", (x, 120), ha="center", va="bottom", fontsize=8, color="#6b7280")
    ax.set_ylim(0, 5000)
    ax.set_xlim(dnum[0] - 1, dnum[-1] + 1)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.set_xlabel("Date (UTC)")
    ax.set_ylabel("Height, m")
    ax.set_title("Daily medians of the stereo height and the ceilometer H1, 23 days (2025-05-15 .. 2025-06-09)")
    handles, labels = ax.get_legend_handles_labels()
    handles += [Patch(facecolor=CLEAR_COLOUR, alpha=0.5, label="clear day"),
                Patch(facecolor=CLOUDY_COLOUR, alpha=0.5, label="cloudy day")]
    ax.legend(handles=handles, loc="upper right", fontsize=8, ncol=2)
    ax.grid(axis="y", color="0.85", lw=0.7)
    fig.text(0.01, 0.01,
             f"stereo: {len(clean)} cloud-flagged frames of {len(frames)}, "
             f"{min(st_all):.0f}-{max(st_all):.0f} m; ceilometer: {len(reference)} valid H1 slots, "
             f"{min(rf_all):.0f}-{max(rf_all):.0f} m. Line breaks where a day has no value.",
             fontsize=8, color="#4b5563")
    path = FIGS / "stereo_ceilometer_overview.png"
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path.relative_to(REPO))

    # ---------------------------------------------------------------- detail days
    for day in DETAIL_DAYS:
        rows = by_day[day]
        clear = day in clear_days
        t0 = day_start(day)
        t_h = np.array([(f["t"] - t0) / 3600.0 for f in rows])
        st_y = np.array([f["H_m"] if cloud_flagged(f) and f.get("h_ref") is not None else np.nan
                         for f in rows], float)
        rf_y = np.array([f["h_ref"] if f.get("h_ref") is not None else np.nan for f in rows], float)
        rej = [(f["t"], f["H_m"]) for f in rows
               if isinstance(f.get("H_m"), (int, float)) and not cloud_flagged(f)]
        ref_t = [(f["t"] - t0) / 3600.0 for f in rows if not isinstance(f.get("H_m"), (int, float))]

        fig, ax = plt.subplots(figsize=(13.0, 6.0))
        ax.plot(t_h, rf_y, color=REF_COLOUR, lw=1.0, marker="s", ms=2.2,
                label="ceilometer H1 (reference, all valid slots)")
        ax.plot(t_h, st_y, color=STEREO_COLOUR, lw=1.0, marker="o", ms=2.8,
                label="stereo height (cloud-flagged only)")
        if rej:
            ax.scatter([(t - t0) / 3600.0 for t, _ in rej], [h for _, h in rej],
                       marker="x", s=18, lw=0.8, color=REJECT_COLOUR, alpha=0.75,
                       label=f"rejected stereo fit (cloud flag off), n={len(rej)}")
        if ref_t:
            ax.plot(ref_t, np.full(len(ref_t), 0.012), marker="|", ls="none", ms=8,
                    color="#374151", alpha=0.8, transform=ax.get_xaxis_transform(),
                    clip_on=False, label=f"refused frame (few matches), n={len(ref_t)}")
        ax.axhline(H_ACCEPTED_M, color="0.55", ls=":", lw=0.9)
        ax.axhline(H_FIT_BOUND_M, color="0.55", ls=":", lw=0.9)
        ax.text(16.45, H_ACCEPTED_M, "accepted ceiling 10 000 m", ha="right", va="bottom",
                fontsize=7, color="0.45")
        ax.text(16.45, H_FIT_BOUND_M, "stereo fit bound 20 000 m", ha="right", va="bottom",
                fontsize=7, color="0.45")
        ax.set_xlim(7.5, 16.5)
        ax.set_ylim(0, Y_MAX_M)
        ax.set_xticks(range(8, 17))
        ax.set_xlabel("Time (UTC), h")
        ax.set_ylabel("Height, m")
        n_st = int(np.isfinite(st_y).sum())
        n_rf = int(np.isfinite(rf_y).sum())
        ax.set_title(f"{day} - {'clear' if clear else 'cloudy'} day: stereo n={n_st}, "
                     f"reference n={n_rf}, rejected fits n={len(rej)}, refused frames n={len(ref_t)}\n"
                     "lines break at every frame without a value; no smoothing or interpolation",
                     fontsize=10)
        if n_st == 0 and n_rf == 0:
            ax.text(12.0, 10000, "no stereo and no reference value on this day",
                    ha="center", va="center", fontsize=12, color="#6b7280")
        ax.grid(color="0.88", lw=0.6)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.95)
        path = FIGS / f"stereo_ceilometer_{day}.png"
        fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("wrote", path.relative_to(REPO))

    return 0


if __name__ == "__main__":
    sys.exit(main())