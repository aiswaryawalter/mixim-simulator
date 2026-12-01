#!/usr/bin/env python3
"""Warm-up vs steady state for one scenario of a run-scenarios.py sweep.

    python plot-warmup.py [DIR] [--scenario baseline] [--bin 0.25] [--title T]

Bins each run's per-message Entropy by arrival time, averages within a run,
then across repetitions -> H_i per bin. epsilon_i = |H_i - H_{i-1}| (the change
INTO bin i from the bin before it).

Steady-state threshold = the largest epsilon seen in the second half of the run
(t >= half the run length) -- i.e. the bin-to-bin noise once the network is
certainly settled, so the threshold is taken from the data, not chosen.
Steady state starts at the first bin from which EVERY later epsilon is <= that
threshold; everything before it is warm-up.

Writes <DIR>/<scenario>_epsilon.csv (one row per bin) and
<DIR>/<scenario>_warmup.png.
"""
import argparse
import glob
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("dir", nargs="?", default="files/scenarios")
ap.add_argument("--scenario", default="baseline")
ap.add_argument("--bin", type=float, default=0.25)
ap.add_argument("--duration", type=float, default=20.0)
ap.add_argument("--title", default="Instant switch – baseline")
a = ap.parse_args()

d = Path(a.dir)
m = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(d / "summary_corrupt_*.csv")))])
m = m[(m["failed"].astype(str) == "0") & (m["scenario"] == a.scenario)]
edges = np.arange(0, a.duration + a.bin, a.bin)
lo, hi = edges[:-1], edges[1:]

per_rep = []
for _, r in m.iterrows():
    e = pd.read_csv(r["entropy"])
    per_rep.append(e.groupby(pd.cut(e["TimeReceived"], edges), observed=False)["Entropy"].mean().to_numpy())
arr = np.vstack(per_rep)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    H = np.nanmean(arr, axis=0)
    sd = np.nanstd(arr, axis=0)
n_reps = (~np.isnan(arr)).sum(axis=0)

eps = np.full_like(H, np.nan)
eps[1:] = np.abs(np.diff(H))

half = lo >= a.duration / 2
threshold = float(np.nanmax(eps[half]))
# First bin i such that every eps from i onwards is <= threshold.
above = np.where(np.nan_to_num(eps, nan=np.inf) > threshold)[0]
steady_i = int(above[-1]) + 1 if len(above) else 0
t_steady = lo[steady_i]
phase = np.where(np.arange(len(H)) < steady_i, "warm-up", "steady")

out_csv = d / f"{a.scenario}_epsilon.csv"
pd.DataFrame({
    "bin_start": lo, "bin_end": hi, "entropy_mean": H, "entropy_sd": sd,
    "reps_with_data": n_reps, "epsilon": eps, "phase": phase,
}).to_csv(out_csv, index=False, float_format="%.6f")

steady_H = H[steady_i:]
print(f"{a.scenario}: {len(per_rep)} reps, threshold (max eps for t >= {a.duration / 2:g}) = {threshold:.4f} bits")
print(f"warm-up 0 - {t_steady:g}, steady {t_steady:g} - {a.duration:g}; "
      f"steady mean H = {np.nanmean(steady_H):.3f} bits, steady mean eps = {np.nanmean(eps[steady_i:]):.4f}")
print(out_csv)

# ---- figure: entropy with shaded phases (top), epsilon vs threshold (bottom)
WARM, STEADY, LINE = "#fde3d3", "#d4f1e9", "#257de0"
fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 6.4), dpi=150, sharex=True,
                              gridspec_kw={"height_ratios": [2.6, 1]})
for axis in (ax, ax2):
    axis.axvspan(0, t_steady, color=WARM, lw=0)
    axis.axvspan(t_steady, a.duration, color=STEADY, lw=0)
    for s in ("top", "right"):
        axis.spines[s].set_visible(False)

mids = (lo + hi) / 2
ax.fill_between(mids, H - sd, H + sd, color=LINE, alpha=0.18, lw=0)
ax.plot(mids, H, color=LINE, lw=2)
ax.axvline(t_steady, color="#555555", lw=1, ls="--")
ax.set_ylabel("Entropy (bits)")
ax.set_ylim(bottom=0)
ax.grid(axis="y", color="#ffffff", lw=0.8)
ytop = ax.get_ylim()[1]
ax.text(t_steady / 2, ytop * 0.06, "warm-up", ha="center", fontsize=10, color="#333333")
ax.text((t_steady + a.duration) / 2, ytop * 0.06,
        f"steady state  (mean {np.nanmean(steady_H):.2f} bits)", ha="center", fontsize=10, color="#333333")
ax.annotate(f"steady from t = {t_steady:g}", (t_steady, H[steady_i]), xytext=(t_steady + 1.2, H[steady_i] - 2.2),
            fontsize=9, color="#333333", arrowprops=dict(arrowstyle="-", color="#555555", lw=0.8))
ax.set_title(a.title, fontsize=12, loc="left")

ax2.plot(mids, eps, color="#333333", lw=1.2)
ax2.axhline(threshold, color="#555555", lw=1, ls=":")
ax2.text(a.duration, threshold, f" threshold {threshold:.3f}", va="bottom", ha="right", fontsize=8.5, color="#333333")
ax2.axvline(t_steady, color="#555555", lw=1, ls="--")
ax2.set_yscale("log")
ax2.set_ylabel("ε (bits)")
ax2.set_xlabel("Arrival time (sim units)")
ax2.set_xlim(0, a.duration)

fig.tight_layout()
out_png = d / f"{a.scenario}_warmup.png"
fig.savefig(out_png)
print(out_png)
