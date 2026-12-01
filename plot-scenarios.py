#!/usr/bin/env python3
"""One figure: entropy progression over the run for every scenario in a
run-scenarios.py output directory, averaged over repetitions.

    python plot-scenarios.py [DIR] [--x received|sent] [--bin 0.25] [--out PNG]

DIR defaults to files/scenarios. Reads every summary_corrupt_*.csv manifest in
DIR, bins each run's per-message Entropy by arrival (default) or send time,
averages within a run, then across repetitions (band = +-1 sd when >1 rep).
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

# Fixed order and colour per scenario (reference categorical palette, slots 1-4).
SCENARIOS = [
    ("baseline", "No dummies", "#257de0"),
    ("client_dummies", "Client dummies", "#f47230"),
    ("link_based_dummies", "Link dummies", "#00b894"),
    ("multiple_hop_dummies", "Multi-hop dummies", "#f2a600"),
]

ap = argparse.ArgumentParser()
ap.add_argument("dir", nargs="?", default="files/scenarios")
ap.add_argument("--x", choices=["sent", "received"], default="received")
ap.add_argument("--bin", type=float, default=0.25)
ap.add_argument("--out")
ap.add_argument("--title", help="replace the default descriptive title")
a = ap.parse_args()

d = Path(a.dir)
m = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(d / "summary_corrupt_*.csv")))])
m = m[m["failed"].astype(str) == "0"]
tcol = "TimeLeft" if a.x == "sent" else "TimeReceived"
edges = np.arange(0, 20 + a.bin, a.bin)
mids = (edges[:-1] + edges[1:]) / 2

fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
ends = []
for key, label, color in SCENARIOS:
    runs = m[m["scenario"] == key]
    if runs.empty:
        continue
    per_rep = []
    for _, r in runs.iterrows():
        e = pd.read_csv(r["entropy"])
        g = e.groupby(pd.cut(e[tcol], edges), observed=False)["Entropy"].mean()
        per_rep.append(g.to_numpy())
    arr = np.vstack(per_rep)
    with warnings.catch_warnings():  # bins before the first arrival are empty -> NaN, not drawn
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(arr, axis=0)
    ax.plot(mids, mean, color=color, lw=2, marker="o" if a.bin >= 0.5 else None, ms=4, label=label)
    if len(per_rep) > 1:
        sd = np.nanstd(arr, axis=0)
        ax.fill_between(mids, mean - sd, mean + sd, color=color, alpha=0.15, lw=0)
    last = np.flatnonzero(~np.isnan(mean))[-1]
    ends.append((mean[last], mids[last], f"{mean[last]:.2f}"))

# End-of-line values, nudged apart so close lines don't print on top of each other.
ends.sort()
lo, hi = ax.get_ylim()
gap = (hi - lo) * 0.045
placed = []
for y, x, txt in ends:
    ty = max(y, placed[-1] + gap) if placed else y
    placed.append(ty)
    ax.annotate(txt, (x, y), xytext=(x + 0.35, ty), textcoords="data", va="center",
                fontsize=9, color="#333333")

ax.set_xlabel(f"{'Send' if a.x == 'sent' else 'Arrival'} time (sim units)")
ax.set_ylabel("Entropy (bits)")
ax.set_xlim(0, 21.5)
ax.grid(axis="y", color="#e5e5e5", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="lower right")  # below the curves once they level off
r0 = m.iloc[0]
ax.set_title(a.title or
             f"Entropy progression by scenario  (L={r0.n_layers}, M={r0.l_mixes_per_layer}, "
             f"corrupt={r0.corrupt_mixes}, latency={r0.latency_model}, "
             f"first-hop pause={float(r0.first_hop_pause):g}; mix dummies excluded)",
             fontsize=12 if a.title else 10.5, loc="left")
fig.tight_layout()
out = Path(a.out) if a.out else d / f"entropy_progression_{a.x}.png"
fig.savefig(out)
print(out)
