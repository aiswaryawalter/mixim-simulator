#!/usr/bin/env python3
"""Entropy progression over time, averaged over repetitions.

Reads every summary_*.csv manifest in --dir (written by run-sweep.py), bins each
run's per-message Entropy by arrival time (default) or send time (--x sent),
takes the mean per bin per run, then averages the runs: mean line + 95% CI band
across repetitions. One line per group (scenario x corruption x swept settings).
The drain window (t >= sim_duration: no new Real messages) is shaded.

Outputs, next to the manifests unless --out is given:
  entropy_progression_<x>_bin<bin>.png
  entropy_progression_<x>_bin<bin>.csv  (group, bin_start, bin_mid, mean, ci95, n_runs, msgs_per_run)

Only Real messages are binned by default; --include-client-dummies adds
ClientDummy rows (they get their own entropy rows, see CLAUDE.md).

    python plot-progression.py --dir files/transition-baseline-nodummy --bin 0.25
"""
from __future__ import annotations

import argparse
import glob
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reference palette (dataviz skill): blue ramp for series, neutral inks.
SERIES = ["#1b64be", "#84b9f3", "#338ced", "#0e3d7e"]
INK, INK2, GRID, AXIS, DRAIN_FILL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"

GROUP_COLS = ["scenario", "corrupt_mixes", "dummy_schedule", "burst_rho", "burst_duration",
              "alpha", "drain", "msg_delivery_percent"]


def group_label(r: pd.Series) -> str:
    parts = [r["scenario"], f"C{r['corrupt_mixes']}"]
    if r["dummy_schedule"]:
        parts.append(r["dummy_schedule"])
    if r["burst_rho"]:
        parts.append(f"burst_rho={r['burst_rho']} dur={r['burst_duration']}")
    if r["alpha"]:
        parts.append(f"alpha={r['alpha']}")
    if r["drain"] == "True":
        parts.append(f"drain {r['msg_delivery_percent']}%")
    return ", ".join(parts)


def bin_runs(runs: list[pd.DataFrame], edges: np.ndarray):
    """Per-run bin means -> (mean across runs, 95% CI, runs per bin, msgs per bin per run)."""
    nb = len(edges) - 1
    means = np.full((len(runs), nb), np.nan)
    counts = np.zeros((len(runs), nb))
    for i, e in enumerate(runs):
        e = e.dropna(subset=["Entropy"])
        idx = np.digitize(e["t"].to_numpy(), edges) - 1
        ok = (idx >= 0) & (idx < nb)
        g = pd.Series(e["Entropy"].to_numpy()[ok]).groupby(idx[ok])
        m, c = g.mean(), g.size()
        means[i, m.index] = m.to_numpy()
        counts[i, c.index] = c.to_numpy()
    n = (~np.isnan(means)).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN bins
        mu = np.nanmean(means, axis=0)
        ci = np.where(n > 1, 1.96 * np.nanstd(means, axis=0, ddof=1) / np.sqrt(n), np.nan)
    return mu, ci, n, counts.mean(axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="directory holding summary_*.csv and the run files")
    ap.add_argument("--bin", type=float, default=0.25)
    ap.add_argument("--x", choices=["arrival", "sent"], default="arrival")
    ap.add_argument("--include-client-dummies", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--xmin", type=float, default=None,
                    help="zoom: start the x axis here (e.g. 17 to look at the drain window)")
    args = ap.parse_args()

    d = Path(args.dir).resolve()
    out = Path(args.out).resolve() if args.out else d
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(d / "summary_*.csv")))
    if not files:
        raise SystemExit(f"no summary_*.csv in {d}")
    man = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files], ignore_index=True)
    man = man[man["failed"] == "0"].drop_duplicates(subset=["entropy"]).copy()
    for c in GROUP_COLS:
        if c not in man.columns:
            man[c] = ""
    man["group"] = man.apply(group_label, axis=1)

    tcol = "TimeReceived" if args.x == "arrival" else "TimeLeft"
    keep = {"Real", "ClientDummy"} if args.include_client_dummies else {"Real"}
    runs, sim_durations, end_times = {}, [], []
    for _, r in man.iterrows():
        e = pd.read_csv(r["entropy"])
        e = e[e["MessageType"].isin(keep)][[tcol, "Entropy"]].rename(columns={tcol: "t"})
        runs.setdefault(r["group"], []).append(e)
        if r.get("run_meta") and Path(r["run_meta"]).exists():
            meta = json.loads(Path(r["run_meta"]).read_text())
            sim_durations.append(meta["sim_duration_config"])
            end_times.append(meta["sim_end_time"])
    t_max = max(float(e["t"].max()) for rs in runs.values() for e in rs)
    edges = np.arange(0.0, np.ceil(t_max / args.bin) * args.bin + args.bin / 2, args.bin)
    sim_duration = float(np.median(sim_durations)) if sim_durations else 20.0
    drained = (man["drain"] == "True").any()

    rows = []
    for g, rs in runs.items():
        mu, ci, n, per_run = bin_runs(rs, edges)
        rows.append(pd.DataFrame({"group": g, "bin_start": edges[:-1], "bin_mid": edges[:-1] + args.bin / 2,
                                  "mean": mu, "ci95": ci, "n_runs": n, "msgs_per_run": per_run}))
    res = pd.concat(rows, ignore_index=True)
    # Plot a bin only if at least half the runs have data in it (the CSV keeps all).
    full = res.groupby("group")["n_runs"].transform("max")
    res["plotted"] = res["n_runs"] >= np.ceil(full / 2)
    stem = f"entropy_progression_{args.x}_bin{args.bin:g}"
    res.to_csv(out / f"{stem}.csv", index=False)
    if args.xmin is not None:
        stem += f"_from{args.xmin:g}"

    # Figure: mean entropy per bin (messages per bin stay in the CSV).
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, ax = plt.subplots(figsize=(10, 5))
    for a in (ax,):
        if drained:
            a.axvspan(sim_duration, edges[-1], color=DRAIN_FILL, zorder=0, lw=0)
        a.axvline(sim_duration, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
        a.grid(axis="y", color=GRID, lw=0.6)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)

    groups = list(runs)
    for i, g in enumerate(groups):
        r = res[(res["group"] == g) & res["plotted"]]
        col = SERIES[i % len(SERIES)]
        ax.fill_between(r["bin_mid"], r["mean"] - r["ci95"], r["mean"] + r["ci95"],
                        color=col, alpha=0.2, lw=0, zorder=2)
        ax.plot(r["bin_mid"], r["mean"], color=col, lw=2, zorder=3, label=g)

    what = "arrival" if args.x == "arrival" else "send"
    title = groups[0] if len(groups) == 1 else "Entropy progression"
    ax.set_title(f"{title}: mean entropy per {args.bin:g}-unit bin, by {what} time",
                 loc="left", fontsize=12, color=INK, pad=34)
    note = f"mean of {int(res['n_runs'].max())} runs; band = 95% CI across runs; dashed line t = {sim_duration:g}"
    if drained:
        note += ": real traffic stops, shaded = drain"
        if end_times:
            note += f"\nruns ended at t = {min(end_times):.2f}–{max(end_times):.2f}, once {man['msg_delivery_percent'].iloc[0]}% of real messages were delivered"
    ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
    ax.set_ylabel("Entropy (bits)")
    ax.set_xlabel(f"{what.capitalize()} time (simulation units)")
    if len(groups) > 1:
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_xlim(args.xmin or 0, edges[-1])
    if args.xmin is None:
        ax.set_ylim(bottom=0)
    else:
        # Zoom: fit the y range to the visible bins so the drain dip is readable.
        vis = res[res["bin_mid"] >= args.xmin]
        lo = np.nanmin(vis["mean"] - vis["ci95"].fillna(0))
        hi = np.nanmax(vis["mean"] + vis["ci95"].fillna(0))
        pad = 0.1 * (hi - lo or 1)
        ax.set_ylim(lo - pad, hi + pad)
        # Direct labels: bin means in the drain window.
        for g in groups:
            r = res[(res["group"] == g) & (res["bin_start"] >= sim_duration) & (res["n_runs"] > 0)]
            for _, b in r.iterrows():
                ax.annotate(f"{b['mean']:.2f}" + ("" if b["n_runs"] == r["n_runs"].max() else f"\n({int(b['n_runs'])} runs)"),
                            (b["bin_mid"], b["mean"]), textcoords="offset points", xytext=(10, 6),
                            ha="left", fontsize=8, color=INK2)
    fig.savefig(out / f"{stem}.png", dpi=180, bbox_inches="tight", facecolor="white")
    print(f"wrote {out / (stem + '.png')} and .csv ({len(groups)} group(s), {len(man)} runs, "
          f"{len(edges) - 1} bins, last arrival {t_max:.3f})")


if __name__ == "__main__":
    main()
