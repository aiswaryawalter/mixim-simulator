#!/usr/bin/env python3
"""Figures for a run-corrupt.py sweep.

Merges every files/corrupt/summary_corrupt_*.csv (or reads the one passed as
argv[1]) and the per-run snapshots it points at. Writes PNGs to
files/corrupt/plots/<timestamp>/.

Unlike plot.py this reads the manifest rather than globbing filenames, so it
works at any M and averages across repetitions. Scenarios are plotted in a
fixed order with fixed colours; any scenario absent from the merged manifests
is simply absent from the legend.

Usage:
    python plot-corrupt.py                         # all manifests merged, arrival time
    python plot-corrupt.py files/corrupt/summary_corrupt_X.csv
    python plot-corrupt.py --x sent                # progression vs send time
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CORRUPT_DIR = ROOT / "files" / "corrupt"

SCENARIO_ORDER = ["baseline", "client_dummies", "link_based_dummies", "multiple_hop_dummies"]
SCENARIO_LABEL = {
    "baseline": "baseline (no dummies)",
    "client_dummies": "client dummies",
    "link_based_dummies": "link dummies",
    "multiple_hop_dummies": "multi-hop dummies",
}
# Same colours as plot.py so figures from the two sweeps are comparable.
SCENARIO_COLOR = {
    "baseline": "#1f77b4",
    "client_dummies": "#2ca02c",
    "link_based_dummies": "#ff7f0e",
    "multiple_hop_dummies": "#d62728",
}
CORRUPT_CMAP = plt.get_cmap("viridis")
# Per-corruption-level colours for the by-scenario grid (blue -> salmon -> red
# -> dark red, for C = 0/3/6/9); falls back to CORRUPT_CMAP past four levels.
CORRUPT_LEVEL_COLOR = ["#1f5fbf", "#f4a582", "#d6604d", "#8b1a1a"]
SCENARIO_TITLE = {
    "baseline": "Baseline",
    "client_dummies": "Client dummies",
    "link_based_dummies": "Link-based dummies",
    "multiple_hop_dummies": "Multiple-hop dummies",
}

# Epoch windows shaded on the progression grid. Entropy for baseline/client
# dummies plateaus by ~t=4; mix dummies keep climbing, so "steady" is a label for
# the traffic regime, not a claim that entropy has converged.
WARMUP_END = 4.0
WINDOW_WARMUP = dict(label="warm-up (0–4)", color="#fdebc8")
WINDOW_STEADY = dict(label="steady",          color="#d9efd3")

TIME_BIN = 0.5      # simulation time units per bin for the progression curves
MIN_PER_BIN = 5     # bins with fewer messages (per rep) are dropped


# --------------------------------------------------------------------------- io

def load_manifest(path: Path | None) -> pd.DataFrame:
    """One explicit manifest, or -- by default -- every summary_corrupt_*.csv in
    files/corrupt/ merged. Scenarios are often run as separate jobs (each writes
    its own manifest), so merging is what makes them land on the same figure.
    If the same (scenario, corrupt_mixes, repetition) appears in several
    manifests, the newest wins."""
    if path is not None:
        paths = [path]
    else:
        paths = sorted(CORRUPT_DIR.glob("summary_corrupt_*.csv"))  # timestamp in name -> chronological
        if not paths:
            sys.exit(f"no summary_corrupt_*.csv in {CORRUPT_DIR}")
    frames = [pd.read_csv(p) for p in paths]
    m = pd.concat(frames, ignore_index=True)
    before = len(m)
    m = m.drop_duplicates(subset=["scenario", "corrupt_mixes", "repetition"], keep="last").reset_index(drop=True)
    m["mean_entropy"] = m["mean_entropy"].astype(float)
    m["corrupt_mixes"] = m["corrupt_mixes"].astype(int)
    for p, f in zip(paths, frames):
        print(f"manifest: {p.name}  ({len(f)} runs, scenarios: {sorted(f['scenario'].unique())})")
    if before != len(m):
        print(f"  {before - len(m)} duplicate (scenario, corrupt, rep) rows superseded by newer manifests")
    return m


def scenarios_present(m: pd.DataFrame) -> list[str]:
    present = [s for s in SCENARIO_ORDER if s in set(m["scenario"])]
    extra = sorted(set(m["scenario"]) - set(SCENARIO_ORDER))
    return present + extra


def read_e2e(m: pd.DataFrame) -> str:
    """E2E from the first run's config snapshot (run-corrupt.py copies it per run).
    Returns '?' for manifests that predate the snapshot."""
    import configparser
    for pth in m.get("config", pd.Series(dtype=str)).dropna():
        if isinstance(pth, str) and pth and Path(pth).exists():
            c = configparser.ConfigParser(); c.read(pth)
            try:
                return c["TOPOLOGY"]["E2E"]
            except KeyError:
                pass
    return "?"


def load_entropy(row: pd.Series) -> pd.DataFrame:
    df = pd.read_csv(row["entropy"])
    return df[["Entropy", "MessageID", "TimeLeft", "TimeReceived"]]


# ---------------------------------------------------------------- progression

def binned_progression(m: pd.DataFrame, x_col: str) -> pd.DataFrame:
    """Per (scenario, corrupt, bin): mean and sd across repetitions of the
    per-repetition bin mean. The sd is rep-to-rep variability, which is the
    honest error bar here -- message-level spread within a bin is much wider
    and is a property of the metric, not of the estimate."""
    rows = []
    for _, r in m.iterrows():
        e = load_entropy(r)
        e["bin"] = np.floor(e[x_col] / TIME_BIN) * TIME_BIN
        g = e.groupby("bin")["Entropy"].agg(["mean", "count"])
        g = g[g["count"] >= MIN_PER_BIN]
        for b, s in g.iterrows():
            rows.append(dict(scenario=r["scenario"], corrupt=r["corrupt_mixes"],
                             rep=r["repetition"], bin=b, entropy=s["mean"]))
    per_rep = pd.DataFrame(rows)
    return (per_rep.groupby(["scenario", "corrupt", "bin"])["entropy"]
                   .agg(mean="mean", sd="std", n="count").reset_index())


def _band(ax, d, col, label):
    ax.plot(d["bin"], d["mean"], color=col, lw=1.8, label=label)
    sd = d["sd"].fillna(0)
    ax.fill_between(d["bin"], d["mean"] - sd, d["mean"] + sd, color=col, alpha=0.15, lw=0)


def plot_progression_by_corruption(prog, scen, x_label, out: Path):
    levels = sorted(prog["corrupt"].unique())
    fig, axes = plt.subplots(1, len(levels), figsize=(5.2 * len(levels), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, levels):
        for s in scen:
            d = prog[(prog.scenario == s) & (prog.corrupt == c)].sort_values("bin")
            if not d.empty:
                _band(ax, d, SCENARIO_COLOR.get(s), SCENARIO_LABEL.get(s, s))
        ax.set_title(f"corrupt_mixes = {c}")
        ax.set_xlabel(x_label)
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("entropy (bits)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Entropy progression over the epoch, by corruption level  (band = ±1 sd across repetitions)",
                 y=0.90, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    fig.savefig(out, dpi=170); plt.close(fig)


def plot_progression_by_scenario(prog, scen, x_label, e2e, out: Path):
    """One panel per scenario, one line per corruption level, so the effect of
    increasing corruption is read within each strategy. Panels do NOT share a
    y-axis: the scenarios sit 3-4 bits apart and a shared scale would flatten
    the within-panel differences that this figure exists to show. Both epoch
    windows are shaded; the corruption legend is per panel, the window legend
    is drawn once."""
    from matplotlib.patches import Patch
    levels = sorted(prog["corrupt"].unique())
    ncols = 2
    nrows = int(np.ceil(len(scen) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.4 * ncols, 4.5 * nrows))
    axes = np.atleast_1d(axes).flatten()
    xmax = float(prog["bin"].max()) + TIME_BIN

    for ax, s in zip(axes, scen):
        # windows first so they sit behind the lines; axvspan is in axes-fraction
        # on y, so it does not disturb the per-panel autoscale
        ax.axvspan(0, WARMUP_END, color=WINDOW_WARMUP["color"], lw=0, zorder=0)
        ax.axvspan(WARMUP_END, xmax, color=WINDOW_STEADY["color"], lw=0, zorder=0)
        for i, c in enumerate(levels):
            d = prog[(prog.scenario == s) & (prog.corrupt == c)].sort_values("bin")
            if d.empty:
                continue
            col = (CORRUPT_LEVEL_COLOR[i] if i < len(CORRUPT_LEVEL_COLOR)
                   else CORRUPT_CMAP(0.15 + 0.7 * i / max(len(levels) - 1, 1)))
            ax.plot(d["bin"], d["mean"], color=col, lw=2.4, label=f"corrupt={c}", zorder=3)
            sd = d["sd"].fillna(0)
            ax.fill_between(d["bin"], d["mean"] - sd, d["mean"] + sd, color=col, alpha=0.18, lw=0, zorder=2)
        ax.set_title(SCENARIO_TITLE.get(s, SCENARIO_LABEL.get(s, s)))
        ax.set_xlabel(x_label)
        ax.set_ylabel("Entropy (bits)")
        ax.set_xlim(0, xmax)
        ax.grid(True, alpha=0.3, zorder=1)
        ax.legend(loc="best", fontsize=9, framealpha=0.9)
    for ax in axes[len(scen):]:
        ax.axis("off")

    fig.legend(handles=[Patch(color=WINDOW_WARMUP["color"], label=WINDOW_WARMUP["label"]),
                        Patch(color=WINDOW_STEADY["color"], label=WINDOW_STEADY["label"])],
               loc="upper right", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.99, 0.985))
    fig.suptitle(f"Effect of corruption level on entropy (E2E={e2e})", fontsize=13, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out, dpi=170); plt.close(fig)


# ------------------------------------------------------------------ summaries

def plot_entropy_vs_corruption(m, scen, out: Path):
    g = m.groupby(["scenario", "corrupt_mixes"])["mean_entropy"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for s in scen:
        d = g[g.scenario == s].sort_values("corrupt_mixes")
        ax.errorbar(d["corrupt_mixes"], d["mean"], yerr=d["std"], marker="o", capsize=3,
                    color=SCENARIO_COLOR.get(s), lw=1.8, label=SCENARIO_LABEL.get(s, s))
    ax.set_xlabel("corrupt_mixes")
    ax.set_ylabel("mean entropy (bits)")
    ax.set_xticks(sorted(m["corrupt_mixes"].unique()))
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    ax.set_title("Mean entropy vs corruption  (error bar = ±1 sd over repetitions)", fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=170); plt.close(fig)


def plot_entropy_distribution(m, scen, out: Path):
    """Per-message entropy distributions, pooled across repetitions. This is the
    view CLAUDE.md asks for: client_dummies has a different row population
    (its dummies are received), so compare shapes, not just means."""
    levels = sorted(m["corrupt_mixes"].unique())
    fig, axes = plt.subplots(1, len(levels), figsize=(5.0 * len(levels), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, levels):
        data, labels, colors = [], [], []
        for s in scen:
            rows = m[(m.scenario == s) & (m.corrupt_mixes == c)]
            if rows.empty:
                continue
            vals = pd.concat([load_entropy(r)["Entropy"] for _, r in rows.iterrows()])
            data.append(vals.values); labels.append(SCENARIO_LABEL.get(s, s)); colors.append(SCENARIO_COLOR.get(s))
        parts = ax.violinplot(data, showmedians=True, showextrema=False)
        for body, col in zip(parts["bodies"], colors):
            body.set_facecolor(col); body.set_alpha(0.55)
        parts["cmedians"].set_color("black")
        ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_title(f"corrupt_mixes = {c}")
        ax.grid(True, axis="y", alpha=0.25)
    axes[0].set_ylabel("per-message entropy (bits)")
    fig.suptitle("Per-message entropy distribution (all repetitions pooled; line = median)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(out, dpi=170); plt.close(fig)


def plot_link_load(m, scen, out: Path):
    g = (m.groupby(["scenario", "corrupt_mixes"])[["avg_real_per_link", "avg_dummy_per_link"]]
          .agg(["mean", "std"]).reset_index())
    g.columns = ["scenario", "corrupt", "real_mean", "real_sd", "dummy_mean", "dummy_sd"]
    levels = sorted(m["corrupt_mixes"].unique())
    x = np.arange(len(levels)); w = 0.8 / max(len(scen), 1)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for i, s in enumerate(scen):
        d = g[g.scenario == s].set_index("corrupt").reindex(levels)
        pos = x + (i - (len(scen) - 1) / 2) * w
        ax.bar(pos, d["real_mean"], w, color="#bbbbbb", edgecolor="none",
               label="real traffic" if i == 0 else None)
        ax.bar(pos, d["dummy_mean"], w, bottom=d["real_mean"], color=SCENARIO_COLOR.get(s),
               yerr=d["dummy_sd"], capsize=2, label=SCENARIO_LABEL.get(s, s))
    ax.set_xticks(x); ax.set_xticklabels([f"corrupt_mixes = {c}" for c in levels])
    ax.set_ylabel("messages per mix→mix link (whole epoch)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Link load: real (grey) + dummy (coloured), per scenario and corruption level", fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=170); plt.close(fig)


def plot_entropy_vs_load(m, scen, out: Path):
    """The trade-off figure: anonymity gained per unit of dummy load."""
    g = (m.groupby(["scenario", "corrupt_mixes"])
          .agg(e=("mean_entropy", "mean"), e_sd=("mean_entropy", "std"),
               d=("avg_dummy_per_link", "mean"), d_sd=("avg_dummy_per_link", "std")).reset_index())
    levels = sorted(m["corrupt_mixes"].unique())
    markers = ["o", "s", "^", "D", "v"]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for s in scen:
        for i, c in enumerate(levels):
            r = g[(g.scenario == s) & (g.corrupt_mixes == c)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.errorbar(r["d"], r["e"], xerr=r["d_sd"], yerr=r["e_sd"], fmt=markers[i % len(markers)],
                        color=SCENARIO_COLOR.get(s), capsize=2, ms=7,
                        label=SCENARIO_LABEL.get(s, s) if i == 0 else None)
    for i, c in enumerate(levels):
        ax.scatter([], [], marker=markers[i % len(markers)], color="black", label=f"corrupt_mixes = {c}")
    ax.set_xlabel("dummy messages per mix→mix link")
    ax.set_ylabel("mean entropy (bits)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Anonymity vs cover-traffic cost", fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=170); plt.close(fig)


def plot_corruption_map(m, out: Path):
    """Which mixes were actually corrupt, as a frequency across repetitions.
    Under balanced_corruption=False placement is random and front-loaded;
    this is where that shows."""
    levels = sorted(m["corrupt_mixes"].unique())
    fig, axes = plt.subplots(1, len(levels), figsize=(4.6 * len(levels), 3.6))
    axes = np.atleast_1d(axes)
    im = None
    for ax, c in zip(axes, levels):
        mats = []
        for _, r in m[m.corrupt_mixes == c].iterrows():
            if not isinstance(r["corruption"], str) or not r["corruption"]:
                continue
            cm = pd.read_csv(r["corruption"])
            L = int(cm["Layer"].max()); M = int(cm.groupby("Layer").size().max())
            mat = np.zeros((L, M))
            for _, x in cm.iterrows():
                mat[int(x["Layer"]) - 1, (int(x["MixID"]) - 1) % M] = float(x["Corrupt"])
            mats.append(mat)
        if not mats:
            ax.set_visible(False); continue
        freq = np.mean(mats, axis=0)
        im = ax.imshow(freq, vmin=0, vmax=1, cmap="Reds", aspect="auto")
        ax.set_title(f"corrupt_mixes = {c}   (avg built: {np.sum(freq):.1f})")
        ax.set_xlabel("mix position in layer"); ax.set_ylabel("layer")
        ax.set_yticks(range(freq.shape[0])); ax.set_yticklabels(range(1, freq.shape[0] + 1))
        ax.set_xticks(range(freq.shape[1])); ax.set_xticklabels(range(1, freq.shape[1] + 1))
    if im is not None:
        fig.colorbar(im, ax=axes.tolist(), label="fraction of repetitions corrupt", shrink=0.85)
    fig.suptitle("Corruption placement actually built (from Corruption.csv)", fontsize=11)
    fig.savefig(out, dpi=170, bbox_inches="tight"); plt.close(fig)


# ----------------------------------------------------------------------- main

def main() -> None:
    args = list(sys.argv[1:])
    x_col, x_label = "TimeReceived", "Arrival time (s)"
    if "--x" in args:
        i = args.index("--x")
        if args[i + 1] == "sent":
            x_col, x_label = "TimeLeft", "Send time (s)"
        del args[i:i + 2]
    manifest = Path(args[0]) if args else None

    m = load_manifest(manifest)
    scen = scenarios_present(m)
    missing = [s for s in SCENARIO_ORDER if s not in scen]
    if missing:
        print(f"note: scenarios not in this sweep, omitted from all figures: {missing}")

    outdir = CORRUPT_DIR / "plots" / datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir.mkdir(parents=True, exist_ok=True)

    print("binning entropy progression ...")
    prog = binned_progression(m, x_col)
    e2e = read_e2e(m)

    figs = {
        "entropy_progression_by_corruption.png": lambda p: plot_progression_by_corruption(prog, scen, x_label, p),
        "entropy_progression_by_scenario.png":   lambda p: plot_progression_by_scenario(prog, scen, x_label, e2e, p),
        "entropy_vs_corruption.png":             lambda p: plot_entropy_vs_corruption(m, scen, p),
        "entropy_distribution.png":              lambda p: plot_entropy_distribution(m, scen, p),
        "link_load.png":                         lambda p: plot_link_load(m, scen, p),
        "entropy_vs_load.png":                   lambda p: plot_entropy_vs_load(m, scen, p),
        "corruption_map.png":                    lambda p: plot_corruption_map(m, p),
    }
    for name, fn in figs.items():
        fn(outdir / name); print(f"  wrote {outdir / name}")

    # A compact table alongside the figures, so numbers and pictures travel together.
    summ = (m.groupby(["scenario", "corrupt_mixes"])
             .agg(runs=("repetition", "count"), mean_entropy=("mean_entropy", "mean"),
                  sd=("mean_entropy", "std"), real_per_link=("avg_real_per_link", "mean"),
                  dummy_per_link=("avg_dummy_per_link", "mean")).reset_index())
    summ.to_csv(outdir / "summary_table.csv", index=False)
    print(f"  wrote {outdir / 'summary_table.csv'}")


if __name__ == "__main__":
    main()
