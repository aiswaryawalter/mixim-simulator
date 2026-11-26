#!/usr/bin/env python3
"""Constant vs Nym link latency, with and without the 2-unit first-hop pause.

Reads every files/nym_latency/summary_corrupt_*.csv written by run-corrupt.py
(LATENCY_MODELS x FIRST_HOP_PAUSES) and answers one question: does switching
mix->mix links from a constant 0.05 to measured Nym delays change the results?

Outputs (files/nym_latency/compare/<timestamp>/):
  latency_table.csv          per (scenario, C, pause): constant vs nym mean +- sd,
                             nym - constant, and Welch's 95% CI on that difference
  entropy_vs_corruption.png  mean entropy vs corrupt_mixes, one panel per scenario
  link_load.png              mix-mix messages per link vs corrupt_mixes
  entropy_ecdf.png           per-message entropy distribution (pooled over reps)

Colour = latency model (blue constant, orange nym); line style = pause
(solid 2, dashed 0). The pause is a separate comparison, so the table compares
latency models within each pause setting, never across.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parent
DIR = ROOT / "files" / "nym_latency"

COLOR = {"constant": "#2a78d6", "nym": "#eb6834"}
DASH = {2.0: "-", 0.0: "--"}
MARKER = {2.0: "o", 0.0: "s"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SCEN_ORDER = ["baseline", "client_dummies", "link_based_dummies", "multiple_hop_dummies"]
METRICS = ["mean_entropy", "avg_real_per_link", "avg_dummy_per_link"]


def load(directory: Path) -> pd.DataFrame:
    paths = sorted(directory.glob("summary_corrupt_*.csv"))
    if not paths:
        sys.exit(f"no summary_corrupt_*.csv in {directory}")
    m = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    m = m[m["failed"].astype(str) == "0"]
    key = ["scenario", "corrupt_mixes", "latency_model", "first_hop_pause", "repetition"]
    m = m.drop_duplicates(subset=key, keep="last").reset_index(drop=True)
    m["first_hop_pause"] = m["first_hop_pause"].astype(float)
    for c in METRICS:
        m[c] = m[c].astype(float)
    print(f"{len(paths)} manifest(s), {len(m)} runs")
    return m


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


def welch(a: np.ndarray, b: np.ndarray):
    """nym - constant difference with Welch's 95% CI and p-value."""
    diff = b.mean() - a.mean()
    if len(a) < 2 or len(b) < 2:
        return diff, np.nan, np.nan, np.nan
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    if se == 0:
        return diff, diff, diff, np.nan
    dof = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = stats.t.ppf(0.975, dof) * se
    p = stats.ttest_ind(b, a, equal_var=False).pvalue
    return diff, diff - h, diff + h, p


def table(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scen, c, pause), g in m.groupby(["scenario", "corrupt_mixes", "first_hop_pause"]):
        row = {"scenario": scen, "corrupt_mixes": c, "first_hop_pause": pause}
        for metric in METRICS:
            a = g[g.latency_model == "constant"][metric].to_numpy()
            b = g[g.latency_model == "nym"][metric].to_numpy()
            row[f"n_constant"], row[f"n_nym"] = len(a), len(b)
            row[f"{metric}_constant"] = f"{a.mean():.3f} ± {a.std(ddof=1):.3f}" if len(a) > 1 else ""
            row[f"{metric}_nym"] = f"{b.mean():.3f} ± {b.std(ddof=1):.3f}" if len(b) > 1 else ""
            if len(a) and len(b):
                d, lo, hi, p = welch(a, b)
                row[f"{metric}_diff"] = round(d, 4)
                row[f"{metric}_diff_ci95"] = f"[{lo:.3f}, {hi:.3f}]"
                row[f"{metric}_p"] = round(p, 3) if not np.isnan(p) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def scenarios(m):
    return [s for s in SCEN_ORDER if s in set(m.scenario)] + sorted(set(m.scenario) - set(SCEN_ORDER))


def legend(fig, pauses):
    handles = [plt.Line2D([], [], color=COLOR[lat], linestyle=DASH[p], marker=MARKER[p], linewidth=2,
                          markersize=7, label=f"{lat}, pause {p:g}")
               for lat in ("constant", "nym") for p in pauses]
    # below the panels so it never collides with the suptitle
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles),
               frameon=False, fontsize=9, labelcolor=INK)


def plot_vs_corruption(m, metric, ylabel, title, out: Path):
    scen = scenarios(m)
    pauses = sorted(m.first_hop_pause.unique(), reverse=True)
    fig, axes = plt.subplots(1, len(scen), figsize=(4.2 * len(scen), 3.9), sharey=True, squeeze=False)
    g = (m.groupby(["scenario", "latency_model", "first_hop_pause", "corrupt_mixes"])[metric]
         .agg(["mean", "std"]).reset_index())
    cs = sorted(m.corrupt_mixes.unique())
    nudge = 0.04 * (cs[-1] - cs[0]) if len(cs) > 1 else 0.04
    for ax, s in zip(axes[0], scen):
        for lat in ("constant", "nym"):
            for p in pauses:
                d = g[(g.scenario == s) & (g.latency_model == lat) & (g.first_hop_pause == p)]
                if d.empty:
                    continue
                # spread the four arms side by side so markers and error bars never hide each other
                arm = 2 * (lat == "nym") + (p == pauses[-1]) - 1.5
                x = d.corrupt_mixes + arm * nudge
                ax.errorbar(x, d["mean"], yerr=d["std"], color=COLOR[lat], linestyle=DASH[p],
                            marker=MARKER[p], markersize=7, linewidth=2, capsize=3,
                            markeredgecolor="white", markeredgewidth=1.5)
        ax.set_title(s.replace("_", " "), fontsize=10, color=INK)
        ax.set_xlabel("corrupt mixes", fontsize=9, color=MUTED)
        ax.set_xticks(cs)
        ax.set_xlim(cs[0] - 0.6 if len(cs) > 1 else cs[0] - 0.5, cs[-1] + 0.6 if len(cs) > 1 else cs[0] + 0.5)
        style(ax)
    axes[0][0].set_ylabel(ylabel, fontsize=9, color=MUTED)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    legend(fig, pauses)
    fig.savefig(out, dpi=170, bbox_inches="tight"); plt.close(fig)


def plot_ecdf(m, out: Path):
    """Per-message entropy, pooled over repetitions -- the mean hides shape."""
    scen = scenarios(m)
    cs = sorted(m.corrupt_mixes.unique())
    pauses = sorted(m.first_hop_pause.unique(), reverse=True)
    fig, axes = plt.subplots(len(cs), len(scen), figsize=(4.2 * len(scen), 3.2 * len(cs)),
                             sharex=True, sharey=True, squeeze=False)
    for i, c in enumerate(cs):
        for j, s in enumerate(scen):
            ax = axes[i][j]
            for lat in ("constant", "nym"):
                for p in pauses:
                    runs = m[(m.scenario == s) & (m.corrupt_mixes == c) & (m.latency_model == lat)
                             & (m.first_hop_pause == p)]
                    vals = [pd.read_csv(f)["Entropy"].to_numpy() for f in runs.entropy if isinstance(f, str) and f]
                    if not vals:
                        continue
                    v = np.sort(np.concatenate(vals))
                    ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=COLOR[lat], linestyle=DASH[p],
                            linewidth=2)
            if i == 0:
                ax.set_title(s.replace("_", " "), fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(f"C = {c}\nfraction of messages", fontsize=9, color=MUTED)
            if i == len(cs) - 1:
                ax.set_xlabel("per-message entropy (bits)", fontsize=9, color=MUTED)
            style(ax)
    fig.suptitle("Per-message entropy distribution (ECDF, pooled over repetitions)", fontsize=11, color=INK)
    fig.tight_layout()
    legend(fig, pauses)
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=Path, default=DIR)
    ap.add_argument("--no-ecdf", action="store_true", help="skip the per-message plot (reads every Entropy CSV)")
    args = ap.parse_args()

    m = load(args.dir)
    out = args.dir / "compare" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    t = table(m)
    t.to_csv(out / "latency_table.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(t[["scenario", "corrupt_mixes", "first_hop_pause", "n_constant", "n_nym",
                 "mean_entropy_constant", "mean_entropy_nym", "mean_entropy_diff",
                 "mean_entropy_diff_ci95", "mean_entropy_p"]].to_string(index=False))

    plot_vs_corruption(m, "mean_entropy", "mean entropy (bits)",
                       "Mean entropy: constant vs Nym link latency (mean ± sd over repetitions)",
                       out / "entropy_vs_corruption.png")
    m = m.assign(avg_total_per_link=m.avg_real_per_link + m.avg_dummy_per_link)
    plot_vs_corruption(m, "avg_total_per_link", "messages per mix-mix link",
                       "Link load (real + dummy): constant vs Nym link latency",
                       out / "link_load.png")
    if not args.no_ecdf:
        plot_ecdf(m, out / "entropy_ecdf.png")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
