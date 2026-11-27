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
  progression_by_setting.png entropy over simulation time, one panel per
                             (C, latency, pause), one line per dummy strategy
  progression_by_arm.png     the same data per (C, strategy), one line per
                             latency/pause arm -- does Nym change the curve?
  progression.csv            the binned means behind both progression figures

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
# Strategy colours avoid blue/orange, which mean constant/nym everywhere else here.
# Three sit below 3:1 on white, so each strategy also gets its own line style.
SCEN_COLOR = {"baseline": "#1baf7a", "client_dummies": "#eda100",
              "link_based_dummies": "#e87ba4", "multiple_hop_dummies": "#6250d6"}
SCEN_DASH = {"baseline": "-", "client_dummies": "--", "link_based_dummies": "-.",
             "multiple_hop_dummies": ":"}
SCEN_LABEL = {"baseline": "baseline (no dummies)", "client_dummies": "client dummies",
              "link_based_dummies": "link dummies", "multiple_hop_dummies": "multi-hop dummies"}
TIME_BIN = 0.5      # simulation time units per bin, as in plot-corrupt.py
MIN_PER_BIN = 5     # bins with fewer messages (per run) are dropped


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


def legend(fig, pauses, markers=True):
    handles = [plt.Line2D([], [], color=COLOR[lat], linestyle=DASH[p], marker=MARKER[p] if markers else None,
                          linewidth=2, markersize=7, label=f"{lat}, pause {p:g}")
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


def progression(m: pd.DataFrame, x_col: str) -> pd.DataFrame:
    """Per (scenario, C, latency, pause, bin): mean and sd across repetitions of
    the per-run bin mean -- the same estimator as plot-corrupt.py, so the band is
    run-to-run variability, not message-level spread."""
    rows = []
    for _, r in m.iterrows():
        if not isinstance(r.entropy, str) or not r.entropy:
            continue
        e = pd.read_csv(r.entropy, usecols=["Entropy", x_col])
        e["bin"] = np.floor(e[x_col] / TIME_BIN) * TIME_BIN
        g = e.groupby("bin")["Entropy"].agg(["mean", "count"])
        for b, s in g[g["count"] >= MIN_PER_BIN].iterrows():
            rows.append(dict(scenario=r.scenario, corrupt=r.corrupt_mixes, latency=r.latency_model,
                             pause=r.first_hop_pause, rep=r.repetition, bin=b, entropy=s["mean"]))
    per_run = pd.DataFrame(rows)
    return (per_run.groupby(["scenario", "corrupt", "latency", "pause", "bin"])["entropy"]
                   .agg(mean="mean", sd="std", n="count").reset_index())


def _curve(ax, d, color, dash, label):
    d = d.sort_values("bin")
    ax.plot(d["bin"], d["mean"], color=color, linestyle=dash, linewidth=2, label=label)
    sd = d["sd"].fillna(0)
    ax.fill_between(d["bin"], d["mean"] - sd, d["mean"] + sd, color=color, alpha=0.15, linewidth=0)


def plot_progression_by_setting(prog, x_label, out: Path):
    """Rows = corruption level, columns = (pause, latency) arm, lines = strategy."""
    cs = sorted(prog.corrupt.unique())
    arms = [(p, lat) for p in sorted(prog.pause.unique(), reverse=True) for lat in ("constant", "nym")
            if not prog[(prog.pause == p) & (prog.latency == lat)].empty]
    scen = [s for s in SCEN_ORDER if s in set(prog.scenario)]
    fig, axes = plt.subplots(len(cs), len(arms), figsize=(4.4 * len(arms), 3.3 * len(cs)),
                             sharex=True, sharey=True, squeeze=False)
    for i, c in enumerate(cs):
        for j, (p, lat) in enumerate(arms):
            ax = axes[i][j]
            for s in scen:
                d = prog[(prog.scenario == s) & (prog.corrupt == c) & (prog.latency == lat) & (prog.pause == p)]
                if not d.empty:
                    _curve(ax, d, SCEN_COLOR[s], SCEN_DASH[s], SCEN_LABEL[s])
            if i == 0:
                ax.set_title(f"{lat} latency, pause {p:g}", fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(f"C = {c}\nentropy (bits)", fontsize=9, color=MUTED)
            if i == len(cs) - 1:
                ax.set_xlabel(x_label, fontsize=9, color=MUTED)
            style(ax)
    fig.suptitle("Entropy over simulation time per setting, by dummy strategy "
                 "(band = ±1 sd across repetitions)", fontsize=11, color=INK)
    fig.tight_layout()
    handles = [plt.Line2D([], [], color=SCEN_COLOR[s], linestyle=SCEN_DASH[s], linewidth=2, label=SCEN_LABEL[s])
               for s in scen]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles),
               frameon=False, fontsize=9, labelcolor=INK)
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_progression_per_arm(prog, x_label, outdir: Path):
    """One file per (latency, pause) arm: 2x2 panels for the corruption levels,
    one line per dummy strategy. All files share one y-range so they can be laid
    side by side."""
    cs = sorted(prog.corrupt.unique())
    scen = [s for s in SCEN_ORDER if s in set(prog.scenario)]
    lo = (prog["mean"] - prog["sd"].fillna(0)).min()
    hi = (prog["mean"] + prog["sd"].fillna(0)).max()
    ylim = (max(0.0, np.floor(lo)), np.ceil(hi))
    xmax = float(prog["bin"].max()) + TIME_BIN
    ncols = 2
    nrows = int(np.ceil(len(cs) / ncols))
    for (lat, p), arm in prog.groupby(["latency", "pause"]):
        fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 4.2 * nrows),
                                 sharex=True, sharey=True, squeeze=False)
        axes = axes.flatten()
        for ax, c in zip(axes, cs):
            for s in scen:
                d = arm[(arm.scenario == s) & (arm.corrupt == c)]
                if not d.empty:
                    _curve(ax, d, SCEN_COLOR[s], SCEN_DASH[s], SCEN_LABEL[s])
            ax.set_title(f"C = {c} corrupt mixes", fontsize=10, color=INK)
            ax.set_ylim(*ylim)
            ax.set_xlim(0, xmax)
            style(ax)
        for ax in axes[len(cs):]:
            ax.axis("off")
        for ax in axes[(nrows - 1) * ncols:]:
            ax.set_xlabel(x_label, fontsize=9, color=MUTED)
        for ax in axes[::ncols]:
            ax.set_ylabel("entropy (bits)", fontsize=9, color=MUTED)
        fig.suptitle(f"Entropy over simulation time by dummy strategy: {lat} link latency, "
                     f"first-hop pause {p:g}\n(band = ±1 sd across repetitions)", fontsize=11, color=INK)
        fig.tight_layout()
        handles = [plt.Line2D([], [], color=SCEN_COLOR[s], linestyle=SCEN_DASH[s], linewidth=2,
                              label=SCEN_LABEL[s]) for s in scen]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles),
                   frameon=False, fontsize=9, labelcolor=INK)
        fig.savefig(outdir / f"progression_{lat}_pause{p:g}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)


def plot_progression_corrupt_style(prog, x_label, outdir: Path):
    """One file per (latency, pause) arm, drawn by plot-corrupt.py's own
    plot_progression_by_corruption so it matches the files/corrupt/ figures
    exactly (1 x C panels, its scenario colours, legend on top)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("plot_corrupt", ROOT / "plot-corrupt.py")
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    scen = [s for s in pc.SCENARIO_ORDER if s in set(prog.scenario)]
    for (lat, p), arm in prog.groupby(["latency", "pause"]):
        pc.plot_progression_by_corruption(arm, scen, x_label,
                                          outdir / f"entropy_progression_by_corruption_{lat}_pause{p:g}.png")


def plot_progression_by_arm(prog, x_label, out: Path):
    """Rows = corruption level, columns = strategy, lines = latency/pause arm."""
    cs = sorted(prog.corrupt.unique())
    scen = [s for s in SCEN_ORDER if s in set(prog.scenario)]
    pauses = sorted(prog.pause.unique(), reverse=True)
    fig, axes = plt.subplots(len(cs), len(scen), figsize=(4.4 * len(scen), 3.3 * len(cs)),
                             sharex=True, squeeze=False)
    for i, c in enumerate(cs):
        for j, s in enumerate(scen):
            ax = axes[i][j]
            for lat in ("constant", "nym"):
                for p in pauses:
                    d = prog[(prog.scenario == s) & (prog.corrupt == c) & (prog.latency == lat) & (prog.pause == p)]
                    if not d.empty:
                        _curve(ax, d, COLOR[lat], DASH[p], f"{lat}, pause {p:g}")
            if i == 0:
                ax.set_title(SCEN_LABEL[s], fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(f"C = {c}\nentropy (bits)", fontsize=9, color=MUTED)
            if i == len(cs) - 1:
                ax.set_xlabel(x_label, fontsize=9, color=MUTED)
            style(ax)
    fig.suptitle("Entropy over simulation time per strategy: constant vs Nym latency, pause 2 vs 0 "
                 "(band = ±1 sd across repetitions)", fontsize=11, color=INK)
    fig.tight_layout()
    legend(fig, pauses, markers=False)
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=Path, default=DIR)
    ap.add_argument("--no-ecdf", action="store_true", help="skip the per-message plot (reads every Entropy CSV)")
    ap.add_argument("--no-progression", action="store_true", help="skip the entropy-over-time plots")
    ap.add_argument("--x", choices=["received", "sent"], default="received",
                    help="progression x-axis: message arrival time (default) or send time")
    ap.add_argument("--progression-csv", type=Path,
                    help="reuse a progression.csv from an earlier run instead of re-reading every Entropy CSV")
    ap.add_argument("--progression-only", action="store_true", help="only write the progression figures")
    ap.add_argument("--style", choices=["latency", "corrupt"], default="latency",
                    help="corrupt = per-arm progression drawn exactly like plot-corrupt.py's "
                         "entropy_progression_by_corruption.png")
    args = ap.parse_args()

    m = load(args.dir)
    out = args.dir / "compare" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    if not args.progression_only:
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
    if not args.no_progression:
        # The csv records only the binned means, not which x-axis built them, so
        # --x must match the run that wrote a reused progression.csv.
        x_col, x_label = (("TimeReceived", "Arrival time (simulation time units)") if args.x == "received"
                          else ("TimeLeft", "Send time (simulation time units)"))
        if args.progression_csv:
            prog = pd.read_csv(args.progression_csv)
        else:
            prog = progression(m, x_col)
        prog.to_csv(out / "progression.csv", index=False)
        if args.style == "corrupt":
            plot_progression_corrupt_style(prog, x_label, out)
        else:
            plot_progression_per_arm(prog, x_label, out)
            plot_progression_by_setting(prog, x_label, out / "progression_by_setting.png")
            plot_progression_by_arm(prog, x_label, out / "progression_by_arm.png")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
