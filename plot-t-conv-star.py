#!/usr/bin/env python3
"""Dot-and-whisker chart of t_conv^* per setting, from t-conv-star.py's CSV.

Four panels: schedule (C0, E2E=1, rho=2), rho (constant), corruption (constant rho=2),
E2E (constant rho=2). One row per setting, one dot per dummy type, whisker = 95% bootstrap CI.

    python plot-t-conv-star.py --csv /scratch/loq85qob/figures/t_conv_star_by_setting.csv \\
        --out /scratch/loq85qob/figures --name t_conv_star_by_setting
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TYPES = [("No dummies", INK2, "s"), ("Client", "#257de0", "o"), ("Link", "#f47230", "o"),
         ("Multi-hop", "#00b894", "o")]
OFF = dict(zip([t for t, _, _ in TYPES], [-0.3, -0.1, 0.1, 0.3]))


def s(v) -> str:
    return "" if pd.isna(v) else f"{float(v):g}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="t_conv_star_by_setting")
    args = ap.parse_args()
    r = pd.read_csv(args.csv)
    for c in ("rho", "burst_rho", "burst_duration", "alpha", "corrupt_mixes", "e2e"):
        r[c] = r[c].map(s)
    r["dummy_schedule"] = r["dummy_schedule"].fillna("")
    base = r[(r.dummy_type == "No dummies") & (r.corrupt_mixes == "0") & (r.e2e == "1")].iloc[0]
    c0e1 = (r.corrupt_mixes == "0") & (r.e2e == "1")

    def sel(**kw):
        m = pd.Series(True, index=r.index)
        for k, v in kw.items():
            m &= r[k] == v
        return m

    sched_rows = [("Constant", c0e1 & sel(dummy_schedule="constant", rho="2"))]
    for br, bd in [("6", "1"), ("6", "2"), ("4", "2"), ("8", "2")]:
        sched_rows.append((f"Burst ρ$_b$ = {br}, {bd} unit{'s' if bd != '1' else ''}",
                           c0e1 & sel(dummy_schedule="burst", burst_rho=br, burst_duration=bd)))
    for a in ["0.05", "0.2", "0.7", "2"]:
        sched_rows.append((f"Exp-decay α = {a}", c0e1 & sel(dummy_schedule="exp_decay", alpha=a)))
    rho_rows = [(f"ρ = {k}", c0e1 & sel(dummy_schedule="constant", rho=k)) for k in ["1", "2", "4"]]
    nod = r.dummy_type == "No dummies"
    cor_rows = [(f"C = {k}", (r.e2e == "1") & (r.corrupt_mixes == k) & (nod | sel(dummy_schedule="constant", rho="2")))
                for k in ["0", "3", "6", "10"]]
    cor_rows[0] = ("C = 0", cor_rows[0][1] & ~(nod & ~sel(corrupt_mixes="0")))
    e2e_rows = [(f"E2E = {k}", (r.corrupt_mixes == "0") & (r.e2e == k) & (nod | sel(dummy_schedule="constant", rho="2")))
                for k in ["1", "3", "5"]]
    panels = [("Dummy schedule  (ρ = 2, C = 0, E2E = 1)", sched_rows, (0, 3.1), False),
              ("Dummy rate ρ  (constant, C = 0, E2E = 1)", rho_rows, (0, 3.1), False),
              ("Corrupted mixes  (constant ρ = 2, E2E = 1)", cor_rows, (0, 8.6), True),
              ("End-to-end latency  (constant ρ = 2, C = 0)", e2e_rows, (0, 3.1), True)]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK, "text.color": INK})
    fig = plt.figure(figsize=(13.5, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[len(sched_rows), max(len(rho_rows), 4) + 0.6],
                          width_ratios=[1, 1], hspace=0.32, wspace=0.42)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]),
            fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])]
    plotted = []
    for ax, (title, rows, xlim, with_nod) in zip(axes, panels):
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
        if not with_nod:
            ax.axvline(base.t_conv_star, color=INK2, lw=1.3, ls=(0, (5, 3)), zorder=1)
        for i, (lab, m) in enumerate(rows):
            y = i
            if i % 2 == 0:
                ax.axhspan(y - 0.45, y + 0.45, color="#f6f6f6", zorder=0, lw=0)
            for tname, col, mk in TYPES:
                g = r[m & (r.dummy_type == tname)]
                if g.empty:
                    continue
                g = g.iloc[0]
                yy = y + OFF[tname]
                if g.status == "not reached":
                    ax.plot(xlim[1] - 0.02 * xlim[1], yy, marker=">", ms=7, color=col, mec="white", mew=1,
                            zorder=3, clip_on=False)
                    ax.annotate("not reached", (xlim[1] - 0.04 * xlim[1], yy), ha="right", va="center",
                                fontsize=8, color=INK2)
                    plotted.append({"panel": title, "row": lab, **g.to_dict()})
                    continue
                ax.errorbar(g.t_conv_star, yy, xerr=[[g.t_conv_star - g.ci95_lo], [g.ci95_hi - g.t_conv_star]],
                            fmt=mk, color=col, ms=7, mec="white", mew=1.2, elinewidth=1.4, capsize=2.5,
                            zorder=3)
                if g.status == "at_first_bin":
                    ax.annotate("≤", (g.t_conv_star, yy), textcoords="offset points", xytext=(-8, 0),
                                ha="right", va="center", fontsize=9, color=INK2)
                if g.ci95_hi > xlim[1]:
                    ax.annotate(f"CI to {g.ci95_hi:.1f}", (xlim[1], yy), ha="right", va="bottom", fontsize=7.5,
                                color=INK2, xytext=(0, 2), textcoords="offset points")
                plotted.append({"panel": title, "row": lab, **g.to_dict()})
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([lab for lab, _ in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(*xlim)
        ax.set_xlabel(r"$t^{*}_{\mathrm{conv}}$ (time units)")
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)

    handles = [Line2D([], [], color=c, marker=mk, ms=7, mec="white", ls="none", label=t) for t, c, mk in TYPES]
    handles += [Line2D([], [], color=INK2, lw=1.3, ls=(0, (5, 3)), label=f"No dummies, C = 0, E2E = 1 ({base.t_conv_star:.2f})"),
                Line2D([], [], color=INK2, lw=1.2, marker="|", ms=10, ls="none", label="whisker = 95% CI (bootstrap over runs)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.955), ncol=6, frameon=False, fontsize=9,
               handletextpad=0.4, columnspacing=1.4)
    fig.suptitle("Convergence time $t^{*}_{\\mathrm{conv}}$" + f" - time to reach the no-dummy steady entropy ({base.H_star_bits:.2f} bits)",
                 x=0.06, y=0.995, ha="left", fontsize=13.5, color=INK)
    out = Path(args.out)
    fig.savefig(out / f"{args.name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    pd.DataFrame(plotted).to_csv(out / f"{args.name}_plotted.csv", index=False, float_format="%.4f")
    print(f"wrote {out / (args.name + '.png')}")


if __name__ == "__main__":
    main()
