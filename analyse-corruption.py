#!/usr/bin/env python3
"""Corruption-robustness table + figure for the uniform-placement sweep.

For every dummy strategy, how does mean entropy fall as corrupt_mixes rises,
and how does that compare with the no-dummy baseline?

Two different questions live in here and they have different answers, so both
are reported:

  absolute loss   entropy(C=0) - entropy(C)        bits lost by that strategy
  advantage       entropy(strategy) - entropy(baseline) at the same C
                  i.e. what the dummies still buy you under that much corruption

"Most impacted" by absolute loss is not the same as "loses its advantage
fastest" -- baseline itself loses entropy as corruption rises, so a strategy can
shed more bits than baseline and still keep more of its lead.

Reads every files/corrupt/summary_corrupt_*.csv (uniform placement, C=0/3/6/10),
de-duplicating on (scenario, corrupt_mixes, repetition) with the newest winning.

Usage:  python analyse-corruption.py
Writes: files/corrupt/analysis/<ts>/corruption_vs_entropy.{csv,png}
        files/corrupt/analysis/<ts>/corruption_summary.csv
"""
from __future__ import annotations

import glob
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CORRUPT_DIR = ROOT / "files" / "corrupt"

ORDER = ["baseline", "client_dummies", "link_based_dummies", "multiple_hop_dummies"]
LABEL = {"baseline": "baseline (no dummies)", "client_dummies": "client dummies",
         "link_based_dummies": "link dummies", "multiple_hop_dummies": "multi-hop dummies"}
COLOR = {"baseline": "#1f77b4", "client_dummies": "#2ca02c",
         "link_based_dummies": "#ff7f0e", "multiple_hop_dummies": "#d62728"}


def load() -> pd.DataFrame:
    paths = sorted(CORRUPT_DIR.glob("summary_corrupt_*.csv"))
    if not paths:
        raise SystemExit(f"no summary_corrupt_*.csv in {CORRUPT_DIR}")
    m = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    key = ["scenario", "corrupt_mixes", "repetition"] + (["layout"] if "layout" in m.columns else [])
    m = m.drop_duplicates(subset=key, keep="last")
    if "layout" in m.columns:                     # keep uniform placement only
        m = m[m["layout"].astype(str).isin(["uniform", "nan", ""])]
    m["mean_entropy"] = m["mean_entropy"].astype(float)
    m["corrupt_mixes"] = m["corrupt_mixes"].astype(int)
    for p in paths:
        print(f"manifest: {p.name}")
    return m


def build(m: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = (m.groupby(["scenario", "corrupt_mixes"])["mean_entropy"]
          .agg(entropy="mean", sd="std", runs="count").reset_index())
    base = g[g.scenario == "baseline"].set_index("corrupt_mixes")["entropy"]
    zero = g.set_index(["scenario", "corrupt_mixes"])["entropy"]

    g["entropy_at_C0"] = [zero[(s, 0)] for s in g.scenario]
    g["loss_from_C0"] = g["entropy_at_C0"] - g["entropy"]           # bits lost vs own C=0
    g["pct_retained"] = 100 * g["entropy"] / g["entropy_at_C0"]
    g["baseline_entropy"] = [base[c] for c in g.corrupt_mixes]
    g["advantage_over_baseline"] = g["entropy"] - g["baseline_entropy"]
    g["excess_loss_vs_baseline"] = g["loss_from_C0"] - [
        (zero[("baseline", 0)] - base[c]) for c in g.corrupt_mixes]

    g["_o"] = g.scenario.map({s: i for i, s in enumerate(ORDER)})
    g = g.sort_values(["_o", "corrupt_mixes"]).drop(columns="_o").reset_index(drop=True)

    levels = sorted(m.corrupt_mixes.unique())
    lo, hi = levels[0], levels[-1]
    rows = []
    for s in ORDER:
        d = g[g.scenario == s].set_index("corrupt_mixes")
        slope = np.polyfit(levels, [d.loc[c, "entropy"] for c in levels], 1)[0]
        rows.append(dict(
            scenario=s,
            entropy_C0=d.loc[lo, "entropy"], entropy_Cmax=d.loc[hi, "entropy"],
            total_loss=d.loc[lo, "entropy"] - d.loc[hi, "entropy"],
            pct_retained=100 * d.loc[hi, "entropy"] / d.loc[lo, "entropy"],
            bits_per_corrupt_mix=slope,
            advantage_C0=d.loc[lo, "advantage_over_baseline"],
            advantage_Cmax=d.loc[hi, "advantage_over_baseline"],
            advantage_kept_pct=(100 * d.loc[hi, "advantage_over_baseline"] / d.loc[lo, "advantage_over_baseline"]
                                if d.loc[lo, "advantage_over_baseline"] else np.nan),
        ))
    return g, pd.DataFrame(rows)


def plot(g: pd.DataFrame, summary: pd.DataFrame, out: Path) -> None:
    levels = sorted(g.corrupt_mixes.unique())
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    ax = axes[0]
    for s in ORDER:
        d = g[g.scenario == s]
        ax.errorbar(d.corrupt_mixes, d.entropy, yerr=d.sd, marker="o", capsize=3, lw=2,
                    color=COLOR[s], label=LABEL[s])
    ax.set_title("Mean entropy vs corruption", fontsize=11)
    ax.set_ylabel("entropy (bits)")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    for s in ORDER:
        d = g[g.scenario == s]
        ax.plot(d.corrupt_mixes, d.loss_from_C0, marker="o", lw=2, color=COLOR[s], label=LABEL[s])
    ax.set_title("Bits lost relative to own C=0\n(how much each strategy degrades)", fontsize=11)
    ax.set_ylabel("entropy lost (bits)")

    ax = axes[2]
    for s in ORDER:
        if s == "baseline":
            continue
        d = g[g.scenario == s]
        ax.plot(d.corrupt_mixes, d.advantage_over_baseline, marker="o", lw=2,
                color=COLOR[s], label=LABEL[s])
    ax.axhline(0, color="black", lw=1, ls="--")
    ax.set_title("Advantage over baseline at the same corruption\n(what the dummies still buy you)", fontsize=11)
    ax.set_ylabel("entropy above baseline (bits)")
    ax.legend(frameon=False, fontsize=9)

    for ax in axes:
        ax.set_xlabel("corrupt mixes (of 30)")
        ax.set_xticks(levels)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Effect of corruption on each dummy strategy — uniform random placement, "
                 "L=3, M=10, 250 clients, 10 repetitions", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    m = load()
    g, summary = build(m)
    outdir = CORRUPT_DIR / "analysis" / datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir.mkdir(parents=True, exist_ok=True)

    g.to_csv(outdir / "corruption_vs_entropy.csv", index=False)
    summary.to_csv(outdir / "corruption_summary.csv", index=False)
    plot(g, summary, outdir / "corruption_vs_entropy.png")

    pd.set_option("display.width", 200)
    print("\n=== per corruption level ===")
    print(g[["scenario", "corrupt_mixes", "runs", "entropy", "sd", "loss_from_C0",
             "pct_retained", "advantage_over_baseline"]].to_string(index=False, float_format="%.3f"))
    print("\n=== summary ===")
    print(summary.to_string(index=False, float_format="%.3f"))
    print(f"\nwrote {outdir}/corruption_vs_entropy.csv")
    print(f"wrote {outdir}/corruption_summary.csv")
    print(f"wrote {outdir}/corruption_vs_entropy.png")


if __name__ == "__main__":
    main()
