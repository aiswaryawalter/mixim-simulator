#!/usr/bin/env python3
"""H_warm-up (and H_steady) vs rho for constant-rate dummies, one line per dummy type.

H for a run = mean entropy of the Real messages arriving in the window
    warm-up [0, t_steady)      steady [t_steady, sim_duration)
then mean and 95% CI across the runs of each (dummy type, rho). t_steady defaults
to 2.75, the no-dummy baseline's warm-up end (figures/baseline_entropy_phase_means.csv),
so every H uses the same windows. The no-dummy H_warm-up is drawn as a dashed
reference, read from --baseline-csv (pooled 20 runs) if given, else from the
baseline runs found in the --dir folders.

    python plot-hwarm-vs-rho.py --dir files/const-rho --dir ../entropy-burst/files/burst-rho6-dur1-C0 \\
        --baseline-csv /scratch/loq85qob/figures/baseline_entropy_phase_means.csv \\
        --out /scratch/loq85qob/figures --name hwarm_vs_rho_constant_C0

Writes <name>.png (H_warm-up vs rho) and <name>.csv (H_warm-up and H_steady per type x rho).
"""
from __future__ import annotations

import argparse
import configparser
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TYPE_COLOR = {"client_dummies": "#257de0", "link_based_dummies": "#f47230",
              "multiple_hop_dummies": "#00b894"}
TYPE_NAME = {"client_dummies": "Client dummies", "link_based_dummies": "Link dummies",
             "multiple_hop_dummies": "Multi-hop dummies"}


def manifests(d: Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(d / "summary_*.csv")))
    if not files:
        raise SystemExit(f"no summary_*.csv in {d}")
    m = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files], ignore_index=True)
    return m[m["failed"] == "0"].drop_duplicates(subset=["entropy"])


def cfg_value(cfg: str, section: str, key: str) -> str:
    cp = configparser.ConfigParser()
    cp.read(cfg)
    return cp[section].get(key, "").strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", required=True)
    ap.add_argument("--baseline-csv", default=None)
    ap.add_argument("--t-steady", type=float, default=2.75)
    ap.add_argument("--sim-duration", type=float, default=20.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="hwarm_vs_rho_constant_C0")
    ap.add_argument("--x", choices=["load", "rho"], default="load",
                    help="x axis: measured average dummy load per mix-mix link (default) or rho")
    args = ap.parse_args()

    m = pd.concat([manifests(Path(d).resolve()) for d in args.dir], ignore_index=True)
    if "dummy_schedule" not in m.columns:
        m["dummy_schedule"] = ""
    dummy = m[m["scenario"].isin(TYPE_COLOR) & (m["dummy_schedule"] == "constant")].copy()
    # rho / E2E / corruption from each run's own config (older manifests have no rho column)
    dummy["rho"] = [cfg_value(c, "DUMMIES", "rho") for c in dummy["config"]]
    dummy["e2e"] = [cfg_value(c, "TOPOLOGY", "E2E") for c in dummy["config"]]
    if dummy["e2e"].nunique() > 1 or dummy["corrupt_mixes"].nunique() > 1:
        raise SystemExit(f"mixed settings: E2E {sorted(dummy['e2e'].unique())}, "
                         f"corruption {sorted(dummy['corrupt_mixes'].unique())}")
    dummy = dummy.drop_duplicates(subset=["scenario", "rho", "repetition", "entropy"])

    tw, T = args.t_steady, args.sim_duration
    per_run = []
    for _, r in dummy.iterrows():
        e = pd.read_csv(r["entropy"])
        e = e[e["MessageType"] == "Real"].dropna(subset=["Entropy"])
        t = e["TimeReceived"]
        ls = pd.read_csv(r["link_summary"])
        allrow = ls[ls["FromLayer"].astype(str) == "ALL"].iloc[0]
        per_run.append({"scenario": r["scenario"], "rho": float(r["rho"]), "run": r["repetition"],
                        # measured: dummy msgs per mix-mix link per time unit (LinkSummary ALL row)
                        "dummy_load": float(allrow["RateDummyPerLinkPerTime"]),
                        "real_load": float(allrow["RateRealPerLinkPerTime"]),
                        "H_warm": e["Entropy"][t < tw].mean(),
                        "H_steady": e["Entropy"][(t >= tw) & (t < T)].mean()})
    pr = pd.DataFrame(per_run)

    rows = []
    for (sc, rho), g in pr.groupby(["scenario", "rho"]):
        row = {"dummy_type": TYPE_NAME[sc], "scenario": sc, "rho": rho, "n_runs": len(g),
               "dummy_load_per_link": g["dummy_load"].mean(),
               "dummy_load_ci95": 1.96 * g["dummy_load"].std(ddof=1) / np.sqrt(len(g)),
               "real_load_per_link": g["real_load"].mean()}
        for h in ("H_warm", "H_steady"):
            x = g[h].dropna()
            row[f"{h}_bits"] = x.mean()
            row[f"{h}_ci95"] = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
        rows.append(row)
    res = pd.DataFrame(rows).sort_values(["scenario", "rho"])

    # no-dummy reference
    base_h = base_ci = None
    if args.baseline_csv:
        b = pd.read_csv(args.baseline_csv)
        b = b[b["phase"] == "warm-up"]
        base_h, base_ci = float(b["H_mean_bits"].iloc[0]), float(b["ci95"].iloc[0])
        base_src = b["runs_from"].iloc[0] if "runs_from" in b.columns else args.baseline_csv
    res = pd.concat([res, pd.DataFrame([{"dummy_type": "No dummies (reference)", "scenario": "baseline",
                                         "rho": np.nan, "n_runs": np.nan, "H_warm_bits": base_h,
                                         "H_warm_ci95": base_ci}])], ignore_index=True) if base_h else res
    res["t_steady"] = tw
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / f"{args.name}.csv", index=False, float_format="%.4f")
    pr.to_csv(out / f"{args.name}_per_run.csv", index=False, float_format="%.4f")
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    rhos = sorted(pr["rho"].unique())
    xcol = "dummy_load_per_link" if args.x == "load" else "rho"
    handles = []
    for sc, col in TYPE_COLOR.items():
        r = res[res["scenario"] == sc].sort_values("rho")
        if r.empty:
            continue
        ax.errorbar(r[xcol], r["H_warm_bits"], yerr=r["H_warm_ci95"], color=col, lw=2, marker="o",
                    ms=7, mec="white", mew=1.5, capsize=4, elinewidth=1.4, zorder=3)
        handles.append(Line2D([], [], color=col, lw=2, marker="o", ms=7, mec="white", label=TYPE_NAME[sc]))
        last = r.iloc[-1]
        ax.annotate(f"{last['H_warm_bits']:.2f}", (last[xcol], last["H_warm_bits"]), textcoords="offset points",
                    xytext=(9, 0), va="center", fontsize=8.5, color=INK2)
    if base_h:
        ax.axhline(base_h, color=INK2, lw=1.4, ls=(0, (5, 3)), zorder=2)
        handles.append(Line2D([], [], color=INK2, lw=1.4, ls=(0, (5, 3)),
                              label=f"No dummies ({base_h:.2f} bits)"))
    if args.x == "load":
        # one tick per rho at the measured load (averaged over the dummy types)
        dum = res[res["scenario"].isin(TYPE_COLOR)]
        ticks = dum.groupby("rho")["dummy_load_per_link"].mean()
        ax.set_xticks(ticks.to_numpy())
        ax.set_xticklabels([f"ρ = {k:g}" for k in ticks.index])
        span = ticks.max() - ticks.min()
        ax.set_xlim(ticks.min() - 0.12 * span, ticks.max() + 0.18 * span)
        ax.set_xlabel("Average dummy load per mix-mix link")
    else:
        ax.set_xticks(rhos)
        ax.set_xticklabels([f"{v:g}" for v in rhos])
        ax.set_xlim(min(rhos) - 0.3, max(rhos) + 0.45)
        ax.set_xlabel("ρ (dummy-to-real link-load ratio)")
    ax.set_ylabel(f"H_warm-up (bits), mean entropy for t < {tw:g}")
    ax.legend(handles=handles + [Line2D([], [], color=INK2, lw=1.2, marker="|", ms=10, ls="none",
                                        label="error bar = 95% CI across runs")],
              frameon=False, fontsize=9, loc="upper left")
    ax.set_title("Warm-up entropy vs " + ("dummy load per link" if args.x == "load" else "ρ")
                 + " - constant-rate dummies", loc="left", fontsize=13, color=INK, pad=12)
    fig.savefig(out / f"{args.name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    print(f"wrote {out / (args.name + '.png')} and .csv")


if __name__ == "__main__":
    main()
