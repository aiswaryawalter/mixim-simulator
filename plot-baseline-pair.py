#!/usr/bin/env python3
"""Two baseline entropy-progression panels side by side, warm-up shaded from epsilon.

Each panel: mean entropy per bin (by arrival time) across repetitions, with the
warm-up phase shaded. Warm-up uses linkload-corruption/plot-warmup.py's rule:
  H_i       = mean over runs of the per-run bin mean
  eps_i     = |H_i - H_(i-1)|
  threshold = max eps over bins with bin_start >= sim_duration / 2     (default)
              or, with --eps-tol d, d x H_ss where H_ss = mean of H over
              bins with bin_start >= sim_duration / 2 (a relative tolerance)
  steady    = from the first bin after which every eps <= threshold
The rule is applied to t < sim_duration only, so a drain tail (no new real
messages after sim_duration) neither sets the threshold nor counts as unsteady;
the drain is shaded separately.

    python plot-baseline-pair.py \\
        --left  ../linkload-corruption/files/scenarios  --left-title  "Instant switch - no dummies" \\
        --right files/transition-baseline-nodummy       --right-title "Transition window - no dummies" \\
        --title "Baseline entropy progression - no dummies" \\
        --shared-warmup --eps-tol 0.02 --phase-means baseline_entropy_phase_means \
        --out /scratch/loq85qob/figures --name baseline_entropy_progression_no_dummies

Writes <name>.png and <name>.csv (one row per panel x bin: entropy, ci95, epsilon, phase),
plus, with --phase-means NAME, NAME.csv (H_warm-up / H_steady / H_drain per setup and
pooled: per-run mean entropy of the Real messages arriving in each phase window, then
mean +/- 95% CI across runs) and NAME_per_run.csv.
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

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LINE = "#257de0"
WARM_FILL = "#fde4d3"     # light orange: warm-up
DRAIN_FILL = "#ececec"    # light grey: drain window
EPS_TOL = None            # set by --eps-tol: threshold = EPS_TOL * steady-state level


def warmup(H: np.ndarray, lo: np.ndarray, hi: np.ndarray, sim_duration: float):
    """plot-warmup.py's epsilon rule on a mean curve H. Returns (eps, threshold, steady_i)."""
    eps = np.full(len(H), np.nan)
    eps[1:] = np.abs(np.diff(H))
    in_epoch = hi <= sim_duration + 1e-9
    second_half = in_epoch & (lo >= sim_duration / 2)
    if EPS_TOL is None:
        threshold = float(np.nanmax(eps[second_half]))          # plot-warmup.py: noise maximum
    else:
        threshold = float(EPS_TOL * np.nanmean(H[second_half]))  # relative tolerance
    above = np.where(in_epoch & (np.nan_to_num(eps, nan=np.inf) > threshold))[0]
    steady_i = int(above[-1]) + 1 if len(above) else 0
    return eps, threshold, steady_i


def apply_warmup(df: pd.DataFrame, meta: dict, steady_i: int, threshold: float, sim_duration: float):
    """Set phase / warm-up end / steady mean of a panel from a given steady_i."""
    in_epoch = (df["bin_end"] <= sim_duration + 1e-9).to_numpy()
    idx = np.arange(len(df))
    df["phase"] = np.where(idx < steady_i, "warm-up", np.where(in_epoch, "steady", "drain"))
    H = df["entropy_mean"].to_numpy()
    meta.update(t_steady=float(df["bin_start"].iloc[steady_i]), threshold=threshold,
                steady_mean=float(np.nanmean(H[(idx >= steady_i) & in_epoch])))


def load_panel(d: Path, scenario: str, bin_w: float, sim_duration: float) -> tuple[pd.DataFrame, dict]:
    files = sorted(glob.glob(str(d / "summary_*.csv")))
    if not files:
        raise SystemExit(f"no summary_*.csv in {d}")
    m = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files], ignore_index=True)
    m = m[(m["failed"] == "0") & (m["scenario"] == scenario)].drop_duplicates(subset=["entropy"])
    if m.empty:
        raise SystemExit(f"no successful '{scenario}' runs in {d}")
    # Drain only when the runs were made with [DRAIN] drain = True; otherwise the
    # few arrivals just past sim_duration (the run stops on the first hop after
    # it) are dropped, as linkload-corruption/plot-warmup.py does.
    drained = ("drain" in m.columns) and (m["drain"] == "True").all()
    runs = []
    for _, r in m.iterrows():
        e = pd.read_csv(r["entropy"])
        runs.append(e[e["MessageType"] == "Real"][["TimeReceived", "Entropy"]].dropna())
    rep_ids = m["repetition"].tolist()
    t_max = max(float(e["TimeReceived"].max()) for e in runs)
    t_end = max(sim_duration, np.ceil(t_max / bin_w) * bin_w) if drained else sim_duration
    edges = np.arange(0.0, t_end + bin_w / 2, bin_w)
    nb = len(edges) - 1
    per_run = np.full((len(runs), nb), np.nan)
    for i, e in enumerate(runs):
        idx = np.digitize(e["TimeReceived"].to_numpy(), edges) - 1   # [lo, hi) bins
        ok = (idx >= 0) & (idx < nb)
        g = pd.Series(e["Entropy"].to_numpy()[ok]).groupby(idx[ok]).mean()
        per_run[i, g.index] = g.to_numpy()
    n = (~np.isnan(per_run)).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        H = np.nanmean(per_run, axis=0)
        ci = np.where(n > 1, 1.96 * np.nanstd(per_run, axis=0, ddof=1) / np.sqrt(n), np.nan)

    lo, hi = edges[:-1], edges[1:]
    eps, threshold, steady_i = warmup(H, lo, hi, sim_duration)
    in_epoch = hi <= sim_duration + 1e-9
    df = pd.DataFrame({"bin_start": lo, "bin_end": hi, "bin_mid": (lo + hi) / 2, "entropy_mean": H,
                       "ci95": ci, "n_runs": n, "epsilon": eps, "phase": "",
                       # drawn only if at least half the runs have data in the bin
                       "plotted": n >= np.ceil(len(runs) / 2)})
    ends = []
    for _, r in m.iterrows():
        if r.get("run_meta") and Path(r["run_meta"]).exists():
            ends.append(json.loads(Path(r["run_meta"]).read_text())["sim_end_time"])
    meta = {"n_runs": len(runs), "drain": bool(drained), "t_end": float(edges[-1]),
            "run_end_min": min(ends) if ends else None, "run_end_max": max(ends) if ends else None,
            # per-run bin means inside the epoch, for a pooled warm-up (--shared-warmup)
            "per_run_epoch": per_run[:, in_epoch],
            # message-level runs, for the phase means (--phase-means)
            "runs": runs, "rep_ids": rep_ids}
    apply_warmup(df, meta, steady_i, threshold, sim_duration)
    return df, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--left-title", default="Instant switch - no dummies")
    ap.add_argument("--right-title", default="Transition window - no dummies")
    ap.add_argument("--title", default="Baseline entropy progression - no dummies")
    ap.add_argument("--scenario", default="baseline")
    ap.add_argument("--bin", type=float, default=0.25)
    ap.add_argument("--sim-duration", type=float, default=20.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="baseline_entropy_progression_no_dummies")
    ap.add_argument("--eps-tol", type=float, default=None,
                    help="epsilon threshold as a fraction of the steady-state level (e.g. 0.02); "
                         "default: the largest epsilon in the second half (plot-warmup.py)")
    ap.add_argument("--phase-means", default=None,
                    help="also write NAME.csv / NAME_per_run.csv with H_warm-up, H_steady, H_drain")
    ap.add_argument("--shared-warmup", action="store_true",
                    help="pool both panels' runs for t < sim_duration: one curve (drawn in both panels), "
                         "one warm-up end and one steady-state mean; valid when the two setups are the "
                         "same process before sim_duration. Drain bins stay per panel")
    ap.add_argument("--steady-label-csv", default=None,
                    help="phase-means CSV (e.g. figures/baseline_entropy_phase_means.csv): label the steady "
                         "mean with its H_steady (per-run message mean, then mean over runs) instead of "
                         "the mean of the binned curve")
    args = ap.parse_args()
    global EPS_TOL
    EPS_TOL = args.eps_tol
    label_mean = None
    if args.steady_label_csv:
        pm = pd.read_csv(args.steady_label_csv)
        label_mean = float(pm.loc[pm["phase"] == "steady", "H_mean_bits"].iloc[0])

    panels = []
    for d, title in ((args.left, args.left_title), (args.right, args.right_title)):
        df, meta = load_panel(Path(d).resolve(), args.scenario, args.bin, args.sim_duration)
        panels.append((title, df, meta))
        print(f"{title}: {meta['n_runs']} runs, own threshold {meta['threshold']:.4f} bits, "
              f"own warm-up 0-{meta['t_steady']:g}")

    warmup_basis = "per panel"
    if args.shared_warmup:
        # Same epsilon rule, once, on the mean over all runs of both panels.
        pooled = np.vstack([m["per_run_epoch"] for _, _, m in panels])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            Hp = np.nanmean(pooled, axis=0)
        ref = panels[0][1]
        k = pooled.shape[1]
        lo, hi = ref["bin_start"].to_numpy()[:k], ref["bin_end"].to_numpy()[:k]
        n_p = (~np.isnan(pooled)).sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ci_p = np.where(n_p > 1, 1.96 * np.nanstd(pooled, axis=0, ddof=1) / np.sqrt(n_p), np.nan)
        eps_p, thr_p, steady_p = warmup(Hp, lo, hi, args.sim_duration)
        warmup_basis = f"pooled {pooled.shape[0]} runs"
        for _, df, m in panels:
            # Up to sim_duration both panels show the same pooled curve; each
            # panel's own 10-run values are kept as own_* columns in the CSV.
            # Past sim_duration (the drain) a panel keeps its own data.
            df["own_entropy_mean"], df["own_ci95"], df["own_n_runs"], df["own_epsilon"] = (
                df["entropy_mean"].copy(), df["ci95"].copy(), df["n_runs"].copy(), df["epsilon"].copy())
            df.loc[:k - 1, "entropy_mean"] = Hp
            df.loc[:k - 1, "ci95"] = ci_p
            df.loc[:k - 1, "n_runs"] = n_p
            df.loc[:k - 1, "epsilon"] = eps_p
            df.loc[:k - 1, "plotted"] = n_p >= np.ceil(pooled.shape[0] / 2)
            apply_warmup(df, m, steady_p, thr_p, args.sim_duration)
        print(f"shared warm-up ({warmup_basis}): threshold {thr_p:.4f} bits, steady from t = {lo[steady_p]:g}")
    for title, _, m in panels:
        print(f"{title}: warm-up 0-{m['t_steady']:g}, steady mean {m['steady_mean']:.3f} bits")

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    csv = pd.concat([df.assign(panel=t, warmup_end=m["t_steady"], epsilon_threshold=m["threshold"],
                               steady_mean=m["steady_mean"], warmup_basis=warmup_basis,
                               threshold_rule=(f"{EPS_TOL:g} x steady-state level" if EPS_TOL is not None
                                               else "max epsilon, second half"))
                     for t, df, m in panels], ignore_index=True)
    cols = ["panel", "bin_start", "bin_end", "bin_mid", "entropy_mean", "ci95", "n_runs",
            "epsilon", "epsilon_threshold", "threshold_rule", "warmup_basis", "phase", "warmup_end", "steady_mean", "plotted",
            "own_entropy_mean", "own_ci95", "own_n_runs", "own_epsilon"]
    cols = [c for c in cols if c in csv.columns]
    csv[cols].to_csv(out / f"{args.name}.csv", index=False, float_format="%.6f")

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.99, wspace=0.08)
    x_end = max(m["t_end"] for _, _, m in panels)   # same time axis on both panels
    ymax = max(float(np.nanmax(df["entropy_mean"] + df["ci95"].fillna(0))) for _, df, _ in panels)
    for ax, (title, df, m) in zip(axes, panels):
        ax.axvspan(0, m["t_steady"], color=WARM_FILL, lw=0, zorder=0)
        if m["drain"]:
            ax.axvspan(args.sim_duration, m["t_end"], color=DRAIN_FILL, lw=0, zorder=0)
            ax.axvline(args.sim_duration, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.axvline(m["t_steady"], color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
        df = df[df["plotted"]]
        ax.fill_between(df["bin_mid"], df["entropy_mean"] - df["ci95"], df["entropy_mean"] + df["ci95"],
                        color=LINE, alpha=0.2, lw=0, zorder=2)
        ax.plot(df["bin_mid"], df["entropy_mean"], color=LINE, lw=2, zorder=3)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(0, x_end)
        ax.set_ylim(0, ymax * 1.05)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Arrival time (simulation units)")
        ax.text(m["t_steady"] / 2, 0.04, "warm-up", transform=ax.get_xaxis_transform(),
                ha="center", fontsize=9, color=INK2)
        ax.text(m["t_steady"] + 0.3, 0.04, f"steady from t = {m['t_steady']:g}  (mean {label_mean if label_mean is not None else m['steady_mean']:.2f} bits)",
                transform=ax.get_xaxis_transform(), ha="left", fontsize=9, color=INK2)
        if m["drain"]:
            ax.text((args.sim_duration + m["t_end"]) / 2, 0.04, "drain", transform=ax.get_xaxis_transform(),
                    ha="center", fontsize=9, color=INK2)
    axes[0].set_ylabel("Entropy (bits)")
    fig.suptitle(args.title, x=axes[0].get_position().x0, ha="left", fontsize=13, color=INK, y=1.0)
    fig.savefig(out / f"{args.name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    print(f"wrote {out / (args.name + '.png')} and .csv")

    if args.phase_means:
        write_phase_means(panels, args, out)


def write_phase_means(panels, args, out: Path) -> None:
    """H per phase: mean entropy of the Real messages arriving in each window,
    per run, then mean +/- 95% CI across runs. Windows: warm-up [0, t_steady),
    steady [t_steady, sim_duration), drain [sim_duration, end of run]."""
    T = args.sim_duration
    rows = []
    for title, _, m in panels:
        tw = m["t_steady"]
        for rep, e in zip(m["rep_ids"], m["runs"]):
            t = e["TimeReceived"]
            wins = [("warm-up", t < tw, 0.0, tw), ("steady", (t >= tw) & (t < T), tw, T)]
            if m["drain"]:
                wins.append(("drain", t >= T, T, float(t.max())))
            for ph, sel, a, b in wins:
                rows.append({"setup": title, "run": rep, "phase": ph, "t_from": a, "t_to": b,
                             "mean_entropy": e["Entropy"][sel].mean() if sel.any() else np.nan,
                             "n_msgs": int(sel.sum())})
    pr = pd.DataFrame(rows)
    groups = [pr]
    if args.shared_warmup:   # t < sim_duration is one process: also report the pooled runs
        groups.append(pr[pr["phase"] != "drain"].assign(setup="Pooled (both setups, t < 20)"))
    allr = pd.concat(groups, ignore_index=True)
    order = {"warm-up": 0, "steady": 1, "drain": 2}
    summ = []
    for (setup, ph), g in allr.groupby(["setup", "phase"], sort=False):
        x = g["mean_entropy"].dropna()
        summ.append({"setup": setup, "phase": ph, "H_mean_bits": x.mean(),
                     "ci95": 1.96 * x.std(ddof=1) / np.sqrt(len(x)), "sd_across_runs": x.std(ddof=1),
                     "n_runs": len(x), "msgs_per_run": g["n_msgs"].mean(),
                     "t_from": g["t_from"].min(), "t_to": g["t_to"].max(),
                     "warmup_end": panels[0][2]["t_steady"] if setup.startswith("Pooled") else
                                   next(m["t_steady"] for t_, _, m in panels if t_ == setup),
                     "epsilon_threshold": panels[0][2]["threshold"] if setup.startswith("Pooled") else
                                          next(m["threshold"] for t_, _, m in panels if t_ == setup),
                     "threshold_rule": (f"{EPS_TOL:g} x steady-state level" if EPS_TOL is not None
                                        else "max epsilon, second half")})
    sm = pd.DataFrame(summ)
    sm = sm.sort_values(["setup", "phase"], key=lambda c: c.map(order) if c.name == "phase" else c)
    sm.to_csv(out / f"{args.phase_means}.csv", index=False, float_format="%.4f")
    pr.to_csv(out / f"{args.phase_means}_per_run.csv", index=False, float_format="%.4f")
    print(sm[["setup", "phase", "H_mean_bits", "ci95", "msgs_per_run", "t_from", "t_to"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"wrote {out / (args.phase_means + '.csv')} and _per_run.csv")


if __name__ == "__main__":
    main()
