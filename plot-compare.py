#!/usr/bin/env python3
"""Compare entropy progression across dummy types / schedules in one figure.

Same binning as plot-progression.py (Real messages, mean per bin per run, then
mean +/- 95% CI across repetitions), by arrival time (or --x sent).

  --layout burst   one panel: no dummies + client/link/multi-hop with a burst
                   (solid) and at constant rate (dotted, same colour per type).
  --layout constant  one panel: no dummies + client/link/multi-hop at constant rate.
  --layout facet   2x2 (no dummies, client, link, multi-hop), constant-rate runs,
                   one line per value of --color-by (corrupt_mixes or e2e).
  --layout types   1x3 (client, link, multi-hop), constant-rate runs, one line per
                   value of --color-by (e.g. rho), no dummies dashed in each panel.
  --layout alpha   one panel per dummy type (client, link, multi-hop): a line
                   per alpha, no dummies dashed in every panel.

    python plot-compare.py --dir files/burst-rho6-dur1-C0 --layout burst
    python plot-compare.py --dir files/const-corrupt --layout facet --color-by corrupt_mixes \
        --ref-dir ../entropy-burst/files/burst-rho6-dur1-C0   # adds corruption 0
    python plot-compare.py --dir files/exp-alpha-C0 --layout alpha \
        --ref-dir ../entropy-burst/files/burst-rho6-dur1-C0   # constant-rate (and baseline) lines

Writes compare_<layout>_<x>_bin<bin>.png and .csv into --dir (or --out).
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("progression", Path(__file__).with_name("plot-progression.py"))
progression = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(progression)

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Dummy type -> categorical slots 1-3 (validated all-pairs; orange/aqua need the
# direct labels drawn below, contrast < 3:1 on white).
TYPE_COLOR = {"client_dummies": "#257de0", "link_based_dummies": "#f47230",
              "multiple_hop_dummies": "#00b894"}
TYPE_NAME = {"baseline": "No dummies", "client_dummies": "Client dummies",
             "link_based_dummies": "Link dummies", "multiple_hop_dummies": "Multi-hop dummies"}
ALPHA_RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # ordinal blue, validated
# Ordinal blue ramps by number of levels (light = low, dark = high); steps from the
# validated reference ramp.
FACET_RAMP = {2: ["#84b9f3", "#0e3d7e"], 3: ["#84b9f3", "#257de0", "#0e3d7e"],
              4: ALPHA_RAMP, 5: ["#b6d5f8", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]}
BASELINE_COLOR = INK
KEY_COLOR = "#9c9c9c"   # neutral grey for line-style legend keys only


def read_manifests(d: Path) -> pd.DataFrame:
    files = sorted(d.glob("summary_*.csv"))
    if not files:
        raise SystemExit(f"no summary_*.csv in {d}")
    man = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files], ignore_index=True)
    return man[man["failed"] == "0"].drop_duplicates(subset=["entropy"]).copy()


def fill_e2e(man: pd.DataFrame) -> pd.DataFrame:
    """Manifests from before E2E was swept have no (or a blank) e2e column: read
    it from each run's snapshotted config instead."""
    import configparser
    if "e2e" not in man.columns:
        man["e2e"] = ""
    for i, r in man[man["e2e"] == ""].iterrows():
        cfg = r.get("config", "")
        if cfg and Path(cfg).exists():
            cp = configparser.ConfigParser(); cp.read(cfg)
            man.at[i, "e2e"] = cp["TOPOLOGY"].get("E2E", "").strip()
    return man


def fill_rho(man: pd.DataFrame) -> pd.DataFrame:
    """rho per run from the snapshotted config (older manifests have no rho
    column); blank for no-dummy runs, where it has no effect."""
    import configparser
    if "rho" not in man.columns:
        man["rho"] = ""
    for i, r in man[man["rho"] == ""].iterrows():
        cfg = r.get("config", "")
        if r["scenario"] != "baseline" and cfg and Path(cfg).exists():
            cp = configparser.ConfigParser(); cp.read(cfg)
            man.at[i, "rho"] = cp["DUMMIES"].get("rho", "").strip()
    man.loc[man["scenario"] == "baseline", "rho"] = ""
    return man


KEY = ["scenario", "dummy_schedule", "alpha", "corrupt_mixes", "e2e", "rho"]


def load(d: Path, x: str, bin_w: float, ref_dirs=()):
    """Runs from d, plus from each ref dir its constant-rate dummy runs (the
    reference lines) and its baseline runs for any (corruption, E2E) setting
    that d has no baseline for."""
    man = fill_rho(fill_e2e(read_manifests(d)))
    for rd in ref_dirs:
        ref = fill_rho(fill_e2e(read_manifests(rd)))
        sched = ref["dummy_schedule"] if "dummy_schedule" in ref.columns else pd.Series("", index=ref.index)
        take = sched == "constant"
        have = set(zip(man.loc[man["scenario"] == "baseline", "corrupt_mixes"],
                       man.loc[man["scenario"] == "baseline", "e2e"]))
        new_setting = pd.Series([(c, e) not in have for c, e in zip(ref["corrupt_mixes"], ref["e2e"])],
                                index=ref.index)
        take |= (ref["scenario"] == "baseline") & new_setting
        if not take.any():
            raise SystemExit(f"no constant-rate or baseline runs in {rd}")
        man = pd.concat([man, ref[take]], ignore_index=True)
    for c in ("dummy_schedule", "alpha", "burst_rho", "burst_duration", "corrupt_mixes", "e2e", "rho"):
        if c not in man.columns:
            man[c] = ""
    tcol = "TimeReceived" if x == "arrival" else "TimeLeft"
    man["key"] = list(zip(*(man[k] for k in KEY)))
    runs = {}
    for _, r in man.iterrows():
        e = pd.read_csv(r["entropy"])
        e = e[e["MessageType"] == "Real"][[tcol, "Entropy"]].rename(columns={tcol: "t"})
        runs.setdefault(r["key"], []).append(e)
    t_max = max(float(e["t"].max()) for rs in runs.values() for e in rs)
    edges = np.arange(0.0, np.ceil(t_max / bin_w) * bin_w + bin_w / 2, bin_w)
    rows = []
    for key, rs in runs.items():
        mu, ci, n, per_run = progression.bin_runs(rs, edges)
        rows.append(pd.DataFrame({**dict(zip(KEY, key)),
                                  "bin_start": edges[:-1], "bin_mid": edges[:-1] + bin_w / 2,
                                  "mean": mu, "ci95": ci, "n_runs": n, "msgs_per_run": per_run}))
    res = pd.concat(rows, ignore_index=True)
    return man, mark_plotted(res, KEY), edges


def mark_plotted(res: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """plotted = at least half the runs have a message in this bin. The first
    bins after t=0 often hold a single message from a single run; plotting
    that as a mean makes the lines' starting points look ordered when they are
    just noise. The CSV keeps every bin."""
    full = res.groupby(keys, dropna=False)["n_runs"].transform("max")
    res["plotted"] = res["n_runs"] >= np.ceil(full / 2)
    return res


def style_axis(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def draw(ax, r, color, ls="-", lw=2.0, band=True, label=None, z=3):
    r = r[r["plotted"]].sort_values("bin_mid")
    if band:
        ax.fill_between(r["bin_mid"], r["mean"] - r["ci95"], r["mean"] + r["ci95"],
                        color=color, alpha=0.15, lw=0, zorder=z - 1)
    ax.plot(r["bin_mid"], r["mean"], color=color, ls=ls, lw=lw, zorder=z, label=label)


def end_labels(ax, items, x_end, min_gap):
    """items: (y, text). Place at the right edge, nudged apart vertically."""
    items = sorted(items)
    placed = []
    for y, txt in items:
        if placed and y - placed[-1][0] < min_gap:
            y = placed[-1][0] + min_gap
        placed.append((y, txt))
    for y, txt in placed:
        ax.text(x_end, y, " " + txt, fontsize=8.5, color=INK, va="center", ha="left", clip_on=False)


def tail_level(r, n=4):
    """Where the line ends: mean of the last n non-empty bins (for end labels)."""
    return r.dropna(subset=["mean"]).sort_values("bin_mid")["mean"].tail(n).mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--layout", choices=["burst", "alpha", "facet", "constant", "types"], required=True)
    ap.add_argument("--color-by", choices=["corrupt_mixes", "e2e", "rho"], default="corrupt_mixes",
                    help="facet layout: one line per value of this setting")
    ap.add_argument("--title", default=None, help="figure title (facet layout)")
    ap.add_argument("--xmax", type=float, default=None,
                    help="constant layout: zoom the time axis to [0, xmax] (e.g. 4 for the warm-up)")
    ap.add_argument("--warmup-end", type=float, default=None,
                    help="constant layout: shade the warm-up phase [0, t) (e.g. 2.75, the baseline's)")
    ap.add_argument("--bin", type=float, default=0.25)
    ap.add_argument("--x", choices=["arrival", "sent"], default="arrival")
    ap.add_argument("--out", default=None, help="output directory (default: --dir)")
    ap.add_argument("--name", default=None, help="output file stem (default: compare_<layout>_<x>_bin<bin>)")
    ap.add_argument("--ref-dir", action="append", default=[],
                    help="extra sweep dir whose constant-rate dummy runs are drawn as reference lines")
    args = ap.parse_args()
    d = Path(args.dir).resolve()
    out = Path(args.out).resolve() if args.out else d
    out.mkdir(parents=True, exist_ok=True)
    man, res, edges = load(d, args.x, args.bin, [Path(r).resolve() for r in args.ref_dir])
    stem = args.name or f"compare_{args.layout}_{args.x}_bin{args.bin:g}"
    res.to_csv(out / f"{stem}.csv", index=False)

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    what = "Arrival" if args.x == "arrival" else "Send"
    n_runs = int(res["n_runs"].max())
    corr = ",".join(sorted(set(man["corrupt_mixes"])))
    base = res[res["scenario"] == "baseline"]

    if args.layout == "burst":
        br = man.loc[man["burst_rho"] != "", "burst_rho"]
        bd = man.loc[man["burst_duration"] != "", "burst_duration"]
        br, bd = (br.iloc[0] if len(br) else "?"), (bd.iloc[0] if len(bd) else "?")
        # base rho is not in the manifest; read it from a run's snapshotted config
        import configparser
        base_rho = "?"
        cfgs = [c for c in man.get("config", []) if c and Path(c).exists()]
        if cfgs:
            cp = configparser.ConfigParser(); cp.read(cfgs[0])
            base_rho = cp["DUMMIES"].get("rho", "?").strip()
        fig, ax = plt.subplots(figsize=(11, 5.6))
        style_axis(ax)
        labels = []
        if len(base):
            draw(ax, base, BASELINE_COLOR, ls="-", lw=1.8)
            labels.append((tail_level(base), "No dummies"))
        for sc, col in TYPE_COLOR.items():
            rb = res[(res["scenario"] == sc) & (res["dummy_schedule"] == "burst")]
            rc = res[(res["scenario"] == sc) & (res["dummy_schedule"] == "constant")]
            if len(rc):
                draw(ax, rc, col, ls=(0, (1, 1.6)), lw=1.8, band=False, z=2)
            if len(rb):
                draw(ax, rb, col, ls="-", lw=2.0)
                labels.append((tail_level(rb), TYPE_NAME[sc]))
        ax.axvspan(0, float(bd), color="#efefef", zorder=0, lw=0)
        ax.text(float(bd) / 2, 0.02, "burst", transform=ax.get_xaxis_transform(),
                ha="center", fontsize=9, color=INK2)
        ax.set_xlim(0, edges[-1])
        ax.set_ylim(bottom=0)
        end_labels(ax, labels, edges[-1], min_gap=0.4)
        handles = [Line2D([], [], color=BASELINE_COLOR, lw=1.8, label="No dummies")]
        handles += [Line2D([], [], color=c, lw=2, label=TYPE_NAME[s]) for s, c in TYPE_COLOR.items()]
        handles += [Line2D([], [], color=KEY_COLOR, lw=2, label=f"solid: burst (ρ = {br} for t < {bd}, then ρ = {base_rho})"),
                    Line2D([], [], color=KEY_COLOR, lw=1.8, ls=(0, (1, 1.6)), label=f"dotted: constant rate (ρ = {base_rho})")]
        ax.legend(handles=handles, frameon=False, fontsize=9, loc="lower right", ncol=2)
        ax.set_title("Entropy progression - start-of-epoch burst vs constant rate",
                     loc="left", fontsize=13, color=INK, pad=12)
        ax.set_ylabel("Entropy (bits)")
        ax.set_xlabel(f"{what} time (simulation units)")
    elif args.layout == "constant":
        # One panel: no dummies + each dummy type at constant rate.
        cfgs = [c for c in man.get("config", []) if c and Path(c).exists()]
        rho = "?"
        if cfgs:
            import configparser
            cp = configparser.ConfigParser(); cp.read(cfgs[0])
            rho = cp["DUMMIES"].get("rho", "?").strip()
        fig, ax = plt.subplots(figsize=(11, 5.6))
        style_axis(ax)
        if args.warmup_end:
            ax.axvspan(0, args.warmup_end, color="#fde4d3", lw=0, zorder=0)
            ax.axvline(args.warmup_end, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
            ax.text(args.warmup_end / 2, 0.03, "warm-up", transform=ax.get_xaxis_transform(),
                    ha="center", fontsize=9, color=INK2)
            ax.text(args.warmup_end + 0.25, 0.03, f"steady from t = {args.warmup_end:g}",
                    transform=ax.get_xaxis_transform(), ha="left", fontsize=9, color=INK2)
        labels = []
        if len(base):
            draw(ax, base, BASELINE_COLOR, lw=2.0)
            labels.append((tail_level(base), "No dummies"))
        for sc, col in TYPE_COLOR.items():
            r = res[(res["scenario"] == sc) & (res["dummy_schedule"] == "constant")]
            if len(r):
                draw(ax, r, col, lw=2.0)
                labels.append((tail_level(r), TYPE_NAME[sc]))
        if args.xmax:
            # Zoomed view: fit y to what is visible; the legend names the lines.
            ax.set_xlim(0, args.xmax)
            vis = res[res["plotted"] & (res["bin_mid"] <= args.xmax)
                      & ((res["scenario"] == "baseline") | (res["dummy_schedule"] == "constant"))]
            ax.set_ylim(0, float(np.nanmax(vis["mean"] + vis["ci95"].fillna(0))) * 1.05)
            ax.xaxis.set_major_locator(plt.MultipleLocator(0.5))
        else:
            ax.set_xlim(0, edges[-1])
            ax.set_ylim(bottom=0)
            end_labels(ax, labels, edges[-1], min_gap=0.4)
        handles = [Line2D([], [], color=BASELINE_COLOR, lw=2, label="No dummies")]
        handles += [Line2D([], [], color=c, lw=2, label=TYPE_NAME[s]) for s, c in TYPE_COLOR.items()
                    if ((res["scenario"] == s) & (res["dummy_schedule"] == "constant")).any()]
        if args.xmax:   # zoom: keep clear of the "steady from" label at the bottom
            ax.legend(handles=handles, frameon=False, fontsize=9, loc="center right",
                      bbox_to_anchor=(1.0, 0.32))
        else:
            ax.legend(handles=handles, frameon=False, fontsize=9, loc="lower right")
        ax.set_title(args.title or (f"Entropy progression - constant-rate dummies (ρ = {rho})"
                                    + (" - warm-up" if args.xmax else "")),
                     loc="left", fontsize=13, color=INK, pad=12)
        ax.set_ylabel("Entropy (bits)")
        ax.set_xlabel(f"{what} time (simulation units)")
    elif args.layout == "types":
        # 1x3: client, link, multi-hop at constant rate; one line per value of
        # --color-by (e.g. rho); no dummies dashed in every panel.
        col = args.color_by
        vals = sorted({v for v in res.loc[res["scenario"] != "baseline", col] if v != ""}, key=float)
        ramp = FACET_RAMP[len(vals)] if len(vals) in FACET_RAMP else ALPHA_RAMP
        sym = {"rho": "ρ", "corrupt_mixes": "corrupt mixes", "e2e": "E2E"}[col]
        types = [t for t in TYPE_COLOR if (res["scenario"] == t).any()]
        fig, axes = plt.subplots(1, len(types), figsize=(5.2 * len(types), 5), sharey=True)
        fig.subplots_adjust(left=0.06, right=0.99, wspace=0.12)
        axes = np.atleast_1d(axes)
        for ax, sc in zip(axes, types):
            style_axis(ax)
            if args.warmup_end:
                ax.axvspan(0, args.warmup_end, color="#fde4d3", lw=0, zorder=0)
                ax.axvline(args.warmup_end, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
            if len(base):
                draw(ax, base, INK2, ls=(0, (5, 3)), lw=1.6, z=4)
            for i, v in enumerate(vals):
                r = res[(res["scenario"] == sc) & (res["dummy_schedule"] == "constant") & (res[col] == v)]
                if len(r):
                    draw(ax, r, ramp[i], lw=1.9)
            ax.set_title(TYPE_NAME[sc], loc="left", fontsize=11, color=INK)
            ax.set_xlim(0, edges[-1])
            ax.set_xlabel(f"{what} time (simulation units)")
        shown = res[res["plotted"]]
        axes[0].set_ylim(0, float(np.nanmax(shown["mean"] + shown["ci95"].fillna(0))) * 1.04)
        axes[0].set_ylabel("Entropy (bits)")
        handles = [Line2D([], [], color=ramp[i], lw=2.2, label=f"{sym} = {v}") for i, v in enumerate(vals)]
        handles.append(Line2D([], [], color=INK2, lw=1.6, ls=(0, (5, 3)), label="No dummies"))
        if args.warmup_end:
            from matplotlib.patches import Patch
            handles.append(Patch(facecolor="#fde4d3", edgecolor="none", label=f"warm-up (t < {args.warmup_end:g})"))
        x0, x1 = axes[0].get_position().x0, axes[-1].get_position().x1
        fig.legend(handles=handles, frameon=False, fontsize=9.5, loc="lower center",
                   ncol=len(handles), bbox_to_anchor=((x0 + x1) / 2, -0.07))
        fig.suptitle(args.title or f"Entropy progression - constant-rate dummies by {sym}",
                     x=x0, ha="left", fontsize=13, color=INK, y=1.0)
    elif args.layout == "facet":
        # 2x2: no dummies, client, link, multi-hop; one line per value of --color-by.
        col = args.color_by
        vals = sorted({v for v in res[col] if v != ""}, key=float)
        ramp = FACET_RAMP[len(vals)] if len(vals) in FACET_RAMP else ALPHA_RAMP
        name = {"corrupt_mixes": "corrupt mixes", "e2e": "E2E"}[col]
        panels = ["baseline"] + list(TYPE_COLOR)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), sharey=True)
        fig.subplots_adjust(left=0.07, right=0.99, top=0.92, wspace=0.08, hspace=0.3)
        for ax, sc in zip(axes.flat, panels):
            style_axis(ax)
            for i, v in enumerate(vals):
                r = res[(res["scenario"] == sc) & (res[col] == v)]
                if sc != "baseline":
                    r = r[r["dummy_schedule"] == "constant"]
                if len(r):
                    draw(ax, r, ramp[i], lw=1.9)
            ax.set_title(TYPE_NAME[sc], loc="left", fontsize=11, color=INK)
            ax.set_xlim(0, edges[-1])
        # y range set once, after every panel is drawn (shared axis)
        shown = res[res["plotted"]]
        ytop = float(np.nanmax(shown["mean"] + shown["ci95"].fillna(0)))
        axes[0, 0].set_ylim(0, ytop * 1.04)
        for ax in axes[-1]:
            ax.set_xlabel(f"{what} time (simulation units)")
        for ax in axes[:, 0]:
            ax.set_ylabel("Entropy (bits)")
        handles = [Line2D([], [], color=ramp[i], lw=2.2, label=f"{name} = {v}") for i, v in enumerate(vals)]
        x0, x1 = axes[0, 0].get_position().x0, axes[0, -1].get_position().x1
        fig.legend(handles=handles, frameon=False, fontsize=9.5, loc="lower center",
                   ncol=len(handles), bbox_to_anchor=((x0 + x1) / 2, -0.035))
        fig.suptitle(args.title or f"Entropy progression - constant-rate dummies by {name}",
                     x=x0, ha="left", fontsize=13, color=INK, y=0.985)
    else:
        alphas = sorted({a for a in res["alpha"] if a}, key=float)
        types = [s for s in TYPE_COLOR if (res["scenario"] == s).any()]
        fig, axes = plt.subplots(1, len(types), figsize=(5.2 * len(types), 5), sharey=True)
        fig.subplots_adjust(left=0.06, right=0.99, wspace=0.12)
        axes = np.atleast_1d(axes)
        for ax, sc in zip(axes, types):
            style_axis(ax)
            if len(base):
                draw(ax, base, INK2, ls=(0, (2.5, 2)), lw=1.6, band=False, z=4)
            rc = res[(res["scenario"] == sc) & (res["dummy_schedule"] == "constant")]
            if len(rc):
                draw(ax, rc, INK, ls=(0, (7, 3)), lw=1.6, band=False, z=5)
            for i, a in enumerate(alphas):
                r = res[(res["scenario"] == sc) & (res["alpha"] == a)]
                if len(r):
                    draw(ax, r, ALPHA_RAMP[i % len(ALPHA_RAMP)], lw=1.8)
            ax.set_title(TYPE_NAME[sc], loc="left", fontsize=11, color=INK)
            ax.set_xlim(0, edges[-1])
            ax.set_xlabel(f"{what} time (simulation units)")
        axes[0].set_ylabel("Entropy (bits)")
        axes[0].set_ylim(bottom=0)
        handles = [Line2D([], [], color=ALPHA_RAMP[i % len(ALPHA_RAMP)], lw=2, label=f"α = {a}")
                   for i, a in enumerate(alphas)]
        if (res["dummy_schedule"] == "constant").any():
            handles.append(Line2D([], [], color=INK, lw=1.6, ls=(0, (7, 3)), label="Constant rate (same dummy type)"))
        handles.append(Line2D([], [], color=INK2, lw=1.6, ls=(0, (2.5, 2)), label="No dummies"))
        # Centre the legend on the panels and start the title at the first
        # panel's edge, so the tight crop has equal margins left and right.
        x0, x1 = axes[0].get_position().x0, axes[-1].get_position().x1
        fig.legend(handles=handles, frameon=False, fontsize=9, loc="lower center",
                   ncol=len(handles), bbox_to_anchor=((x0 + x1) / 2, -0.06))
        fig.suptitle("Entropy progression - exponential decay dummies by α",
                     x=x0, ha="left", fontsize=13, color=INK, y=1.0)
    fig.savefig(out / f"{stem}.png", dpi=180, bbox_inches="tight", facecolor="white")
    print(f"wrote {out / (stem + '.png')} and .csv")


if __name__ == "__main__":
    main()
