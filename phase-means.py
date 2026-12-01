#!/usr/bin/env python3
"""H_warm-up / H_steady (/ H_drain) per setting, from run-sweep.py output.

For each run: mean entropy of the Real messages arriving in each window
    warm-up [0, t_steady)   steady [t_steady, sim_duration)   drain [sim_duration, end]
then mean, 95% CI and SD across the runs of each setting. A setting is the
combination of --group-by columns (manifest columns, e.g. burst_rho).

    python phase-means.py --dir files/burst-link-dur2-C0 --dir files/burst-rho6-dur2-C0 \\
        --scenario link_based_dummies --schedule burst --burst-duration 2 --group-by burst_rho \\
        --ref-constant files/burst-rho6-dur1-C0 \\
        --out /scratch/loq85qob/figures --name link_burst_dur2_phase_means_by_burst_rho

t_steady defaults to 2.75: the warm-up end of the no-dummy baseline (pooled epsilon
rule, figures/baseline_entropy_progression_no_dummies.csv), so all H values here use
the same windows as the baseline phase means.

Writes <name>.csv (one row per setting x phase) and <name>_per_run.csv.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd


def manifests(d: Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(d / "summary_*.csv")))
    if not files:
        raise SystemExit(f"no summary_*.csv in {d}")
    m = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files], ignore_index=True)
    return m[m["failed"] == "0"].drop_duplicates(subset=["entropy"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", required=True)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--schedule", default=None, help="keep only this dummy_schedule")
    ap.add_argument("--burst-duration", default=None, help="keep only this burst_duration")
    ap.add_argument("--group-by", action="append", required=True)
    ap.add_argument("--ref-constant", default=None,
                    help="dir whose constant-rate runs of --scenario are added as a reference row")
    ap.add_argument("--t-steady", type=float, default=2.75)
    ap.add_argument("--sim-duration", type=float, default=20.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    m = pd.concat([manifests(Path(d).resolve()) for d in args.dir], ignore_index=True)
    m = m[m["scenario"] == args.scenario]
    if args.schedule:
        m = m[m["dummy_schedule"] == args.schedule]
    if args.burst_duration:
        m = m[m["burst_duration"].astype(float) == float(args.burst_duration)]
    if args.ref_constant:
        r = manifests(Path(args.ref_constant).resolve())
        r = r[(r["scenario"] == args.scenario) & (r["dummy_schedule"] == "constant")]
        if r.empty:
            raise SystemExit(f"no constant-rate {args.scenario} runs in {args.ref_constant}")
        m = pd.concat([m, r], ignore_index=True)
    m = m.drop_duplicates(subset=["entropy"])
    for c in args.group_by:
        m[c] = m[c].where(m[c] != "", "-")      # constant-rate runs have no burst_rho

    T, tw = args.sim_duration, args.t_steady
    rows = []
    for _, r in m.iterrows():
        e = pd.read_csv(r["entropy"])
        e = e[e["MessageType"] == "Real"].dropna(subset=["Entropy"])
        t = e["TimeReceived"]
        wins = [("warm-up", t < tw), ("steady", (t >= tw) & (t < T))]
        if (t >= T).sum() and r.get("drain", "False") == "True":
            wins.append(("drain", t >= T))
        for ph, sel in wins:
            rows.append({**{c: r[c] for c in args.group_by}, "dummy_schedule": r["dummy_schedule"],
                         "run": r["repetition"], "phase": ph,
                         "mean_entropy": e["Entropy"][sel].mean() if sel.any() else np.nan,
                         "n_msgs": int(sel.sum())})
    pr = pd.DataFrame(rows)
    keys = ["dummy_schedule"] + args.group_by
    out_rows = []
    for k, g in pr.groupby(keys + ["phase"], sort=False):
        x = g["mean_entropy"].dropna()
        out_rows.append({**dict(zip(keys + ["phase"], k)), "scenario": args.scenario,
                         "H_mean_bits": x.mean(), "ci95": 1.96 * x.std(ddof=1) / np.sqrt(len(x)),
                         "sd_across_runs": x.std(ddof=1), "n_runs": len(x),
                         "msgs_per_run": g["n_msgs"].mean(),
                         "t_from": {"warm-up": 0.0, "steady": tw, "drain": T}[k[-1]],
                         "t_to": {"warm-up": tw, "steady": T, "drain": np.nan}[k[-1]]})
    s = pd.DataFrame(out_rows)
    # order: constant reference first, then numeric group values; warm-up before steady
    s["_g"] = pd.to_numeric(s[args.group_by[0]], errors="coerce").fillna(-1)
    s["_p"] = s["phase"].map({"warm-up": 0, "steady": 1, "drain": 2})
    s = s.sort_values(["_g", "_p"]).drop(columns=["_g", "_p"])
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    s.to_csv(out / f"{args.name}.csv", index=False, float_format="%.4f")
    pr.to_csv(out / f"{args.name}_per_run.csv", index=False, float_format="%.4f")
    print(s.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"wrote {out / (args.name + '.csv')} and _per_run.csv")


if __name__ == "__main__":
    main()
