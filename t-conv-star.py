#!/usr/bin/env python3
"""t_conv^*: time for a setting's entropy curve to reach the no-dummy H_steady level.

Reference level H* = H_steady of the no-dummy default setting (C0, E2E=1), pooled over
the 20 baseline runs (instant switch + transition window), window 2.75 <= t < 20:
read from --baseline-csv (figures/baseline_entropy_phase_means.csv, 8.559 bits).

Per setting:
  1. per run, mean entropy of the Real messages arriving in each 0.25 bin (arrival time, t < 20)
  2. mean curve H(t) = mean over runs of the per-run bin means; bins with messages in
     fewer than half the runs are skipped (the plotting rule)
  3. t_conv^* = first time H(t) reaches H*, linearly interpolated between bin midpoints
     (if the first usable bin is already >= H*, t_conv^* = that bin's midpoint, flagged
     'at_first_bin'; if H never reaches H* before t = 20, 'not reached')
  4. 95% CI: percentile bootstrap over runs (resample runs, recompute curve and t_conv^*)

    python t-conv-star.py --out /scratch/loq85qob/figures --name t_conv_star_by_setting
"""
from __future__ import annotations

import argparse
import configparser
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/scratch/loq85qob")
DIRS = {  # dir -> what to take from it
    "linkload-corruption/files/scenarios": "baseline",            # instant switch, 10
    "entropy-transition/files/transition-baseline-nodummy": "baseline",  # transition window, 10
    "entropy-burst/files/burst-rho6-dur1-C0": "dummies",          # constant rho2 + burst dur1
    "entropy-burst/files/burst-rho6-dur2-C0": "dummies",
    "entropy-burst/files/burst-link-dur2-C0": "dummies",
    "entropy-exponential/files/exp-alpha-C0": "dummies",
    "entropy-transition/files/const-rho": "dummies",
    "entropy-transition/files/const-corrupt": "all",              # incl. no-dummy at C3/6/10
    "entropy-transition/files/const-e2e": "all",                  # incl. no-dummy at E3/5
}
TYPE_NAME = {"baseline": "No dummies", "client_dummies": "Client", "link_based_dummies": "Link",
             "multiple_hop_dummies": "Multi-hop"}
BW, T = 0.25, 20.0


def cfg(path: str, section: str, key: str) -> str:
    cp = configparser.ConfigParser()
    cp.read(path)
    return cp[section].get(key, "").strip() if section in cp else ""


def load_runs() -> pd.DataFrame:
    parts = []
    for d, take in DIRS.items():
        files = glob.glob(str(ROOT / d / "summary_*.csv"))
        m = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files], ignore_index=True)
        m = m[m["failed"] == "0"].drop_duplicates(subset=["entropy"])
        if take == "baseline":
            m = m[m["scenario"] == "baseline"]
        elif take == "dummies":
            m = m[m["scenario"] != "baseline"]
        m = m.assign(source=d)
        parts.append(m)
    m = pd.concat(parts, ignore_index=True)
    for c in ("dummy_schedule", "burst_rho", "burst_duration", "alpha"):
        if c not in m.columns:
            m[c] = ""
    m["e2e"] = [cfg(c, "TOPOLOGY", "E2E") for c in m["config"]]
    m["rho"] = [cfg(c, "DUMMIES", "rho") for c in m["config"]]
    base = m["scenario"] == "baseline"
    m.loc[base, ["dummy_schedule", "rho"]] = ""
    sched = m["dummy_schedule"]
    m.loc[sched != "burst", ["burst_rho", "burst_duration"]] = ""
    m.loc[sched != "exp_decay", "alpha"] = ""
    return m.drop_duplicates(subset=["entropy"])


def run_bins(path: str, edges: np.ndarray) -> np.ndarray:
    e = pd.read_csv(path, usecols=["Entropy", "MessageType", "TimeReceived"])
    e = e[(e["MessageType"] == "Real") & (e["TimeReceived"] < T)].dropna(subset=["Entropy"])
    idx = np.digitize(e["TimeReceived"], edges) - 1
    s = pd.Series(e["Entropy"].to_numpy()).groupby(idx).mean()
    out = np.full(len(edges) - 1, np.nan)
    out[s.index.to_numpy()] = s.to_numpy()
    return out


def t_cross(B: np.ndarray, mids: np.ndarray, level: float):
    """B: runs x bins. Returns (t, status, stays_above)."""
    n = np.sum(~np.isnan(B), axis=0)
    H = np.where(n >= np.ceil(B.shape[0] / 2), _nanmean(B), np.nan)
    ok = np.where(~np.isnan(H))[0]
    hit = [i for i in ok if H[i] >= level]
    if not hit:
        return np.nan, "not reached", False
    i = hit[0]
    stays = bool(np.all(H[ok[ok >= i]] >= level))
    prev = ok[ok < i]
    if len(prev) == 0:
        return mids[i], "at_first_bin", stays
    j = prev[-1]
    t = mids[j] + (level - H[j]) * (mids[i] - mids[j]) / (H[i] - H[j])
    return float(t), "crossed", stays


def _nanmean(B):
    with np.errstate(invalid="ignore"):
        return np.nanmean(B, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-csv", default="/scratch/loq85qob/figures/baseline_entropy_phase_means.csv")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="t_conv_star_by_setting")
    args = ap.parse_args()

    b = pd.read_csv(args.baseline_csv)
    level = float(b.loc[b["phase"] == "steady", "H_mean_bits"].iloc[0])
    print(f"H* (no-dummy default H_steady) = {level:.4f} bits")

    m = load_runs()
    edges = np.arange(0, T + BW / 2, BW)
    mids = (edges[:-1] + edges[1:]) / 2
    keys = ["scenario", "dummy_schedule", "rho", "burst_rho", "burst_duration", "alpha", "corrupt_mixes", "e2e"]
    rng = np.random.default_rng(1)
    rows, curves = [], []
    for k, g in m.groupby(keys, sort=False):
        B = np.vstack([run_bins(p, edges) for p in g["entropy"]])
        t, status, stays = t_cross(B, mids, level)
        boots = []
        for _ in range(args.boot):
            tb, _, _ = t_cross(B[rng.integers(0, len(B), len(B))], mids, level)
            boots.append(tb)
        boots = np.array(boots)
        reached = np.mean(~np.isnan(boots))
        lo, hi = (np.nanpercentile(boots, [2.5, 97.5]) if reached > 0 else (np.nan, np.nan))
        row = dict(zip(keys, k))
        row.update(dummy_type=TYPE_NAME[row["scenario"]], n_runs=len(g), H_star_bits=level,
                   t_conv_star=t, ci95_lo=lo, ci95_hi=hi, boot_frac_reached=reached,
                   status=status, stays_above_after=stays,
                   sources=";".join(sorted(g["source"].unique())))
        rows.append(row)
        curves.append(pd.DataFrame({**{c: row[c] for c in keys}, "bin_mid": mids,
                                    "entropy_mean": _nanmean(B), "n_runs": np.sum(~np.isnan(B), axis=0)}))
        print(f"{row['dummy_type']:10s} {row['dummy_schedule'] or '-':9s} rho={row['rho'] or '-':2s} "
              f"BR={row['burst_rho'] or '-':2s} BD={row['burst_duration'] or '-':2s} a={row['alpha'] or '-':5s} "
              f"C={row['corrupt_mixes']:2s} E={row['e2e']}  t*={t:.3f} [{lo:.3f},{hi:.3f}] {status}")
    res = pd.DataFrame(rows)
    order = ["dummy_type", "dummy_schedule", "rho", "burst_rho", "burst_duration", "alpha", "corrupt_mixes",
             "e2e", "n_runs", "H_star_bits", "t_conv_star", "ci95_lo", "ci95_hi", "boot_frac_reached",
             "status", "stays_above_after", "scenario", "sources"]
    res = res[order]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / f"{args.name}.csv", index=False, float_format="%.4f")
    pd.concat(curves).to_csv(out / f"{args.name}_curves.csv", index=False, float_format="%.4f")
    print(f"wrote {out / (args.name + '.csv')} and _curves.csv")


if __name__ == "__main__":
    main()
