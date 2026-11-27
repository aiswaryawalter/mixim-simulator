#!/usr/bin/env python3
from __future__ import annotations

import configparser
import csv
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from datetime import datetime
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "ConfigFile.ini"       # read once as a template; never written
RUNS_DIR = ROOT / "runs"                    # per-run scratch: config.ini, Logs/, stdout.log
OUT_DIR = ROOT / "files" / "nym_latency"   # constant-vs-Nym link latency comparison

# Fixed topology for this sweep.
N_LAYERS = 3
MIXES_PER_LAYER = 10

# Threat model. One entry per corruption setting:
#   an int   -> draw that many corrupt mixes uniformly from the whole network
#   a tuple  -> exact count per layer, positions random within each layer
# Each sweep writes its own summary_corrupt_<timestamp>.csv; plot-corrupt.py
# merges every manifest in OUT_DIR. Uniform sweeps (C = 0/3/6/10, jobs
# 23739324 + 23809582) live in files/corrupt/; this layout sweep asks which
# layer's corruption does the damage, since under uniform placement the
# multi-hop variance was entirely the layer-3 count (r = -1.00).
CORRUPTION = [0, 3, 6, 10]
# CORRUPTION = [(4, 1, 1), (1, 4, 1), (1, 1, 4), (6, 0, 0), (0, 6, 0), (0, 0, 6), (2, 2, 2)]  # layout sweep -> files/corrupt_layout
# CORRUPTION = [0, 3, 6, 10]   # the uniform sweep (set OUT_DIR back to files/corrupt)

# Link latency ([LATENCY] model): constant = every hop 0.05; nym = mix->mix hops
# from the Nym one-way delay matrix (client hops stay 0.05). See Latency.py.
LATENCY_MODELS = ["constant", "nym"]
# [LATENCY] first_hop_pause: the 2-unit wait before every real/client-dummy
# message's first hop (2 = every result before 2026-11-27; 0 = removed, the
# default since then). Add 2 back here only to reproduce old results.
FIRST_HOP_PAUSES = [0]

# Repetitions per (corruption, scenario) pair. Client.py calls np.random.seed()
# with no argument, so each repetition draws a fresh network/traffic sample.
REPEATS = 10

# Concurrent main.py subprocesses. Each is single-threaded and ~4-5 GB peak, so
# size to the cores of an --exclusive node. Only safe now that every run gets
# its own config + Logs/ via MIXIM_CONFIG / MIXIM_LOGDIR and the per-hop prints
# are gated behind printing=False -- 14 parallel writers of unbounded stdout
# would stall the shared filesystem.
WORKERS = int(os.environ.get("MIXIM_WORKERS") or os.environ.get("SLURM_CPUS_PER_TASK") or 1)

SCENARIOS = {
    # baseline is the control: no dummies, so the layout effect on it is pure
    # "real traffic met a corrupt mix"; subtract it from multi-hop to isolate
    # the cover-rule effect.
    "baseline": {
        "client_dummies": False,
        "link_based_dummies": False,
        "multiple_hop_dummies": False,
    },
    "client_dummies": {
        "client_dummies": True,
        "link_based_dummies": False,
        "multiple_hop_dummies": False,
    },
    "link_based_dummies": {
        "client_dummies": False,
        "link_based_dummies": True,
        "multiple_hop_dummies": False,
    },
    "multiple_hop_dummies": {
        "client_dummies": False,
        "link_based_dummies": False,
        "multiple_hop_dummies": True,
    },
}


def spec_count(spec) -> int:
    return sum(spec) if isinstance(spec, tuple) else int(spec)


def spec_layout(spec) -> str:
    """'4,1,1' for a tuple, '' for a uniform draw (what goes in the config)."""
    return ",".join(str(k) for k in spec) if isinstance(spec, tuple) else ""


def spec_label(spec) -> str:
    """Filename token: C6_D4-1-1 for a layout, C6 for a uniform draw."""
    c = f"C{spec_count(spec)}"
    return f"{c}_D{'-'.join(str(k) for k in spec)}" if isinstance(spec, tuple) else c


FIELDNAMES = [
    "run_timestamp",
    "scenario",
    "repetition",
    "n_layers",
    "l_mixes_per_layer",
    "corrupt_mixes",
    "layout",
    "latency_model",
    "first_hop_pause",
    "balanced_corruption",
    "client_dummies",
    "link_based_dummies",
    "multiple_hop_dummies",
    "sent_msgs",
    "received_msgs",
    "dummy_msgs_total",
    "dummy_types_breakdown",
    "mean_entropy",
    "avg_msgs_per_link",
    "avg_real_per_link",
    "avg_dummy_per_link",
    "rate_per_link_per_time",
    "entropy",
    "targets",
    "sent",
    "received",
    "dummy",
    "link_load",
    "link_summary",
    "corruption",
    "config",
    "failed",
]


def bool_str(v: bool) -> str:
    return "True" if v else "False"


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.copy2(src, dst)


def compute_run_metrics(outputs: dict[str, str]) -> dict[str, str]:
    sent_count = 0
    received_count = 0
    dummy_count = 0
    dummy_breakdown: dict[str, int] = {}
    mean_entropy = 0.0
    avg_per_link = 0.0
    avg_real_per_link = 0.0
    avg_dummy_per_link = 0.0
    rate_per_link = 0.0

    if outputs.get("sent"):
        df_sent = pd.read_csv(outputs["sent"])
        sent_count = len(df_sent)

    if outputs.get("received"):
        df_recv = pd.read_csv(outputs["received"])
        received_count = len(df_recv)

    if outputs.get("dummy"):
        df_dummy = pd.read_csv(outputs["dummy"])
        dummy_count = len(df_dummy)
        if "DummyType" in df_dummy.columns and not df_dummy.empty:
            counts = df_dummy["DummyType"].value_counts(dropna=False).to_dict()
            dummy_breakdown = {str(k): int(v) for k, v in counts.items()}

    if outputs.get("entropy"):
        df_entropy = pd.read_csv(outputs["entropy"])
        if "Entropy" in df_entropy.columns and not df_entropy.empty:
            mean_entropy = float(df_entropy["Entropy"].mean())

    if outputs.get("link_summary"):
        df_links = pd.read_csv(outputs["link_summary"])
        # aggregate_link_load() appends a global mix-mix row tagged ALL->ALL.
        overall = df_links[df_links["FromLayer"].astype(str) == "ALL"]
        if not overall.empty:
            row = overall.iloc[0]
            avg_per_link = float(row["AvgMsgsPerLink"])
            avg_real_per_link = float(row["AvgRealPerLink"])
            avg_dummy_per_link = float(row["AvgDummyPerLink"])
            rate_per_link = float(row["RatePerLinkPerTime"])

    return {
        "sent_msgs": str(sent_count),
        "received_msgs": str(received_count),
        "dummy_msgs_total": str(dummy_count),
        "dummy_types_breakdown": json.dumps(dummy_breakdown, sort_keys=True),
        "mean_entropy": f"{mean_entropy:.8f}",
        "avg_msgs_per_link": f"{avg_per_link:.8f}",
        "avg_real_per_link": f"{avg_real_per_link:.8f}",
        "avg_dummy_per_link": f"{avg_dummy_per_link:.8f}",
        "rate_per_link_per_time": f"{rate_per_link:.8f}",
    }


def snapshot_outputs(prefix: str, logs_dir: Path, cfg_path: Path) -> dict[str, str]:
    """Move this run's Logs/* into OUT_DIR under unique names (move, not copy:
    the run dir is scratch and the files are ~1.5 GB per run)."""
    pre = f"{N_LAYERS}layers_{MIXES_PER_LAYER}mixes"
    sources = {
        "entropy":      (logs_dir / f"{pre}_player_Entropy.csv", "Entropy"),
        "targets":      (logs_dir / f"{pre}_player_Targets.csv", "Targets"),
        "sent":         (logs_dir / "SentMessages.csv",           "SentMessages"),
        "received":     (logs_dir / "ReceivedMessages.csv",       "ReceivedMessages"),
        "dummy":        (logs_dir / "DummyMessages.csv",          "DummyMessages"),
        "link_load":    (logs_dir / f"{pre}_LinkLoad.csv",        "LinkLoad"),
        "link_summary": (logs_dir / f"{pre}_LinkSummary.csv",     "LinkSummary"),
        "corruption":   (logs_dir / f"{pre}_Corruption.csv",      "Corruption"),
    }
    outputs: dict[str, str] = {}
    for key, (src, suffix) in sources.items():
        dst = OUT_DIR / f"{prefix}_{suffix}.csv"
        if src.exists():
            shutil.move(str(src), str(dst))
        outputs[key] = str(dst) if dst.exists() else ""
    cfg_dst = OUT_DIR / f"{prefix}_config.ini"
    shutil.copy2(cfg_path, cfg_dst)
    outputs["config"] = str(cfg_dst)
    return outputs


def run_one(template: str, spec, scenario_name: str, flags: dict, latency: str, pause: float,
            rep: int, run_ts: str) -> dict[str, str]:
    """Prepare an isolated run dir, run main.py in it, snapshot, and return the
    manifest row. Never raises: a failed run comes back with failed=1 so the
    rest of the pool carries on."""
    prefix = (f"{scenario_name}_L{N_LAYERS}_M{MIXES_PER_LAYER}_{spec_label(spec)}"
              f"_{latency}_P{pause:g}_R{rep:02d}")
    run_dir = RUNS_DIR / prefix
    logs_dir = run_dir / "Logs"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    logs_dir.mkdir(parents=True)

    cfg = configparser.ConfigParser()
    cfg.read_string(template)
    cfg["TOPOLOGY"]["n_layers"] = str(N_LAYERS)
    cfg["TOPOLOGY"]["l_mixes_per_layer"] = str(MIXES_PER_LAYER)
    cfg["THREATMODEL"]["corrupt_mixes"] = str(spec_count(spec))
    cfg["THREATMODEL"]["corrupt_layout"] = spec_layout(spec)
    cfg["DUMMIES"]["client_dummies"] = bool_str(flags["client_dummies"])
    cfg["DUMMIES"]["link_based_dummies"] = bool_str(flags["link_based_dummies"])
    cfg["DUMMIES"]["multiple_hop_dummies"] = bool_str(flags["multiple_hop_dummies"])
    if not cfg.has_section("LATENCY"):
        cfg.add_section("LATENCY")
    cfg["LATENCY"]["model"] = latency
    cfg["LATENCY"]["first_hop_pause"] = f"{pause:g}"
    cfg_path = run_dir / "config.ini"
    with cfg_path.open("w") as f:
        cfg.write(f)

    row = {
        "run_timestamp": run_ts,
        "scenario": scenario_name,
        "repetition": str(rep),
        "n_layers": str(N_LAYERS),
        "l_mixes_per_layer": str(MIXES_PER_LAYER),
        "corrupt_mixes": str(spec_count(spec)),
        "layout": spec_layout(spec) or "uniform",
        "latency_model": latency,
        "first_hop_pause": f"{pause:g}",
        "balanced_corruption": cfg["THREATMODEL"]["balanced_corruption"],
        "client_dummies": bool_str(flags["client_dummies"]),
        "link_based_dummies": bool_str(flags["link_based_dummies"]),
        "multiple_hop_dummies": bool_str(flags["multiple_hop_dummies"]),
        "failed": "0",
    }

    env = dict(os.environ, MIXIM_CONFIG=str(cfg_path), MIXIM_LOGDIR=str(logs_dir) + "/")
    t0 = time.time()
    with (run_dir / "stdout.log").open("w") as log:
        rc = subprocess.run([sys.executable, "main.py"], cwd=ROOT, env=env,
                            stdout=log, stderr=subprocess.STDOUT).returncode
    row["_seconds"] = f"{time.time() - t0:.0f}"
    if rc != 0:
        row["failed"] = str(rc)
        return row

    outputs = snapshot_outputs(prefix, logs_dir, cfg_path)
    row.update(compute_run_metrics(outputs))
    row.update(outputs)
    shutil.rmtree(logs_dir, ignore_errors=True)   # anything left is stale
    return row


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(exist_ok=True)
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    template = CONFIG_PATH.read_text()

    jobs = [(spec, name, flags, lat, pause, rep)
            for spec in CORRUPTION for name, flags in SCENARIOS.items()
            for lat in LATENCY_MODELS for pause in FIRST_HOP_PAUSES for rep in range(REPEATS)]
    manifest_path = OUT_DIR / f"summary_corrupt_{run_ts}.csv"
    started = time.time()
    print(f"Sweep: n_layers={N_LAYERS}, l_mixes_per_layer={MIXES_PER_LAYER}, "
          f"corruption={CORRUPTION}, scenarios={list(SCENARIOS)}, latency={LATENCY_MODELS}, "
          f"first_hop_pause={FIRST_HOP_PAUSES}, repeats={REPEATS} "
          f"-> {len(jobs)} runs on {WORKERS} workers", flush=True)

    done = failed = 0
    # Rows are written and flushed as they complete, so a killed sweep still
    # leaves a usable manifest. Only the main thread touches the file.
    with manifest_path.open("w", newline="") as f, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader(); f.flush()
        futures = {pool.submit(run_one, template, *j, run_ts): j for j in jobs}
        for fut in as_completed(futures):
            spec, name, _, lat, pause, rep = futures[fut]
            row = fut.result()
            writer.writerow(row); f.flush()
            done += 1; failed += row["failed"] != "0"
            print(f"[{done}/{len(jobs)}] {name} {spec_label(spec)} {lat} P{pause:g} rep={rep} "
                  f"{'FAILED rc=' + row['failed'] if row['failed'] != '0' else row['_seconds'] + 's'}", flush=True)

    elapsed = time.time() - started
    print(f"Done in {elapsed / 60:.1f} min ({failed} failed). Saved outputs to: {OUT_DIR}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
