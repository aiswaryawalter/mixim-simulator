#!/usr/bin/env python3
from __future__ import annotations

import configparser
import csv
import itertools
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
# per-run scratch (config.ini, Logs/, stdout.log). MIXIM_RUNSDIR gives concurrent
# jobs from this folder separate scratch trees.
RUNS_DIR = Path(os.environ["MIXIM_RUNSDIR"]).resolve() if os.environ.get("MIXIM_RUNSDIR") else ROOT / "runs"
OUT_DIR = Path(os.environ["MIXIM_OUTDIR"]).resolve() if os.environ.get("MIXIM_OUTDIR") else ROOT / "files" / "combined"
MANIFEST_TAG = "combined"                # summary_<tag>_<timestamp>.csv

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
CORRUPTION = [0]
# CORRUPTION = [(4, 1, 1), (1, 4, 1), (1, 1, 4), (6, 0, 0), (0, 6, 0), (0, 0, 6), (2, 2, 2)]  # layout sweep

# Link latency ([LATENCY] model): constant = every hop 0.05; nym = mix->mix hops
# from the Nym one-way delay matrix (client hops stay 0.05). See Latency.py.
LATENCY_MODELS = ["nym"]
# [LATENCY] first_hop_pause: the 2-unit wait before every real/client-dummy
# message's first hop (2 = every result before 2026-11-27; 0 = removed, the
# default since then). Add 2 back here only to reproduce old results.
FIRST_HOP_PAUSES = [0]

# Repetitions per (corruption, scenario) pair. Client.py calls np.random.seed()
# with no argument, so each repetition draws a fresh network/traffic sample.
REPEATS = int(os.environ.get("MIXIM_REPEATS") or 10)    # MIXIM_REPEATS overrides (e.g. 1 for a smoke test)

# Extra config keys to sweep: (section, key) -> values. The full cross product
# runs for every (corruption, scenario, latency, pause, repeat), except that
# values which cannot affect a run are collapsed and the duplicate dropped (see
# effective_params): schedule keys for the no-dummy baseline, burst_* unless
# dummy_schedule = burst, alpha unless dummy_schedule = exp_decay, and
# msg_delivery_percent / drain_timeout unless drain = True. Keys left out keep
# their ConfigFile.ini value.
# Default: every schedule, each with the transition window (drain) on. Keys that
# cannot affect a run are collapsed by effective_params, so listing burst_* and
# alpha here adds no duplicate runs. Add "False" to drain for the instant switch.
# Prefer a sweeps/*.json file (MIXIM_SWEEP_FILE) for anything else.
SWEEP = {
    ("DUMMIES", "dummy_schedule"): ["constant", "burst", "exp_decay"],
    ("DUMMIES", "burst_rho"): ["6"],
    ("DUMMIES", "burst_duration"): ["2"],
    ("DUMMIES", "alpha"): ["0.2"],
    ("DRAIN", "drain"): ["True"],
    ("DRAIN", "msg_delivery_percent"): ["99"],
}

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


# List-valued env overrides accept ',' or ':' as separator. Use ':' through
# `sbatch --export`, which itself splits on commas (a comma list gets cut).
def _env_list(name):
    return [x.strip() for x in os.environ[name].replace(":", ",").split(",") if x.strip()]


# MIXIM_SWEEP_FILE=path.json replaces SWEEP: {"SECTION.key": [values, ...], ...}.
# A file (not an env list) so concurrent jobs never depend on edits to this script.
if os.environ.get("MIXIM_SWEEP_FILE"):
    _sw = json.loads(Path(os.environ["MIXIM_SWEEP_FILE"]).read_text())
    SWEEP = {tuple(k.split(".", 1)): [str(v) for v in vals] for k, vals in _sw.items()}

# MIXIM_CORRUPTION=0:3 overrides CORRUPTION with uniform draws of those counts.
if os.environ.get("MIXIM_CORRUPTION"):
    CORRUPTION = [int(x) for x in _env_list("MIXIM_CORRUPTION")]

# MIXIM_SCENARIOS=baseline:client_dummies runs only those (default: all).
if os.environ.get("MIXIM_SCENARIOS"):
    _wanted = _env_list("MIXIM_SCENARIOS")
    _unknown = set(_wanted) - set(SCENARIOS)
    if _unknown:
        raise SystemExit(f"MIXIM_SCENARIOS: unknown {sorted(_unknown)}; known {list(SCENARIOS)}")
    SCENARIOS = {k: SCENARIOS[k] for k in _wanted}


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
    "dummy_schedule",
    "burst_rho",
    "burst_duration",
    "alpha",
    "e2e",
    "rho",
    "drain",
    "msg_delivery_percent",
    "drain_timeout",
    "sim_end_time",
    "real_sent",
    "real_received",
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
    "run_meta",
    "config",
    "failed",
]


PARAM_COLS = {("DUMMIES", "dummy_schedule"): "dummy_schedule",
              ("DUMMIES", "burst_rho"): "burst_rho",
              ("DUMMIES", "burst_duration"): "burst_duration",
              ("DUMMIES", "alpha"): "alpha",
              ("TOPOLOGY", "E2E"): "e2e",
              ("DUMMIES", "rho"): "rho",
              ("DRAIN", "drain"): "drain",
              ("DRAIN", "msg_delivery_percent"): "msg_delivery_percent",
              ("DRAIN", "drain_timeout"): "drain_timeout"}


def base_params(template: str) -> dict:
    """The tracked keys as ConfigFile.ini sets them."""
    cfg = configparser.ConfigParser()
    cfg.read_string(template)
    return {k: (cfg[k[0]].get(k[1], "").strip() if cfg.has_section(k[0]) else "")
            for k in PARAM_COLS}


def effective_params(flags: dict, params: dict) -> dict:
    """Blank out values that cannot affect this run, so duplicate jobs collapse."""
    p = dict(params)
    has_dummies = any(flags.values())
    sched = p[("DUMMIES", "dummy_schedule")] or "constant"
    if not has_dummies:
        sched = ""
        p[("DUMMIES", "rho")] = ""          # rho is irrelevant without dummies
    p[("DUMMIES", "dummy_schedule")] = sched
    if sched != "burst":
        p[("DUMMIES", "burst_rho")] = ""
        p[("DUMMIES", "burst_duration")] = ""
    if sched != "exp_decay":
        p[("DUMMIES", "alpha")] = ""
    if p[("DRAIN", "drain")].lower() not in ("1", "true", "yes", "on"):
        p[("DRAIN", "drain")] = "False"
        p[("DRAIN", "msg_delivery_percent")] = ""
        p[("DRAIN", "drain_timeout")] = ""
    return p


def params_label(p: dict) -> str:
    """Filename token for the swept settings, e.g. Sburst_BR8_BD2_D99."""
    parts = []
    sched = p[("DUMMIES", "dummy_schedule")]
    if sched:
        parts.append({"constant": "Sconst", "burst": "Sburst", "exp_decay": "Sexp"}.get(sched, "S" + sched))
    if p[("DUMMIES", "burst_rho")]:
        parts.append(f"BR{p[('DUMMIES', 'burst_rho')]}_BD{p[('DUMMIES', 'burst_duration')]}")
    if p[("DUMMIES", "alpha")]:
        parts.append(f"A{p[('DUMMIES', 'alpha')]}")
    if p[("DUMMIES", "rho")]:
        parts.append(f"rho{p[('DUMMIES', 'rho')]}")   # keeps rho sweeps' run dirs apart
    if p[("TOPOLOGY", "E2E")]:
        parts.append(f"E{p[('TOPOLOGY', 'E2E')]}")   # keeps E2E sweeps' run dirs apart
    if p[("DRAIN", "drain")] != "False":
        parts.append(f"D{p[('DRAIN', 'msg_delivery_percent')]}")
    return "_".join(parts) or "default"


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
        "run_meta":     (logs_dir / f"{pre}_RunMeta.json",        "RunMeta"),
    }
    outputs: dict[str, str] = {}
    for key, (src, suffix) in sources.items():
        dst = OUT_DIR / f"{prefix}_{suffix}{src.suffix}"
        if src.exists():
            shutil.move(str(src), str(dst))
        outputs[key] = str(dst) if dst.exists() else ""
    cfg_dst = OUT_DIR / f"{prefix}_config.ini"
    shutil.copy2(cfg_path, cfg_dst)
    outputs["config"] = str(cfg_dst)
    return outputs


def run_one(template: str, spec, scenario_name: str, flags: dict, params: dict, latency: str,
            pause: float, rep: int, run_ts: str) -> dict[str, str]:
    """Prepare an isolated run dir, run main.py in it, snapshot, and return the
    manifest row. Never raises: a failed run comes back with failed=1 so the
    rest of the pool carries on."""
    prefix = (f"{scenario_name}_L{N_LAYERS}_M{MIXES_PER_LAYER}_{spec_label(spec)}"
              f"_{params_label(params)}_{latency}_P{pause:g}_R{rep:02d}")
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
    for (section, key), value in params.items():
        if value == "":
            continue          # irrelevant for this run; leave the template value
        if not cfg.has_section(section):
            cfg.add_section(section)
        cfg[section][key] = value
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
    row.update({col: params[k] for k, col in PARAM_COLS.items()})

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
    if outputs.get("run_meta"):
        meta = json.loads(Path(outputs["run_meta"]).read_text())
        row["sim_end_time"] = f"{meta['sim_end_time']:.4f}"
        row["real_sent"] = str(meta["real_sent"])
        row["real_received"] = str(meta["real_received"])
    row.update(outputs)
    shutil.rmtree(logs_dir, ignore_errors=True)   # anything left is stale
    return row


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(exist_ok=True)
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    template = CONFIG_PATH.read_text()

    base = base_params(template)
    keys = list(SWEEP)
    combos = [{**base, **dict(zip(keys, vals))} for vals in itertools.product(*SWEEP.values())]
    jobs, seen = [], set()
    for spec in CORRUPTION:
        for name, flags in SCENARIOS.items():
            for combo in combos:
                params = effective_params(flags, combo)
                key = (spec, name, tuple(sorted(params.items())))
                if key in seen:
                    continue
                seen.add(key)
                for lat in LATENCY_MODELS:
                    for pause in FIRST_HOP_PAUSES:
                        for rep in range(REPEATS):
                            jobs.append((spec, name, flags, params, lat, pause, rep))
    manifest_path = OUT_DIR / f"summary_{MANIFEST_TAG}_{run_ts}.csv"
    started = time.time()
    print(f"Sweep: n_layers={N_LAYERS}, l_mixes_per_layer={MIXES_PER_LAYER}, "
          f"corruption={CORRUPTION}, scenarios={list(SCENARIOS)}, latency={LATENCY_MODELS}, "
          f"first_hop_pause={FIRST_HOP_PAUSES}, sweep={ {f'{s}.{k}': v for (s, k), v in SWEEP.items()} }, repeats={REPEATS} "
          f"-> {len(jobs)} runs on {WORKERS} workers", flush=True)

    done = failed = 0
    # Rows are written and flushed as they complete, so a killed sweep still
    # leaves a usable manifest. Only the main thread touches the file.
    with manifest_path.open("w", newline="") as f, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader(); f.flush()
        futures = {pool.submit(run_one, template, *j, run_ts): j for j in jobs}
        for fut in as_completed(futures):
            spec, name, _, params, lat, pause, rep = futures[fut]
            row = fut.result()
            writer.writerow(row); f.flush()
            done += 1; failed += row["failed"] != "0"
            print(f"[{done}/{len(jobs)}] {name} {spec_label(spec)} {params_label(params)} {lat} P{pause:g} rep={rep} "
                  f"{'FAILED rc=' + row['failed'] if row['failed'] != '0' else row['_seconds'] + 's'}", flush=True)

    elapsed = time.time() - started
    print(f"Done in {elapsed / 60:.1f} min ({failed} failed). Saved outputs to: {OUT_DIR}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
