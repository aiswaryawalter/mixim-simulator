#!/usr/bin/env python3
"""Scenario sweep: no dummies / client / link / multi-hop dummies x REPEATS,
everything else taken from ConfigFile.ini as-is (n_clients, lambda_c, E2E, rho,
topology, corruption, latency model, first_hop_pause).

Reuses run-corrupt.py's machinery -- one isolated runs/<prefix>/ dir per run,
MIXIM_WORKERS / SLURM_CPUS_PER_TASK parallel workers, outputs moved to OUT_DIR,
a summary_corrupt_<ts>.csv manifest written row by row -- so plot-corrupt.py
reads its output unchanged:  python plot-corrupt.py  (pointed at OUT_DIR).

Env overrides (all optional):
  MIXIM_BASE_CONFIG  template config        (default ConfigFile.ini)
  MIXIM_REPEATS      repetitions/scenario   (default 10)
  MIXIM_OUT          output directory       (default files/scenarios)
  MIXIM_RUNS         per-run scratch dir    (default runs/; set it when two
                     sweeps run at the same time)
"""
import configparser
import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("run_corrupt", ROOT / "run-corrupt.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)

base = Path(os.environ.get("MIXIM_BASE_CONFIG", ROOT / "ConfigFile.ini"))
cfg = configparser.ConfigParser()
cfg.read(base)

# Everything but the dummy flags comes from the base config. run_one() reads
# these module globals at call time, so overriding them here is enough.
rc.CONFIG_PATH = base
rc.OUT_DIR = Path(os.environ.get("MIXIM_OUT", ROOT / "files" / "scenarios"))
# Separate scratch dir lets two sweeps run at once: run dirs are named by
# scenario/rep only, and run_one() deletes an existing one before starting.
rc.RUNS_DIR = Path(os.environ.get("MIXIM_RUNS", rc.RUNS_DIR))
rc.N_LAYERS = int(cfg["TOPOLOGY"]["n_layers"])
rc.MIXES_PER_LAYER = int(cfg["TOPOLOGY"]["l_mixes_per_layer"])
layout = cfg["THREATMODEL"].get("corrupt_layout", "").strip()
rc.CORRUPTION = [tuple(int(x) for x in layout.split(","))] if layout else [int(cfg["THREATMODEL"]["corrupt_mixes"])]
rc.LATENCY_MODELS = [cfg["LATENCY"].get("model", "constant").strip()] if cfg.has_section("LATENCY") else ["constant"]
rc.FIRST_HOP_PAUSES = [float(cfg["LATENCY"].get("first_hop_pause", 0))] if cfg.has_section("LATENCY") else [0.0]
rc.REPEATS = int(os.environ.get("MIXIM_REPEATS", 10))
# rc.SCENARIOS already holds exactly the four: baseline (no dummies),
# client_dummies, link_based_dummies, multiple_hop_dummies -- each with exactly
# one flag set, so the if/elif in main.py never sees two on at once.

if cfg["DEFAULT"].getboolean("single_real_msg", fallback=False):
    raise SystemExit("single_real_msg = True in the base config: set it False for a sweep")

print(f"[run-scenarios] base={base} n_clients={cfg['DEFAULT']['n_clients']} "
      f"lambda_c={cfg['DEFAULT']['lambda_c']} E2E={cfg['TOPOLOGY']['E2E']} rho={cfg['DUMMIES']['rho']}",
      flush=True)
rc.main()
