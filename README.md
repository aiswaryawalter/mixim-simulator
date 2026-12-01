# entropy-combined

A SimPy mixnet simulator for measuring how **dummy traffic** affects sender anonymity (entropy), with every dummy-timing feature in one code base:

| Feature | Switch |
|---|---|
| Constant-rate dummies | `[DUMMIES] dummy_schedule = constant` |
| Start-of-epoch burst dummies | `dummy_schedule = burst` |
| Exponential-decay dummies | `dummy_schedule = exp_decay` |
| Transition window (drain) | `[DRAIN] drain = True` |

Each schedule works with each **dummy type** (client, link, multi-hop), with the transition window on or off. One run uses one combination. A sweep runs many combinations.

`entropy-burst`, `entropy-exponential` and `entropy-transition` contain the **same simulator code**: identical file hashes as of 2026-12-01. They differ only in default config and sweep grid, and they hold the data of the experiments listed in §7. Developer notes are in `CLAUDE.md`.

---

## 1. Fixed setup used in all experiments

| Parameter | Section / key | Value |
|---|---|---|
| Clients | `[DEFAULT] n_clients` | 250 |
| Real-message rate per client | `[DEFAULT] lambda_c` | 1 per time unit |
| Epoch length (real messages sent on [0, T)) | `[DEFAULT] sim_duration` | T = 20 |
| Topology | `[TOPOLOGY] type`, `n_layers`, `l_mixes_per_layer` | stratified, L = 3 layers, M = 10 mixes per layer |
| Mix type | `[MIXING] mix_type` | poisson (the only working type) |
| Latency model | `[LATENCY] model` | nym: mix-mix hops from the Nym one-way delay matrix, client hops 0.05 |
| First-hop pause | `[LATENCY] first_hop_pause` | 0 |

Real messages are sent at 250 per time unit network-wide. That gives a measured real load of about **2.44 messages per mix-mix link per time unit**.

---

## 2. Every parameter that defines an experiment

### 2.1 Dummy type: `[DUMMIES]`

Set **at most one** of these to `True`. They are checked in order (if/elif), so only the first `True` one takes effect. All three `False` gives the **no-dummy baseline**.

| Dummy type | Flags | Who sends | Route | Rate per source, from ρ |
|---|---|---|---|---|
| No dummies (baseline) | all `False` | – | – | – |
| Client dummies | `client_dummies = True` | every client | full L-hop loop back to the sender (counts as a received message) | λ_cd = ρ·M²/C = **0.4ρ per client** |
| Link dummies | `link_based_dummies = True` | every mix in layers 1…L−1 | one hop, dropped at the next mix | λ_ld = ρ·M = **10ρ per mix** |
| Multi-hop dummies | `multiple_hop_dummies = True` | every mix in layers 1…L−1 | to the last layer, dropped there | λ_md = 2Mρ/L = **6.67ρ per mix** |

**ρ (`rho`)** is the dummy-to-real link-load ratio. The formulas are chosen so that, at the same ρ, all three dummy types put the same dummy load on mix-mix links. Measured load: **0.98, 1.96 and 3.93** dummy messages per mix-mix link per time unit at ρ = 1, 2, 4, for every type.

`rate_client_dummies` and `rate_mix_dummies` in the config are **ignored**. Rates always come from ρ.

### 2.2 Dummy schedule: `[DUMMIES] dummy_schedule`

The schedule changes only the **timing** of the active dummy type, never its route. λ is the per-type rate from §2.1 at the given ρ.

| `dummy_schedule` | Rate over time | Parameters used | Total expected dummies over [0, T) |
|---|---|---|---|
| `constant` | λ(ρ) throughout | `rho` | λ·T |
| `burst` | λ(`burst_rho`) on [0, `burst_duration`), then λ(ρ) | `rho`, `burst_rho`, `burst_duration` | higher than constant by (λ(burst_rho) − λ(ρ))·burst_duration |
| `exp_decay` | λ(t) = λ0·e^(−αt), with λ0 = α·λ(ρ)·T / (1 − e^(−αT)) | `rho`, `alpha` | **equal to constant** (λ·T): the same budget, front-loaded |

λ0 for exponential decay at T = 20, as a multiple of the constant rate λ(ρ):

| α | 0.05 | 0.2 | 0.7 | 2.0 |
|---|---|---|---|---|
| λ0 / λ(ρ) | 1.58 | 4.07 | 14.0 | 40.0 |
| rate at t = 20, as a multiple of λ(ρ) | 0.58 | 0.07 | ≈ 0 | ≈ 0 |

Rules:
- `burst_rho` and `burst_duration` are read **only** when the schedule is `burst`.
- `alpha` is read **only** when the schedule is `exp_decay`, and must be > 0.
- `burst_rho < rho` is allowed and gives a reduced rate at the start.
- `burst_duration ≥ sim_duration` makes the whole epoch a burst.
- With no dummies (baseline), the schedule is ignored.
- Both schedules are sampled exactly. A burst gap that crosses the burst boundary is redrawn at the boundary. Exponential decay inverts the integrated rate.

### 2.3 Transition window: `[DRAIN]`

| Key | Values | Meaning |
|---|---|---|
| `drain` | `False` | **Instant switch.** The run stops at `sim_duration`. Messages still in the network are never delivered. |
| | `True` | **Transition window.** Clients stop sending *real* messages at `sim_duration`, while dummies keep flowing. The run continues until `msg_delivery_percent` of the real messages sent have been delivered. |
| `msg_delivery_percent` | 0–100 (used: 99) | the delivery target that ends a drain |
| `drain_timeout` | time units (used: 20), or blank for no limit | a safety stop at `sim_duration + drain_timeout` |

Dummies during the drain depend on the schedule:

| Schedule | Dummy rate during the drain |
|---|---|
| constant | stays at λ(ρ) |
| burst | λ(ρ) |
| exp_decay | continues on its curve, so almost none for α ≥ 0.2 (see the table in §2.2) |

`msg_delivery_percent` and `drain_timeout` are ignored when `drain = False`.

### 2.4 Other swept settings

| Parameter | Section / key | Values used | Effect |
|---|---|---|---|
| End-to-end latency target | `[TOPOLOGY] E2E` | 1 (default), 3, 5 | Mean mix delay per layer = (E2E − 4·0.05)/3: 0.27, 0.93 and 1.60 time units. **Integer only**: `int()` is applied, so 0.5 fails. `[MIXING] mu` is ignored. |
| Corrupted mixes | `[THREATMODEL] corrupt_mixes` | 0 (default), 3, 6, 10 | That many mixes are drawn uniformly from all 30 (`balanced_corruption = False`). Corrupt mixes do not mix probabilities. |
| Per-layer corruption | `[THREATMODEL] corrupt_layout` | e.g. `4,1,1` | exact count per layer; overrides `corrupt_mixes` |

---

## 3. All valid combinations

A complete experimental setting is one choice from each row:

| Dimension | Choices |
|---|---|
| Dummy type | baseline · client · link · multi-hop |
| Schedule | constant · burst (`burst_rho`, `burst_duration`) · exp_decay (`alpha`) |
| ρ | any > 0 (used: 1, 2, 4) |
| Transition window | off · on (`msg_delivery_percent`, `drain_timeout`) |
| E2E | integer ≥ 1 (used: 1, 3, 5) |
| Corruption | 0…30 (used: 0, 3, 6, 10) |

The baseline has no dummies, so schedule, ρ and the burst and α parameters don't apply to it. It still varies with the transition window, E2E and corruption.

For each choice of ρ, burst values, α, E2E and corruption, the distinct runs are:

| | Baseline | Client | Link | Multi-hop |
|---|---|---|---|---|
| constant, drain off | ✓ (no schedule) | ✓ | ✓ | ✓ |
| constant, drain on | ✓ (no schedule) | ✓ | ✓ | ✓ |
| burst, drain off | = baseline | ✓ | ✓ | ✓ |
| burst, drain on | = baseline | ✓ | ✓ | ✓ |
| exp_decay, drain off | = baseline | ✓ | ✓ | ✓ |
| exp_decay, drain on | = baseline | ✓ | ✓ | ✓ |

That is 2 baseline runs plus 18 dummy runs per point. `run-sweep.py` collapses the duplicates automatically (§5).

---

## 4. Running one simulation

Edit `ConfigFile.ini`, then:

```bash
python3.12 -m venv --clear venv_mixim && source venv_mixim/bin/activate
pip install -r requirements.txt
python main.py
```

Results are written to `Logs/`, and the next run overwrites them. Example configs:

```ini
# Link dummies, start-of-epoch burst (rho 6 for 2 units, then rho 2), with transition window
[DUMMIES]
client_dummies = False
link_based_dummies = True
multiple_hop_dummies = False
rho = 2
dummy_schedule = burst
burst_rho = 6
burst_duration = 2
[DRAIN]
drain = True
msg_delivery_percent = 99
drain_timeout = 20
```

```ini
# Client dummies, exponential decay alpha = 0.2, instant switch
[DUMMIES]
client_dummies = True
link_based_dummies = False
multiple_hop_dummies = False
rho = 2
dummy_schedule = exp_decay
alpha = 0.2
[DRAIN]
drain = False
```

A full-size run (250 clients) takes hours and about 5 GB of memory. Runtime grows with the square of the number of messages. For a quick check, set `n_clients` to about 20.

---

## 5. Running many combinations: `run-sweep.py`

`run-sweep.py` reads `ConfigFile.ini` as a template and **never modifies it**. It runs:

> every dummy type in `SCENARIOS` × every corruption value × every combination of the `SWEEP` values × `REPEATS`

Each run gets its own scratch folder under `runs/`. Results go to `files/combined/`, with a manifest `summary_combined_<timestamp>.csv` (one row per run, recording every swept value, the end time and real messages sent and received). The manifest is written row by row, so an interrupted sweep keeps its finished runs.

**Duplicates are removed.** Values that cannot affect a run are blanked before runs are listed:
- the schedule and ρ for the baseline
- `burst_*` unless the schedule is burst
- `alpha` unless the schedule is exp_decay
- the drain settings unless drain is on

Listing all of them in one sweep is therefore safe.

### What to sweep: a JSON file (recommended)

Keys are `SECTION.key`, and values are lists of strings:

```json
{"DUMMIES.dummy_schedule": ["constant", "burst", "exp_decay"],
 "DUMMIES.burst_rho": ["6"], "DUMMIES.burst_duration": ["2"], "DUMMIES.alpha": ["0.2"],
 "DRAIN.drain": ["True"], "DRAIN.msg_delivery_percent": ["99"]}
```

Ready-made files in `sweeps/`:

| File | Runs (4 dummy types, C = 0, 10 repeats) |
|---|---|
| `all-schedules-drain.json` | 3 schedules, drain on: baseline + 9 dummy settings = **100 runs** |
| `all-schedules-drain-onoff.json` | 3 schedules × drain on/off: 2 baseline + 18 dummy settings = **200 runs** |

More examples:

```json
{"DUMMIES.dummy_schedule": ["constant"], "DUMMIES.rho": ["1", "2", "4"]}                 // rho sweep
{"DUMMIES.dummy_schedule": ["exp_decay"], "DUMMIES.alpha": ["0.05", "0.2", "0.7", "2.0"]}  // alpha sweep
{"DUMMIES.dummy_schedule": ["burst"], "DUMMIES.burst_rho": ["4", "6", "8"],
 "DUMMIES.burst_duration": ["1", "2"]}                                                     // burst sweep
{"DUMMIES.dummy_schedule": ["constant"], "TOPOLOGY.E2E": ["1", "3", "5"]}                  // latency sweep
```

These example lines contain `//` comments for readability. JSON does not allow comments, so remove them before saving a file.

### Environment overrides

| Variable | Example | Overrides |
|---|---|---|
| `MIXIM_SWEEP_FILE` | `sweeps/all-schedules-drain.json` | the `SWEEP` grid |
| `MIXIM_SCENARIOS` | `client_dummies:link_based_dummies` | which dummy types run (default: all 4 incl. `baseline`) |
| `MIXIM_CORRUPTION` | `0:3:6:10` | `CORRUPTION` (default `[0]`) |
| `MIXIM_REPEATS` | `10` | `REPEATS` (default 10) |
| `MIXIM_WORKERS` | `16` | parallel runs (default `SLURM_CPUS_PER_TASK`) |
| `MIXIM_OUTDIR` / `MIXIM_RUNSDIR` | `files/my-exp` / `runs-my-exp` | output and scratch folders; give concurrent jobs separate ones |

Use **`:`** to separate list values inside `sbatch --export`, which itself splits on commas.

### On the cluster

```bash
sbatch --export=ALL,VENV=venv_combined,MIXIM_SWEEP_FILE=sweeps/all-schedules-drain.json,\
MIXIM_OUTDIR=files/all-schedules-drain,MIXIM_RUNSDIR=runs-all-schedules-drain mixim.sbatch
```

`mixim.sbatch` reserves a whole node (16 workers), recreates the venv named by `VENV`, and runs `run-sweep.py`. Two jobs running at the same time must use **different `VENV`, `MIXIM_OUTDIR` and `MIXIM_RUNSDIR`**.

### Output per run

The files go to `files/<…>/` and are named `<scenario>_L3_M10_C<c>_<S…>_nym_P0_R<rep>_<kind>`. The `<S…>` token encodes the settings, e.g. `Sburst_BR6_BD2_D99`. Each run produces:

| File kind | Contents |
|---|---|
| `_Entropy.csv` | one row per delivered message: `Entropy` (bits, mix-dummy columns excluded), `MessageType`, `TimeLeft`, `TimeReceived` |
| `_SentMessages`, `_ReceivedMessages`, `_DummyMessages` | message logs |
| `_LinkLoad`, `_LinkSummary` | per-hop and aggregated real and dummy load per mix-mix link |
| `_Corruption` | which mixes were corrupt |
| `_config.ini` | the exact config of the run |
| `_RunMeta.json` | end time, why the run ended, real messages sent and received, schedule |

---

## 6. Analysis scripts

All entropy figures use **arrival time** and 0.25-unit bins, with **Real** messages only. Phase windows are warm-up t < 2.75, steady 2.75 ≤ t < 20, and drain t ≥ 20. t_steady = 2.75 comes from the ε rule on the no-dummy baseline. The full method is in `/scratch/loq85qob/figures/phase_entropy_methodology.md`.

| Script | Output |
|---|---|
| `plot-compare.py --dir … --layout {burst,alpha,facet,constant,types}` | entropy progression figures + CSV |
| `plot-baseline-pair.py` | instant switch vs. transition window, no dummies, with ε-rule warm-up shading |
| `phase-means.py --dir … --scenario … --group-by …` | H_warm, H_steady and H_drain per setting (mean, 95% CI) |
| `plot-hwarm-vs-rho.py` | H_warm vs. ρ / dummy load |
| `t-conv-star.py`, `plot-t-conv-star.py` | t_conv^*: time to reach the no-dummy steady entropy (8.559 bits) |

`t-conv-star.py` still lists its input folders in `DIRS` at the top of the file. Edit that list to include new runs.

---

## 7. Experiments already run (code identical to this folder)

All of these runs use C = 0, E2E = 1, ρ = 2 and 10 repeats unless stated.

| Experiment | Settings | Data folder |
|---|---|---|
| No dummies, instant switch | baseline | `linkload-corruption/files/scenarios` |
| No dummies, transition window | baseline, drain on, 99 % | `entropy-transition/files/transition-baseline-nodummy` |
| Constant rate | client / link / multi-hop | `entropy-burst/files/burst-rho6-dur1-C0` |
| Burst, 1 unit | burst_rho 6, burst_duration 1, all types | `entropy-burst/files/burst-rho6-dur1-C0` |
| Burst, 2 units | burst_rho 6, burst_duration 2, all types | `entropy-burst/files/burst-rho6-dur2-C0` |
| Link burst | burst_rho 4 and 8, burst_duration 2 | `entropy-burst/files/burst-link-dur2-C0` |
| Exponential decay | α = 0.05, 0.2, 0.7, 2.0, all types | `entropy-exponential/files/exp-alpha-C0` |
| Constant, ρ sweep | ρ = 1, 4, all types | `entropy-transition/files/const-rho` |
| Constant, corruption | C = 3, 6, 10, all types + baseline | `entropy-transition/files/const-corrupt` |
| Constant, latency | E2E = 3, 5, all types + baseline | `entropy-transition/files/const-e2e` |

**Not run yet:** any dummy schedule with the transition window on. That is what `sweeps/all-schedules-drain*.json` are for.

---

## 8. Known limitations for reviewers

- **Link and multi-hop entropy keeps rising until t = 20.** A dropped mix dummy stays in its mix's pool (`PoissonMix.drop_dummies`), so pools grow throughout the run. This is a suspected cause of the rising entropy, not yet confirmed or fixed. Their "steady" values average a rising curve. Warm-up and t_conv^* values are less affected.
- **A message whose probability row fails the 1 ± 0.3 sum check gets entropy 0.** These zeros are included in the means. At C = 0 every row passes.
- **Runs are not seeded.** Repeats are independent samples, and results are reported as mean ± 95% CI over runs.
- **E2E 3 and 5 runs had not delivered all messages by t = 20:** 85 % and 75 % of real messages had been delivered by then.
