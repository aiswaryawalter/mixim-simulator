# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A SimPy discrete-event mixnet simulator used for research on **dummy-traffic strategies**: how client dummies, link-based dummies, and multi-hop dummies affect anonymity (entropy) versus the traffic load they put on mix-to-mix links.

No tests, no linter, no build step. Validation is "run a simulation and look at the CSVs/plots".

## This folder: all schedules + transition window (entropy-combined)

Created 2026-12-01 from `entropy-transition` (code and scripts only; no data). It is the one place to run any combination of dummy type × schedule (constant / burst / exp_decay) × drain on/off. Differences from entropy-transition: `run-sweep.py` writes to `files/combined/` with manifest tag `combined`, `CORRUPTION = [0]`, the default `SWEEP` lists all three schedules with drain on, and `MIXIM_REPEATS` overrides `REPEATS`; ready-made grids are in `sweeps/`; `ConfigFile.ini` has `burst_rho = 6`. README.md lists every parameter combination for reviewers. The paragraphs below describe the lineage it inherits (text written for entropy-transition: read its `files/transition/` / `summary_transition_` as `files/combined/` / `summary_combined_` here).

Copied from `linkload-corruption` on 2026-11-30 (working tree, including its uncommitted edits), so it carries every change described below: mix-dummy columns excluded from `Entropy`, mix dummies logged before their one-hot, non-covering dummies kept out of pools, `first_hop_pause = 0`, silent `printing=False`, per-run `MIXIM_CONFIG`/`MIXIM_LOGDIR`, `corrupt_layout`, the Nym latency model. `entropy-burst`, `entropy-exponential` and `entropy-transition` share **identical code**; they differ only in `ConfigFile.ini` defaults and the `SWEEP` block of `run-sweep.py`. Keep it that way: a code fix in one folder should be copied to the other two.

Added on top of linkload-corruption:

- **`[DUMMIES] dummy_schedule`** (`Schedule.py`) sets the timing of whichever dummy type is on (client, link or multi-hop): `constant` (linkload-corruption's behaviour), `burst` (rate from `burst_rho` on `[0, burst_duration)`, then from `rho`), or `exp_decay` (`λ(t) = λ0·e^(−αt)`, with `λ0` chosen so the expected count over `sim_duration` equals the constant-rate count). Rates use the same per-type formulas as `rho` (`λ_cd = ρM²/C`, `λ_ld = ρM`, `λ_md = 2Mρ/L`). Both schedules are sampled exactly: burst by resampling at the boundary, exp-decay by inverting the integrated rate. linkload-exponential resampled at the current rate after each event instead, which is an approximation. Start-of-session burst client dummies are plain `ClientDummy` (linkload-burst called them `BurstDummy`, which the new entropy code would not have recognised). Mix dummies keep linkload-corruption's ordering: created, logged and pooled first, then wait one gap before leaving.
- **`[DRAIN]`** is the transition window from `transition-window`. With `drain = True`, clients stop sending `Real` messages at `sim_duration`, while dummies keep flowing. The run ends once `msg_delivery_percent` of the Real messages sent have been delivered (counted in `Simulation.real_sent`/`real_received`), or at `sim_duration + drain_timeout` as a safety stop. A run that empties its event queue first ends cleanly instead of crashing. Under drain, `LinkSummary` rates divide by the actual run length (`load_duration`), because the counts include the drain tail.
- **`[DEFAULT] sim_duration`** replaces the hardcoded 20.
- **`..._RunMeta.json`** per run records the end time, why the run ended, `real_sent`/`real_received`, the drain settings and both schedules.
- **`run-sweep.py`** is `run-corrupt.py` plus a `SWEEP` grid of `(section, key) -> values`. Values that cannot affect a run are collapsed and the duplicate jobs dropped: schedule keys for the baseline, `burst_*` unless the schedule is burst, `alpha` unless it is exp_decay, and drain keys unless drain is on. Output goes to `files/transition/`, with manifest `summary_transition_<ts>.csv` (which carries the swept values plus `sim_end_time`, `real_sent`, `real_received`) and a snapshotted `_RunMeta.json`. `LATENCY_MODELS = ["nym"]` by default. `mixim.sbatch` runs `run-sweep.py` unless `DRIVER=` is set. `plot-corrupt.py` globs `summary_corrupt_*` and does not group by the swept keys, so plotting these manifests still needs a script.

Defaults: `dummy_schedule = constant`, `drain = True`, `msg_delivery_percent = 99`, `drain_timeout = 20`. The sweep runs corruption 0/3/6/10 × 4 scenarios (baseline included) × 10 repeats = 160 runs.

## Commands

```bash
source venv_mixim/bin/activate          # venv is gitignored; recreate with python3.12 -m venv --clear venv_mixim
pip install -r requirements.txt

python main.py                          # one simulation using ConfigFile.ini as-is
python run.py                           # sweep: mixes-per-layer 3..10 x 4 dummy scenarios -> files/
python run-sweep.py                     # this folder's sweep (SWEEP grid x corruption x scenarios) -> files/transition/
python run-corrupt.py                   # linkload-corruption's sweep, unchanged (reads this folder's config, so the schedule/drain defaults apply)
python plot.py                          # entropy-vs-arrival-time grid from files/*_Entropy.csv
python plot-corrupt.py                  # 7 figures + table, merging every files/corrupt/summary_corrupt_*.csv

sbatch mixim.sbatch                     # SLURM (epyc-256, --exclusive, 16 workers, 1 day); recreates the venv, then runs run-sweep.py (DRIVER=... to override)
```

There is no checked-in venv and no smoke test. Before iterating on code, cut `n_clients` (250 → ~10) and `l_mixes_per_layer` in `ConfigFile.ini`: cost is O(N²) in messages (see below), so the stock config is a multi-hour run, not a sanity check. Restore the config afterwards — the sweep drivers read it as their base.

**`run-corrupt.py` runs its grid in parallel and never touches the shared config or `Logs/`.** Each run gets `runs/<prefix>/` with its own `config.ini` and `Logs/`, passed to `main.py` via `MIXIM_CONFIG` / `MIXIM_LOGDIR` (both read with a default, so a bare `python main.py` behaves as before). `WORKERS` = `MIXIM_WORKERS` or `SLURM_CPUS_PER_TASK` or 1; runs are ~4–5 GB each, single-threaded, so size it to the cores of an `--exclusive` node. Outputs are *moved* out of the run dir on completion; a failed run records `failed=<rc>` in the manifest instead of aborting the sweep. Its `CORRUPTION` list takes ints (uniform draw of that many) or tuples like `(4, 1, 1)` (exact per-layer counts, random positions within each layer — written to the config as `corrupt_layout = 4,1,1`, which overrides `corrupt_mixes`/`balanced_corruption`; `main.py` rejects an entry above `l_mixes_per_layer`). Layout sweeps go to `files/corrupt_layout/`, uniform sweeps to `files/corrupt/` — the manifest's `layout` column is part of the dedup key in `plot-corrupt.py`, but that script does not yet group by layout, so plotting a layout sweep needs a small extension.

**`printing=False` is now genuinely silent.** All 18 per-hop prints (`PoissonMix`, `Client`, `Relay`, `Simulation`) sit behind the flag; a full run emits ~4 KB of stdout instead of ~1 GB. This is what makes parallel runs safe on the shared filesystem — before it, one sequential job wrote 30–160 GB and stalled for hours on a bad BeeGFS night.

`mixim.sbatch` hardcodes which driver it runs — edit the last `python3.12 <script>` line ([mixim.sbatch:62](mixim.sbatch#L62), currently `run-corrupt.py`) to switch between `run.py`, `run-corrupt.py`, and `main.py`. Measured on the stock config (250 clients, M=10, `REPEATS=10`, 90 runs): 4h06m wall, **MaxRSS 4.8 GB** — so `--mem=50G` is ~10× over, and dropping it to ~8G lets the job land on the many nodes that have free CPUs but only ~10 GB unallocated. `epyc-256` was memory-saturated (every node 240/256 GB allocated); `epyc-768` started immediately. Check fit with CPU *and* memory on the same node, not idle-CPU counts. Stdout runs ~9 MB/s and the `tee` doubles it; 90 runs left ~120 GB on disk (sparse, ~2.5× that apparent) — delete `Logs/mixim-*` afterwards.

`plot.py` only reads the **flat** `files/` directory and silently skips anything outside `3 <= M <= 9`, so it pairs with `run.py` output, not `run-corrupt.py`'s `files/corrupt/` — and it drops the `M=10` run that `run.py` produces. `plot-corrupt.py` is the driver for corrupt sweeps: it reads the manifest rather than globbing filenames, so it works at any M, averages over repetitions, and takes `--x sent` to plot against send time instead of arrival time. It plots whatever scenarios the manifest contains — `run-corrupt.py`'s `SCENARIOS` has no `baseline`, so there is no no-dummy line unless you add one.

With `printing=True` simulations print one or more lines **per message per hop** and a sweep produces tens of GB of stdout — never `cat` such a log; use `head`/`grep`/`tail`. `main.py` now passes `printing=False`; `logging` stays `True` (the CSVs). Old job logs of that size may still sit in `Logs/mixim-*` — safe to delete.

## Architecture

Flow: `main.py` (config → derived rates) → `Simulation` (owns the SimPy env, builds `Network` + `Client`s, runs, computes entropy) → CSVs in `Logs/`.

**Every hop goes through `Attacker.relay()`** in [Relay.py](Relay.py). Nodes never call each other directly — a sender always does `env.process(simulation.attacker.relay(msg, sender, receiver))`. That single choke point applies the 0.05 link delay, marks target messages, logs link load, and checks the end-of-simulation condition. Anything that must observe all traffic belongs there.

**Entropy is computed by propagating probability vectors, not by post-hoc analysis.** Each `Message` carries `pr_target` (probability it is each target) and each `Mix` carries `Pmix` (accumulated probability in its pool). `PoissonMix.update_probabilities` splits `Pmix` evenly across the pool on flush. `Simulation.run()` then reads the final `pr_target` of every received message and computes Shannon entropy **row-wise per message**. Corrupt mixes skip `update_probabilities` entirely — that is the whole mechanism by which corruption reduces anonymity.

**A message whose probability row does not sum to ~1 gets entropy 0, not a missing value.** [Simulation.py:307](Simulation.py#L307) gates on `np.isclose(row_sum, 1.0, atol=0.3)` and writes `0.0` otherwise. Messages that arrive before the vectors stabilise, or whose mass leaked, land in the same bucket as genuinely deanonymised ones. Every downstream `mean_entropy` in the manifests averages those zeros in, so a "low entropy" result is ambiguous between real deanonymisation and unconverged rows — check the row-sum prints or the entropy distribution before drawing a conclusion.

**Pool membership and `Pmix` contribution must move together — that invariant is what keeps entropy meaningful.** `Pmix[j]` is the mass held by the messages currently in the pool, and `update_probabilities` divides it by `len(self.pool)`. A message may therefore occupy a pool slot only if it also contributed its `pr_target` to `Pmix`. [`PoissonMix.drop_dummies`](PoissonMix.py) still appends dropped dummies and never removes them, so pools grow monotonically under `link_based_dummies`/`multiple_hop_dummies` (hundreds of entries; `pool.remove` is an O(n) scan) — but this is **benign**, because a dropped covering dummy leaves behind both a slot and the mass it deposited on arrival, and the two balance. Verified: at `corrupt_mixes = 0` row sums are exactly 1.00 with zero gate failures despite pools reaching ~130. The destructive case is a message holding a slot without contributing mass — which is what non-covering dummies used to do, collapsing mean row sums to 0.74 and zeroing 54.5% of rows at `corrupt_mixes = 3`. They are now excluded from the pool at all three append sites, with a matching guard on `send_msg`'s `pool.remove`. Preserve this invariant in any change to pool handling.

**Targeting is unconditional.** The original design gated target selection on `startAttack` and reset `var = False` after each pick; both are commented out in `Attacker.relay()` ([Relay.py](Relay.py)). So every `Real`/`ClientDummy` message is marked a target on its first hop. Targeting used to also pause each such message 2 time units before that hop; that pause is now `[LATENCY] first_hop_pause`, **0 by default since 2026-11-27** (config, `main.py`, `Simulation` and `run-corrupt.py`'s `FIRST_HOP_PAUSES`). Every result before that date ran with 2 — a 2.0 delay on a 20.0 simulation — so its latencies and early-epoch entropy are not comparable with pause-0 runs. The stable-mix machinery (`set_stable_mix`, `stableMixL1`, `PoissonMix.receive_message`'s pool-average check) still runs but no longer gates anything.

**Runtime and memory are quadratic in message count.** `pr_target` and `Pmix` are grown to `len(Log.sent_messages)` on every hop, and `update_probabilities` loops over the whole vector per message per hop. With 250 clients over 20 time units that is thousands of messages each carrying a thousands-long float list — this, not SimPy, is why a sweep needs hours and 50G. Raising `n_clients`, `simDuration`, or `rho` costs O(N²).

**Client dummies are self-addressed round trips, and they count as received messages.** [Client.py:89](Client.py#L89) sets `receiver = self` for `ClientDummy`, so a client dummy traverses the full L-hop route back to its own sender, is logged by `received_messages_f`, and therefore gets its own entropy row. Enabling `client_dummies` changes the *denominator* of `mean_entropy`, not just the cover traffic — compare scenarios on distributions, not means alone.

**Column `j` of every `pr_target` is row `j` of `SentMessages.csv`**, so a column's owner (and its `MessageType`) is a row lookup. Real messages and client dummies are logged by `Client.send_message` before `relay()` puts their one-hot at `total_messages - 1`; `PoissonMix.send_dummies` likewise logs a mix dummy via `Log.sent_messages_f` *before* placing its one-hot. Before 2026-11-27 the dummy was logged *after*, so every link/multi-hop dummy aliased the previous message's column and the first dummy from each mix (at `t=0`) carried no mass; per-column mass in link/multi-hop results from before that date is unreliable (the row-wise entropy less so). Rows of `ReceivedMessages.csv` and `..._player_Entropy.csv` align positionally; `MessageID` is unique (`<client>_<n>` for client messages, `d_<mix>_<n>` for mix dummies).

**Reported `Entropy` excludes mix-generated dummies (since 2026-11-27).** Mix dummies never reach a client, so a global passive adversary knows a delivered message cannot be one. `Simulation.run()` zeroes every `Dummy`-typed column (link and multi-hop dummies; `ClientDummy` columns are kept, since they look like real messages) in each received row and renormalises the rest before taking Shannon entropy. The 1 ± 0.3 row-sum gate is still applied to the raw row; a row with no non-dummy mass gets NaN, and the returned mean/median/q25 are nan-aware. `..._player_Entropy.csv` also carries `EntropyWithMixDummies` (the old computation, which is what every `Entropy` column and `mean_entropy` before that date means), `NonDummyMass` (raw mass on non-dummy columns before renormalising) and `MessageType`. Check: one real message + link dummies gives `Entropy = 0`. Link/multi-hop results from before this date are not comparable with ones after it; baseline and client-dummy runs are unchanged.

**Nothing is seeded.** `Client.create_message` calls bare `np.random.seed()` on every message ([Client.py:35](Client.py#L35)), reseeding from OS entropy, and mix/route selection uses the unseeded `random` module. Runs are not reproducible and there is no seed knob to add one from — repetitions (`REPEATS` in `run-corrupt.py`) are the only way to average out variance.

**`n_targets` is vestigial in target-all mode.** `Simulation.__init__` still derives and prints it, and `Mix.__init__` sizes `Pmix` from it, but `PoissonMix` immediately grows `Pmix` past that size. It only really drives the dead `Pool`/`TimedMix` paths. Likewise `link_delay = [0.01, 0.1]` at the top of [Relay.py](Relay.py#L1) is unused (the real delay is the hardcoded `0.05`), and `main.py`'s `multiprocessing.Pool`/`param = [3]` is vestigial — `main(rate)` ignores its argument.

**`# to target-all-msgs` / `# to target-fixed-msgs` comment pairs mark two mutually exclusive modes.** The repo is currently in *target-all* mode: every real/ClientDummy message becomes a target, `pr_target` vectors grow dynamically as more messages are sent, and entropy is per-message. The commented-out blocks are the older *target-fixed* mode (a fixed `n_targets` set, entropy column-wise). If you switch modes, you must flip every marked block consistently — they are spread across `Client.py`, `Mix.py`, `PoissonMix.py`, `Relay.py`, and `Simulation.py`.

**Only `PoissonMix` is current.** `Pool.py` and `TimedMix.py` still use fixed `range(self.n_targets)` loops and were never updated for target-all mode or dummy traffic; setting `mix_type = pool`/`time` will `IndexError`. Treat `mix_type = poisson` as the only working path. Likewise only `topology = stratified` is exercised — the `XRD` branches in `Simulation.set_clients`/`Network.create_network` call methods that do not exist (`setStableChain`), and `cascade`/`freeroute` are half-wired.

**`Network` shares `network_dict` at class level.** `Network.network_dict` is a class attribute mutated by `create_network` (`all_mixes` is shadowed by an instance attribute, so only `network_dict` actually leaks). Safe only because the sweep drivers launch each run as a fresh subprocess. Do not run two `Simulation`s in one process.

## Configuration traps

`ConfigFile.ini` is the input, but several values in it are dead:

- **`[MIXING] mu` is ignored.** `mu` is derived as `(E2E - (n_layers+1)*0.05) / n_layers` in [main.py:29](main.py#L29) — i.e. the target end-to-end latency minus link delays, split across layers. `E2E` is parsed with `int()`, so a fractional `E2E = 0.5` raises `ValueError`.
- **`rate_client_dummies` and `rate_mix_dummies` are ignored.** Both are derived from `rho` (dummy-to-real link-load ratio) in [main.py:62-85](main.py#L62-L85), with a different closed form per strategy: `λ_cd = ρM²/C`, `λ_ld = ρM`, `λ_md = 2Mρ/L`. Rates passed to the simulation are the *inverse* (mean inter-arrival time), because `numpy.random.exponential` takes a scale.
- **The three dummy flags are an if/elif chain**, so only the first true one takes effect. Set exactly one; all false is the baseline.
- **`simDuration=20` and `burnout=0` are hardcoded** in [main.py:90](main.py#L90) and [Simulation.py:55](Simulation.py#L55).
- **A run where nothing is received crashes at the end rather than reporting zero.** [Simulation.py:338](Simulation.py#L338) divides by `len(received_messages)`, so a too-short duration or too-low client rate fails with `ZeroDivisionError` *after* the simulation has already run.
- **`balanced_corruption` picks between two placement models.** `False` (the research default) draws **exactly** `corrupt_mixes` distinct mixes uniformly from the whole network, so every layer is equally exposed and the count is exact ([Network.py](Network.py) `create_network`). `True` is deterministic: the first `ceil(corrupt / n_layers)` mixes of every layer, which over-provisions when `n_layers` does not divide `corrupt` (4 over 3 layers builds 6). Before 2026-09-10, `False` was a coin-walk that started at layer 1 and stopped when the budget was spent — corruption never reached the last layer at M=10, and `corrupt_mixes` was only an upper bound. That code is kept commented in `create_network` (marked `FRONT-LOADED`), and its results are archived in `files/corrupt_frontloaded/` as the entry-layer-adversary variant. `..._Corruption.csv` per run records what was actually built under either model.

The sweep drivers **rewrite `ConfigFile.ini` in place** and restore it in a `finally`. A crashed/killed sweep can leave it modified — `git diff ConfigFile.ini` before trusting it. `configparser.write()` also drops every comment, so a config that went through a driver loses the inline notes listing allowed values (`type` = stratified/cascade/free route, `routing` = source/hopbyhop, ...); recover them from git history rather than reconstructing them.

Only `client_dummies` reaches clients (`Client.__init__` spawns a second `send_message` process); `link_based_dummies`/`multiple_hop_dummies` are handed to `Network` → `PoissonMix`, which starts `send_dummies` on **every mix outside the last layer, corrupt or not**, so the achieved dummy load is independent of `corrupt_mixes`.

**Whether a mix dummy counts as cover is decided once, at birth, from its route.** `Mix.create_dummies` fixes the entire route up front, so [`PoissonMix.set_dummy_policy`](PoissonMix.py) can inspect every downstream hop's corruption status and stamp two fields on the message:

- `provides_cover` — true only if the **last mix on the route is honest** *and* **not every earlier mix on the path is corrupt**. A dummy without cover is excluded from the probability machinery entirely: no one-hot at birth, no `Pmix` contribution on arrival, and no pooled share on departure (`update_probabilities` returns without touching it, so it cannot carry mass away and strand it at the drop). It still generates link load and is still logged.
- `drop_layer` — normally `n_layers`, pulled back one layer when the last-layer mix is corrupt *and* the path has ≥3 mixes, so a dummy is never handed to a corrupt mix as its final hop when it has somewhere earlier to stop. A one-hop dummy always completes its single hop.

A covering dummy born at a corrupt mix still gets its one-hot: that mix skips `update_probabilities`, so the dummy leaves one-hot exactly as a real message leaving a corrupt layer-1 mix does. Real messages and client dummies keep the `Message.__init__` defaults (`provides_cover=True`) and are unaffected — a client dummy is treated exactly like a real message at every mix, corrupt or not.

(Before 2026-09 corrupt mixes emitted no dummies at all and `corrupt_mixes` silently lowered dummy load. `files/corrupt_frontloaded/` post-dates that fix and the cover rule but pre-dates uniform corrupt placement; see its README.)

## Outputs

`Logs/` is overwritten by every run, so drivers snapshot it into `files/` between runs under `<scenario>_L<layers>_M<mixes>[_C<corrupt>_R<rep>]_<kind>.csv`, plus a `summary_*.csv` manifest with one row per run. Both `Logs/` and `files/` are gitignored.

**`Logs/` filenames are inconsistent, and any new driver must handle both forms.** `SentMessages.csv`, `ReceivedMessages.csv` and `DummyMessages.csv` are written unprefixed, while `..._player_Entropy.csv`, `..._player_Targets.csv`, `LinkLoad.csv` and `LinkSummary.csv` all carry a `<L>layers_<M>mixes_` prefix ([Simulation.py:264-269](Simulation.py#L264-L269)). That split is exactly what broke the driver below.

**`run-corrupt.py` snapshots seven CSVs plus the config per run.** Besides Entropy/Targets/Sent/Received/Dummy it copies the prefixed `LinkLoad.csv` and `LinkSummary.csv`, the `Corruption.csv` map, and a `..._config.ini` (the manifest alone omits `n_clients`, `rho`, `lambda_c`, `E2E`). Before 2026-09-09 it looked for *unprefixed* link-load names and `copy_if_exists` silently skipped them, so every manifest older than that has `0.00000000` in all four `avg_*_per_link` columns — those numbers are not real, re-derive or re-run.

`LinkLoad.csv` is one row per hop; `LinkSummary.csv` is `Simulation.aggregate_link_load()`'s per-layer-transition aggregate plus a global `FromLayer=ALL` row. It keeps only mix→mix hops (client→mix and mix→client are excluded), and link counts are *assumed* from a fully connected stratified topology (`M²` directed links per transition, `(L-1)·M²` overall) rather than counted from the data.

`run-corrupt.py` writes and flushes its manifest row-by-row, so a killed sweep still leaves usable rows; `run.py` only writes its manifest after the whole sweep finishes and leaves `run_timestamp` blank. Prefer the `run-corrupt.py` shape when adding a driver.

## Other directories

`experiments/` holds frozen copies of earlier runs — plots, their driver scripts, and a readme pinning the config used. When finishing an experiment, snapshot the scripts and config there rather than relying on the working tree. Note `experiments/ target-row-sent-time/` has a **leading space** in its name; quote paths into it.

`valid_topologies/` is unrelated standalone combinatorics (hypergeometric corruption probabilities over topologies) — it does not import from or feed the simulator, and `all_topologies_optimized.py` needs `tqdm`, which is not in `requirements.txt`.
