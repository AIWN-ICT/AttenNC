# AttenNC

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/AIWN-ICT/AttenNC/blob/main/LICENSE)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)

AttenNC is an adaptive learning and simulation framework for generalizable network coding. It combines Source/Relay DQN with optional GNN-based relay-node selection, and includes training, evaluation, topology/protocol configuration, and experiment-output utilities.

### What this repo is / is not

- **This repo is** a research prototype for RL + network coding and a reproducible experiment framework for algorithm comparison.
- **This repo is not** a high-fidelity industrial network simulator for strict real-world latency/capacity certification.

---

## Table of Contents

- [Project structure](#project-structure)
- [Environment](#environment)
- [Quick start](#quick-start)
- [Mode behavior (`--mode on|off`)](#mode-behavior---mode-onoff)
- [Outputs](#outputs)
- [Rank and decodability (GF(2))](#rank-and-decodability-gf2)
- [Configuration](#configuration)
- [Recommended `EPISODES` / `Max_test` settings](#recommended-episodes--max_test-settings)
- [Paper topologies (Fig. 5)](#paper-topologies-fig-5)
- [TDMA schedule](#tdma-schedule)
- [Notes for GitHub publishing](#notes-for-github-publishing)
- [Simulation time model and event scheduling](#simulation-time-model-and-event-scheduling)
- [Packet loss model](#packet-loss-model)
- [FAQ](#faq)

---

## Project structure

### 1) Minimal must-read (quick start map)

```text
AttenNC/
├─ main.py                   # CLI entry: `train` / `test`
├─ train.py                  # Training workflow
├─ test.py                   # Test/evaluation command wrapper
├─ evaluate.py               # Main simulation + evaluation loop
├─ config.py                 # RL/MAC/PHY hyperparameters
├─ config_topology.py        # Topology, links, TDMA slots (derived)
├─ config_topology_paper.py  # Paper Fig. 5 topologies (N = 5/6/15/20)
├─ reproduce_paper_fig7.py   # Reproduce Fig. 7 / Table II metrics
├─ config_parser.py          # Runtime config merge/parse
├─ simulation_slots.py       # Episode/slot-level simulation orchestration
├─ utils/                    # Source/Relay DQN, GNN, replay buffer
└─ models/examples/          # Lightweight demo checkpoints
```

### 2) Complete file map (full list)

```text
AttenNC/
├─ Core entry files
│  ├─ main.py
│  ├─ train.py
│  ├─ test.py
│  ├─ evaluate.py
│  ├─ config.py
│  ├─ config_topology.py
│  └─ config_parser.py
│
├─ Simulation core modules
│  ├─ simulation_slots.py
│  ├─ slot_simulator.py
│  ├─ simulation_context.py
│  ├─ network_layers.py
│  ├─ layer_node.py
│  ├─ node.py
│  ├─ mac_layer.py
│  ├─ phy_layer.py
│  ├─ forwarding.py
│  ├─ coding_actions.py
│  ├─ coding_buffers.py
│  ├─ link_utils.py
│  ├─ link_events.py
│  ├─ topology_utils.py
│  ├─ rewards.py
│  ├─ efficiency_stats.py
│  ├─ interference_radius_check.py
│  ├─ pdu.py
│  ├─ results_writer.py
│  └─ data_processor.py
│
├─ Topology and reproduction tooling
│  ├─ config_topology_paper.py # paper Fig. 5 topologies + schedule builder
│  ├─ reproduce_paper_fig7.py  # P(N_s <= n), N_s, redundancy overhead
│  └─ tests/
│     ├─ test_finite_field_rank.py # GF(2) rank unit tests
│     └─ test_frame_slot.py        # TDMA schedule unit tests
│
├─ Learning modules
│  └─ utils/
│     ├─ source_dqn_agent.py
│     ├─ relay_dqn_agent.py
│     ├─ gnn_model.py
│     ├─ replay_buffer.py
│     ├─ noisy_linear.py
│     ├─ source_agent_pytorch.py
│     ├─ relay_agent_pytorch.py
│     └─ __init__.py
│
├─ Models and artifacts
│  ├─ models/
│  │  ├─ examples/
│  │  ├─ checkpoints/
│  │  └─ README.md
│  ├─ results/             # generated at runtime
│  ├─ packet_log/          # generated at runtime
│  └─ data_attenNC/        # generated at runtime
│
├─ requirements.txt
├─ .gitignore
└─ README.md
```

## Environment

- Python 3.10+
- PyTorch-compatible CPU or GPU environment

Install dependencies:

```bash
pip install -r requirements.txt
```

### Dependency installation notes

`torch-geometric` must match your installed `torch` build, Python version, and CPU/CUDA setup. If `pip install -r requirements.txt` fails at `torch-geometric`, install PyTorch first, verify it works, then install PyG with platform-specific instructions.

Recommended order:

```bash
pip install torch
pip install -r requirements.txt
```

References:

- PyG install guide: `https://pytorch-geometric.readthedocs.io/`
- PyTorch install guide: `https://pytorch.org/get-started/locally/`

This is especially important on:

- CUDA-enabled environments
- Windows
- newer Python versions
- custom GPU driver/toolkit combinations

## Quick start

Run commands from the `AttenNC` directory.

### Train

```bash
python main.py train
```

Optional arguments:

- `--model-dir`: directory for saving/loading checkpoints
- `--result-dir`: directory for generated outputs
- `--best-state`: filename or path of the random-state snapshot
- `--skip-compile`: disable `torch.compile` for compatibility
- `--mode`: `on` / `off`
- `--eval-interval`: run evaluation every N episodes (`>= 1`), overriding `TRAIN_EVAL_INTERVAL` in `config.py` for that run

Example:

```bash
python main.py train --model-dir ./models/checkpoints/best_by_avg_source_send --result-dir ./results --skip-compile --mode on --eval-interval 5
```

### Test / evaluate

```bash
python main.py test
```

Example:

```bash
python main.py test --model-dir ./models/examples/best_by_avg_source_send --result-dir ./results --skip-compile --mode off
```

You can also run `test.py` directly with explicit checkpoint paths:

```bash
python test.py --model-dir models/best_by_avg_source_send --best-state models/best_by_avg_source_send/best_epoch.pkl
```

If `--model-dir` / `--best-state` are omitted, `test.py` uses built-in default paths.

`--best-state` supports:
- filename only (resolved under final `--model-dir`), e.g. `best_epoch.pkl`
- relative path (resolved from project directory)
- absolute path

`best_epoch.pkl` is used for RNG-state restoration; missing it does not block testing but affects strict reproducibility. See [`models/README.md`](./models/README.md).

## Mode behavior (`--mode on|off`)

`--mode` controls relay coding-node selection and automatically uses mode-specific subfolders (`selection_on/` or `selection_off/`) under the provided `--model-dir` and output directories.

In short: `--mode on` trains/tests Source DQN + Relay DQN + GNN, while `--mode off` trains/tests Source DQN + Relay DQN without relay coding-node selection.

For the complete checkpoint layout and naming/saving rules (including `episode_<index>` best-checkpoint folders), see [`models/README.md`](./models/README.md).

## Rank and decodability (GF(2))

Coding vectors are XOR combinations of source packets, so they live in GF(2). Every rank/decode/reward decision uses `coding_buffers.finite_field_rank`, which performs Gaussian elimination over GF(`field_size`) with modular inverses instead of the real-valued `np.linalg.matrix_rank` SVD estimate.

The two definitions disagree on such packets: `[1, 1, 0]`, `[1, 0, 1]`, `[0, 1, 1]` sum to zero modulo 2 (rank 2), while the same rows are linearly independent over R (rank 3). Using the real-valued rank therefore overestimates decodability and gives the source/reward signals a rank increase that the destination cannot actually decode.

- `CODING_FIELD_SIZE` (default `2`) selects the field. `field_size` must be prime, since every non-zero element needs a modular inverse; passing a composite size raises `ValueError`.
- `finite_field_rank(matrix, field_size=CODING_FIELD_SIZE)` returns `0` for an empty buffer and accepts integral floats, so existing `np.zeros(K)` buffers work unchanged.
- `tests/test_finite_field_rank.py` cross-checks the implementation against an independent bitmask elimination and covers the GF(2)/R discrepancy (`python3 tests/test_finite_field_rank.py`).

## Outputs

By default, artifacts are written to mode-specific subfolders (`selection_on/` / `selection_off/`) under:

- `results/`: per-run summaries and logs
  - `reward_log`: episode reward metric
  - definition: `(sum of episode rewards) / (source packet transmissions at decode time)`
  - in training: single evaluated episode value
  - in testing: mean value over `Max_test` runs
- `packet_log/`: packet transmission count CSV files
- `data_attenNC/`: aggregated decode-probability and related metrics
  - includes summary statistics suitable for plotting decode-latency CDF (cumulative distribution), used as a supplementary stability/comparison view
- `models/checkpoints/`: local training checkpoints (typically untracked)
- `models/examples/`: lightweight demo checkpoints for reproducibility

See [`models/README.md`](./models/README.md) for checkpoint layout details.

## Configuration

Main settings:

- `config.py`: episode count, RL hyperparameters, timing parameters, MAC/PHY packet settings
  - `EPISODES`: number of training episodes in `train` mode.
  - `Max_test`: number of repeated simulation runs used to compute evaluation/test averages.
- `config_topology.py`: node layout, connectivity, link structure, and the
  topology-derived TDMA `FRAME_SLOT` (`topology_utils.derive_frame_slot`)

### Recommended `EPISODES` / `Max_test` settings

These are baseline recommendations for the default topology/config; larger topologies may require more episodes.

Recommended values used in this project workflow:

- **Training (`python main.py train`)**
  - `EPISODES = 10000`
  - `Max_test = 100` or `1000`
    - `Max_test = 1000` gives more stable evaluation statistics but significantly increases training time.
- **Testing (`python main.py test`)**
  - When running pure test/inference, `EPISODES` is not used.
  - `Max_test = 1000` for stable statistics.

Training-model selection note:

- During training, the code periodically runs evaluation (`run_evaluate`) and uses test/evaluation metrics to select and save the current best model checkpoint (see `train.py`, e.g., `metrics["is_best"]`, `metrics["avg_s_f"]`, and `save_best_models(...)`).

Relay coding-node selection can be set in code and overridden by CLI:

- `ENABLE_RELAY_CODING_SELECTION = True/False`
- `python main.py train --mode on|off`
- `python main.py test --mode on|off`

For reproducible experiments, record exact configuration values used in these files.

### Paper topologies (Fig. 5)

`config_topology.py` keeps the 8-node example as the default. The four
topologies of the AttenNC paper are available through `config_topology_paper.py`
and are selected with environment variables:

| Variable | Meaning |
|---|---|
| `ATTNC_TOPOLOGY` | `n5`, `n6`, `n15` or `n20` (relay count `N` of Fig. 5). Unset keeps the legacy example. |
| `ATTNC_PER` | Packet error rate of the uniform erasure channel, default `0.05`. Link success probability is `1 - PER`. |

`n6` is the same 8-node graph as the default example (`S -> {R1,R2,R3}`, cross
links `R1->{R4,R5}`, `R2->{R5,R6}`, `R3->{R6}`, all relays `-> D`), but with
uniform link success probability, matching the paper's erasure-channel model.
`n20` edges are an approximate reconstruction from Fig. 5(d).

Example - reproduce the Fig. 7(a) / Table II setting (K = 5, N = 6):

```bash
ATTNC_TOPOLOGY=n6 ATTNC_PER=0.05 python main.py test --mode on --skip-compile
```

For the paper's PER sweep, evaluate per error rate and aggregate the
per-episode source transmissions (`result/.../evaluation_avg_source_sends.txt`)
into a decoding-probability CDF.

### TDMA schedule

`config_topology.FRAME_SLOT` is derived from the adjacency matrix by
`topology_utils.derive_frame_slot`: the destination never transmits, the source
gets slot 1, and every relay gets one slot per upstream branch (its in-degree,
at least one, capped at `max_slots_per_node=4`).

For the default 8-node graph this reproduces the former hand-written table
exactly (`0:[1], 1:[2], 2:[3], 3:[4], 4:[5], 5:[6,7], 6:[8,9], 7:[0]`), so
existing results are unchanged, while larger topologies now receive a complete
schedule automatically instead of leaving nodes 8+ without a transmit slot.
Set `ATTNC_FRAME_SLOT=manual` to fall back to the hand-written `config.FRAME_SLOT`.

Schedule tests: `python3 tests/test_frame_slot.py`.

## Notes for GitHub publishing

- Keep source code and documentation in the repository.
- Ignore generated outputs and temporary files via `.gitignore`.
- Commit only small demo checkpoints under `models/examples/`.
- Keep training outputs in `models/checkpoints/` local-only, or distribute large files via Git LFS/GitHub Releases.

## Simulation time model and event scheduling

AttenNC uses a slot-driven simulation loop with delayed event commitment. In each frame, source/relay transmission decisions are made in TDMA slots, while packet arrivals, ACK/NACK feedback, and decode/reward acknowledgments are applied when modeled arrival times are reached.

### ACK timing approximation

In this release, control feedback packets are modeled with propagation/transmission delay but do **not** consume an additional dedicated TDMA data slot. This applies to link-level `ACK`/`NACK`, destination-to-source `DECODE_ACK`, and reward propagation `REWARD_ACK`. These packets are inserted into delayed event queues and committed when their modeled arrival times are reached.

### Implications and limitations

This approximation is suitable for **relative** comparison of coding/forwarding policies under fixed configurations because it keeps RL decision points aligned with data-transmission slots and improves reproducibility by avoiding extra control-channel contention assumptions. However, it is less suitable for strict absolute-latency claims in systems where control-channel occupancy is a dominant bottleneck.

Future higher-fidelity directions include explicit control-slot (or mini-slot) modeling for ACK/NACK/DECODE_ACK, control-traffic contention/collision modeling, and a fully event-driven concurrent scheduler with globally ordered same-timestamp processing.

Why this design is used now:

- Aligns control decisions with TDMA slots for RL state/action construction and reward accounting.
- Supports explicit propagation/transmission delay modeling on data and control paths.
- Keeps behavior stable and reproducible across topology-level experiments.

Scope note:

- This release is not a fully asynchronous event-only network simulator.
- Delay values are more suitable for relative algorithm comparison under fixed configurations than for absolute real-world latency matching.
- In high-concurrency cases, a pure event-driven engine with globally ordered same-timestamp events can provide better delay fidelity.

Future direction: evolve from hybrid slot+event scheduling toward event-level concurrent scheduling while preserving metric comparability with existing results.

## Packet loss model

AttenNC currently uses a link-quality packet-loss model: each directed link has a delivery probability, and each packet reception is sampled from that probability during simulation.

Per-link delivery probabilities are defined in `config_topology.py` and consumed at runtime.

For the paper topologies (`ATTNC_TOPOLOGY`, see [Paper topologies](#paper-topologies-fig-5)) every link is instead an independent erasure channel with a uniform packet error rate: success probability is `1 - ATTNC_PER` (default `0.05`), matching the paper's `PER in [0, 0.1]` setting. Without `ATTNC_TOPOLOGY` the per-link table above is used unchanged.

Alternative: a SINR/interference-threshold model, where packet success depends on instantaneous signal, noise, and interference.

Why link-quality model is used in this release:

- easy to calibrate
- stable for RL training
- reproducible for topology-level evaluation

SINR/interference-threshold modeling remains a natural next step for stronger wireless-physics fidelity.

---

## FAQ

### Q1. `pip install -r requirements.txt` fails at `torch-geometric`.

**Symptoms**
- Installation stops at `torch-geometric` or related wheel/build steps.

**Checklist**
- Confirm your Python version.
- Confirm whether you use CPU or CUDA PyTorch.
- Confirm your PyTorch version is installed and importable.

**Recommended action**
1. Install PyTorch first.
2. Install remaining dependencies.
3. If needed, install `torch-geometric` using the official platform-specific command.

References:
- `https://pytorch.org/get-started/locally/`
- `https://pytorch-geometric.readthedocs.io/`

### Q2. `test` cannot find checkpoint files.

**Symptoms**
- Missing required model files (`*.pt`) errors.
- Optional `best_epoch.pkl` not found (when `--best-state` points to a missing file).

**Checklist**
- Run training first.
- Ensure `--model-dir` points to the correct mode subfolder (`selection_on` or `selection_off`).
- Ensure required `*.pt` files exist for that mode.

**Recommended action**
- Re-run with explicit `--model-dir` and `--best-state` paths.
- If `best_epoch.pkl` is missing, test can still run; use the matching file to troubleshoot reproducibility differences (see [`models/README.md`](./models/README.md)).
- If model dimensions/config changed, retrain and test with newly generated checkpoints.

### Q3. Should I use `--mode on` or `--mode off`?

**Short answer**
- Use `on` when you want GNN-assisted relay coding-node selection.
- Use `off` when you want the simpler DQN-only relay path without GNN gating.

**Why**
- The two modes train/load different model sets and use different checkpoint subfolders.
- Mixing mode and checkpoint folder is a common source of loading errors.