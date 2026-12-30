# myFab

Simulation and intelligent dispatching for semiconductor wafer fabs. The project has three parts:

```text
Simulator (DES) ──training data──→ Fabotron ──training environment──→ RL dispatching
      ↑                                                                    │
      └───────────────────────── policy validation ────────────────────────┘
```

## 1. Fab simulator (DES)

A discrete-event simulator written in Python. The engine depends only on the standard library. It models the HVLM fab from the public [SMT2020](https://doi.org/10.1109/TSM.2020.3001933) dataset: 1443 tools, 106 tool groups, 2 products, and routes of up to 583 steps. It supports re-entrant flow, batching, setups, rework, maintenance and breakdowns, and includes 6 dispatching rules.

### Results

After a 1-year FIFO warm-up, measured over days 425–1095 and averaged over 4 seeds:

| Metric | Reference | myFab | Difference |
|---|---:|---:|---:|
| Regular 3 cycle time | 51.21 days | 51.10 days | −0.2% |
| Regular 4 cycle time | 28.38 days | 28.01 days | −1.3% |
| Average WIP | 2265 lots | 2242 lots | −1.0% |
| Throughput | 57.21 lots/day | 57.19 lots/day | −0.04% |

Cycle time references come from the SMT2020 paper. WIP and throughput references come from the AutoSched reports shipped with the dataset.

- **Speed**: one simulated day takes about 1.2–1.6 seconds in a single PyPy process (WIP of about 1900 lots).
- **Limitations**: hot lot cycle times are within 2% of the reference, but hot lot on-time delivery is 83.7%, below the paper's roughly 90%. CQT (critical queue time) violations are recorded but do not affect dispatching.

### Usage

```bash
python -m fab.run_model --strategy SMT2020
python -m fab.run_model --strategy strategy.cr:CRRule
```

→ [Simulator design and validation](docs/simulator.md) · [Dispatching rule comparison](docs/dispatching-rules.md)

## 2. Fabotron: a learned simulator

A neural network trained on DES data. Given the last 4 days of fab state and the dispatching policy of each tool group, it predicts the probability distribution of the state 6 hours later, then rolls forward step by step. It serves as the training environment for the reinforcement learning in Section 3.

### Strengths

**Accurate**: mean error in fab-wide WIP (about 2230 lots) for continuous rollouts on 20 test seeds:

| Model | 7 days | 30 days | 116 days |
|---|---:|---:|---:|
| **Fabotron** | **11.1** | **33.2** | **136.0** |
| Transformer (same parameter count in interaction layers) | 18.0 | 80.3 | 343.5 |
| MLP (each group sees only its own history) | 74.2 | 384.3 | 1077.4 |
| Assume no change | 28.2 | 72.7 | 240.1 |

Of the three models, only Fabotron beats "assume no change" at every horizon.

**Fast**: rolling out 256 fabs in parallel on one A40 gives about 650 fab-days per second. A single DES process simulates less than 1 day per second.

**Limitation**: long rollouts overestimate fab-wide WIP, by about 1% at 30 days and about 5% at 116 days.

### Architecture highlights

**Space → Time → Step backbone**

- **Space**: attention across the 106 tool groups captures the state of the whole fab.
- **Time**: each tool group looks back at its own history.
- **Step**: the model expands to 926 process steps. Each step looks at all tool groups, its upstream steps on the route, and the other steps that share its tools.

**Conserving output head**

- Instead of predicting WIP directly, the model predicts how many lots leave each step, then moves them along the process route.
- Outflow can never exceed the lots already there plus those arriving, so lots never appear or vanish during a rollout.

### Usage

```bash
# Collect training data
python -m fabotron.data_collection.collect_branches --plan fabotron/data_collection/collection_plan_v4_modes.json --workers 4

# Train (requires a GPU)
python -m fabotron.train --collection-manifest data/result/branches_v4_modes/manifest.json --d-model 128 --heads 4 --batch-size 8 --epochs 50
```

→ [Fabotron architecture, data and evaluation](docs/fabotron.md)

## 3. RL dispatching

A dispatching policy is trained with PPO inside Fabotron, then validated in the DES. The policy does not pick individual lots. Every 10 days it selects 16 tool groups and sets the weights of 6 dispatching rules for each; all other groups use FIFO_SA.

### Strengths

Validated in the DES on 20 new seeds, with 725 days per run and the first 60 days discarded. ± is the half-width of the 95% confidence interval of the paired difference from FIFO_SA:

| Policy | Average WIP (lots) | WIP change | Average cycle time (days) | On-time delivery |
|---|---:|---:|---:|---:|
| FIFO_SA | 2181.8 | — | 38.14 | 97.1% |
| **PPO** | **2144.4** | **−37.4 ± 8.8** | **37.49** | **98.6%** |
| PPO fixed table | 2140.2 | −41.6 ± 8.4 | 37.41 | 98.9% |

- **Consistent**: WIP drops on 19 of 20 seeds, and all 5 training runs with different random seeds beat FIFO_SA.
- **Easy to deploy**: the PPO fixed table is a rule table extracted from the trained policy. It performs on par with the full policy (no significant difference) and needs no neural network at runtime.
- **Limitations**: WIP falls by about 1.7%. The gain comes from Product 4, while Product 3 WIP rises slightly. The policy only adjusts dispatching rule weights: it does not control lot release, and the rules do not consider downstream congestion.

### Usage

Requires a GPU, a trained Fabotron, and the data collected in Section 2. First point the `MYFAB_CHECKPOINT` environment variable at the model file (in Windows PowerShell, use `$env:MYFAB_CHECKPOINT = "path/to/best.pt"`):

```bash
export MYFAB_CHECKPOINT=path/to/best.pt            # best.pt in the Fabotron training output directory
python -m gym.fabotron_starts                      # sample starting states
python -m rl.train data/rl/runs/my_run --v3        # train
python -m rl.before_after data/rl/runs/my_run      # compare before and after training
```

Then compare PPO, FIFO_SA and rule table B in the DES. The summary script requires exactly 4 or 20 seeds:

```bash
python -m gym.warmup 2026122400 2026122401 2026122402 2026122403 --output data/rl/des_states   # one-year warm-up per seed
python -m rl.des_eval results data/rl/des_states python --run data/rl/runs/my_run --days 725
python -m rl.des_summary results
```

Warm-up and DES runs are slow, so PyPy is recommended: run the first command with `pypy3`, and replace the `python` argument in the second command with `pypy3`. A checkpoint can only be read by the same interpreter that created it.

→ [RL method and experiments](docs/reinforcement-learning.md)

## Quick start

```bash
git clone https://github.com/xiaozhe19/myFab.git
cd myFab
python -m pip install -r requirements.txt

# Import the SMT2020 HVLM workbook (not included)
python -m fab.importer --input "path/to/SMT_2020_Model_Data_-_HVLM.xlsx" --database data/model/fab_model.sqlite --end-time 86400 --release-interval 30 --warmup-time 36000

# Run a simulation
python -m fab.run_model --strategy SMT2020 --order-seed 2026061700
```

→ [Full usage guide](docs/usage.md)

## Code structure

| Path | Purpose |
|---|---|
| `fab/` | Simulation engine, fab model, data import and plugins |
| `strategy/` | Dispatching rules and release policies |
| `fabotron/` | Data collection, model and training |
| `gym/` | RL environments |
| `rl/` | PPO training and policy evaluation |

## Future work

1. **Post-training calibration of Fabotron**: continue training the model on states from its own rollouts to reduce autoregressive error accumulation.
2. **Cross-fab transfer**: freeze the backbone and train pluggable embeddings and LoRA adapters for each fab, without retraining the backbone.
3. **Better RL**: add release control and rules that consider downstream congestion, and try finer-grained decisions.
4. **Simulator performance**: keep improving DES speed.

This project is for study and research and contains no real production data. Code is released under the [MIT License](LICENSE). Author: [xiaozhe19](https://github.com/xiaozhe19)
