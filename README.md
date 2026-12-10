# myFab

**A discrete-event simulator (DES) of a semiconductor wafer fab, used to compare dispatching policies and to train Fabotron, a learned simulator that runs in batches on a GPU to speed up simulation.**

The fab is built from the HVLM dataset of the public benchmark [SMT2020](https://doi.org/10.1109/TSM.2020.3001933): 1443 tools in 106 tool groups, with multi-product re-entrant routes, batching, setups, preventive maintenance (PM), breakdowns, rework and CQT (critical queue time) constraints.

| Question | Approach | Result |
|---|---|---|
| Can the simulator be trusted? | Compared with the SMT2020 paper and the AutoSched reference reports | Mean cycle time within 2% for all four lot types; WIP −1.0%, throughput −0.04% |
| Which dispatching rule is best? | 6 rules switched in from the same steady-state snapshot, 4 paired seeds, common random numbers | FIFO_SA cuts cycle time and WIP by 2.4%; CR reaches 99.5% on-time delivery at the cost of 3.5% longer cycle time; EDD/SPT/SRPT drive the fab out of steady state |
| Can a learned model approximate the simulator? | Probabilistic forecasting model trained on branched simulation trajectories from 55 seeds | 6-hour WIP error is 52% of the persistence baseline; clearly beats an MLP and a generic transformer of the same parameter count |

## 1. Simulator

```text
SMT2020 workbook → SQLite model database → FabModel
                                              ↓
          FabEngine (event queue: arrival, load, process, unload, PM, breakdown, release)
            ↑ dispatching decisions      ↑ release triggers
       Strategy (BaseRule)            ReleasePolicy
                                              ↓
              Plugins: metrics, CQT, event log, SQLite, Tokenizer
```

- **Dispatching**: `strategy/base_rule.py` is the shared base. It sorts by "priority → setup time → `rank_key`" and handles tool reservation for Super Hot lots, setup avoidance and batching. `fifo / edd / spt / srpt / cr` only override `rank_key`; `mixed.py` supports weighted mixtures of several rules per tool group.
- **Release**: each ReleasePolicy in `strategy/release/` declares the events it reacts to, and the engine calls it back on them, so new release policies need no engine changes.
- **Common random numbers (CRN)**: every lot and every tool has its own random stream. Switching the dispatching rule does not change the random numbers a given entity draws, so rule comparisons are not mixed with random noise.
- **Snapshots and branching**: the engine can save a snapshot at any time and continue from it under a different policy; the state is identical before and after the switch. Both the rule comparison and Fabotron data collection use this to avoid repeating the warm-up.
- **Speed**: about 1.5 s per simulated day under PyPy (steady-state WIP of about 2200 lots). The two main optimizations (merged load events, an idle-group cache for dispatching) give bit-identical results.

### Validation

FIFO, warmed up for 1 year from an empty fab, statistics over the following ~1.8 years (days 425–1095), 4 seeds. Compared with Table AI-2 in the electronic appendix of the SMT2020 paper (20 replications, 1-year warm-up, 1-year statistics):

| Lot type | Paper (days) | myFab (days) | Deviation |
|---|---:|---:|---:|
| Regular Lot 3 | 51.21 | 51.10 | −0.2% |
| Regular Lot 4 | 28.38 | 28.01 | −1.3% |
| Hot Lot 3 | 31.73 | 32.26 | +1.7% |
| Hot Lot 4 | 18.46 | 18.70 | +1.3% |

Against the AutoSched reference reports shipped with SMT2020: mean WIP 2242 vs 2265 lots (−1.0%), throughput 57.19 vs 57.21 lots/day.

Known gap: hot-lot on-time delivery is 83.7%, versus about 90% in the paper. Diagnosis shows that hot lots change setups differently in the two simulators, but how AutoSched computes its statistics cannot be verified.

## 2. Dispatching rule comparison

All rules share the same dispatching base and differ only in the last sorting level. FIFO_SA has the same sort key as FIFO, but computes setup time from the tool's **current** setup, so it prefers to group lots with the same setup.

**Experiment design**: for each seed, warm up with FIFO for 365 days and save a snapshot, then switch from that snapshot to each rule and run 730 days. The first 60 days after the switch are discarded as transition; statistics cover days 425–1095. 4 seeds; within a seed, releases and all entity random numbers are identical, so comparisons are paired by seed. Code: `experiments/rule_comparison_d365_20261204/`.

The FIFO row shows absolute values; the other rows show the mean paired difference relative to FIFO. `*` means the 95% confidence interval (t distribution, 3 degrees of freedom) excludes 0.

| Rule | Regular 3 cycle time | Regular 4 cycle time | Regular-lot on-time | Throughput | Mean WIP | CQT violations / lot | WIP trend |
|---|---:|---:|---:|---:|---:|---:|---:|
| FIFO | 51.1 d | 28.0 d | 94.1% | 57.2 lots/day | 2242 | 4.27 | stable |
| FIFO_SA | −2.4%\* | −2.5%\* | 97.7% | +0.2% | −2.4%\* | −0.5% | stable |
| CR | +3.5%\* | +4.2%\* | 99.5%\* | +0.2% | +3.7%\* | −9.3%\* | stable |
| EDD | +15.2%\* | +12.9%\* | 21.1%\* | −1.3%\* | +14.1%\* | −29.5%\* | +0.7 lots/day |
| SRPT | +39.3%\* | −24.9%\* | 50.7%\* | −1.5%\* | +16.2%\* | −16.4%\* | +0.8 lots/day |
| SPT | +49.2%\* | +27.4%\* | 4.0%\* | −2.8%\* | +40.6%\* | +0.6% | +1.3 lots/day |

- **FIFO_SA**: fewer setup changes; cycle time and WIP both drop significantly, by about 2.4%, with unchanged throughput.
- **CR**: pulls lots that are behind their due date forward, raising regular-lot on-time delivery from 94% to 99.5% with the smallest seed-to-seed variation; the cost is 3–4% higher mean cycle time and WIP.
- **EDD / SRPT / SPT**: throughput falls below the release rate and WIP keeps rising, so there is **no steady state**, and Little's law does not hold (λW is 1–3% below L). Their cycle time and WIP therefore depend on the length of the observation window; the numbers in the table only show that they are worse, not steady-state values. SRPT shortens Regular 4 cycle time by 25% at the cost of 39% longer Regular 3 cycle time, a trade-off between product routes.
- **Hot / Super Hot lots**: already first in the top priority level, so their cycle time changes by mostly within ±5% across rules.

## 3. Fabotron: a learned simulator

**Motivation**: a DES runs one trajectory at a time, while policy screening and reinforcement learning need a lot of trial and error. Fabotron learns "current fab state + dispatching policy of each tool group → probability distribution of the state 6 hours later", and can be rolled out frame by frame, in batches, on a GPU as an approximate simulator.

**Input**: one frame every 6 hours, the last 16 frames. Each frame contains:
- the number of lots in each processing stage at each of the 926 route steps;
- for each of the 106 tool groups, the number of idle and down tools and the current dispatching policy (mixture weights over several rules).

**Architecture**:
- Tool-group level: attention across groups (fab-wide exchange within a frame) → causal temporal attention (sliding window of 8 frames).
- Step level: each step reads from its tool group and outputs flows along the route.
- Inference uses a KV cache, so each step only computes the new frame.

**Output**: probability distributions for all groups, trained on a joint negative log-likelihood of:

- the change in idle and down tool counts of each tool group;
- the number of lots crossing each step boundary, and the release count of each product;
- the distribution of lots over stages within each step.

When sampling, lots are moved according to the flows, so the total number of lots in the fab is conserved.

**Data**: 55 simulation seeds (30 train / 5 validation / 20 test). Each seed is warmed up for 365 days, then several 120–240-day trajectories are branched from the snapshot. Dispatching policies are generated at random in four ways (change only busy tool groups, change a random subset of groups, one fab-wide mixture, one fab-wide single rule), so the model sees a wide variety of policies.

### Results (test set, 20 seeds not used in training)

Single-step (6-hour) prediction, compared with two control models with the same number of interaction parameters (about 930k), the same input encoding and the same output heads:

| | Fabotron | Generic spatio-temporal transformer | MLP (own group history only) | Persistence baseline |
|---|---:|---:|---:|---:|
| WIP MAE (lots/group) | **2.99** | 3.68 | 5.22 | 5.77 |
| WIP CRPS | **1.92** | 2.36 | 3.39 | 5.77 |
| WIP 90% interval coverage | 0.912 | 0.915 | 0.909 | — |

Multi-step rollout (only the initial state and the policy are given; everything after that is generated by the model), bias of total fab WIP (about 2230 lots):

| Rollout days | 7 | 30 | 116 | 236 |
|---|---:|---:|---:|---:|
| Fabotron | +4 | +20 | +134 | +257 |
| Generic transformer | +14 | +80 | +344 | +731 |
| MLP | +74 | +384 | +1077 | +2148 |

- The single-step gap comes mainly from flow prediction; the MLP is only slightly better than persistence, showing that interaction between groups is the main source of information.
- The architectural advantage grows over long rollouts: at 236 days, Fabotron's CRPS on total WIP is about 1/3 of the transformer's.
- All three models drift by the same mechanism: releases are essentially correct, but exits are slightly too low, and the error accumulates.

## Usage

The simulator needs NumPy and openpyxl; Fabotron training also needs PyTorch.

```bash
git clone https://github.com/xiaozhe19/myFab.git
cd myFab
python -m pip install -r requirements.txt
```

**1. Import the fab model** (bring your own SMT2020 HVLM workbook; time unit is minutes):

```bash
python -m fab.importer --input "path/to/SMT_2020_Model_Data_-_HVLM.xlsx" --database data/model/fab_model.sqlite --end-time 86400 --release-interval 30 --warmup-time 36000
```

**2. Run a simulation**. `--strategy` accepts `SMT2020`, `FIFO`, or `module:Class`:

```bash
python -m fab.run_model --strategy SMT2020 --order-seed 2026061700
python -m fab.run_model --strategy strategy.cr:CRRule --order-seed 2026061700
```

**3. Rule comparison** (warm-up, branching, paired analysis):

```bash
python -m experiments.rule_comparison_d365_20261204.run_all 24 4
python -m experiments.rule_comparison_d365_20261204.analyze --cut 60
```

**4. Collect data and train Fabotron**:

```bash
python -m fabotron.data_collection.collect_branches --plan fabotron/data_collection/collection_plan_v4_modes.json --workers 4
python -m fabotron.train --collection-manifest data/result/branches_v4_modes/manifest.json --d-model 128 --heads 4 --batch-size 8 --epochs 50
```

The control models have their own entry point with otherwise identical arguments: `python -m fabotron.baselines.train --backbone mlp|transformer ...`.

**Interpreters**: PyPy 3.12 is recommended for simulation and data collection; it is about 2× faster than CPython with bit-identical results. Use CPython 3.11+ for workbook import and training. Snapshots (pickle) can only be read by the same interpreter that wrote them.

## Code layout

| Path | Responsibility |
|---|---|
| `fab/engine/` | DES events, processing, batching, downtime and release settlement |
| `fab/model/`, `fab/importer/` | Fab model construction and SMT2020 workbook import |
| `fab/strategy.py` | Strategy and ReleasePolicy interfaces |
| `fab/plugins/` | Metrics, event log, SQLite and Tokenizer plugins |
| `strategy/` | Dispatching rules and release policies |
| `experiments/` | Experiment scripts such as the rule comparison |
| `fabotron/data_collection/` | Snapshot-branching data collection |
| `fabotron/model/`, `fabotron/train.py` | Forecasting model and training |
| `fabotron/baselines/` | MLP and generic transformer control models |

This is a learning and research project and uses no real production data. The workbook, model database, simulation results and training artifacts are not included in the repository; the numbers above come from experiments run locally and on an HPC cluster.

Created by [xiaozhe19](https://github.com/xiaozhe19)
