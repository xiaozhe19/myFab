# Usage guide

[← Back to README](../README.md)

## Environment

```bash
git clone https://github.com/xiaozhe19/myFab.git
cd myFab
python -m pip install -r requirements.txt
```

| Task | Interpreter |
|---|---|
| Simulation and data collection | PyPy 3.12 recommended: about 2× as fast as CPython, with bit-identical results |
| Workbook import and model training | CPython 3.11 or later |

Simulation alone needs NumPy and openpyxl. Training Fabotron and PPO also needs PyTorch, and the DES-based RL environment also needs Gymnasium.

Checkpoints are saved with pickle and must be read by the same interpreter that wrote them.

## 1. Import the fab model

You need to provide the SMT2020 HVLM workbook. Times are in minutes:

```bash
python -m fab.importer --input "path/to/SMT_2020_Model_Data_-_HVLM.xlsx" --database data/model/fab_model.sqlite --end-time 86400 --release-interval 30 --warmup-time 36000
```

## 2. Run a simulation

`--strategy` accepts `SMT2020`, `FIFO`, or `module:ClassName`:

```bash
python -m fab.run_model --strategy SMT2020 --order-seed 2026061700
python -m fab.run_model --strategy strategy.cr:CRRule --order-seed 2026061700
```

## 3. Collect data and train Fabotron

```bash
python -m fabotron.data_collection.collect_branches --plan fabotron/data_collection/collection_plan_v4_modes.json --workers 4
python -m fabotron.train --collection-manifest data/result/branches_v4_modes/manifest.json --d-model 128 --heads 4 --batch-size 8 --epochs 50
```

To train the baselines, use the entry points below with the same remaining arguments:

```bash
python -m fabotron.baselines.train --backbone mlp ...
python -m fabotron.baselines.train --backbone transformer ...
```

## 4. Train PPO

Requires a GPU. First point the `MYFAB_CHECKPOINT` environment variable at a trained Fabotron model (in Windows PowerShell, use `$env:MYFAB_CHECKPOINT = "path/to/best.pt"`), then sample starting states from the data collected in Step 3:

```bash
export MYFAB_CHECKPOINT=path/to/best.pt
python -m gym.fabotron_starts
```

Then train and compare results before and after training:

```bash
python -m rl.train data/rl/runs/my_run --v3
python -m rl.before_after data/rl/runs/my_run
```

`--v3` selects the method described in the [RL document](reinforcement-learning.md), and `--seed` sets the training random seed. For validation in the DES, see [Section 3 of the README](../README.md#3-rl-dispatching).

The workbook, model database, simulation results and trained models are not included in this repository.
