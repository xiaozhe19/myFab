# Fabotron: architecture, data and evaluation

[← Back to README](../README.md)

Fabotron takes the last 4 days of fab state and dispatching policy and predicts the probability distribution of the state 6 hours later. Sampling the next frame, appending it to the history and predicting again lets it roll forward indefinitely. The model has about 2.57 million parameters.

## 1. Input

One frame every 6 hours, 16 frames in total. Each frame contains:

- **Step table** `[926, 7]`: the number of lots at each step and stage. The 7 stages are waiting, transport, setup, and 4 processing stages split by remaining time.
- **Tool group features** `[106, 9]`: idle fraction, down fraction, and a 7-dimensional dispatching policy.

Each step-and-stage cell has a learnable vector. These are summed with weights given by the lot count (after `log1p`), then combined with the tool group features and a tool group embedding to form one vector per tool group.

## 2. Backbone: Space → Time → Step

A fab has two levels of detail: **tool groups** determine capacity, and **steps** determine where lots go next. The model therefore first builds a view of the whole fab over 106 tool groups, then expands to 926 steps.

| Layer | Level | Looks at | Question answered |
|---|---|---|---|
| Space | Tool group | All tool groups in the same frame | What is happening across the fab? |
| Time | Tool group | Its own last 8 frames | Are things getting better or worse? |
| Step ① | Step | All tool groups | How does the state of the fab affect this step? |
| Step ② | Step | The 7 upstream steps on the route | How many lots are about to arrive? |
| Step ③ | Step | Other steps in the same tool group | Who is competing for my tools? |
| Step ④ | Step | Its own last 8 frames | How has this step changed recently? |

The output is a tool group representation H `[106, 128]` and a step representation Z `[926, 128]`.

**Why the Step layers were added**: early versions had only tool group layers and could not see where lots were on their routes. In early ablations, adding step layers lowered validation loss from 3.22–3.26 to 2.91–2.96.

**What the model learned**: each upstream distance has a learnable weight. After training, the weights from nearest to farthest are 1.00, 0.60, 0.34, 0.17, 0.08, 0.04 and 0.01, so the model relies mainly on the nearest few steps.

Rollouts use a KV cache, so only the new frame is computed at each step.

## 3. Output head: conserved flow

The model does not predict WIP directly. It predicts, in order:

1. **Tools**: changes in the number of idle and down tools in each group.
2. **Flow**: how many lots each step tries to send out, and how many lots of each product are released.
3. **Stages**: which stage the lots at each step are in.

Lots are then moved along their routes:

```text
outflow = min(attempted outflow, current + inflow)
inflow  = outflow of the previous step (releases for the first step)
next lot count = current + inflow − outflow
```

Lots can only enter through releases and leave from the last step. Conservation is guaranteed by the structure rather than learned.

**Why it is designed this way**: the first version predicted the WIP of each group directly and independently, with no constraint on the fab total. After a 72-hour rollout, fab-wide WIP was about 330 lots too low. With the flow head, the bias was about +13. The two versions were trained for different numbers of epochs, so this is not a strict comparison.

**Flow loss**: if every available lot leaves a step, the data only shows that the attempted outflow was at least the number available, not its exact value. The likelihood is then computed as P(attempted ≥ available) rather than treating it as an exact observation.

## 4. Data and training

- **Data**: 55 simulation seeds (30 train, 5 validation, 20 test) and 770 trajectories of 120–240 days. Dispatching policies were deliberately randomized during collection so that the model learns the effect of changing them.
- **Training**: a weighted sum of the negative log-likelihoods of the three outputs, 50 epochs, about 3.7 hours on one A40.

## 5. Evaluation

Uses 20 test seeds and 280 trajectories, with three baselines:

- **No change**: assumes the state always stays the same as at the start.
- **Transformer**: joint attention over tool groups and time.
- **MLP**: each tool group sees only its own history.

The Transformer and MLP use the same input encoding, output head and training setup as Fabotron, and their interaction layers have the same number of parameters (about 0.93 million). The gap therefore comes from the backbone.

### Long rollouts

The dispatching policy follows the real record, and the model generates everything else. The table shows the mean error in fab-wide WIP (lots), starting from about 2230:

| Days | No change | Fabotron | Transformer | MLP |
|---|---:|---:|---:|---:|
| 1 | 10.3 | **3.6** | 4.2 | 10.6 |
| 7 | 28.2 | **11.1** | 18.0 | 74.2 |
| 30 | 72.7 | **33.2** | 80.3 | 384.3 |
| 116 | 240.1 | **136.0** | 343.5 | 1077.4 |
| 236 | 374.4 | **256.6** | 731.2 | 2148.4 |

Each prediction is the mean of 16 samples per trajectory. The 236-day row covers only 120 trajectories; the others cover 280.

Of the three models, only Fabotron beats "no change" at every horizon, with less than half its error up to 30 days. The MLP has no advantage even on day 1, and the Transformer is worse than "no change" by day 30.

### Single-step prediction (6 hours)

| | No change | Fabotron | Transformer | MLP |
|---|---:|---:|---:|---:|
| Mean WIP error per group (lots) | 5.77 | **2.99** | 3.68 | 5.22 |
| Actual coverage of 90% intervals | — | 91.2% | 91.5% | 90.9% |

Single-step error is 19% lower than the Transformer's, and the gap keeps widening during rollouts.

### Speed

With 256 fabs in parallel on one A40, Fabotron runs about 650 fab-days per second. The DES takes about 1.2–1.6 seconds per fab-day in a single PyPy process.

## 6. Known limitations

- **Long-horizon drift**: fab-wide WIP is about 5% too high at 116 days, because the model completes about 1 lot too few per day and the error accumulates. Its advantage over "no change" also shrinks, from 54% lower error at 30 days to 31% at 236 days.
- **Underestimated policy effects**: on 10 tool groups with significant changes, the direction was always correct, but the magnitude was only about 30% of that in the DES. Fabotron is therefore used to screen policies, and the DES has the final say.
- **Baselines could be stronger**: the Transformer was still improving when training ended, its hyperparameters were not tuned separately, and each model was trained with only one seed.
- **Source of the advantage not isolated**: it is unclear whether it comes from step-level detail or from the route structure.
- **Only one fab** was used, and lot due dates are not modeled.
