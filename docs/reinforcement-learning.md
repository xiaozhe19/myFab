# RL dispatching: method and experiments

[← Back to README](../README.md)

A dispatching policy is trained with PPO inside Fabotron, then transferred unchanged to the DES for validation.

## 1. Problem definition

| Element | Definition |
|---|---|
| State | The last 4 days of fab state, encoded by a frozen Fabotron as `[106, 128]` |
| Action | Select 16 of the 106 tool groups and set the weights of 6 rules for each; the other 90 groups use FIFO_SA |
| Decision interval | Every 10 days; 120 days per episode, 12 decisions in total |
| Objective | Average WIP over the last 60 days, lower is better |

The policy does not pick lots directly. It sets the rules, and the rules still decide which lot goes first based on the live queue. The same policy can therefore be trained in Fabotron and run directly in the DES.

## 2. Method

- **Actor**: tool group embeddings plus one layer of attention across groups, producing a selection score and a weight distribution (Dirichlet) for each group.
- **Critic**: a separate network that estimates future return.
- **Group selection**: during training, 16 distinct groups are sampled according to their scores. At execution time, the 16 highest-scoring groups are chosen and the mean weights are used.
- **Training budget**: 256 parallel fabs, 65 iterations, about 2 million simulated days.

## 3. From failure to success

The first versions never beat rule table B, a set of rules for 8 tool groups found by earlier screening and used as a stronger baseline at the time.

| Version | Change | WIP relative to B after training (Fabotron) |
|---|---|---:|
| V1 | 60-day episodes; each group independently decides whether to switch rules | +23.9 |
| V2 | 120-day episodes, scored on the last 60 days only, no discounting | +36.8 |
| **V3** | Always selects exactly 16 groups | **−35.2** |

V1 was trained for about 1 million simulated days and evaluated with sampled actions. V2 and V3 were each trained for about 2 million simulated days and evaluated with deterministic actions.

**V1 could not see long-term consequences.** In Fabotron, one rule table had 18 fewer lots of WIP than FIFO_SA over the first 30 days, but 39 more after day 60. With 60-day episodes, the policy can learn actions that help in the short term and hurt in the long term.

**V2 stopped exploring.** Random rule changes usually make things worse, so the policy learned to change less: the average number of groups switched fell from 21.4 to 1.7. The weights of a group that is not selected receive no training, so the policy learned less and less.

**V3 always selects 16 groups.** The policy can no longer avoid losses by doing nothing. It has to learn which groups to select and how to change them. The number 16 is close to the initial number of switched groups in V1 and was not tuned. V3 changed both the selection method and the probability calculation, so "a fixed number of groups helps" is currently the most plausible explanation, not a separately verified conclusion.

## 4. DES validation

Each seed is warmed up for 365 days, then run with FIFO_SA for 4 days to build up history. All policies start from the same state and run for 725 days, measured over days 60–725. ± is the half-width of the 95% confidence interval of the paired difference.

| Policy (20 new seeds) | Average WIP | vs. FIFO_SA | Average cycle time | On-time delivery |
|---|---:|---:|---:|---:|
| FIFO_SA | 2181.8 | — | 38.14 days | 97.1% |
| Rule table B | 2181.2 | −0.6 ± 8.7 | 38.13 days | 96.7% |
| **PPO** | **2144.4** | **−37.4 ± 8.8** | **37.49 days** | **98.6%** |
| PPO fixed table | 2140.2 | −41.6 ± 8.4 | 37.41 days | 98.9% |

- **A second set of 20 new seeds**: across all 40 seeds, PPO beats B on 38, with 35.1 ± 6.3 fewer lots of WIP on average.
- **Repeated training**: 5 training runs with different random seeds each reduce WIP by 30–40 lots relative to FIFO_SA on the first set of seeds.
- **Further fine-tuning in the DES**: no significant improvement (−1.1 ± 5.6 over 40 seeds), so the original model was kept.

## 5. What PPO learned

PPO's decisions were recorded on 4 separate seeds, and the 16 most frequently selected groups and their mean weights were turned into a **fixed table**. It does not differ significantly from PPO, whose WIP is 4.3 ± 8.4 lots higher.

The main role of RL here was therefore to **find a good rule table among the combinations of 106 groups and 6 rules**. There is no evidence that adjusting decisions in real time adds further benefit. The upside is that deployment needs no neural network.

## 6. Known limitations

- **Uneven gains across products**: relative to FIFO_SA, Product 4 WIP falls by 43 lots, while Product 3 WIP rises by about 6 and its cycle time by about 0.2 days. The objective covers only total WIP and does not constrain individual products.
- **Fabotron overestimates the gain**: over days 60–120, the improvement over B is 35 lots in Fabotron but only 9 in the DES. The starting states differ, so model error may not explain the whole gap.
- **CQT results vary**: the main model has fewer violations than B, but 3 of the 5 training runs have more.

## 7. Code map

| Path | Contents |
|---|---|
| `gym/fabotron_env.py` | Parallel training environment based on Fabotron |
| `gym/env.py`, `gym/sim.py`, `gym/warmup.py` | DES-based environment and warm-up checkpoints |
| `rl/policy.py`, `rl/ppo.py` | Policy network and PPO |
| `rl/train.py`, `rl/before_after.py` | Training and before/after comparison |
| `rl/des_eval.py`, `rl/des_summary.py` | Paired DES evaluation and statistics |
| `rl/final_eval.py`, `rl/des_tune.py` | Evaluation of the fixed table and repeated training runs; DES fine-tuning |
