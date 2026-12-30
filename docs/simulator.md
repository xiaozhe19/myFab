# Simulator design and validation

[← Back to README](../README.md)

## 1. Model

The fab data comes from the SMT2020 HVLM dataset. It is imported from an Excel workbook into SQLite, then built into a fab model.

| Item | Size |
|---|---|
| Tools | 1443 tools in 106 tool groups |
| Products | Product 3 (583 steps), Product 4 (343 steps) |
| Lot types | Regular × 2, Hot × 2, Super Hot |
| Downtime rules | 292 maintenance, 11 breakdown |

## 2. Architecture

```text
SMT2020 workbook → SQLite → fab model
                              ↓
    Engine (event queue: arrivals, processing, transport, maintenance, breakdowns, ...)
           ↑ dispatching rule        ↑ release policy
                              ↓
    Plugins (metrics, CQT, event logs, storage, tokenizer)
```

The engine only advances time and carries out the physical process. Strategies decide what to dispatch and what to release, and plugins record data. Each can be replaced without changing the engine.

## 3. Implementation

### Event loop

Events are kept in a time-ordered heap (`heapq`). Each iteration:

1. The clock jumps to the earliest event and all events at that time are processed.
2. The dispatching rule is called and returns tool-to-lot assignments.
3. If a release is triggered, it is carried out, followed by one more dispatch for the newly released lots.

Dispatching happens only after all events at the same time have been processed, so rules always see a complete state. The engine checks every assignment again and raises an error if one is invalid.

### Index of waiting lots

Scanning about 2000 lots across the fab at every dispatch is too slow. The engine keeps two indexes per tool group, one for waiting lots and one for idle tools. When a lot arrives, a lot is dispatched, or a tool changes state, only the affected tool groups are recomputed.

Lots bound to a specific tool are stored separately, because they can only go to that tool. All other lots treat the tools in a group the same, so their candidate list is computed once per group.

### Skipping dispatches that cannot succeed

Some tool groups have both idle tools and waiting lots, but reservations or setup restrictions block every assignment. `BaseRule` remembers the inputs of such an attempt: tools, candidate lots, current setups, reservations and wait timers. If the inputs are unchanged and no wait has expired, the result must be the same, so the dispatch is skipped.

### Random numbers

There is no global random stream. Each stream is derived from the seed and the object it belongs to:

- **One per lot**: sampling, rework, transport, and processing times of non-batch steps.
- **One per tool and purpose**: setups, batch processing times, and each maintenance or breakdown rule.

With a single fab-wide stream, a different rule would change the processing order and shift every later random number, making paired comparisons between rules impossible.

### Downtime

When a tool breaks down, the lot being processed keeps its remaining time and resumes after the repair. Each downtime invalidates the completion events already scheduled for that tool, and they are rescheduled when it recovers, so old events never need to be removed from the heap.

Downtimes that occur during another downtime are queued and run one after another.

### Extension points

| To add | Write |
|---|---|
| A dispatching rule | Subclass `BaseRule` and implement `rank_key(lot)` |
| A release policy | Declare its `triggers`, then implement `initialize()` and `on_trigger()` |
| Data recording | Subclass `FabPlugin` and implement the callbacks you need, such as `on_lot_completed()` |

For example, this is the entire ranking logic of EDD (earliest due date first):

```python
class EDDRule(BaseRule):
    name = "SMT2020_EDD"
    rank_rule = "EDD"

    def rank_key(self, lot):
        due = inf if lot.due_time is None else lot.due_time
        return (due, lot.ready_time, lot.input_order, lot.id)
```

Lower values go first. The trailing `input_order` and `id` make the order fully deterministic, so results are reproducible.

### Code map

| Path | Contents |
|---|---|
| `fab/importer/`, `fab/model/` | Workbook import and fab model construction |
| `fab/engine/engine.py` | Event loop |
| `fab/engine/lot/` | Lot routing, sampling, rework, CQT and transport |
| `fab/engine/tool/` | Processing, batching and downtime |
| `fab/engine/index/` | Indexes of waiting lots and idle tools |
| `strategy/` | Dispatching rules and release policies |
| `fab/plugins/` | Metrics, logs and storage |

## 4. Simulated mechanisms

Step counts cover both routes, 926 steps in total.

### Process route

| Mechanism | Steps | Behavior |
|---|---:|---|
| Sampling | 149 | Performed with a given probability, otherwise skipped |
| Rework | 14 | With a given probability, the lot returns to an earlier step and repeats that section |
| CQT | 66 | Timed from the end of processing until the target step starts; exceeding the limit records a violation and the lot continues |
| Lithography tool binding | 18 | Designated later lithography steps must return to the same tool |

### Tool processing

| Mechanism | Steps | Behavior |
|---|---:|---|
| Cascading | 379 | The next lot can enter after a set interval, before the previous lot finishes |
| Setup | 93 | If the tool is not in the required setup, it changes over first and cannot process during that time |
| Batching | 28 | Lots of the same product at the same step form a batch; it starts only at the minimum batch size and never exceeds the maximum |

### Downtime and transport

- **Maintenance**: 79 rules are triggered by time and 213 by wafers processed. If the tool is processing, maintenance waits until it is idle.
- **Breakdowns**: time between failures and repair time are random. A breakdown interrupts processing.
- **Transport**: 5–10 minutes between steps, uniformly distributed.

## 5. Dispatching and release

All rules share one procedure and compare lots in this order:

1. **Lot priority**: Super Hot > Hot > Regular.
2. **Setup time**: shorter first.
3. **The rule's own ranking**: for example, arrival time for FIFO or due date for EDD.

Level 2 can be computed in two ways. By default it uses the step's nominal setup time and ignores the tool's current state, consistent with AutoSched. FIFO_SA uses the tool's current setup instead: a matching setup counts as 0, so it tends to run similar lots back to back.

The shared procedure also handles two special cases:

- **Tool reservation** (103 tool groups): one tool is reserved in advance for the next step of a Super Hot lot and waits only for that lot.
- **Setup avoidance** (3 Implant groups): after a setup, a tool must process at least 7 lots before changing again. If this leaves the tool with nothing to process, it may switch after idling for one full setup time. This second part is our addition, because the SMT2020 specification does not cover the case.

`MixedRule` assigns each tool group weights for FIFO, EDD, CR, SPT, SRPT and setup, dispatches by weighted rank, and allows the weights to change during a run. This is the interface used by the reinforcement learning.

Two release policies are available: release on arrival (default) and fixed interval.

## 6. Repeatable experiments

- **Paired comparison**: different rules run on the same seeds and are compared seed by seed, which reduces the effect of random variation.
- **Checkpoints and branches**: warm up once, save a checkpoint, then switch to different strategies from the same state without repeating the warm-up. The checkpoint code is in `fabotron/data_collection/branching.py`.

## 7. Validation

FIFO, 1-year warm-up from an empty fab, measured over days 425–1095 and averaged over 4 seeds.

**Cycle time**, compared with Table AI-2 in the electronic appendix of the SMT2020 paper (20 replications, 1-year warm-up, 1 year measured):

| Lot type | Paper (days) | myFab (days) | Difference |
|---|---:|---:|---:|
| Regular 3 | 51.21 | 51.10 | −0.2% |
| Regular 4 | 28.38 | 28.01 | −1.3% |
| Hot 3 | 31.73 | 32.26 | +1.7% |
| Hot 4 | 18.46 | 18.70 | +1.3% |

**WIP and throughput**, compared with the AutoSched reports shipped with the dataset:

| Metric | AutoSched | myFab | Difference |
|---|---:|---:|---:|
| Average WIP (lots) | 2265 | 2242 | −1.0% |
| Throughput (lots/day) | 57.21 | 57.19 | −0.04% |

## 8. Performance

Single process, 120-day run, measured over days 60–120, with WIP of about 1900 lots and about 59,000 events per simulated day:

| Interpreter | Per simulated day |
|---|---:|
| CPython 3.11 | 2.6–3.0 s |
| PyPy 3.12 | 1.2–1.6 s |

Besides the indexes and skipped dispatches described in Section 3, loading, processing and unloading are merged into one event, which cuts the number of events by 43%. Merging changes the order in which random numbers are used, so results are no longer bit-identical to earlier versions. In multi-seed comparisons, the differences are within random variation.

## 9. Known limitations

- Hot lot on-time delivery is 83.7%, compared with about 90% in the paper. The two simulators handle hot lot setups differently, but this has not been confirmed as the cause.
- CQT violations are recorded but do not affect dispatching.
- Only FIFO has been checked against external references.
- Only the HVLM dataset is used.
