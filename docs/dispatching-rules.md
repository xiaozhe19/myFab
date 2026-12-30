# Dispatching rule comparison

[← Back to README](../README.md)

Six dispatching rules compared in the same fab. They share the same underlying procedure and differ only in how lots are ranked.

| Rule | Ranking |
|---|---|
| FIFO | First come, first served |
| FIFO_SA | Same as FIFO, but setup time is computed from the tool's current setup, which favors running similar lots back to back |
| EDD | Earliest due date first |
| CR | Lowest critical ratio first, which favors lots that are behind schedule |
| SPT | Shortest processing time at the current step first |
| SRPT | Shortest remaining processing time first |

## Experiment design

- For each seed, the fab is warmed up with FIFO for 365 days and a checkpoint is saved. Each rule then starts from that checkpoint and runs for 730 days.
- The first 60 days after the switch are discarded, so results cover days 425–1095.
- There are 4 seeds. For a given seed, all rules see the same releases and random numbers, and differences are paired by seed.

## Results

The FIFO row shows absolute values. All other rows show changes relative to FIFO, except for on-time delivery and WIP trend. `*` means the 95% confidence interval excludes 0.

| Rule | Regular 3 cycle time | Regular 4 cycle time | Regular on-time delivery | Throughput | Average WIP | CQT violations per lot | WIP trend |
|---|---:|---:|---:|---:|---:|---:|---:|
| FIFO | 51.1 days | 28.0 days | 94.1% | 57.2 lots/day | 2242 | 4.27 | Stable |
| FIFO_SA | −2.4%\* | −2.5%\* | 97.7% | +0.2% | −2.4%\* | −0.5% | Stable |
| CR | +3.5%\* | +4.2%\* | 99.5%\* | +0.2% | +3.7%\* | −9.3%\* | Stable |
| EDD | +15.2%\* | +12.9%\* | 21.1%\* | −1.3%\* | +14.1%\* | −29.5%\* | +0.7 lots/day |
| SRPT | +39.3%\* | −24.9%\* | 50.7%\* | −1.5%\* | +16.2%\* | −16.4%\* | +0.8 lots/day |
| SPT | +49.2%\* | +27.4%\* | 4.0%\* | −2.8%\* | +40.6%\* | +0.6% | +1.3 lots/day |

- **FIFO_SA** reduces setups. Cycle time and WIP both fall by about 2.4%, with no change in throughput.
- **CR** prioritizes late lots. Regular lots reach 99.5% on-time delivery, while cycle time and WIP rise by 3–4%.
- **EDD, SRPT and SPT** complete fewer lots than are released, so WIP keeps growing and the values in the table depend on how long the run is observed.
- **Hot and Super Hot lots** always go first, and their cycle times mostly stay within ±5% under every rule.
