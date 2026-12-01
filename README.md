# myFab

**基于 SMT2020 的晶圆厂离散事件仿真器（DES）：比较派工与投料策略，并用仿真数据训练 WIP 预测模型 Fabotron。**

工厂按 SMT2020 HVLM 数据集构建：1443 台设备、106 个设备组，包含多产品重入路线、组批、setup、PM、故障、返工和 CQT。

| 部分 | 内容 | 主要结果 |
|---|---|---|
| **仿真引擎** `fab/` | 事件、设备、组批、停机、投料结算 | 四类 Lot 平均周期与论文参考值偏差均小于 2% |
| **策略** `strategy/` | 派工规则与投料方式，可任意组合 | 考虑当前 setup 的 FIFO：周期与 WIP 下降约 4%；CR：平均周期相近，普通 Lot 准时率 99.9%（FIFO 91.3%） |
| **Fabotron** `fabotron/` | 预测下一帧设备组状态的分布 | 6 小时 WIP MAE 2.88 Lot，持续性基线 5.90 |

## 架构

```text
SMT2020 工作簿 → SQLite 模型库 → FabModel
                                    ↓
            FabEngine（事件队列：到达、装载、加工、卸载、PM、故障、投料）
              ↑ 派工决策          ↑ 投料触发
         Strategy（BaseRule）   ReleasePolicy
                                    ↓
             插件：指标、CQT、事件日志、SQLite、Tokenizer
                                    ↓
               分支树采集 → 快照序列 → Fabotron
```

- **派工**：`strategy/base_rule.py` 是公共底座，按"优先级 → setup 时长 → `rank_key`"排序，并负责 Super Hot 设备预留、setup avoidance 和组批。`fifo / edd / spt / srpt / cr` 各自只覆盖 `rank_key`；`mixed.py` 按设备组做加权混合。
- **投料**：`strategy/release/` 中的 ReleasePolicy 声明自己关心的触发事件，引擎在派工后的结算点统一交给它处理，新增拉式投料（如 CONWIP）不需要改引擎。现有 `PushRelease` 和 `FixedIntervalRelease`。
- **CQT**：只做测量，由插件统计违规；派工不感知 CQT，与 AutoSched 的默认做法一致。

## SMT2020 基线一致性校验

使用 SMT2020 的 **HVLM（dataset 1）** 模型，将 myFab 的 SMT2020 基线（推式投料 + FIFO）与 [SMT2020 论文](https://doi.org/10.1109/TSM.2020.3001933)电子附录 Table AI-2 比较。周期从 Lot 放行算到完工，表中为各类型完工 Lot 的平均周期：

| Lot 类型 | 论文参考（天） | myFab（天） | 相对偏差 |
|---|---:|---:|---:|
| Regular Lot 3 | 51.21 | 51.14 | −0.13% |
| Regular Lot 4 | 28.38 | 27.93 | −1.60% |
| Hot Lot 3 | 31.73 | 32.33 | +1.90% |
| Hot Lot 4 | 18.46 | 18.70 | +1.31% |

论文附录报告的是 20 次重复的均值，预热 1 年后统计 1 年；myFab 用 4 个种子，均从空厂运行 480 天，统计第 240–480 天。两者的起始状态和观察窗口不完全相同，因此这是**基线输出一致性检验**，不是同条件下的逐次复现，也不能当作整个模拟器的统一准确率。

与 SMT2020 随附的单次 AutoSched 参考报表比较：平均 WIP 为 2241 对 2265 Lot（−1.07%），完工量为 56.85 对约 57.21 Lot/天（−0.63%）。该报表的观察窗口约 3 年，只作为辅助对照。

已知偏差：

- **Hot Lot 准时率偏低**：Hot Lot 3 / 4 的准时率为 83.3% / 84.6%，低于论文的 90.8% / 89.5%。诊断发现两边 Hot Lot 的换型时间不同，但 AutoSched 的 Lot 级换型统计口径尚未核实。
- **部分设备组的换型行为未完全对齐**：DE_BE_13 / 66 使用 setup 矩阵，myFab 在这两组上的换型行为介于 AutoSched 的两种可能解释之间，未完全对齐。

## 派工规则对比

在相同的推式投料和公共派工机制下，比较 FIFO、EDD、SPT、SRPT 和 CR。FIFO SA 是 FIFO 的变体，按设备当前 setup 计算换型时间。各规则只差派工排序的最后一层（`rank_key`）；FIFO SA 与 FIFO 的 `rank_key` 相同，只差 setup 的计法。

每种规则跑 4 个种子，同一种子下各规则的投料序列相同。每次都从空厂运行 480 天，统计第 240–480 天完工的 Lot。

下表中 FIFO 行为绝对值，其余行为相对 FIFO 的同种子配对差均值。`*` 表示 95% t 置信区间（自由度 3）不含 0。普通 Lot 准时率按 Regular Lot 3 和 4 合并计算。

| 规则 | Regular 3 周期 | Regular 4 周期 | 普通 Lot 准时率 | 产出 | 平均 WIP | CQT 违规 / Lot |
|---|---:|---:|---:|---:|---:|---:|
| FIFO | 51.1 天 | 27.9 天 | 91.3% | 56.9 Lot/天 | 2241 | 4.18 |
| FIFO SA | −4.6%\* | −4.0%\* | 99.1% | ±0.0% | −4.3%\* | −2.5% |
| CR | +2.2% | +2.0% | 99.9% | +0.6% | +2.1% | −10.3% |
| EDD | +12.2%\* | +9.1%\* | 21.5%\* | −1.6%\* | +10.9%\* | −29.6%\* |
| SRPT | +30.9%\* | −25.2%\* | 50.9%\* | −1.3%\* | +10.9%\* | −16.7%\* |
| SPT | +36.0%\* | +17.5%\* | 11.0%\* | −3.9%\* | +29.1%\* | −3.0% |

- **FIFO SA**：优先加工与设备当前 setup 相同的 Lot，换型减少，周期和 WIP 都显著下降约 4%。它偏离了 AutoSched 按名义换型时间（STIME）排序的做法，属于改进候选，不是基线复现。
- **CR**：平均周期与 FIFO 无显著差异，准时率却达到 99.9%，种子间波动也最小。它不改变整体速度，只把落后于交期的 Lot 提前。
- **EDD / SPT / SRPT**：普通 Lot 的周期和 WIP 都变差。交期大约落在 FIFO 周期分布的 P90 附近，所以周期整体变长约 10%，准时率就会大幅下降。SRPT 缩短了 Regular Lot 4 的周期，代价是 Regular Lot 3 变长，体现了不同产品路线之间的取舍。
- **Hot Lot / Super Hot Lot**：在各规则下的变化多在 ±5% 以内，因为它们在第一层优先级中已经排在最前，`rank_key` 很少起作用。

局限：

- **种子少**：只有 4 个种子，FIFO 准时率在种子间波动较大（83.5%–97.3%），FIFO SA 与 CR 在准时率上的优势还不显著。
- **只统计窗口内完工的 Lot**：窗口末尚未完工的 Lot 没有计入。
- **稳态未逐一确认**：240 天预热不能保证每种规则都已进入稳态，产出偏低的规则尤其可能仍在持续积压。

## 仿真速度

使用 SMT2020 基线从空厂运行 120 天，统计第 60–120 天的稳态段（平均 WIP 约 1890 Lot，每仿真日约 5.9 万个事件），在 Windows 笔记本上测得：

| 解释器 | 秒/仿真日 | 微秒/事件 | 内存峰值 |
|---|---:|---:|---:|
| CPython 3.11 | 2.59 | — | 约 58 MB |
| PyPy 3.12 | 约 1.3 | 21.5 | 约 135 MB |

CPython 的数值为加入空闲组缓存后的结果（加入前为 2.97 秒/仿真日、49.8 微秒/事件）；PyPy 为加入缓存前的结果。

主要优化：

- **合并装载事件**：事件调用次数减少约 40%。
- **派工空闲组缓存**：Implant 等设备组被 setup avoidance 挡住后会长时间空闲，而策略原本在每次决策时都要重新评估这些组。现在只要输入不变，就直接跳过评估。`decide` 的耗时占比从 45% 降到 30%。

两项优化前后的结果指纹逐位一致。

## Fabotron

Fabotron 学习的是"当前工厂状态 + 各设备组派工策略 → 下一帧（6 小时后）状态的分布"，目标是作为可在 GPU 上批量运行的近似仿真器，用于策略粗筛和后续强化学习。

- **输入**：每帧 106 个设备组 token，内容是组内各工步、各阶段的 Lot 数，空闲与停机，以及该组的派工策略。
- **主干**：组间 attention → 因果时间 attention（滑动窗口 8 帧）→ 工步流。推理使用 KV cache，每步只计算新的一帧。
- **输出**：设备状态变化、工步间流量和阶段的概率分布。抽样时按流量更新工步 Lot 数，保证 Lot 守恒。
- **数据**：每个种子预热 365 天一次，再从检查点分出多条 240 天轨迹，热门设备组使用随机混合规则。

测试集为 5 个未参与训练的仿真种子（20 条轨迹），6 小时单步预测，106 组平均（2026-11 版本）：

| 量 | 模型 MAE | 持续性基线 MAE | 90% 区间覆盖率 |
|---|---:|---:|---:|
| WIP（Lot） | 2.88 | 5.90 | 0.919 |
| 排队（Lot） | 2.15 | 4.10 | 0.851 |

局限：

- 多步滚动的误差尚未给出：现有评估回放了真实轨迹的派工策略，其中含有未来排队的间接信息，12 小时以后的数字可能偏乐观。
- 排队的区间偏窄；同一种子的多条轨迹起点相同，20 条轨迹更接近 5 个独立单位。
- 只在同一座厂、同一种策略生成方式上测试；架构迭代期间参考过测试结果的可能性没有排除。

## 使用

仿真需要 NumPy 和 openpyxl；Fabotron 训练另需 PyTorch。

```bash
git clone https://github.com/xiaozhe19/myFab.git
cd myFab
python -m pip install -r requirements.txt
```

**1. 导入工厂模型**（自行准备 SMT2020 HVLM 工作簿，时间单位为分钟）：

```bash
python -m fab.importer --input "path/to/SMT_2020_Model_Data_-_HVLM.xlsx" --database data/model/fab_model.sqlite --end-time 86400 --release-interval 30 --warmup-time 36000
```

**2. 运行仿真**。`--strategy` 可以写 `SMT2020`、`FIFO`，或 `module:Class`；构造参数放在 JSON 文件里，通过 `--strategy-params` 传入：

```bash
python -m fab.run_model --strategy SMT2020 --order-seed 2026061700
python -m fab.run_model --strategy strategy.cr:CRRule --order-seed 2026061700
```

在 Python 中组合派工与投料：

```python
from strategy.edd import EDDRule
from strategy.release import FixedIntervalRelease

strategy = EDDRule(release=FixedIntervalRelease())
```

**3. 采集数据并训练 Fabotron**：

```bash
python -m fabotron.data_collection.collect_branches --plan fabotron/data_collection/collection_plan_v3.json --dry-run
python -m fabotron.data_collection.collect_branches --plan fabotron/data_collection/collection_plan_v3.json --workers 4
python -m fabotron.train --collection-manifest data/result/branches_v3_40seed/manifest.json
```

**解释器**：仿真和采集推荐 PyPy 3.12（v8.0.1），比 CPython 快约 1.7–2 倍，结果逐位相同；导入工作簿和训练使用 CPython 3.11+。预热检查点（pickle）只能由同一解释器读取。

## 代码布局

| 路径 | 职责 |
|---|---|
| `fab/engine/` | DES 事件、加工、组批、停机与投料结算 |
| `fab/model/`、`fab/importer/` | 工厂模型构造与 SMT2020 工作簿导入 |
| `fab/strategy.py` | 策略与 ReleasePolicy 接口 |
| `fab/plugins/` | 指标、事件日志、SQLite 与 Tokenizer 插件 |
| `strategy/` | 派工规则与投料方式 |
| `fabotron/data_collection/` | 分支树数据采集 |
| `fabotron/model/`、`fabotron/train.py` | 预测模型与训练 |

## 限制

- 只在 SMT2020 HVLM 上校验过，其他数据集和真实工厂的准确性未经验证。
- 工作簿、模型库、仿真结果、实验脚本和测试不随仓库发布，上面的数字来自本地实验。
- 这是学习与研究项目，没有接入真实生产数据，也不提供生产调度保证。

Created by [xiaozhe19](https://github.com/xiaozhe19)
