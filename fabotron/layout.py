"""Token V2 的静态结构 + 预测目标的编码。

- ``TokenLayout``：由 schema 推出的不变量（工步 -> 组、组内格子排布、设备台数、产品路线链）。
  一个"格子"= 一道路线工步 × 一个阶段。每组的格子数不同，这里按组补齐成
  [组数, 最大格子数] 的矩阵，补出来的位置用 mask 标掉。
- 过线流量：每个产品的工步连续排成一条链。工步 s 的"出流" = 6h 内越过 s→s+1 边界的 lot 数，
  产品的"投料" = 进入第一步的 lot 数；入流 = 上一步的出流（第一步 = 投料）。
  下一帧工步 lot 数 = 原有 + 入流 − 出流，所以全厂 lot 守恒是结构保证的。
- ``TargetCoder``：把相邻两帧变成模型要预测的离散类别，并保存训练集统计
  （C 的分档与先验、每个边界的流量先验）。它是模型的一部分，随 checkpoint 保存。
"""

from __future__ import annotations

import torch
from torch import nn

V2 = "tool-group-token-v2"
# 过线流量的类别：0..126 各一类，127 = "≥127"（训练集最大 99，>63 的只占 1e-5）
FLOW_CLASSES = 128
# C 块按台数互斥：空闲 + 忙 + 停机 = 总台数（total_tools 永远是 1）。
# 只预测空闲和停机两列，忙 = 总 − 空闲 − 停机，由它们算出。
C_TARGETS = ("idle_tools", "down_tools")
C_BUSY = "busy_tools"
# C 的分档：每组每列的"范围" r = 训练集里 6h 最大 |Δ| × 1.25 + 1（不超过容量），
# 归到不小于 r 的最小一档 R；同一档共用一个 2R+1 类的头，类别 j 表示 Δ = j − R。
C_TIERS = (2, 4, 8, 16, 32, 64, 128, 256, 512)
C_HIST = C_TIERS[-1]
# 组内格子数的分档上界（最后一档到最大格子数）；SMT2020 下补位后真实格子占比 11% -> 54%。
CELL_BUCKETS = (16, 64, 256)


class TokenLayout(nn.Module):
    """只有 buffer、没有参数；随模型一起 .to(device)。"""

    def __init__(self, schema: dict) -> None:
        super().__init__()
        if schema.get("version") != V2:
            raise ValueError(f"expected {V2} schema")
        groups = {g: i for i, g in enumerate(schema["group_ids"])}
        steps, stages = schema["step_counts"]["shape"]
        if steps != len(schema["steps"]) or stages != len(schema["stages"]):
            raise ValueError("step table shape does not match steps/stages")
        self.groups, self.steps, self.stages = len(groups), steps, stages
        self.ready = schema["stages"].index("Ready")

        step_group = [groups[group] for _p, _i, group, _r, _v in schema["steps"]]
        cells = [[] for _ in groups]                   # 每组拥有的格子（展平下标 = 工步 * 阶段数 + 阶段）
        for step, g in enumerate(step_group):
            cells[g].extend(step * stages + k for k in range(stages))
        self.max_cells = max(len(c) for c in cells)
        pad = steps * stages                            # 指向额外补的一列 0
        index = torch.full((self.groups, self.max_cells), pad, dtype=torch.long)
        for g, owned in enumerate(cells):
            index[g, :len(owned)] = torch.tensor(owned)
        self.register_buffer("step_group", torch.tensor(step_group), persistent=False)
        self.register_buffer("cell_index", index, persistent=False)
        self.register_buffer("cell_mask", index != pad, persistent=False)

        # 格子分档：各组格子数差别很大（7 ~ 546，中位 28），全按 546 补齐时 89% 是补位。
        # 按格子数把组分进几档，每档只补到本档最大格子数；带 d 维的计算都按档做。
        sizes = [len(c) for c in cells]
        self.cell_buckets = []                          # [(本档组数, 本档宽度)]
        order, lower = [], 0
        for upper in [*CELL_BUCKETS, self.max_cells]:
            members = [g for g, n in enumerate(sizes) if lower < n <= upper]
            lower = upper
            if not members:
                continue
            k = len(self.cell_buckets)
            width = max(sizes[g] for g in members)
            self.register_buffer(f"bucket_groups_{k}", torch.tensor(members), persistent=False)
            self.register_buffer(f"bucket_index_{k}", index[members, :width].clone(), persistent=False)
            self.cell_buckets.append((len(members), width))
            order += members
        inverse = torch.empty(len(order), dtype=torch.long)
        inverse[torch.tensor(order)] = torch.arange(len(order))
        self.register_buffer("bucket_inverse", inverse, persistent=False)

        # 设备：C 是比例，乘回分母（总台数）就是整数台数。
        slices = schema["group_features"]["slices"]
        self.c_start = slices["C"][0]
        columns = list(schema["C_columns"])
        if C_BUSY not in columns or any(name not in columns for name in C_TARGETS):
            raise ValueError("schema C block must be (total, idle, busy, down) tool counts; convert old data")
        self.c_columns = [self.c_start + columns.index(name) for name in C_TARGETS]
        denominators = {row[0]: row[1:] for row in schema["normalization"]["C"]}
        capacity = [[denominators[g][columns.index(name)] for name in C_TARGETS] for g in schema["group_ids"]]
        self.register_buffer("capacity", torch.tensor(capacity, dtype=torch.float32), persistent=False)
        self.max_capacity = [int(c) for c in self.capacity.max(0).values.tolist()]
        self.features = schema["group_features"]["shape"][1]
        # Token v3 的组动态特征：空闲、停机（占总台数的比例）+ 派工策略。
        # 总台数是静态的（capacity），忙 = 总 − 空闲 − 停机，M/B 与停机台数重复，都不进 token。
        policy = list(range(*slices["policy"]))
        self.register_buffer("dynamic_columns", torch.tensor(self.c_columns + policy), persistent=False)

        # 路线链：每个产品的工步必须连续排列、route_index 递增
        rows, products, starts = schema["steps"], [], []
        for i, (product, route_index, *_rest) in enumerate(rows):
            if i == 0 or product != rows[i - 1][0]:
                if product in products:
                    raise ValueError(f"steps of product {product} must be contiguous")
                products.append(product)
                starts.append(i)
            elif route_index <= rows[i - 1][1]:
                raise ValueError(f"route_index must increase within product {product}")
        self.products = products
        self.segments = list(zip(starts, starts[1:] + [steps]))                # 每个产品的 [起, 止)
        previous = torch.arange(steps) - 1
        previous[starts] = steps                                                # 第一步的"上一步"指向补的 0 行
        self.register_buffer("prev_step", previous, persistent=False)

    # ---------- 过线流量 ----------
    def flows(self, n0: torch.Tensor, n1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """两帧各工步 lot 数 [..., S] -> (出流 [..., S], 投料 [..., P])。

        每条链：出流_s = 投料 + Σ_{j≤s}(n0_j − n1_j)；投料取使全部出流 ≥ 0 的最小值
        （6h 内总有某个边界无人通过，这个最小值就是真实投料；返工表现为那一段净流量变小）。
        """
        delta = (n0 - n1).float()
        outs, releases = [], []
        for a, b in self.segments:
            cumulative = delta[..., a:b].cumsum(-1)
            release = (-cumulative.min(-1).values).clamp(min=0)
            outs.append(cumulative + release.unsqueeze(-1))
            releases.append(release)
        return torch.cat(outs, -1), torch.stack(releases, -1)

    def inflow(self, out: torch.Tensor, release: torch.Tensor) -> torch.Tensor:
        """入流 [..., S]：第一步 = 投料，其余 = 上一步的出流。"""
        parts = []
        for p, (a, b) in enumerate(self.segments):
            parts += [release[..., p:p + 1], out[..., a:b - 1]]
        return torch.cat(parts, -1)

    def capped_flows(self, n0: torch.Tensor, wanted: torch.Tensor, release: torch.Tensor) -> torch.Tensor:
        """出流_s = min(想走的数_s, n0_s + 入流_s)：出去的不能多于原有的 + 刚进来的。

        沿链递推的闭式解：出流_s = C_s + min(投料, min_{k≤s}(想走_k − C_k))，C = 本产品 n0 的前缀和。
        """
        outs = []
        for p, (a, b) in enumerate(self.segments):
            prefix = n0[..., a:b].float().cumsum(-1)
            sequence = torch.cat([release[..., p:p + 1].float(), wanted[..., a:b].float() - prefix], -1)
            outs.append(prefix + sequence.cummin(-1).values[..., 1:])
        return torch.cat(outs, -1)

    def totals(self, counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """工步表 [..., S, K] -> 每组 W、Q [..., G]（按"工步 -> 组"加起来）。"""
        lead = counts.shape[:-2]
        flat = counts.reshape(-1, self.steps, self.stages).float()
        zeros = flat.new_zeros(flat.shape[0], self.groups)
        wip = zeros.index_add(1, self.step_group, flat.sum(-1))
        queue = zeros.index_add(1, self.step_group, flat[..., self.ready])
        return wip.reshape(*lead, self.groups), queue.reshape(*lead, self.groups)

    def cells(self, counts: torch.Tensor) -> torch.Tensor:
        """工步表 [..., S, K] -> 按组排好的格子 [..., G, 最大格子数]，补位为 0。"""
        lead = counts.shape[:-2]
        flat = counts.reshape(-1, self.steps * self.stages).float()
        flat = torch.cat([flat, flat.new_zeros(flat.shape[0], 1)], 1)
        grouped = flat[:, self.cell_index]
        return grouped.reshape(*lead, self.groups, self.max_cells)

    def bucket_groups(self, k: int) -> torch.Tensor:
        return getattr(self, f"bucket_groups_{k}")

    def bucket_cells(self, counts: torch.Tensor) -> list[torch.Tensor]:
        """工步表 [..., S, K] -> 每档一份格子 [..., 本档组数, 本档宽度]，补位为 0。"""
        lead = counts.shape[:-2]
        flat = counts.reshape(-1, self.steps * self.stages).float()
        flat = torch.cat([flat, flat.new_zeros(flat.shape[0], 1)], 1)
        result = []
        for k, (size, width) in enumerate(self.cell_buckets):
            result.append(flat[:, getattr(self, f"bucket_index_{k}")].reshape(*lead, size, width))
        return result

    def group_tokens(self, counts: torch.Tensor, features: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Token v3：每个设备组一个 token = 本组各工步 × 各阶段的 lot 个数 + 空闲 / 停机 + 策略。

        counts 工步表 [..., S, K]、features 组表 [..., G, F] ->
        (每档一份本组格子个数 [..., 本档组数, 本档宽度]，组动态特征 [..., G, 2 + 策略数])。
        W、Q 是格子之和，不单独给；工步属于哪组、路线顺序、总台数是静态的，在本 layout 里。
        """
        return self.bucket_cells(counts), features[..., self.dynamic_columns]

    def unbucket(self, parts: list[torch.Tensor], dim: int) -> torch.Tensor:
        """各档沿组维度的结果拼回原来的组顺序。"""
        return torch.cat(parts, dim).index_select(dim, self.bucket_inverse)

    def equipment(self, features: torch.Tensor) -> torch.Tensor:
        """组表 [..., G, F] -> 空闲 / 停机的整数台数 [..., G, 2]（long）。"""
        return torch.round(features[..., self.c_columns] * self.capacity).long()


class TargetCoder(nn.Module):
    """相邻两帧 -> 训练目标；统计量只用训练集拟合（calibrate）。"""

    def __init__(self, layout: TokenLayout) -> None:
        super().__init__()
        self.layout = layout
        g = layout.groups
        # C：每组每列所在的档 R [G, 列数]；各列 Δ 的全局 log 频率（−512..512），用于初始化各档的偏置
        self.register_buffer("c_tier", torch.zeros(g, len(C_TARGETS), dtype=torch.long))
        self.register_buffer("c_prior", torch.zeros(len(C_TARGETS), 2 * C_HIST + 1))
        # 流量：每个边界（S 个出流 + P 个投料）各类别的 log 频率，用于初始化流量头的偏置
        self.register_buffer("flow_prior", torch.zeros(layout.steps + len(layout.segments), FLOW_CLASSES))
        self.register_buffer("calibrated", torch.tensor(False))

    def tiers(self) -> list[tuple[int, int, list[int]]]:
        """(列, 档 R, 属于这一档的组) 的列表；只包含有组的档。"""
        result = []
        for column in range(len(C_TARGETS)):
            for tier in C_TIERS:
                groups = (self.c_tier[:, column] == tier).nonzero().squeeze(1).tolist()
                if groups:
                    result.append((column, tier, groups))
        return result

    @torch.no_grad()
    def targets(self, x_counts, x_features, y_counts, y_features) -> dict:
        layout = self.layout
        steps0, steps1 = x_counts[:, -1].float(), y_counts.float()              # [B, S, K]
        n0, n1 = steps0.sum(-1), steps1.sum(-1)                                  # 各工步 lot 数 [B, S]
        out, release = layout.flows(n0, n1)
        inflow = layout.inflow(out, release)
        flow = torch.cat([out, release], -1)                                     # [B, S + P]
        # 可走数：出流 ≤ 原有 + 入流；投料没有上限
        available = torch.cat([n0 + inflow, torch.full_like(release, float("inf"))], -1)
        w0, q0 = layout.totals(steps0)
        w1, q1 = layout.totals(steps1)
        c0, c1 = layout.equipment(x_features[:, -1]), layout.equipment(y_features)
        return {
            "w0": w0, "q0": q0, "w1": w1, "q1": q1, "c0": c0, "c1": c1,
            "c1_share": y_features[..., layout.c_columns],
            "steps0": steps0, "steps1": steps1, "n1": n1,
            "out": out, "release": release, "inflow": inflow,
            "flow_class": flow.clamp(max=FLOW_CLASSES - 1).long(),
            "flow_cap": available.clamp(max=FLOW_CLASSES - 1).long(),
            "flow_active": available > 0,
        }

    # ---------- 用训练集拟合 ----------
    @torch.no_grad()
    def calibrate(self, dataset) -> dict:
        """dataset: TokenSequenceDataset（训练集）。只用其中作为标签出现的帧。"""
        layout, history = self.layout, dataset.history_len
        c_deltas, flow_classes = [], []
        for trajectory, segment in zip(dataset.trajectories, dataset.segments):
            start, stop = segment["snapshot_start"] + history, segment["snapshot_stop_exclusive"]
            lots = trajectory.step_counts[start - 1:stop].float().sum(-1)        # [N+1, S]
            out, release = layout.flows(lots[:-1], lots[1:])
            flow_classes.append(torch.cat([out, release], -1).clamp(max=FLOW_CLASSES - 1).long())
            equipment = layout.equipment(trajectory.group_features[start - 1:stop])
            c_deltas.append(equipment.diff(dim=0))                               # [N, G, 列数]
        stats = {}
        classes = torch.cat(flow_classes)                                        # [N, S + P]
        boundaries = classes.shape[1]
        count = torch.zeros(boundaries * FLOW_CLASSES)
        flat = (torch.arange(boundaries) * FLOW_CLASSES + classes).reshape(-1)
        count.scatter_add_(0, flat, torch.ones(flat.numel()))
        count = count.reshape(boundaries, FLOW_CLASSES) + 0.1
        self.flow_prior.copy_((count / count.sum(-1, keepdim=True)).log())
        stats["flow"] = {"max": int(classes.max()), "mean": float(classes.float().mean()),
                         "release_mean": classes[:, layout.steps:].float().mean(0).tolist()}
        c_delta = torch.cat(c_deltas)                                            # [N, G, 列数]
        largest = c_delta.abs().amax(0).float()                                  # 训练集里的最大 |Δ|
        needed = torch.minimum(torch.ceil(largest * 1.25) + 1, layout.capacity).clamp(min=1)
        tiers = torch.tensor(C_TIERS)
        self.c_tier.copy_(tiers[torch.searchsorted(tiers, needed.long())])
        for column in range(len(C_TARGETS)):
            values = c_delta[..., column].reshape(-1).clamp(-C_HIST, C_HIST) + C_HIST
            frequency = torch.bincount(values, minlength=2 * C_HIST + 1).float() + 1e-3
            self.c_prior[column] = (frequency / frequency.sum()).log()
        self.calibrated.fill_(True)
        tier_counts = {C_TARGETS[c]: {str(r): len(g) for cc, r, g in self.tiers() if cc == c} for c in range(len(C_TARGETS))}
        stats["C"] = {"max_abs_change": largest.tolist(), "tier": self.c_tier.tolist(), "groups_per_tier": tier_counts}
        return {"flow_classes": FLOW_CLASSES, **stats}
