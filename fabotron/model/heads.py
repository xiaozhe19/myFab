"""Fabotron 的头：只有线性层，把主干的 H、Z 读成下一帧的概率表。

    C    = Linear(H) ─► 空闲 / 停机的 Δ（整数分类，−R..R，按容量 mask）       ─► 抽 c1
    流量 = Linear(Z + Linear(c1)) ─► 每道工步"想走的数"、每个产品的投料（0..127）  ─► 抽
           出流_s = min(想走_s, 原有_s + 入流_s)；下一帧工步 lot 数 = 原有 + 入流 − 出流（守恒）
    阶段 = Linear(Z + Linear(c1) + Linear(流量条件)) + 照抄上一帧比例 ─► 4 个阶段 ─► 多项分布分格子

C 的范围 R 和各头的先验来自训练集（``TargetCoder.calibrate``），所以用校准过的 coder 构造、初始化。
"""

import torch
from torch import nn

from fabotron.layout import C_HIST, C_TARGETS, FLOW_CLASSES

MASKED = -1e9


class FabotronHeads(nn.Module):
    def __init__(self, coder, d_model=64):
        super().__init__()
        layout = coder.layout
        self.layout = layout

        # ---- C 头：所有组共用一个线性层，每列一张 Δ 表（类别 j 表示 Δ = j − R） ----
        self.c_range = int(coder.c_tier.max())
        classes = 2 * self.c_range + 1
        self.c_head = nn.Linear(d_model, len(C_TARGETS) * classes)
        self.register_buffer("c_offsets", torch.arange(classes) - self.c_range, persistent=False)
        self.c_condition = nn.Linear(len(C_TARGETS), d_model)

        # ---- 流量头、阶段头 ----
        self.release_embedding = nn.Parameter(torch.randn(len(layout.segments), d_model) * 0.02)
        self.flow_head = nn.Linear(d_model, FLOW_CLASSES)
        self.stage_condition = nn.Linear(4, d_model)                             # log1p(入流, 出流, 原有, 下一帧)
        self.stage_head = nn.Linear(d_model, layout.stages)
        # 照抄上一帧阶段比例的强度；初值 1 = 一开始就接近"抄上一个"
        self.persistence_weight = nn.Parameter(torch.ones(()))

    # ---------- 初始化：先验分布 ----------
    @torch.no_grad()
    def init_from_coder(self, coder):
        """头的权重置零、偏置 = 训练集先验 log 频率：初始输出就是边际分布。"""
        r = self.c_range
        nn.init.zeros_(self.c_head.weight)
        self.c_head.bias.copy_(coder.c_prior[:, C_HIST - r:C_HIST + r + 1].reshape(-1))
        nn.init.zeros_(self.flow_head.weight)
        # 所有边界合起来的流量频率（不再给每个边界单独一张偏置表）
        pooled = coder.flow_prior.logsumexp(0) - torch.log(torch.tensor(float(coder.flow_prior.shape[0])))
        self.flow_head.bias.copy_(pooled)
        nn.init.zeros_(self.stage_head.weight)
        nn.init.zeros_(self.stage_head.bias)

    # ---------- C ----------
    def c_logits(self, h, c0):
        """h [N,G,d]、c0 [N,G,列数] -> [N, G, 列数, 2R+1]；下一帧个数不在 [0, 容量] 内的类别被 mask。"""
        logits = self.c_head(h).unflatten(-1, (len(C_TARGETS), -1))
        after = c0.unsqueeze(-1) + self.c_offsets
        capacity = self.layout.capacity.unsqueeze(-1)
        return logits.masked_fill((after < 0) | (after > capacity), MASKED)

    def c_classes(self, c0, c1):
        """真实的 C 变化 -> 类别编号；超出 ±R 的归到最外一格。"""
        return (c1 - c0).clamp(-self.c_range, self.c_range) + self.c_range

    def c_feasible(self, c1):
        """两列独立抽样可能 空闲 + 停机 > 总台数：把空闲截到 总 − 停机（停机更像外生事件，保留）。"""
        idle, down = C_TARGETS.index("idle_tools"), C_TARGETS.index("down_tools")
        total = self.layout.capacity[:, idle].to(c1.dtype)
        result = c1.clone()
        result[..., idle] = torch.minimum(c1[..., idle], total - c1[..., down])
        return result

    def conditioned(self, h, z, c1_share):
        """把下一帧的 C（占总台数比例 [N,G,列数]）加进组向量和工步向量。"""
        condition = self.c_condition(c1_share)                                   # [N, G, d]
        return h + condition, z + condition[:, self.layout.step_group]

    # ---------- 流量与阶段 ----------
    def flow_logits(self, h, z):
        """[N, S+P, 类别]：前 S 行是各工步"想走的数"，后 P 行是各产品的投料。"""
        release = h.mean(1, keepdim=True) + self.release_embedding
        return self.flow_head(torch.cat([z, release], 1))

    def stage_logits(self, z, steps0, n1, inflow, out):
        """各工步下一帧 lot 的阶段分布 logits [N,S,K]；带"照抄上一帧阶段比例"项。"""
        n0 = steps0.sum(-1)
        condition = torch.stack([inflow, out, n0, n1], -1).float().log1p()
        logits = self.stage_head(z + self.stage_condition(condition))
        previous = steps0 / n0.clamp(min=1).unsqueeze(-1)
        return logits + self.persistence_weight * (previous + 1e-3).log()

    # ---------- teacher forcing ----------
    def forward(self, h, z, targets):
        """条件都用 targets 里的真实值（下一帧 C、流量），返回各头的 logits。"""
        c = self.c_logits(h, targets["c0"])
        h, z = self.conditioned(h, z, targets["c1_share"])
        return {"c": c, "c_class": self.c_classes(targets["c0"], targets["c1"]),
                "flow": self.flow_logits(h, z),
                "stage": self.stage_logits(z, targets["steps0"], targets["n1"], targets["inflow"], targets["out"])}
