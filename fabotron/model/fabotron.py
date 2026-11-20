"""Fabotron：输入 Token v3（每个设备组一个 token），输出下一帧的分布（按过线流量建模，全厂 lot 守恒）。

Token v3（``TokenLayout.group_tokens``）：组 g = [本组各工步 × 各阶段的 lot 个数 | 空闲, 停机 | 策略]。
W、Q、忙台数可由它算出，工步归属 / 路线 / 总台数是静态的，都不进 token。

主干（所有推理都在这里，每一帧都算）：

    格子个数 ─► Σ log1p(个数) × 格子向量 ─┐
    空闲/停机/策略 ─► Linear ──────────────┼─► + 组 embedding ─► [S 组间 → T 时间(因果)] × N ─► H（每帧每组）
                                                                                              │
    工步流（step_stream.py）：z_s = H[所属组] + 格子向量 ─► Step 块 × M ─► Z（每帧每道工步）  ◄┘

头（只有线性层，负责把概率表读出来）：

    C    = Linear(H) ─► 空闲 / 停机的 Δ（整数分类，−R..R，按容量 mask）       ─► 抽 c1
    流量 = Linear(Z + Linear(c1)) ─► 每道工步"想走的数"、每个产品的投料（0..127）  ─► 抽
           出流_s = min(想走_s, 原有_s + 入流_s)；下一帧工步 lot 数 = 原有 + 入流 − 出流（守恒）
    阶段 = Linear(Z + Linear(c1) + Linear(流量条件)) + 照抄上一帧比例 ─► 4 个阶段 ─► 多项分布分格子

时间 attention 有因果 mask，第 t 帧的输出只看第 0..t 帧，所以每一帧都可以预测下一帧：
训练时 ``forward(..., all_frames=True)`` 对每帧都给 logits（目标用 ``frame_targets``）；
评估和 ``sample`` 只用最后一帧（与"8 帧历史预测下一帧"同口径）。

C 的范围 R 和流量先验由训练集决定，所以先 ``TargetCoder.calibrate``，再用它构造模型：

    coder = TargetCoder(TokenLayout(schema)); coder.calibrate(train_set)
    model = Fabotron(schema, coder, ...); model.init_from_coder()
"""

import torch
from torch import nn

from fabotron.layout import C_HIST, C_TARGETS, FLOW_CLASSES, TargetCoder, TokenLayout
from fabotron.model.spatial_transformer_block import SpatialTransformerBlock
from fabotron.model.step_decoder_block import UPSTREAM
from fabotron.model.step_stream import StepStream
from fabotron.model.temporal_transformer_block import TemporalTransformerBlock

MASKED = -1e9


def draw(logits, generator=None):
    """按 logits 的最后一维抽一个类别。"""
    probs = logits.softmax(-1)
    flat = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=generator)
    return flat.reshape(probs.shape[:-1])


def split_counts(total, probs, generator=None):
    """total [...] 个 lot 按 probs [..., K] 分到 K 格（多项分布，逐格二项抽样），返回整数个数（float）。"""
    parts, remaining, rest = [], total.float().clone(), torch.ones_like(total, dtype=torch.float)
    for k in range(probs.shape[-1] - 1):
        p = (probs[..., k] / rest.clamp(min=1e-12)).clamp(0.0, 1.0)
        n = torch.binomial(remaining, p, generator=generator)
        parts.append(n)
        remaining = remaining - n
        rest = rest - probs[..., k]
    parts.append(remaining)
    return torch.stack(parts, -1)


class Fabotron(nn.Module):
    def __init__(self, schema, coder, d_model=64, ff_mult=4, dropout=0.1, group_layers=1, step_layers=1,
                 step_temporal=False, route_bias=None):
        super().__init__()
        if not bool(coder.calibrated):
            raise ValueError("calibrate the TargetCoder before building the model (C range comes from data)")
        if group_layers < 1:
            raise ValueError("group layers must be positive")
        self.coder, self.layout = coder, coder.layout
        layout = self.layout
        self.amp = False                     # 主干用 bf16 autocast（不进 state_dict；train.py 按 --amp 设）

        # ---- 输入编码 ----
        # 每个格子一个向量，按格子数分档存放：每档 [本档组数, 本档宽度, d]（见 TokenLayout.cell_buckets），
        # 直接作参数用、不按下标取，反向传播快（补位格的个数恒为 0，梯度恒为 0）。工步流也用这组向量。
        self.cell_in = nn.ParameterList(nn.Parameter(torch.randn(size, width, d_model) * 0.02)
                                        for size, width in layout.cell_buckets)
        self.feature_proj = nn.Linear(len(layout.dynamic_columns), d_model)    # 空闲、停机比例 + 策略
        self.group_embedding = nn.Parameter(torch.zeros(layout.groups, d_model))

        # ---- 主干 ----
        self.spatial = nn.ModuleList(SpatialTransformerBlock(d_model, ff_mult=ff_mult, dropout=dropout)
                                     for _ in range(group_layers))
        self.temporal = nn.ModuleList(TemporalTransformerBlock(d_model, ff_mult=ff_mult, dropout=dropout)
                                      for _ in range(group_layers))
        self.register_buffer("route_bias", None if route_bias is None else route_bias.detach().clone())
        # step_temporal：每层 Step 块后加工步时间层（每道工步看自己的历史）；默认关 = 旧 checkpoint 照常加载
        self.step_stream = StepStream(layout, d_model, layers=step_layers, ff_mult=ff_mult, dropout=dropout,
                                      temporal=step_temporal)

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
    def init_from_coder(self):
        """头的权重置零、偏置 = 训练集先验 log 频率：初始输出就是边际分布。"""
        if not bool(self.coder.calibrated):
            raise ValueError("calibrate the TargetCoder first")
        r = self.c_range
        nn.init.zeros_(self.c_head.weight)
        self.c_head.bias.copy_(self.coder.c_prior[:, C_HIST - r:C_HIST + r + 1].reshape(-1))
        nn.init.zeros_(self.flow_head.weight)
        # 所有边界合起来的流量频率（不再给每个边界单独一张偏置表）
        pooled = self.coder.flow_prior.logsumexp(0) - torch.log(torch.tensor(float(self.coder.flow_prior.shape[0])))
        self.flow_head.bias.copy_(pooled)
        nn.init.zeros_(self.stage_head.weight)
        nn.init.zeros_(self.stage_head.bias)

    # ---------- 主干 ----------
    def encode(self, x_counts, x_features):
        """x_counts [B,T,S,K]、x_features [B,T,G,F] -> 每帧每组隐向量 H [B,T,G,d]。

        组向量 = Σ log1p(格子个数) × 格子向量 + Linear(动态特征) + 组 embedding，
        再过 N 层 [组间 attention → 时间 attention（因果）]。第 t 帧只依赖第 0..t 帧。
        """
        layout = self.layout
        cells, dynamic = layout.group_tokens(x_counts, x_features)
        parts = [torch.einsum("btgc,gcd->btgd", count.log1p(), weight) for count, weight in zip(cells, self.cell_in)]
        hidden = self.feature_proj(dynamic) + layout.unbucket(parts, 2) + self.group_embedding
        for spatial, temporal in zip(self.spatial, self.temporal):
            hidden, _ = spatial(hidden, route_bias=self.route_bias)
            hidden, _ = temporal(hidden)
        return hidden

    def backbone(self, x_counts, x_features, all_frames=False):
        """主干全部：-> (H [N,G,d], Z [N,S,d])。all_frames=False 只取最后一帧（N = B），否则每帧（N = B×T）。

        有工步时间层时，工步流要先跑完全部帧（最后一帧要看前面各帧），再取最后一帧；没有时直接只跑最后一帧。

        self.amp = True 时主干在 bf16 autocast 下算（GPU 上快约 20%），输出转回 fp32：
        头、loss、抽样都保持 fp32（流量尾概率、抽样概率对精度敏感）。
        """
        with torch.autocast(x_counts.device.type, dtype=torch.bfloat16, enabled=self.amp):
            h = self.encode(x_counts, x_features)
            steps = x_counts.float()
            if not all_frames and self.step_stream.temporal is None:
                h, steps = h[:, -1:], steps[:, -1:]
            z = self.step_stream(h, steps, self.cell_in)
        if not all_frames:
            h, z = h[:, -1:], z[:, -1:]
        return h.float().flatten(0, 1), z.float().flatten(0, 1)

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
    def frame_targets(self, x_counts, x_features, y_counts, y_features):
        """每帧预测下一帧的目标：历史 + 下一帧拼成 T+1 帧，(第 t 帧, 第 t+1 帧) 两两配对，按 [B×T] 摊平。

        顺序与 ``forward(..., all_frames=True)`` 的输出一致（第 b 个样本第 t 帧在 b×T + t）。
        """
        counts = torch.cat([x_counts, y_counts.unsqueeze(1)], 1)
        features = torch.cat([x_features, y_features.unsqueeze(1)], 1)
        before = lambda x: x[:, :-1].flatten(0, 1).unsqueeze(1)
        after = lambda x: x[:, 1:].flatten(0, 1)
        return self.coder.targets(before(counts), before(features), after(counts), after(features))

    def forward(self, x_counts, x_features, targets, all_frames=False, encoded=None):
        """Teacher forcing：条件都用 targets 里的真实值。返回各头的 logits。

        all_frames=False：只预测最后一帧之后那一帧，targets = ``coder.targets(...)``；
        all_frames=True：每帧都预测下一帧，targets = ``frame_targets(...)``。
        encoded：已经算好的 ``backbone(...)`` 输出 (H, Z)，给了就不再算主干（评估时和抽样共用）。
        """
        h, z = self.backbone(x_counts, x_features, all_frames) if encoded is None else encoded
        c = self.c_logits(h, targets["c0"])
        h, z = self.conditioned(h, z, targets["c1_share"])
        return {"c": c, "c_class": self.c_classes(targets["c0"], targets["c1"]),
                "flow": self.flow_logits(h, z),
                "stage": self.stage_logits(z, targets["steps0"], targets["n1"], targets["inflow"], targets["out"])}

    # ---------- 抽样 ----------
    def _sample_next(self, h, z, steps0, c0, generator=None):
        """从主干输出抽一份下一帧：C -> 流量（截断）-> 工步 lot 数 -> 阶段 -> 整数工步表。"""
        layout = self.layout
        delta = draw(self.c_logits(h, c0), generator) - self.c_range
        c1 = self.c_feasible(c0 + delta)
        h, z = self.conditioned(h, z, c1 / layout.capacity)
        wanted = draw(self.flow_logits(h, z), generator).float()                # [N, S+P]
        n0 = steps0.sum(-1)
        release = wanted[:, layout.steps:]
        out = layout.capped_flows(n0, wanted[:, :layout.steps], release)
        inflow = layout.inflow(out, release)
        n1 = (n0 + inflow - out).round().clamp(min=0)
        stages = self.stage_logits(z, steps0, n1, inflow, out).softmax(-1)
        steps1 = split_counts(n1, stages, generator)
        w1, q1 = layout.totals(steps1)
        return {"steps1": steps1, "w1": w1, "q1": q1, "c1": c1, "out": out, "release": release}

    @torch.no_grad()
    def sample(self, x_counts, x_features, generator=None):
        """抽一份下一帧（整数工步表 + 组级 W、Q、C）。"""
        h, z = self.backbone(x_counts, x_features)
        return self._sample_next(h, z, x_counts[:, -1].float(), self.layout.equipment(x_features[:, -1]), generator)

    @torch.no_grad()
    def sample_many(self, x_counts, x_features, samples=8, generator=None, encoded=None):
        """同一历史抽 samples 份下一帧（主干只算一次）。返回 w1、q1 [N,B,G]，c1 [N,B,G,列数]。

        encoded：已经算好的 ``backbone(x_counts, x_features)`` 输出 (H, Z)，给了就不再算主干。
        """
        h, z = self.backbone(x_counts, x_features) if encoded is None else encoded
        steps0, c0 = x_counts[:, -1].float(), self.layout.equipment(x_features[:, -1])
        drawn = [self._sample_next(h, z, steps0, c0, generator) for _ in range(samples)]
        return {key: torch.stack([d[key] for d in drawn]) for key in ("w1", "q1", "c1")}

    def upstream_weights(self):
        return self.step_stream.upstream_weights()

    @classmethod
    def from_checkpoint(cls, checkpoint, route_bias=None):
        """从 train.py 保存的 checkpoint 重建：先按保存的统计量建 coder，再建模型。"""
        coder = TargetCoder(TokenLayout(checkpoint["schema"]))
        # 11-20 前的 checkpoint 把上游距离权重叫 upstream_gate_logits
        state = {key.replace("upstream_gate_logits", "upstream_weight_logits"): value
                 for key, value in checkpoint["model_state"].items()}
        coder.load_state_dict({key[len("coder."):]: value for key, value in state.items() if key.startswith("coder.")})
        if route_bias is None:
            route_bias = state.get("route_bias")
        if "step_stream.blocks.0.upstream_weight_logits" not in state:
            raise ValueError("Checkpoint uses the previous architecture; load it with the code from its training commit")
        if state["step_stream.blocks.0.upstream_weight_logits"].numel() != UPSTREAM:
            raise ValueError(f"Checkpoint uses a different number of upstream hops (current code: {UPSTREAM}); "
                             "load it with the code from its training commit")
        model = cls(checkpoint["schema"], coder, **checkpoint["model_config"], route_bias=route_bias)
        model.load_state_dict(state)
        return model
