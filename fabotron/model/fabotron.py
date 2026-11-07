"""Fabotron：输入两张表，输出下一帧的分布（按过线流量建模，全厂 lot 守恒）。

    工步表 ─► 格子 embedding（按组内比例加权求和）─┐
    组特征 ─► Linear ─────────────────────────────┼─► + 组 embedding ─► S-T-S 主干 ─► h（最后一帧，每组）
                                                   │
    h ─► C 头（空闲 / 停机台数的 Δ，整数分类；按变化幅度分档，每档一个头）
         两列并行、互不为条件；忙 = 总 − 空闲 − 停机。抽样后若空闲 + 停机 > 总台数，把空闲截到 总 − 停机
      ─► + C 条件 ─► 工步表示 z_s = h[所属组] + 工步 embedding + Linear(本步、上一步的阶段 lot 数)
      ─► 流量头：每道工步"想走的数"F̃_s、每个产品的投料（0..127 类，127 = "≥127"）
         出流_s = min(F̃_s, 原有_s + 入流_s)（约束：出去的不多于原有的 + 刚进来的）
         下一帧工步 lot 数 = 原有 + 入流 − 出流
      ─► 阶段头：每道工步下一帧 lot 在各阶段（Ready/Transport/Setup/Processing）的比例

可选（消融）：decoder = sts（默认）/ step（工步块替换最后的 S）/ sts+step；head_type = mlp / linear（流量头、阶段头）；
input_flows：工步表示里加上一段 6h 的入流 / 出流。工步块见 step_decoder_block.py。

W、Q 由工步表算出（W = 组内各工步 lot 数之和，Q = Ready 阶段之和），不再单独预测。
训练时用真实值做条件（teacher forcing）；``sample`` 逐个抽样，得到整数的下一帧工步表。

C 头的分档、流量先验由训练集决定，所以先 ``TargetCoder.calibrate``，再用它构造模型：

    coder = TargetCoder(TokenLayout(schema)); coder.calibrate(train_set)
    model = Fabotron(schema, coder, ...); model.init_from_coder()
"""

import torch
from torch import nn

from fabotron.layout import C_HIST, C_TARGETS, FLOW_CLASSES, TargetCoder, TokenLayout
from fabotron.model.spatial_transformer_block import SpatialTransformerBlock
from fabotron.model.step_decoder_block import StepDecoderBlock
from fabotron.model.temporal_transformer_block import TemporalTransformerBlock

MASKED = -1e9
# T 之后的结构：sts = 组级 S（原来的）；step = 工步块替换最后的 S；sts+step = 组级 S 之后再接工步块
DECODERS = ("sts", "step", "sts+step")
HEADS = ("mlp", "linear")


def head(d_model, out_dim, kind="mlp"):
    """mlp：LayerNorm → Linear → GELU → Linear；linear：LayerNorm → Linear。最后一层总是 Linear（初始化时置零）。"""
    if kind == "linear":
        return nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, out_dim))
    return nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, out_dim))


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
    def __init__(self, schema, coder, d_model=64, ff_mult=4, dropout=0.1, route_bias=None, c_hidden=None, use_mb=False,
                 decoder="sts", head_type="mlp", input_flows=False):
        super().__init__()
        if not bool(coder.calibrated):
            raise ValueError("calibrate the TargetCoder before building the model (C tiers come from data)")
        if decoder not in DECODERS or head_type not in HEADS:
            raise ValueError(f"decoder must be one of {DECODERS}, head_type one of {HEADS}")
        self.coder, self.layout = coder, coder.layout
        layout = self.layout
        self.use_mb, self.decoder, self.head_type, self.input_flows = use_mb, decoder, head_type, input_flows

        # ---- 输入编码 ----
        # 每个格子一个向量，按格子数分档存放：每档 [本档组数, 本档宽度, d]（见 TokenLayout.cell_buckets），
        # 直接作参数用、不按下标取，反向传播快（补位格的输入比例恒为 0，梯度恒为 0）
        self.cell_in = nn.ParameterList(nn.Parameter(torch.randn(size, width, d_model) * 0.02)
                                        for size, width in layout.cell_buckets)
        # 组特征：W/100、Q/100、log1p(W)、log1p(Q) + 组表（去掉恒为 1 的 total_tools）。
        # M/B（此刻因 PM / 故障停机的比例档位）与 C 的停机台数基本重复，默认不读（use_mb=True 时读）
        drop = {layout.total_tools_column}
        if not use_mb:
            for block in ("M", "B"):
                start, stop = schema["group_features"]["slices"][block]
                drop.update(range(start, stop))
        keep = [i for i in range(layout.features) if i not in drop]
        self.feature_proj = nn.Linear(4 + len(keep), d_model)
        self.group_embedding = nn.Parameter(torch.zeros(layout.groups, d_model))
        self.register_buffer("feature_keep", torch.tensor(keep), persistent=False)

        # ---- 主干 ----
        self.spatial_before = SpatialTransformerBlock(d_model, ff_mult=ff_mult, dropout=dropout)
        self.temporal = TemporalTransformerBlock(d_model, ff_mult=ff_mult, dropout=dropout)
        self.spatial_after = (SpatialTransformerBlock(d_model, ff_mult=ff_mult, dropout=dropout)
                              if decoder in ("sts", "sts+step") else None)
        self.step_decoder = (StepDecoderBlock(layout, d_model, ff_mult=ff_mult, dropout=dropout)
                             if decoder in ("step", "sts+step") else None)
        self.register_buffer("route_bias", None if route_bias is None else route_bias.detach().clone())

        # ---- C 头 ----
        # 每个 (列, 档) 一个头，只算属于这一档的组。
        # 各头结构相同（LayerNorm → Linear → GELU → Linear），参数叠成 [档数, ...] 一次算完：
        # 每档的组补到最多组数、类别补到最多类别数（补位的结果切掉不用）
        tiers = coder.tiers()
        self.c_tiers = [(column, tier) for column, tier, _ in tiers]
        for k, (_, _, groups) in enumerate(tiers):
            self.register_buffer(f"c_groups_{k}", torch.tensor(groups), persistent=False)
        self.c_sizes = [len(groups) for _, _, groups in tiers]
        n_tiers, max_groups = len(tiers), max(self.c_sizes)
        max_classes = 2 * max(tier for _, tier in self.c_tiers) + 1
        # 每档每个位置取 h 的哪一行（h 按 [列, 组] 摊平），补位取第 0 行
        index = torch.zeros(n_tiers, max_groups, dtype=torch.long)
        for k, (column, _, groups) in enumerate(tiers):
            index[k, :len(groups)] = column * layout.groups + torch.tensor(groups)
        self.register_buffer("c_index", index, persistent=False)
        offsets = torch.arange(max_classes) - torch.tensor([tier for _, tier in self.c_tiers])[:, None]
        self.register_buffer("c_offsets", offsets, persistent=False)            # 类别 -> Δ，[档数, 最多类别]
        c_hidden = c_hidden or d_model                                           # C 头隐藏层宽度，默认 = d_model
        bound = d_model ** -0.5                                                  # 同 nn.Linear 的默认初始化范围
        self.c_norm_weight = nn.Parameter(torch.ones(n_tiers, 1, d_model))
        self.c_norm_bias = nn.Parameter(torch.zeros(n_tiers, 1, d_model))
        self.c_weight1 = nn.Parameter(torch.empty(n_tiers, d_model, c_hidden).uniform_(-bound, bound))
        self.c_bias1 = nn.Parameter(torch.empty(n_tiers, 1, c_hidden).uniform_(-bound, bound))
        self.c_weight2 = nn.Parameter(torch.empty(n_tiers, c_hidden, max_classes).uniform_(-c_hidden ** -0.5, c_hidden ** -0.5))
        self.c_bias2 = nn.Parameter(torch.empty(n_tiers, 1, max_classes).uniform_(-c_hidden ** -0.5, c_hidden ** -0.5))
        self.c_condition = nn.Linear(len(C_TARGETS), d_model)

        # ---- 工步表示、流量头、阶段头 ----
        stages, products = layout.stages, len(layout.segments)
        self.step_embedding = nn.Parameter(torch.randn(layout.steps, d_model) * 0.02)
        # 本步、上一步各阶段的 log1p(lot 数)；input_flows 时再加上一段（倒数第二帧 -> 最后一帧）的 log1p(入流, 出流)
        self.step_proj = nn.Linear(2 * stages + (2 if input_flows else 0), d_model)
        self.release_embedding = nn.Parameter(torch.randn(products, d_model) * 0.02)
        self.flow_head = head(d_model, FLOW_CLASSES, head_type)
        self.flow_bias = nn.Parameter(torch.zeros(layout.steps + products, FLOW_CLASSES))   # 每个边界自己的偏置
        self.stage_condition = nn.Linear(4, d_model)                             # log1p(入流, 出流, 原有, 下一帧)
        self.stage_head = head(d_model, stages, head_type)
        # 照抄上一帧阶段比例的强度；初值 1 = 一开始就接近"抄上一个"
        self.persistence_weight = nn.Parameter(torch.ones(()))

    # ---------- 初始化：先验分布 ----------
    @torch.no_grad()
    def init_from_coder(self):
        """末层权重置零、偏置 = 训练集先验 log 频率：初始输出就是边际分布。"""
        if not bool(self.coder.calibrated):
            raise ValueError("calibrate the TargetCoder first")
        self.c_weight2.zero_()
        self.c_bias2.zero_()
        for k, (column, tier) in enumerate(self.c_tiers):
            self.c_bias2[k, 0, :2 * tier + 1] = self.coder.c_prior[column, C_HIST - tier:C_HIST + tier + 1].log_softmax(-1)
        for module in (self.flow_head, self.stage_head):
            nn.init.zeros_(module[-1].weight)
            nn.init.zeros_(module[-1].bias)
        self.flow_bias.copy_(self.coder.flow_prior)

    # ---------- 编码 ----------
    def encode(self, x_counts, x_features):
        """x_counts [B,T,S,K]、x_features [B,T,G,F] -> 最后一帧每组隐向量 [B,G,d]。"""
        layout = self.layout
        wip, queue = layout.totals(x_counts)                                     # [B,T,G]
        parts = []
        for k, (cells, weight) in enumerate(zip(layout.bucket_cells(x_counts), self.cell_in)):
            share = cells / wip[..., layout.bucket_groups(k)].clamp(min=1).unsqueeze(-1)   # 组内比例 [B,T,g,c]
            parts.append(torch.einsum("btgc,gcd->btgd", share, weight))
        composition = layout.unbucket(parts, 2)
        scalars = torch.stack([wip / layout.wip_scale, queue / layout.queue_scale,
                               wip.log1p(), queue.log1p()], -1)
        features = torch.cat([scalars, x_features[..., self.feature_keep]], -1)
        hidden = self.feature_proj(features) + composition + self.group_embedding
        hidden, _ = self.spatial_before(hidden, route_bias=self.route_bias)
        hidden, _ = self.temporal(hidden)
        hidden = hidden[:, -1]
        if self.spatial_after is not None:
            # 只用最后一帧：spatial_after 是逐帧的（组间 attention + FFN），前几帧算了也不用
            hidden, _ = self.spatial_after(hidden, route_bias=self.route_bias)
        return hidden

    # ---------- C 头 ----------
    def c_groups(self, k):
        return getattr(self, f"c_groups_{k}")

    def c_heads(self, h_columns, c0, ks):
        """档 ks（连续切片）的 logits 列表，每个 [B, 该档组数, 2R+1]；下一帧个数不在 [0, 容量] 内的类别被 mask。

        h_columns [B, 列数, G, d]：每列各自的隐向量。
        """
        index = self.c_index[ks]                                                 # [K, 最多组数]
        x = h_columns.flatten(1, 2)[:, index]                                    # [B, K, 最多组数, d]
        x = nn.functional.layer_norm(x, x.shape[-1:]) * self.c_norm_weight[ks] + self.c_norm_bias[ks]
        x = nn.functional.gelu(torch.einsum("bkgd,kde->bkge", x, self.c_weight1[ks]) + self.c_bias1[ks])
        logits = torch.einsum("bkgd,kde->bkge", x, self.c_weight2[ks]) + self.c_bias2[ks]
        after = c0.transpose(1, 2).flatten(1)[:, index, None] + self.c_offsets[ks, None]
        capacity = self.layout.capacity.transpose(0, 1).flatten()[index, None]
        logits = logits.masked_fill((after < 0) | (after > capacity), MASKED)
        # 先 unbind 再切：直接逐档切大张量，反向时每档都要建一个整块大小的零张量再累加
        return [part[:, :self.c_sizes[k], :2 * self.c_tiers[k][1] + 1]
                for part, k in zip(logits.unbind(1), range(len(self.c_tiers))[ks])]

    def c_logits(self, h, c0, generator=None, sample=False):
        """全部 (列, 档) 的 logits（顺序同 c_tiers），各列都直接读 h、互不为条件。

        sample=True 时顺带抽样。返回 (logits 列表, 抽到的 Δ 列表或 None)。
        """
        h_columns = h.unsqueeze(1).expand(-1, len(C_TARGETS), -1, -1)
        logits = self.c_heads(h_columns, c0, slice(None))
        if not sample:
            return logits, None
        return logits, [draw(value, generator) - tier for value, (_, tier) in zip(logits, self.c_tiers)]

    def c_classes(self, c0, c1):
        """真实的 C 变化 -> 各档的类别编号；超出本档范围的归到最外一格。"""
        return [(c1 - c0)[:, self.c_groups(k), column].clamp(-tier, tier) + tier
                for k, (column, tier) in enumerate(self.c_tiers)]

    def c_apply(self, c0, values):
        """各档的 Δ（[B, 该档组数]）写回 [B, G, 列数]。"""
        result = c0.clone().to(values[0].dtype if values else c0.dtype)
        for k, ((column, _), delta) in enumerate(zip(self.c_tiers, values)):
            groups = self.c_groups(k)
            result[:, groups, column] = c0[:, groups, column].to(result.dtype) + delta
        return result

    def c_feasible(self, c1):
        """两列独立抽样可能 空闲 + 停机 > 总台数：把空闲截到 总 − 停机（停机更像外生事件，保留）。"""
        idle, down = C_TARGETS.index("idle_tools"), C_TARGETS.index("down_tools")
        total = self.layout.capacity[:, idle].to(c1.dtype)
        result = c1.clone()
        result[..., idle] = torch.minimum(c1[..., idle], total - c1[..., down])
        return result

    # ---------- 流量与阶段 ----------
    def step_hidden(self, h, steps0, steps_previous=None):
        """组隐向量 h [B,G,d] + 当前工步表 [B,S,K]（+ 上一帧工步表）-> 工步表示 [B,S,d]、投料表示 [B,P,d]。"""
        layout = self.layout
        own = steps0.float().log1p()
        padded = torch.cat([own, own.new_zeros(own.shape[0], 1, own.shape[-1])], 1)
        upstream = padded[:, layout.prev_step]                                   # 第一步的上一步 = 0
        parts = [own, upstream]
        if self.input_flows:
            # 上一段 6h 的过线流量：由最后两帧精确反推（和训练目标同一个函数）
            n_previous, n_now = steps_previous.float().sum(-1), steps0.float().sum(-1)
            out, release = layout.flows(n_previous, n_now)
            parts.append(torch.stack([layout.inflow(out, release), out], -1).log1p())
        z = h[:, layout.step_group] + self.step_embedding + self.step_proj(torch.cat(parts, -1))
        if self.step_decoder is not None:
            z = self.step_decoder(z, h)
        release = h.mean(1, keepdim=True) + self.release_embedding
        return z, release

    def flow_logits(self, z, release):
        """[B, S+P, 类别]：前 S 行是各工步"想走的数"，后 P 行是各产品的投料。"""
        return self.flow_head(torch.cat([z, release], 1)) + self.flow_bias

    def stage_logits(self, z, steps0, n1, inflow, out):
        """各工步下一帧 lot 的阶段分布 logits [B,S,K]；带"照抄上一帧阶段比例"项。"""
        n0 = steps0.sum(-1)
        condition = torch.stack([inflow, out, n0, n1], -1).float().log1p()
        logits = self.stage_head(z + self.stage_condition(condition))
        previous = steps0 / n0.clamp(min=1).unsqueeze(-1)
        return logits + self.persistence_weight * (previous + 1e-3).log()

    def forward(self, x_counts, x_features, targets):
        """Teacher forcing：条件都用 targets 里的真实值。返回各头的 logits。"""
        h = self.encode(x_counts, x_features)
        c, _ = self.c_logits(h, targets["c0"])
        c_class = self.c_classes(targets["c0"], targets["c1"])
        h = h + self.c_condition(targets["c1_share"])
        z, release = self.step_hidden(h, targets["steps0"], x_counts[:, -2])
        return {"c": c, "c_class": c_class, "flow": self.flow_logits(z, release),
                "stage": self.stage_logits(z, targets["steps0"], targets["n1"], targets["inflow"], targets["out"])}

    # ---------- 抽样 ----------
    def _sample_next(self, h, steps0, c0, generator=None, steps_previous=None):
        """从 h 抽一份下一帧：C -> 流量（截断）-> 工步 lot 数 -> 阶段 -> 整数工步表。"""
        layout = self.layout
        _, deltas = self.c_logits(h, c0, generator, sample=True)
        c1 = self.c_feasible(self.c_apply(c0, deltas))
        h = h + self.c_condition(c1 / layout.capacity)
        z, release_h = self.step_hidden(h, steps0, steps_previous)
        wanted = draw(self.flow_logits(z, release_h), generator).float()         # [B, S+P]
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
        steps0 = x_counts[:, -1].float()
        return self._sample_next(self.encode(x_counts, x_features), steps0,
                                 self.layout.equipment(x_features[:, -1]), generator, x_counts[:, -2])

    @torch.no_grad()
    def sample_many(self, x_counts, x_features, samples=8, generator=None):
        """同一历史抽 samples 份下一帧（主干只算一次）。返回 w1、q1 [N,B,G]，c1 [N,B,G,列数]。"""
        h = self.encode(x_counts, x_features)
        steps0, c0 = x_counts[:, -1].float(), self.layout.equipment(x_features[:, -1])
        drawn = [self._sample_next(h, steps0, c0, generator, x_counts[:, -2]) for _ in range(samples)]
        return {key: torch.stack([d[key] for d in drawn]) for key in ("w1", "q1", "c1")}

    @classmethod
    def from_checkpoint(cls, checkpoint, route_bias=None):
        """从 train.py 保存的 checkpoint 重建：先按保存的分档建 coder，再建模型。"""
        coder = TargetCoder(TokenLayout(checkpoint["schema"]))
        state = checkpoint["model_state"]
        coder.load_state_dict({key[len("coder."):]: value for key, value in state.items() if key.startswith("coder.")})
        if route_bias is None:
            route_bias = state.get("route_bias")
        config = {"use_mb": True, **checkpoint["model_config"]}                 # 加开关之前的 checkpoint 读了 M/B
        model = cls(checkpoint["schema"], coder, **config, route_bias=route_bias)
        model.load_state_dict(state)
        return model
