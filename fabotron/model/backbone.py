"""Fabotron 主干：Token v3 -> 每帧每组隐向量 H、每帧每道工步隐向量 Z（所有推理都在这里，每一帧都算）。

    格子个数 ─► Σ log1p(个数) × 格子向量 ─┐
    空闲/停机/策略 ─► Linear ──────────────┼─► + 组 embedding ─► [S 组间 → T 时间(因果)] × N ─► H（每帧每组）
                                                                                              │
    工步流（step_stream.py）：z_s = H[所属组] + 格子向量 ─► Step 块 × M ─► Z（每帧每道工步）  ◄┘

时间 attention 是因果滑动窗口：每层第 t 帧只看 t−7..t（temporal_attention.WINDOW = 8），所以每一帧都可以预测下一帧。
两层时间 attention 叠起来（组 T 层 + 工步时间层），最新帧间接看到 2×7+1 = 15 帧（``context_frames``）。

推理（KV cache）：S 层、Step 块只在本帧内算；只有时间层跨帧，缓存它们最近 7 帧的 K、V 即可：

    h, z, cache = backbone.prefill(真实历史)          # 至少 context_frames − 1 帧才与长序列完全一致
    h, z, cache = backbone.step(新一帧, cache)         # 每步只算 1 帧
"""

import torch
from torch import nn

from fabotron.model.spatial_transformer_block import SpatialTransformerBlock
from fabotron.model.step_stream import StepStream
from fabotron.model.temporal_attention import WINDOW
from fabotron.model.temporal_transformer_block import TemporalTransformerBlock


class FabotronBackbone(nn.Module):
    def __init__(self, layout, d_model=64, ff_mult=4, dropout=0.1, group_layers=1, step_layers=1,
                 step_temporal=False, route_bias=None):
        super().__init__()
        if group_layers < 1:
            raise ValueError("group layers must be positive")
        self.layout = layout
        self.amp = False                     # 主干用 bf16 autocast（不进 state_dict；train.py 在 GPU 上打开）

        # ---- 输入编码 ----
        # 每个格子一个向量，按格子数分档存放：每档 [本档组数, 本档宽度, d]（见 TokenLayout.cell_buckets），
        # 直接作参数用、不按下标取，反向传播快（补位格的个数恒为 0，梯度恒为 0）。工步流也用这组向量。
        self.cell_in = nn.ParameterList(nn.Parameter(torch.randn(size, width, d_model) * 0.02)
                                        for size, width in layout.cell_buckets)
        self.feature_proj = nn.Linear(len(layout.dynamic_columns), d_model)    # 空闲、停机比例 + 策略
        self.group_embedding = nn.Parameter(torch.zeros(layout.groups, d_model))

        # ---- [S → T] × N ----
        self.spatial = nn.ModuleList(SpatialTransformerBlock(d_model, ff_mult=ff_mult, dropout=dropout)
                                     for _ in range(group_layers))
        self.temporal = nn.ModuleList(TemporalTransformerBlock(d_model, ff_mult=ff_mult, dropout=dropout)
                                      for _ in range(group_layers))
        self.register_buffer("route_bias", None if route_bias is None else route_bias.detach().clone())
        # step_temporal：每层 Step 块后加工步时间层（每道工步看自己的历史）
        self.step_stream = StepStream(layout, d_model, layers=step_layers, ff_mult=ff_mult, dropout=dropout,
                                      temporal=step_temporal)

    @property
    def context_frames(self):
        """最新帧间接看到的帧数 = 串联的时间层数 × (WINDOW − 1) + 1（组 T 层 N 个 + 工步时间层 M 个）。"""
        layers = len(self.temporal) + (0 if self.step_stream.temporal is None else len(self.step_stream.temporal))
        return layers * (WINDOW - 1) + 1

    def embed(self, x_counts, x_features):
        """组向量 = Σ log1p(格子个数) × 格子向量 + Linear(动态特征) + 组 embedding（逐帧，不跨帧）-> [B,T,G,d]。"""
        layout = self.layout
        cells, dynamic = layout.group_tokens(x_counts, x_features)
        parts = [torch.einsum("btgc,gcd->btgd", count.log1p(), weight) for count, weight in zip(cells, self.cell_in)]
        return self.feature_proj(dynamic) + layout.unbucket(parts, 2) + self.group_embedding

    def encode(self, x_counts, x_features):
        """x_counts [B,T,S,K]、x_features [B,T,G,F] -> 每帧每组隐向量 H [B,T,G,d]。

        组向量（``embed``）再过 N 层 [组间 attention → 时间 attention（因果滑动窗口）]。
        """
        hidden = self.embed(x_counts, x_features)
        for spatial, temporal in zip(self.spatial, self.temporal):
            hidden, _ = spatial(hidden, route_bias=self.route_bias)
            hidden, _ = temporal(hidden)
        return hidden

    def forward(self, x_counts, x_features, all_frames=False):
        """-> (H [N,G,d], Z [N,S,d])。all_frames=False 只取最后一帧（N = B），否则每帧（N = B×T）。

        有工步时间层时，工步流要先跑完全部帧（最后一帧要看前面各帧），再取最后一帧；没有时直接只跑最后一帧。

        self.amp = True 时在 bf16 autocast 下算（GPU 上快约 20%），输出转回 fp32：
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

    # ---------- 推理：KV cache ----------
    def prefill(self, x_counts, x_features):
        """真实历史 [B,P,S,K]、[B,P,G,F] -> 最后一帧的 (H [B,G,d], Z [B,S,d]) 和缓存。

        就是完整 forward（帧号 0..P−1），顺手收下每个时间层最后 WINDOW−1 帧的 K、V。
        P ≥ context_frames − 1 时，之后每步的结果与"从很早开始的长序列"完全一致；更短时等价于从第 0 帧开始的序列。
        """
        with torch.autocast(x_counts.device.type, dtype=torch.bfloat16, enabled=self.amp):
            hidden = self.embed(x_counts, x_features)
            group = []
            for spatial, temporal in zip(self.spatial, self.temporal):
                hidden, _ = spatial(hidden, route_bias=self.route_bias)
                hidden, layer_cache = temporal.prefill(hidden)
                group.append(layer_cache)
            z, step = self.step_stream(hidden, x_counts.float(), self.cell_in, cache=True)
        cache = {"group": group, "step": step, "pos": x_counts.shape[1]}
        return hidden[:, -1].float(), z[:, -1].float(), cache

    def step(self, counts, features, cache):
        """新的一帧 counts [B,S,K]、features [B,G,F] -> 这一帧的 (H [B,G,d], Z [B,S,d]) 和新缓存（不改动传入的缓存）。"""
        pos = cache["pos"]
        counts, features = counts.unsqueeze(1), features.unsqueeze(1)
        with torch.autocast(counts.device.type, dtype=torch.bfloat16, enabled=self.amp):
            hidden = self.embed(counts, features)
            group = []
            for spatial, temporal, layer_cache in zip(self.spatial, self.temporal, cache["group"]):
                hidden, _ = spatial(hidden, route_bias=self.route_bias)
                hidden, layer_cache = temporal.step(hidden, layer_cache, pos)
                group.append(layer_cache)
            z, step = self.step_stream.step(hidden, counts.float(), self.cell_in, cache["step"], pos)
        return hidden[:, 0].float(), z[:, 0].float(), {"group": group, "step": step, "pos": pos + 1}

    def upstream_weights(self):
        return self.step_stream.upstream_weights()
