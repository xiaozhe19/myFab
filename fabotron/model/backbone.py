"""Fabotron 主干：Token v3 -> 每帧每组隐向量 H、每帧每道工步隐向量 Z（所有推理都在这里，每一帧都算）。

    格子个数 ─► Σ log1p(个数) × 格子向量 ─┐
    空闲/停机/策略 ─► Linear ──────────────┼─► + 组 embedding ─► [S 组间 → T 时间(因果)] × N ─► H（每帧每组）
                                                                                              │
    工步流（step_stream.py）：z_s = H[所属组] + 格子向量 ─► Step 块 × M ─► Z（每帧每道工步）  ◄┘

时间 attention 有因果 mask，第 t 帧的输出只看第 0..t 帧，所以每一帧都可以预测下一帧。
"""

import torch
from torch import nn

from fabotron.model.spatial_transformer_block import SpatialTransformerBlock
from fabotron.model.step_stream import StepStream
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

    def upstream_weights(self):
        return self.step_stream.upstream_weights()
