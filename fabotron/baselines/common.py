"""两个基线共用的部分：和 Fabotron 一样的输入编码、一样的 Z 底座，外加每工步一个 FFN。

对照的原则：输入、头、loss、抽样、训练设置都和 Fabotron 一模一样，只换"交互"那一段。

    输入编码  embed = Σ log1p(格子个数) × 格子向量 + Linear(动态特征) + 组 embedding
              （直接借 FabotronBackbone.embed；参数按同样顺序创建，同一 seed 下初始值也一样）
    组交互    子类自己实现 ``encode``：[B,T,G,d] -> [B,T,G,d]（MLP / 普通 transformer）
    Z 底座    H[所属组] + Σ_k u_{s,k} + Σ_k log1p(n_{s,k}) u_{s,k}（同 StepStream._initial，u 就是 cell_in）
    工步 FFN  Z = 底座 + FFN(LN(底座))：每道工步各算各的，工步之间不交流（没有上游 / 同组 attention）
"""

import torch
from torch import nn

from fabotron.model.backbone import FabotronBackbone
from fabotron.model.step_stream import StepStream


class StepFFN(nn.Module):
    """Z = 底座 + Dropout(FFN(LN(底座)))；底座的算法和 StepStream 完全一样（借它的两个方法）。"""

    cell_vectors = StepStream.cell_vectors
    _initial = StepStream._initial

    def __init__(self, layout, d_model, ff_mult=4, dropout=0.1):
        super().__init__()
        self.layout = layout
        # 格子 (s, k) 的向量在摊平后的 cell_in 里是第几行（同 StepStream.__init__）
        steps, stages = layout.steps, layout.stages
        position = torch.full((steps * stages,), -1, dtype=torch.long)
        offset = 0
        for k, (size, width) in enumerate(layout.cell_buckets):
            flat = getattr(layout, f"bucket_index_{k}").reshape(-1)
            real = flat < steps * stages
            position[flat[real]] = offset + torch.arange(size * width)[real]
            offset += size * width
        if bool((position < 0).any()):
            raise ValueError("every (step, stage) cell must own a cell_in vector")
        self.register_buffer("cell_position", position.reshape(steps, stages), persistent=False)
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * ff_mult), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_model * ff_mult, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, steps, cell_in):
        """h [B,T,G,d]、steps [B,T,S,K] -> Z [B,T,S,d]。"""
        z = self._initial(h, steps, cell_in)
        return z + self.dropout(self.ffn(self.norm(z)))


class BaselineBackbone(nn.Module):
    """接口和 FabotronBackbone 一样：forward / prefill / step / context_frames / upstream_weights。"""

    embed = FabotronBackbone.embed

    def __init__(self, layout, d_model, ff_mult=4, dropout=0.1):
        super().__init__()
        self.layout = layout
        self.amp = False
        # 和 FabotronBackbone 同样的顺序创建：cell_in -> feature_proj -> group_embedding
        self.cell_in = nn.ParameterList(nn.Parameter(torch.randn(size, width, d_model) * 0.02)
                                        for size, width in layout.cell_buckets)
        self.feature_proj = nn.Linear(len(layout.dynamic_columns), d_model)
        self.group_embedding = nn.Parameter(torch.zeros(layout.groups, d_model))

    def build_step(self, d_model, ff_mult, dropout):
        """子类在组交互层之后调用：参数创建顺序 = 输入编码 -> 组交互 -> 工步 FFN（同 Fabotron）。"""
        self.step_ffn = StepFFN(self.layout, d_model, ff_mult=ff_mult, dropout=dropout)

    # ---- 子类实现 ----
    def encode(self, x_counts, x_features):
        raise NotImplementedError

    def encode_prefill(self, x_counts, x_features):
        """-> (H [B,T,G,d]，缓存)"""
        raise NotImplementedError

    def encode_step(self, counts, features, cache):
        """counts [B,1,S,K]、features [B,1,G,F] -> (H [B,1,G,d]，新缓存)"""
        raise NotImplementedError

    # ---- 共用 ----
    def forward(self, x_counts, x_features, all_frames=False):
        """-> (H [N,G,d], Z [N,S,d])。all_frames=False 只取最后一帧（N = B），否则每帧（N = B×T）。

        工步部分只在本帧内算（没有工步时间层），所以只要最后一帧时先取最后一帧再算 Z。
        """
        with torch.autocast(x_counts.device.type, dtype=torch.bfloat16, enabled=self.amp):
            h = self.encode(x_counts, x_features)
            steps = x_counts.float()
            if not all_frames:
                h, steps = h[:, -1:], steps[:, -1:]
            z = self.step_ffn(h, steps, self.cell_in)
        return h.float().flatten(0, 1), z.float().flatten(0, 1)

    def prefill(self, x_counts, x_features):
        """真实历史 [B,P,S,K]、[B,P,G,F] -> 最后一帧的 (H [B,G,d], Z [B,S,d]) 和缓存。"""
        with torch.autocast(x_counts.device.type, dtype=torch.bfloat16, enabled=self.amp):
            h, cache = self.encode_prefill(x_counts, x_features)
            h = h[:, -1:]
            z = self.step_ffn(h, x_counts[:, -1:].float(), self.cell_in)
        return h[:, 0].float(), z[:, 0].float(), cache

    def step(self, counts, features, cache):
        """新的一帧 counts [B,S,K]、features [B,G,F] -> 这一帧的 (H, Z) 和新缓存（不改动传入的缓存）。"""
        counts, features = counts.unsqueeze(1), features.unsqueeze(1)
        with torch.autocast(counts.device.type, dtype=torch.bfloat16, enabled=self.amp):
            h, cache = self.encode_step(counts, features, cache)
            z = self.step_ffn(h, counts.float(), self.cell_in)
        return h[:, 0].float(), z[:, 0].float(), cache

    def upstream_weights(self):
        """没有上游权重：返回 [1,1] 的 0（train.py 的 L1 项为 0，history 里照常记录）。"""
        return self.group_embedding.new_zeros(1, 1)
