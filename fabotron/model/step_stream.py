"""工步流：把组向量落到每道工步上，再沿路线交流（主干的最后一段，每一帧都跑）。

    组向量 H[所属组] ─┐
    工步身份 Σ_k u_{s,k} ─┼─► z_s ─► Step 块 × M（看全部组 / 上游 / 同组 / FFN）─► Z
    本步现状 Σ_k log1p(n_{s,k}) × u_{s,k} ─┘

每层 = Step 块（同一帧内，工步沿路线 / 同组交流）→ 工步时间层（可选；每道工步看自己过去各帧，因果）。
和主干的 [S 组间 → T 时间] 对称：组看自己的历史在 T 里，工步看自己的历史在这里。

u_{s,k} 是"工步 s 的阶段 k"这个格子的向量，就是输入编码里的 ``cell_in``（共享，不另设工步 embedding）：
输入时 token = Σ log1p(格子个数) × 格子向量；这里同一组向量按工步取出来，表示"这道工步是谁、现在有什么"。

输入、输出都带帧维度 [B, T, ...]；Step 块按帧摊平各算各的，时间层沿 T 做因果 attention。
"""

import torch
from torch import nn

from fabotron.model.step_decoder_block import StepDecoderBlock
from fabotron.model.temporal_transformer_block import TemporalTransformerBlock


class StepStream(nn.Module):
    def __init__(self, layout, d_model, layers=1, ff_mult=4, dropout=0.1, temporal=False, heads=1):
        super().__init__()
        if layers < 1:
            raise ValueError("step layers must be positive")
        self.layout = layout
        self.blocks = nn.ModuleList(StepDecoderBlock(layout, d_model, ff_mult=ff_mult, dropout=dropout, heads=heads)
                                    for _ in range(layers))
        self.temporal = (nn.ModuleList(TemporalTransformerBlock(d_model, ff_mult=ff_mult, dropout=dropout, heads=heads)
                                       for _ in range(layers)) if temporal else None)
        # cell_in 按格子数分档存放（每档 [组数, 宽度, d]）。摊平拼接后，格子 (s, k) 的向量在第几行：
        steps, stages = layout.steps, layout.stages
        position = torch.full((steps * stages,), -1, dtype=torch.long)
        offset = 0
        for k, (size, width) in enumerate(layout.cell_buckets):
            flat = getattr(layout, f"bucket_index_{k}").reshape(-1)              # 每个位置是哪个格子（补位 = S×K）
            real = flat < steps * stages
            position[flat[real]] = offset + torch.arange(size * width)[real]
            offset += size * width
        if bool((position < 0).any()):
            raise ValueError("every (step, stage) cell must own a cell_in vector")
        self.register_buffer("cell_position", position.reshape(steps, stages), persistent=False)

    def cell_vectors(self, cell_in):
        """cell_in（ParameterList，各档 [组数, 宽度, d]）-> 每道工步各阶段的格子向量 [S, K, d]。"""
        weights = torch.cat([part.reshape(-1, part.shape[-1]) for part in cell_in], 0)
        return weights[self.cell_position]

    def _initial(self, h, steps, cell_in):
        """每帧的初始工步向量 [B, T, S, d] = H[所属组] + 工步身份 + 本步现状（逐帧，不跨帧）。"""
        u = self.cell_vectors(cell_in)                                           # [S, K, d]
        own = torch.einsum("btsk,skd->btsd", steps.float().log1p(), u)
        return h[:, :, self.layout.step_group] + u.sum(1) + own

    def forward(self, h, steps, cell_in, cache=False):
        """h [B, T, G, d]（每帧的组向量），steps [B, T, S, K]（每帧的工步表）-> Z [B, T, S, d]。

        cache=True 时另返回各层工步时间层的缓存（最后 WINDOW−1 帧的 K、V），给 prefill 用。
        """
        frames = h.shape[:2]
        z = self._initial(h, steps, cell_in).flatten(0, 1)
        h = h.flatten(0, 1)
        caches = []
        for k, block in enumerate(self.blocks):
            z = block(z, h)
            if self.temporal is not None:
                if cache:
                    z, layer_cache = self.temporal[k].prefill(z.unflatten(0, frames))
                    caches.append(layer_cache)
                else:
                    z, _ = self.temporal[k](z.unflatten(0, frames))
                z = z.flatten(0, 1)
        z = z.unflatten(0, frames)
        return (z, caches) if cache else z

    def step(self, h, steps, cell_in, caches, pos):
        """新的一帧：h [B, 1, G, d]、steps [B, 1, S, K]（帧号 pos）-> Z [B, 1, S, d]、更新后的缓存。

        Step 块只在本帧内交流（不用缓存）；工步时间层用缓存看前 WINDOW−1 帧。
        """
        z = self._initial(h, steps, cell_in)[:, 0]                               # [B, S, d]
        h = h[:, 0]
        new_caches = []
        for k, block in enumerate(self.blocks):
            z = block(z, h)
            if self.temporal is not None:
                z, layer_cache = self.temporal[k].step(z.unsqueeze(1), caches[k], pos)
                z = z[:, 0]
                new_caches.append(layer_cache)
        return z.unsqueeze(1), new_caches

    def upstream_weights(self):
        """各层的上游距离权重 [层数, UPSTREAM]。"""
        return torch.stack([block.upstream_weights() for block in self.blocks])
