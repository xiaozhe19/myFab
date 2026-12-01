"""工步块：在最后一帧上让工步之间交流（多头 attention，pre-LN + 残差，和 S / T 块同一写法）。

    z（每道工步）─► ① 看全部组：交叉 attention，query = 工步，key/value = 组的 h   （全局视野）
               ─► ② 看上游：本步 + 路线上游 UPSTREAM 跳（有向，只从上游指向下游）（马上会进来多少 lot）
                    每个距离一个可学的权重 w∈(0,1)（全部工步共享），log w 加到 attention 分数上，
                    相当于把该距离的 attention 权重乘 w 再归一化；训练、评估一样，不做硬截断
               ─► ③ 看同组：同一设备组的工步之间双向 attention                    （抢同一批设备）
               ─► FFN

同组 attention 按组的工步数分档补齐（每组 1~78 道，全补到 78 时 80% 是补位），每档单独算。
"""

import torch
from torch import nn

UPSTREAM = 7                       # 上游跳数（11-20 训练学到第 8 跳起权重 ≤0.005，原为 12）
STEP_BUCKETS = (2, 9, 36)          # 每组工步数的分档上界（最后一档到最大工步数）


class _Attention(nn.Module):
    """多头 attention：q 来自 x，k/v 来自 memory。"""

    def __init__(self, d_model, heads=1):
        super().__init__()
        if d_model % heads:
            raise ValueError(f"d_model {d_model} must be divisible by heads {heads}")
        self.heads = heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _split(self, x):
        """切头：[..., N, D] -> [..., H, N, D/H]。"""
        return x.unflatten(-1, (self.heads, -1)).transpose(-2, -3)

    def forward(self, x, memory, mask=None, log_weight=None):
        """x [..., Q, d]，memory [..., K, d]，mask [..., Q, K] 或可广播（True = 不看，各头相同）。"""
        q, k, v = (self._split(part) for part in (self.q_proj(x), self.k_proj(memory), self.v_proj(memory)))
        scores = q @ k.transpose(-2, -1) / (q.shape[-1] ** 0.5)
        if log_weight is not None:
            scores = scores + (log_weight if log_weight.dim() < 2 else log_weight.unsqueeze(-3))
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(-3), float("-inf"))
        output = torch.softmax(scores, dim=-1) @ v
        return self.out_proj(output.transpose(-2, -3).flatten(-2))

    def indexed(self, x, index, mask, log_weight):
        """每个工步先投影一次，再按上游索引取 K/V，避免对重复邻居重复投影。"""
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        zero = k.new_zeros(k.shape[0], 1, k.shape[-1])
        q = q.unflatten(-1, (self.heads, -1))                                    # [B,S,H,d]
        k = torch.cat([k, zero], 1)[:, index].unflatten(-1, (self.heads, -1))    # [B,S,1+U,H,d]
        v = torch.cat([v, zero], 1)[:, index].unflatten(-1, (self.heads, -1))
        scores = (q.unsqueeze(2) * k).sum(-1) / (q.shape[-1] ** 0.5)             # [B,S,1+U,H]
        scores = (scores + log_weight[:, None]).masked_fill(mask.unsqueeze(-1), float("-inf"))
        output = (torch.softmax(scores, dim=2).unsqueeze(-1) * v).sum(2)         # 沿上游加权 -> [B,S,H,d]
        return self.out_proj(output.flatten(-2))

    def grouped(self, x, indices):
        """对真实工步只投影一次，再分档收集；补位只参与 mask。"""
        q, k, v = (layer(x) for layer in (self.q_proj, self.k_proj, self.v_proj))
        zero = x.new_zeros(x.shape[0], 1, x.shape[-1])
        q, k, v = (torch.cat([part, zero], 1) for part in (q, k, v))
        result = []
        for index in indices:
            query, key, value = (self._split(part[:, index]) for part in (q, k, v))   # [B,组数,H,宽度,d]
            scores = query @ key.transpose(-2, -1) / (query.shape[-1] ** 0.5)
            scores = scores.masked_fill((index == x.shape[1])[None, :, None, None, :], float("-inf"))
            output = (torch.softmax(scores, -1) @ value).transpose(-2, -3).flatten(-2)
            result.append(self.out_proj(output).reshape(x.shape[0], -1, x.shape[-1]))
        return result


class StepDecoderBlock(nn.Module):
    def __init__(self, layout, d_model, ff_mult=4, dropout=0.1, heads=1):
        super().__init__()
        # sigmoid(2) ≈ 0.88，初始时保留上游信息；自身始终保持权重 1。
        self.upstream_weight_logits = nn.Parameter(torch.full((UPSTREAM,), 2.0))
        steps = layout.steps
        # ② 上游：第 0 列是自己，后面依次是上一步、上上步……；越过产品起点的指向补位行（steps）
        hops = [torch.arange(steps)]
        for _ in range(UPSTREAM):
            previous = hops[-1]
            padded = torch.cat([layout.prev_step, torch.tensor([steps])])
            hops.append(padded[previous])
        upstream = torch.stack(hops, 1)                                          # [S, 1 + UPSTREAM]
        self.register_buffer("upstream", upstream, persistent=False)
        self.register_buffer("upstream_mask", upstream == steps, persistent=False)
        # ③ 同组：按工步数分档，每档 [本档组数, 本档宽度] 的工步下标，补位 = steps
        members = [[] for _ in range(layout.groups)]
        for s, g in enumerate(layout.step_group.tolist()):
            members[g].append(s)
        sizes = [len(m) for m in members]
        self.buckets, slot, lower, offset = [], torch.zeros(steps, dtype=torch.long), 0, 0
        for upper in [*STEP_BUCKETS, max(sizes)]:
            groups = [g for g, n in enumerate(sizes) if lower < n <= upper]
            lower = upper
            if not groups:
                continue
            width = max(sizes[g] for g in groups)
            index = torch.full((len(groups), width), steps, dtype=torch.long)
            for row, g in enumerate(groups):
                index[row, :sizes[g]] = torch.tensor(members[g])
                slot[members[g]] = offset + row * width + torch.arange(sizes[g])
            k = len(self.buckets)
            self.register_buffer(f"group_index_{k}", index, persistent=False)
            self.buckets.append(index.shape)
            offset += index.numel()
        self.register_buffer("group_slot", slot, persistent=False)               # 工步 -> 摊平后各档里的位置

        self.norm_cross, self.norm_memory = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.cross = _Attention(d_model, heads)
        self.norm_up = nn.LayerNorm(d_model)
        self.up = _Attention(d_model, heads)
        self.norm_group = nn.LayerNorm(d_model)
        self.group = _Attention(d_model, heads)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * ff_mult), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_model * ff_mult, d_model))
        self.dropout = nn.Dropout(dropout)

    def group_index(self, k):
        return getattr(self, f"group_index_{k}")

    def upstream_weights(self):
        """共享的上游距离权重 [UPSTREAM]；自身不在此向量中（权重恒为 1）。"""
        return self.upstream_weight_logits.sigmoid()

    def forward(self, z, h):
        """z [B,S,d]（工步），h [B,G,d]（组）-> [B,S,d]。"""
        batch, _, d = z.shape
        # ① 看全部组
        z = z + self.dropout(self.cross(self.norm_cross(z), self.norm_memory(h)))
        # ② 看上游（含自己）：[B,S,1+UPSTREAM,d]
        x = self.norm_up(z)
        weight = self.upstream_weights()
        log_weight = torch.cat([weight.new_ones(1), weight]).clamp_min(1e-8).log()
        update = self.up.indexed(x, self.upstream, self.upstream_mask[None, :, :], log_weight)
        z = z + self.dropout(update)
        # ③ 看同组：每档 [B, 组数, 宽度, d]，补位不看；再按 group_slot 取回每道工步
        x = self.norm_group(z)
        parts = self.group.grouped(x, [self.group_index(k) for k in range(len(self.buckets))])
        update = torch.cat(parts, 1)[:, self.group_slot]
        z = z + self.dropout(update)
        return z + self.dropout(self.ffn(self.norm_ffn(z)))
