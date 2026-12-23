"""普通 transformer 基线：每帧 106 个组 token，时间 × 组铺平做联合 attention，没有任何路线结构。

    x = embed(每帧)                                  [B,T,G,d]
    × LAYERS 层 pre-LN 块：
        token (t, g) 看第 t−4..t 帧的全部组 token（因果滑动窗口 WINDOW=5，同帧全看）
        时间位置用 RoPE（按帧号，同帧各组同一个位置；和 Fabotron 的 T 层一样）；组身份已在 embed 的组 embedding 里
    H = 最后一层输出；Z = 工步 FFN（见 common.py）

对齐 Fabotron 1x1（d=128）：
  - 交互参数：4 层 × 198.3k + 工步 FFN 132.0k ≈ 925.1k（Fabotron 1x1：926.0k）
  - 看到的历史：4 层 × (5 − 1) + 1 = 17 帧（Fabotron 1x1：15 帧；训练窗口 16 帧）
  - 块的写法（pre-LN、GELU、FFN ×4、dropout、q/k/v/out 带偏置、手写 softmax、不用 SDPA）和现有时间层一样

缓存：每层存最后 WINDOW−1 帧全部组的 K（已按绝对帧号做 RoPE）、V，step 只算新的一帧。
"""

import torch
from torch import nn

from fabotron.baselines.common import BaselineBackbone

LAYERS = 4
WINDOW = 5          # 每帧看自己 + 前 4 帧（全部组）


class JointAttention(nn.Module):
    def __init__(self, d_model, heads=1, rope_base=10000.0):
        super().__init__()
        if d_model % heads or (d_model // heads) % 2:
            raise ValueError(f"d_model {d_model} / heads {heads}: 每头的维度必须是正偶数（RoPE）")
        self.heads = heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        head_dim = d_model // heads
        self.register_buffer("inv_freq", rope_base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))

    def _split(self, x):
        """[B,T,G,D] -> [B,H,T,G,D/H]。"""
        return x.unflatten(-1, (self.heads, -1)).permute(0, 3, 1, 2, 4)

    def _rope(self, x, start=0):
        """x [B,H,T,G,D/H]，第 i 帧的帧号 = start + i；同帧各组同一个位置。"""
        position = torch.arange(start, start + x.shape[2], device=x.device, dtype=self.inv_freq.dtype)
        angles = (position[:, None] * self.inv_freq[None, :])[:, None, :]          # [T,1,D/2H]
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    def _project(self, x, start):
        return (self._rope(self._split(self.q_proj(x)), start), self._rope(self._split(self.k_proj(x)), start),
                self._split(self.v_proj(x)))

    @staticmethod
    def _attend(q, keys, values, hidden=None):
        """q [B,H,T,G,d]，keys/values [B,H,T,W×G,d]，hidden [T,W×G]（True = 不看）-> [B,T,G,H×d]。"""
        scores = q @ keys.transpose(-2, -1) / (q.shape[-1] ** 0.5)                 # [B,H,T,G,W×G]
        if hidden is not None:
            scores = scores.masked_fill(hidden[:, None, :], float("-inf"))
        output = torch.softmax(scores, dim=-1) @ values                           # [B,H,T,G,d]
        return output.permute(0, 2, 3, 1, 4).flatten(-2)

    def forward(self, x):
        """完整序列 x [B,T,G,D]（帧号 0..T−1）-> 输出 [B,T,G,D]、缓存 (k, v)：最后 WINDOW−1 帧，各 [B,H,≤4,G,D/H]。"""
        frames, groups = x.shape[1], x.shape[2]
        q, k, v = self._project(x, 0)
        # 第 t 帧的窗口 = 第 t−4..t 帧：前面补 WINDOW−1 个 0 帧，再取 WINDOW 个错位切片
        pad = lambda t: torch.cat([t.new_zeros(*t.shape[:2], WINDOW - 1, *t.shape[3:]), t], 2)
        window = lambda t: torch.stack([t[:, :, i:i + frames] for i in range(WINDOW)], 3).flatten(3, 4)
        keys, values = window(pad(k)), window(pad(v))                             # [B,H,T,W×G,d]
        # 窗口第 i 格是第 t − (WINDOW−1) + i 帧；帧号 < 0 的是补位
        frame = torch.arange(frames, device=x.device)[:, None] - (WINDOW - 1) + torch.arange(WINDOW, device=x.device)
        hidden = (frame < 0).repeat_interleave(groups, dim=1)                       # [T, W×G]
        output = self._attend(q, keys, values, hidden)
        return output, (k[:, :, -(WINDOW - 1):], v[:, :, -(WINDOW - 1):])

    def step(self, x, cache, pos):
        """新的一帧 x [B,1,G,D]（帧号 pos），cache = 前面最多 WINDOW−1 帧的 (k, v) -> 输出 [B,1,G,D]、新缓存。"""
        q, k, v = self._project(x, pos)
        k_cache, v_cache = cache
        k = torch.cat([k_cache.to(k.dtype), k], 2)                                 # [B,H,≤5,G,d]
        v = torch.cat([v_cache.to(v.dtype), v], 2)
        output = self._attend(q, k.flatten(2, 3).unsqueeze(2), v.flatten(2, 3).unsqueeze(2))
        return output, (k[:, :, -(WINDOW - 1):], v[:, :, -(WINDOW - 1):])


class JointBlock(nn.Module):
    """pre-LN 块，写法同 TemporalTransformerBlock。"""

    def __init__(self, d_model, ff_mult=4, dropout=0.1, heads=1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = JointAttention(d_model, heads=heads)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * ff_mult), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_model * ff_mult, d_model))
        self.dropout2 = nn.Dropout(dropout)

    def _residual(self, x, attended):
        x = x + self.dropout1(self.out_proj(attended))
        return x + self.dropout2(self.ffn(self.norm2(x)))

    def forward(self, x):
        attended, cache = self.attention(self.norm1(x))
        return self._residual(x, attended), cache

    def step(self, x, cache, pos):
        attended, cache = self.attention.step(self.norm1(x), cache, pos)
        return self._residual(x, attended), cache


class PlainTransformerBackbone(BaselineBackbone):
    def __init__(self, layout, d_model, ff_mult=4, dropout=0.1, heads=1):
        super().__init__(layout, d_model, ff_mult=ff_mult, dropout=dropout)
        self.blocks = nn.ModuleList(JointBlock(d_model, ff_mult=ff_mult, dropout=dropout, heads=heads)
                                    for _ in range(LAYERS))
        self.build_step(d_model, ff_mult, dropout)

    @property
    def context_frames(self):
        return LAYERS * (WINDOW - 1) + 1

    def encode_prefill(self, x_counts, x_features):
        x, caches = self.embed(x_counts, x_features), []
        for block in self.blocks:
            x, cache = block(x)
            caches.append(cache)
        return x, {"layers": caches, "pos": x_counts.shape[1]}

    def encode(self, x_counts, x_features):
        return self.encode_prefill(x_counts, x_features)[0]

    def encode_step(self, counts, features, cache):
        x, pos, caches = self.embed(counts, features), cache["pos"], []
        for block, layer_cache in zip(self.blocks, cache["layers"]):
            x, layer_cache = block.step(x, layer_cache, pos)
            caches.append(layer_cache)
        return x, {"layers": caches, "pos": pos + 1}
