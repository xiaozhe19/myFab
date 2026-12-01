"""
时间Attention
时间按照RoPE编码

滑动窗口：每一帧只看自己和前 WINDOW−1 帧（因果）。不管窗口从哪里开始，第 t 帧看到的都是 t−7..t，
所以算过的帧不会因为后面来了新帧而改变 —— 推理时可以缓存 K、V（KV cache），每步只算新的一帧：

    forward(x)            完整序列（训练 / 评估）
    prefill(x)            同 forward，另返回最后 WINDOW−1 帧的 (K, V)
    step(x, cache, pos)   只算新的一帧（绝对帧号 pos），返回输出和更新后的缓存

缓存里的 K 按各自的绝对帧号做过 RoPE；RoPE 下 q·k 只取决于帧号之差，所以和完整计算一致。
"""
import torch
from torch import nn

WINDOW = 8          # 每帧看自己 + 前 7 帧


class TemporalSelfAttention(nn.Module):
    def __init__(self,d_model, rope_base = 10000.0, heads=1):
        super().__init__()

        if d_model <= 0 or d_model % 2 != 0:
            raise ValueError("d_model 必须是正偶数")

        if d_model % heads != 0 or (d_model // heads) % 2 != 0:
            raise ValueError(f"d_model {d_model} / heads {heads}: 每头的维度必须是正偶数（RoPE）")
        self.heads = heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model,d_model)
        self.v_proj = nn.Linear(d_model,d_model)


        head_dim = d_model // heads                  # RoPE 在每个头内部做
        inv_freq = rope_base ** (
            -torch.arange(0, head_dim, 2, dtype=torch.float32)
            / head_dim
        )

        self.register_buffer("inv_freq",inv_freq)

    def _split(self, x):
        """切头：[B,G,T,D] -> [B,G,H,T,D/H]。"""
        return x.unflatten(-1, (self.heads, -1)).transpose(-2, -3)

    def _apply_rope(self, x, start=0):
        # x: [B,G,H,T,D/H]；第 i 个位置的帧号是 start + i

        steps = x.shape[-2]
        position = torch.arange(
            start,
            start + steps,
            device=x.device,
            dtype=self.inv_freq.dtype,
        )

        angles = position[:, None] * self.inv_freq[None, :]
        cos = angles.cos().to(x.dtype)                    # [T, d/2]，自动广播到 B、G、H
        sin = angles.sin().to(x.dtype)

        even = x[...,0::2]
        odd = x[...,1::2]

        rotated_even = even * cos - odd *sin
        rotated_odd = even *sin + odd * cos

        return torch.stack(
            (rotated_even, rotated_odd),
            dim=-1,
        ).flatten(-2)

    def _attend(self, x):
        """x [B,T,G,D] -> 输出 [B,T,G,D]、attention 权重、旋转后的 k 和 v [B,G,H,T,D/H]。"""
        x = x.transpose(1,2)

        q = self._apply_rope(self._split(self.q_proj(x)))
        k = self._apply_rope(self._split(self.k_proj(x)))
        v = self._split(self.v_proj(x))

        scores = q @ k.transpose(-2,-1)
        scores = scores / (q.shape[-1]**0.5)

        # 第 i 行（query 帧）只看第 j 列：j ≤ i（不看未来）且 i − j < WINDOW（不看太老的帧）
        steps = x.shape[-2]
        frame = torch.arange(steps, device=x.device)
        offset = frame[:, None] - frame[None, :]                # i − j
        hidden_mask = (offset < 0) | (offset >= WINDOW)

        scores = scores.masked_fill(
            hidden_mask,
            float("-inf")
        )

        weights = torch.softmax(scores,dim=-1)
        output = (weights @ v).transpose(-2,-3).flatten(-2)        # 合头

        return output.transpose(1,2), weights, k, v

    def forward(self,x):
        output, weights, _, _ = self._attend(x)
        return output, weights

    def prefill(self, x):
        """完整序列 x [B,T,G,D]（帧号 0..T−1）-> 输出、缓存 (k, v)：最后 WINDOW−1 帧，各 [B,G,H,≤7,D/H]。"""
        output, _, k, v = self._attend(x)
        return output, (k[..., -(WINDOW - 1):, :], v[..., -(WINDOW - 1):, :])

    def step(self, x, cache, pos):
        """新的一帧 x [B,1,G,D]（帧号 pos），cache = 前面最多 WINDOW−1 帧的 (k, v) -> 输出 [B,1,G,D]、新缓存。"""
        x = x.transpose(1,2)
        q = self._apply_rope(self._split(self.q_proj(x)), start=pos)
        k = self._apply_rope(self._split(self.k_proj(x)), start=pos)
        v = self._split(self.v_proj(x))

        k_cache, v_cache = cache
        k = torch.cat([k_cache.to(k.dtype), k], dim=-2)            # [B,G,H,≤8,D/H]：缓存的帧 + 新帧
        v = torch.cat([v_cache.to(v.dtype), v], dim=-2)

        scores = q @ k.transpose(-2,-1) / (q.shape[-1]**0.5)     # 缓存里都是过去的帧，不需要 mask
        output = (torch.softmax(scores,dim=-1) @ v).transpose(-2,-3).flatten(-2)

        return output.transpose(1,2), (k[..., -(WINDOW - 1):, :], v[..., -(WINDOW - 1):, :])
