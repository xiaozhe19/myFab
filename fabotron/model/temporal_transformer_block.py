from torch import nn

from fabotron.model.temporal_attention import TemporalSelfAttention


class TemporalTransformerBlock(nn.Module):
    """pre-LN 时间层。attention 之外（LayerNorm、FFN）都是逐帧算的，所以 KV cache 只需要缓存 attention 的 K、V。"""

    def __init__(
        self,
        d_model,
        ff_mult=4,
        dropout=0.1,
        rope_base=10000.0,
        heads=1,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.attention = TemporalSelfAttention(
            d_model,
            rope_base=rope_base,
            heads=heads,
        )
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)

        ff_dim = d_model * ff_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
        )
        self.dropout2 = nn.Dropout(dropout)

    def _residual(self, x, attended):
        attended = self.out_proj(attended)
        x = x + self.dropout1(attended)

        transformed = self.ffn(self.norm2(x))
        return x + self.dropout2(transformed)

    def forward(self, x):
        attended, weights = self.attention(self.norm1(x))
        return self._residual(x, attended), weights

    def prefill(self, x):
        """完整序列 -> 输出、本层缓存（见 TemporalSelfAttention.prefill）。"""
        attended, cache = self.attention.prefill(self.norm1(x))
        return self._residual(x, attended), cache

    def step(self, x, cache, pos):
        """新的一帧 x [B,1,N,d]（帧号 pos）-> 输出、本层新缓存。"""
        attended, cache = self.attention.step(self.norm1(x), cache, pos)
        return self._residual(x, attended), cache
