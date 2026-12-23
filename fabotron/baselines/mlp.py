"""MLP 基线：每个组只看自己的历史，组和组之间、工步和工步之间都不交流。

    e_t = embed(第 t 帧)                                       [B,T,G,d]
    x_t = [e_{t−14}, …, e_t] 拼起来（不够 15 帧的在前面补 0）      [B,T,G,15d]
    H_t = e_t + Dropout(Linear(Dropout(GELU(Linear(LN(x_t))))))   所有组共用一个 MLP

看到的历史 = 15 帧，和 Fabotron 1x1 的 context_frames 一样。
隐层宽度 HIDDEN 让"组交互 + 工步 FFN"的参数和 Fabotron 1x1 的交互部分（S + T + 工步流 ≈ 926k，d=128）对齐。
"""

import torch
from torch import nn

from fabotron.baselines.common import BaselineBackbone

HISTORY = 15           # 和 Fabotron 1x1 的 context_frames 一样
HIDDEN = 386           # d=128 时组 MLP ≈ 794.8k + 工步 FFN ≈ 132.0k ≈ 926.9k（Fabotron 1x1：926.0k）


class MLPBackbone(BaselineBackbone):
    def __init__(self, layout, d_model, ff_mult=4, dropout=0.1, heads=1):
        super().__init__(layout, d_model, ff_mult=ff_mult, dropout=dropout)
        width = HISTORY * d_model
        self.norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, HIDDEN), nn.GELU(), nn.Dropout(dropout), nn.Linear(HIDDEN, d_model))
        self.dropout = nn.Dropout(dropout)
        self.build_step(d_model, ff_mult, dropout)

    @property
    def context_frames(self):
        return HISTORY

    def _read(self, padded):
        """padded [B, T+HISTORY−1, G, d]（前面补过 0）-> 每帧的 H [B,T,G,d]。"""
        frames = padded.shape[1] - (HISTORY - 1)
        window = torch.stack([padded[:, i:i + frames] for i in range(HISTORY)], 3)    # [B,T,G,HISTORY,d]，旧 -> 新
        update = self.mlp(self.norm(window.flatten(-2)))
        return padded[:, HISTORY - 1:] + self.dropout(update)

    def _pad(self, e):
        return torch.cat([e.new_zeros(e.shape[0], HISTORY - 1, *e.shape[2:]), e], 1)

    def encode(self, x_counts, x_features):
        return self._read(self._pad(self.embed(x_counts, x_features)))

    def encode_prefill(self, x_counts, x_features):
        """缓存 = 最后 HISTORY−1 帧的 embed（不够的是补的 0），和完整序列从第 0 帧开始一致。"""
        padded = self._pad(self.embed(x_counts, x_features))
        return self._read(padded), padded[:, -(HISTORY - 1):]

    def encode_step(self, counts, features, cache):
        e = self.embed(counts, features)
        padded = torch.cat([cache.to(e.dtype), e], 1)
        return self._read(padded), padded[:, 1:]
