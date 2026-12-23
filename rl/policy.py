"""actor 和 critic。输入都是 Fabotron 主干的输出 h [N, 106, 128]。

actor 对每个组给一个分布，一次决策 = 从中抽 106 个组的 (gate, weights)：
    gate    ~ Bernoulli(p)          1 = 换规则
    weights ~ Dirichlet(α)，6 维     gate = 0 时没有作用，也不计入 log 概率
各组条件独立，所以 log 概率逐组给出 [N, 106]。
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Bernoulli, Dirichlet

RULES = 6
INITIAL_GATE = 0.2  # 初始每组换规则的概率：平均约 21 个组。太小时每个组换规则的样本太少，学不出好坏


class Actor(nn.Module):
    def __init__(self, groups: int = 106, width: int = 128) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.group = nn.Parameter(torch.zeros(groups, width))  # 组 embedding，区分各组
        # 组间 attention：一个组的决定可以参考其他组现在的状态
        self.mix = nn.TransformerEncoderLayer(width, nhead=4, dim_feedforward=2 * width, dropout=0.0,
                                              activation="gelu", batch_first=True, norm_first=True)
        self.head = nn.Linear(width, 1 + RULES, bias=False)
        nn.init.zeros_(self.head.weight)  # 开始时与状态无关，只由下面的逐组偏置决定
        self.bias = nn.Parameter(torch.zeros(groups, 1 + RULES))
        self._set_start(torch.full((groups,), INITIAL_GATE), torch.full((groups, RULES), 1 + math.log(2)))

    @torch.no_grad()
    def _set_start(self, gate: torch.Tensor, alpha: torch.Tensor) -> None:
        self.bias[:, 0] = torch.logit(gate)
        self.bias[:, 1:] = (alpha - 1).log()

    def start_from(self, table: dict[str, dict[str, float]], group_ids, rules) -> None:
        """把初始策略设在一张固定表附近：表里的组 p = 0.9、权重集中在表的值附近，其余组 p = 0.05、权重均匀。"""

        gate = torch.full((len(group_ids),), 0.05)
        alpha = torch.full((len(group_ids), RULES), 1 + math.log(2))
        for group, by_rule in table.items():
            g = group_ids.index(group)
            weights = torch.tensor([float(by_rule.get(rule, 0)) for rule in rules])
            gate[g] = 0.9
            alpha[g] = (70 * weights / weights.sum()).clamp(min=1.02)  # 总和约 70：主要规则的权重上下波动约 0.03
        self._set_start(gate, alpha)

    def outputs(self, h: torch.Tensor) -> torch.Tensor:
        """每组 7 个数：gate 的 logit + 6 个 α 的参数。"""

        return self.head(self.mix(self.norm(h) + self.group)) + self.bias

    def forward(self, h: torch.Tensor) -> tuple[Bernoulli, Dirichlet]:
        out = self.outputs(h)
        alpha = 1 + out[..., 1:].clamp(max=6).exp()  # α ≥ 1，密度在边界不会趋于无穷
        return Bernoulli(logits=out[..., 0]), Dirichlet(alpha)

    def weights_count(self, gate: torch.Tensor) -> torch.Tensor:
        """哪些组的 weights 真正起作用（1 / 0）；不起作用的不计入 log 概率。"""

        return gate

    def env_action(self, gate: torch.Tensor, weights: torch.Tensor):
        """网络的动作 -> 环境的 (gate [N,106], weights [N,106,6])。这里两者相同，见 residual.py。"""

        return gate, weights

    def log_prob(self, dists, gate: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """这份动作的逐组 log 概率 [N, 组]。"""

        switch, mixture = dists
        return switch.log_prob(gate) + self.weights_count(gate) * mixture.log_prob(weights)

    @torch.no_grad()
    def act(self, h: torch.Tensor):
        """抽一份动作 -> (gate, weights, 逐组 log 概率)。"""

        dists = self(h)
        gate = dists[0].sample()
        weights = dists[1].sample().clamp(min=1e-6)  # 恰好为 0 时 log 会是负无穷
        weights = weights / weights.sum(-1, keepdim=True)
        return gate, weights, self.log_prob(dists, gate, weights)

    def sampled(self, h: torch.Tensor):
        """评估用：抽样动作，已转成环境的格式。"""

        return self.env_action(*self.act(h)[:2])

    @torch.no_grad()
    def best(self, h: torch.Tensor):
        """评估用：确定性动作，gate 的 p > 0.5 才为 1，权重取分布的均值，已转成环境的格式。"""

        switch, mixture = self(h)
        return self.env_action((switch.probs > 0.5).float(), mixture.mean)


class Critic(nn.Module):
    """V(s)：从这个状态起，之后折扣奖励之和的估计。不与 actor 共享参数。"""

    def __init__(self, groups: int = 106, width: int = 128) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.group = nn.Parameter(torch.zeros(groups, width))
        self.each = nn.Sequential(nn.Linear(width, width), nn.GELU())
        self.value = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.value(self.each(self.norm(h) + self.group).mean(-2)).squeeze(-1)
