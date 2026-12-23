"""以表 B 为默认、只控制 14 个关键组的 actor：学"什么状态下、哪个组该偏离 B"。

每个受控组一个 gate：0 = 照默认，1 = 偏离。
    表 B 的 8 个组：默认用 B 的规则，偏离 = 换回 FIFO_SA（没有权重可选）
    另外 6 个组  ：默认用 FIFO_SA，偏离 = 用网络给出的 6 维权重
其余 92 个组始终 FIFO_SA。所有 gate 都是 0 时正好等于表 B。
"""

from __future__ import annotations

import torch

from rl.policy import Actor

# 不在表 B 里、FIFO_SA 下排队最长的组。Implant 的 3 个组排队也长，但只适合 FIFO_SA / SETUP，不放进来。
EXTRA_GROUPS = ("Litho_FE_92", "Litho_BE_110", "Diffusion_FE_101", "TF_Met_FE_61", "DefMet_FE_10", "Dielectric_FE_31")


class ResidualActor(Actor):
    """网络与 Actor 相同（看全厂 106 组），只取受控组的输出；gate [N,14]，weights [N,14,6]。"""

    def __init__(self, table: dict[str, dict[str, float]], group_ids, rules) -> None:
        super().__init__(groups=len(group_ids))
        names = (*table, *EXTRA_GROUPS)
        if len(set(names)) != len(names):
            raise ValueError("EXTRA_GROUPS 不能与表里的组重复")
        # 都可以由 table 和 EXTRA_GROUPS 重建，不进 checkpoint
        self.register_buffer("index", torch.tensor([group_ids.index(g) for g in names]), persistent=False)
        self.register_buffer("custom", torch.arange(len(names)) >= len(table), persistent=False)  # 偏离时自定权重的组
        base = torch.zeros(len(names), len(rules))
        for i, by_rule in enumerate(table.values()):
            base[i] = torch.tensor([float(by_rule.get(rule, 0)) for rule in rules])
        self.register_buffer("base", base, persistent=False)
        self.groups = len(group_ids)

    def outputs(self, h):
        return super().outputs(h)[..., self.index, :]

    def weights_count(self, gate):
        return gate * self.custom

    def env_action(self, gate, weights):
        deviate = gate == 1
        env_gate = gate.new_zeros(*gate.shape[:-1], self.groups)
        env_weights = weights.new_zeros(*env_gate.shape, weights.shape[-1])
        env_gate[..., self.index] = torch.where(self.custom, deviate, ~deviate).to(gate.dtype)
        env_weights[..., self.index, :] = torch.where(self.custom[:, None], weights, self.base)
        return env_gate, env_weights
