"""在 Fabotron 里用固定的验证集起点对比策略。各策略用同样的起点和抽样种子，差值按轨迹配对。

这里的分数只用来看训练进展：Fabotron 会低估换规则的效果，策略到底好不好要到 DES（gym/env.py）里比。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from gym.fabotron_env import VALIDATION_STARTS, FabotronEnv

HOLD_DAYS = 10  # 一次决策持续几天，训练和评估相同。太短时单次决策的效果会淹没在噪声里
TABLE_B = json.loads((Path(__file__).parent / "table_b.json").read_text(encoding="utf-8"))


def fixed_table(env: FabotronEnv, table: dict[str, dict[str, float]]):
    """{组: {规则: 权重}} -> 与状态无关的策略；空表 = 全厂 FIFO_SA（A）。"""

    gate = torch.zeros(env.num_envs, len(env.group_ids), device=env.device)
    weights = torch.zeros(*gate.shape, len(env.rules), device=env.device)
    for group, by_rule in table.items():
        g = env.group_ids.index(group)
        gate[:, g] = 1
        weights[:, g] = torch.tensor([float(by_rule.get(rule, 0)) for rule in env.rules], device=env.device)
    return lambda h: (gate, weights)


class Evaluator:
    def __init__(self, model, *, days: int = 120, skip_days: int = 60) -> None:
        with np.load(VALIDATION_STARTS) as file:
            starts, jobs = (file["steps"], file["group"]), file["job"]
        self.env = FabotronEnv(model, starts, num_envs=len(jobs), episode_days=days)
        self.trajectory = np.unique(jobs, return_inverse=True)[1]
        self.days, self.skip_days = days, skip_days  # 换规则的效果要几周才显现，前面的天数不计
        self.baseline = {"A": self.run(fixed_table(self.env, {}))[0], "B": self.run(fixed_table(self.env, TABLE_B))[0]}

    def run(self, policy, seed: int = 0):
        """-> (每个起点在窗口内的平均 WIP [M, 产品]，各组换规则的频率 [106])。"""

        h = self.env.reset(seed=seed, starts=torch.arange(self.env.num_envs))
        wip, used = [], []
        for day in range(self.days):
            if day % HOLD_DAYS == 0:
                gate, weights = policy(h)
                used.append(gate.mean(0))
            h, _, _, info = self.env.step(gate, weights)
            if day >= self.skip_days:
                wip.append(info["wip"])
        return torch.stack(wip).mean(0).cpu().numpy(), torch.stack(used).mean(0).cpu().numpy()

    def difference(self, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        """x − y 的均值和 95% 误差。同一条轨迹的几个起点先平均，不当成独立样本。"""

        n = self.trajectory.max() + 1
        d = np.bincount(self.trajectory, x - y) / np.bincount(self.trajectory)
        return round(float(d.mean()), 2), round(float(1.96 * d.std(ddof=1) / n ** 0.5), 2)

    def compare(self, policy) -> dict[str, object]:
        wip, used = self.run(policy)
        total = wip.sum(1)
        report = {"wip": round(float(total.mean()), 1), "groups_switched": round(float(used.sum()), 1)}
        for name, base in self.baseline.items():
            report[f"minus_{name}"] = self.difference(total, base.sum(1))
        for i, product in enumerate(self.env.products):
            report[f"{product}_minus_A"] = self.difference(wip[:, i], self.baseline["A"][:, i])
        top = np.argsort(-used)[:8]
        report["most_switched"] = {self.env.group_ids[g]: round(float(used[g]), 2) for g in top}
        return report
