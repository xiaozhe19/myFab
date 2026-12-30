"""Fabotron 版环境：一次并行 N 个工厂，张量全程在 GPU 上。预训练用；策略最终好坏以 DES（env.py）为准。

与 env.py 相同：一步 = 一天，动作 = gate + weights，奖励公式在 reward.py，到天数是 truncated。
不同：
- 各张量前面多一维 N；所有工厂同时开局、同时结束，结束后由调用者再 reset；
- 观测 = Fabotron 主干的输出 h [N, 106, 128]。DES 的 token 用 ``encode`` 得到同样的 h；
- token 里没有交期，奖励只有 WIP，没有迟到项。

每天主干要算 5 次而不是 4 次：做决定前，"现在"这一帧的策略槽还是昨天的（给 agent 看）；
动作定下后换成今天的，这一帧重算一次，再往前推。env.py 的 token 也是这个约定。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from fabotron.model.fabotron import Fabotron
from gym.reward import daily_reward

ROOT = Path(__file__).resolve().parents[1]
# Fabotron 模型文件，可用环境变量 MYFAB_CHECKPOINT 指定
CHECKPOINT = Path(os.environ.get("MYFAB_CHECKPOINT")
                  or ROOT / "data" / "training" / "fabotron" / "v4_h4_1x1_1662537" / "best.pt")
STARTS = ROOT / "data" / "rl" / "fabotron_starts.npz"
VALIDATION_STARTS = ROOT / "data" / "rl" / "fabotron_starts_validation.npz"
FRAMES_PER_DAY = 4
PREFILL_BATCH = 32  # 算历史时每批几个工厂：16 帧一起算很占显存（256 个约 39 GB），推演时每次只算 1 帧，不用分批


def load_model(path=CHECKPOINT, device="cuda") -> Fabotron:
    model = Fabotron.from_checkpoint(torch.load(path, map_location="cpu", weights_only=True), None)
    model = model.to(device).eval().requires_grad_(False)
    model.amp = torch.device(device).type == "cuda"
    return model


@torch.no_grad()
def encode(model: Fabotron, steps: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
    """env.py 的观测 steps [N,16,926,7]、group [N,16,106,19] -> h [N,106,128]。"""

    return model.backbone(steps, group)[0]


def _join(parts):
    """把各批的缓存（嵌套的 dict / list / tuple，张量第 0 维按工厂排）拼成一份；帧号等非张量各批相同。"""

    first = parts[0]
    if torch.is_tensor(first):
        return torch.cat(parts)
    if isinstance(first, dict):
        return {key: _join([part[key] for part in parts]) for key in first}
    if isinstance(first, (list, tuple)):
        return type(first)(_join(list(items)) for items in zip(*parts))
    return first


class FabotronEnv:
    def __init__(self, model: Fabotron, starts=STARTS, *, num_envs: int = 256, episode_days: int = 60) -> None:
        """``starts``：起点文件（gym/fabotron_starts.py 生成），或 (steps [M,16,926,7], group [M,16,106,19])。"""

        self.model, self.layout = model, model.layout
        self.num_envs, self.episode_days = int(num_envs), int(episode_days)
        self.device = self.layout.capacity.device
        if isinstance(starts, (str, Path)):
            with np.load(starts) as file:
                starts = file["steps"], file["group"]
        self.start_steps, self.start_group = (torch.as_tensor(x) for x in starts)  # 留在 CPU，抽中了再搬
        if self.start_steps.shape[1] < model.context_frames:
            raise ValueError(f"起点至少要 {model.context_frames} 帧历史")

        schema = model.schema
        self.group_ids = tuple(schema["group_ids"])
        self.rules = tuple(schema["dispatch_rules"][1:])  # 第 0 个是 FIFO_SA
        self._policy = slice(*schema["group_features"]["slices"]["policy"])
        self.products = tuple(sorted({row[0] for row in schema["steps"]}))
        self._product_of_step = torch.tensor(
            [[float(row[0] == p) for p in self.products] for row in schema["steps"]], device=self.device)
        self._day = None  # None = 还没 reset

    @torch.no_grad()
    def reset(self, seed: int, starts=None) -> torch.Tensor:
        """``seed`` 决定起点和之后的抽样；``starts`` = 起点编号 [N]，可直接指定。返回 h。"""

        if starts is None:
            starts = torch.randint(len(self.start_steps), (self.num_envs,), generator=torch.Generator().manual_seed(seed))
        starts = torch.as_tensor(starts)
        if starts.shape != (self.num_envs,):
            raise ValueError(f"起点编号形状必须是 {(self.num_envs,)}")
        self._random = torch.Generator(self.device).manual_seed(seed)
        steps = self.start_steps[starts].to(self.device).float()
        group = self.start_group[starts].to(self.device).float()
        self._past = _join([self.model.prefill(c[:, :-1], g[:, :-1])[2]  # 不含"现在"这一帧
                            for c, g in zip(steps.split(PREFILL_BATCH), group.split(PREFILL_BATCH))])
        self._steps, self._group = steps[:, -1], group[:, -1]
        self._day = 0
        return self.model.step(self._steps, self._group, self._past)[0]

    @torch.no_grad()
    def step(self, gate: torch.Tensor, weights: torch.Tensor):
        """gate [N,106]、weights [N,106,6] -> (h, 奖励 [N], truncated, {"wip": 当天平均 WIP [N, 产品]})。"""

        if self._day is None or self._day >= self.episode_days:
            raise RuntimeError("先调用 reset()")
        policy = self._policy_slots(gate, weights)
        self._group = self._group.clone()
        self._group[..., self._policy] = policy
        h, z, cache = self.model.step(self._steps, self._group, self._past)
        wip = 0
        for _ in range(FRAMES_PER_DAY):
            drawn = self.model.sample_next(h, z, self._steps, self.layout.equipment(self._group), self._random)
            self._steps, self._group = drawn["steps1"], self._next_group(drawn["c1"], policy)
            wip = wip + self._steps.sum(-1) @ self._product_of_step / FRAMES_PER_DAY
            self._past = cache
            h, z, cache = self.model.step(self._steps, self._group, self._past)
        self._day += 1
        reward = daily_reward({"wip": wip.sum(-1), "late": 0.0}, 0.0)
        return h, reward, self._day >= self.episode_days, {"wip": wip}

    def _policy_slots(self, gate, weights) -> torch.Tensor:
        """动作 -> 策略槽 [N,106,7]；检查规则与 env.py 相同。"""

        shape = (self.num_envs, len(self.group_ids))
        if tuple(gate.shape) != shape or tuple(weights.shape) != (*shape, len(self.rules)):
            raise ValueError(f"动作形状必须是 gate {shape}、weights {(*shape, len(self.rules))}")
        gate, weights = gate.to(self.device), weights.to(self.device).float()
        on = gate == 1
        if not bool((on | (gate == 0)).all()):
            raise ValueError("gate 只能是 0 或 1")
        total = weights.sum(-1)
        if not bool((~on | (torch.isfinite(total) & (total > 0) & (weights >= 0).all(-1))).all()):
            raise ValueError("换规则的组，权重必须非负且不全为 0")
        share = torch.where(on[..., None], weights / torch.where(on, total, 1.0)[..., None], 0.0)
        return torch.cat([(~on).float()[..., None], share], -1)

    def _next_group(self, equipment: torch.Tensor, policy: torch.Tensor) -> torch.Tensor:
        """下一帧组表。模型只读空闲、停机比例和策略槽（layout.dynamic_columns），其余列留 0。"""

        group = torch.zeros_like(self._group)
        group[..., self.layout.c_columns] = equipment / self.layout.capacity
        group[..., self._policy] = policy
        return group
