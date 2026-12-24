"""PPO：由奖励和 V 算 advantage，再用同一批数据更新几遍。"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rl.policy import Actor, Critic


@dataclass
class PPOConfig:
    gamma: float = 0.904       # 每次决策（10 天）的折扣，等于每天 0.99
    lam: float = 0.82          # 与 gamma 合起来，advantage 大约往后看 34 天
    clip: float = 0.2          # 每组动作概率的变化限制在 ±20%
    epochs: int = 4            # 同一批数据最多用几遍
    minibatch: int = 512
    target_kl: float = 0.1     # 新旧策略（各组合计）的差异超过它，就提前结束这一批
    entropy: float = 0.001     # 只鼓励权重保持多样；不加在 gate 上，否则会被推向 p = 0.5
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    max_grad_norm: float = 0.5


def compute_advantage(rewards: torch.Tensor, values: torch.Tensor, gamma: float, lam: float):
    """rewards [T,N]、values [T+1,N] -> (advantage, critic 的目标)，都是 [T,N]。

    values 最后一行是末端状态的 V。连续任务用它接续，有限目标由调用方填零。
    """

    advantage = torch.zeros_like(rewards)
    after = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        error = rewards[t] + gamma * values[t + 1] - values[t]
        advantage[t] = after = error + gamma * lam * after
    return advantage, advantage + values[:-1]


class PPO:
    def __init__(self, actor: Actor, critic: Critic, config: PPOConfig) -> None:
        self.actor, self.critic, self.config = actor, critic, config
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), config.critic_lr)

    def update(self, h, gate, weights, old_log_prob, advantage, target, *, value_scale=None) -> dict[str, float]:
        """第 0 维都是样本（每个工厂的每次决策一个）。advantage [M]，old_log_prob [M,组]。"""

        c = self.config
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        kl = 0.0
        stopped = False  # KL 超限后不再更新 actor，critic 照常
        actor_updates = 0
        for _ in range(c.epochs):
            for i in torch.randperm(len(h), device=h.device).split(c.minibatch):
                estimate = self.critic(h[i])
                if value_scale is not None:
                    estimate = estimate * value_scale[i]
                critic_loss = (estimate - target[i]).pow(2).mean()
                self._step(self.critic, self.critic_optimizer, critic_loss)
                if stopped:
                    continue
                dists = self.actor(h[i])
                change = self.actor.log_prob(dists, gate[i], weights[i]) - old_log_prob[i]
                ratio = change.exp()  # 逐组：现在的概率 / 收集数据时的概率
                with torch.no_grad():
                    kl = float((ratio - 1 - change).sum(-1).mean())
                if kl > c.target_kl:
                    stopped = True
                    continue
                a = advantage[i, None]  # 奖励是全厂的，各组共用一个 advantage
                gain = torch.min(ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a).mean()
                diversity = (self.actor.weights_count(gate[i]) * dists[1].entropy()).mean()
                self._step(self.actor, self.actor_optimizer, -gain - c.entropy * diversity)
                actor_updates += 1
        return {"kl": kl, "actor_updates": actor_updates, "critic_loss": float(critic_loss.detach())}

    def _step(self, network, optimizer, loss) -> None:
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), self.config.max_grad_norm)
        optimizer.step()
