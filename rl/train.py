"""在 Fabotron 里预训练 PPO。

默认每局 60 天。--v2 每局 120 天，优化后 60 天平均 WIP，65 轮约 200 万天。
用法：python -m rl.train <输出目录> [--iterations 65] [--envs 256] [--eval-every 10] [--seed 0]
                              [--start-from-b | --residual] [--paired]
输出：log.jsonl（每轮一行）、eval.jsonl（每次评估一行）、start.pt（训练前）、last.pt。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch

from gym.fabotron_env import FabotronEnv, load_model
from gym.reward import WIP_REF
from rl.evaluate import HOLD_DAYS, TABLE_B, Evaluator
from rl.policy import Actor, Critic, Fixed16Actor
from rl.ppo import PPO, PPOConfig, compute_advantage
from rl.residual import ResidualActor

DECISIONS = 6  # 每轮每个工厂决策几次；一轮 = 一局
V2_DECISIONS = 120 // HOLD_DAYS
SCORE_DAYS = 60


def apply_v2_objective(batch):
    """整局采完再转换。Critic 预测剩余计分日的平均奖励，乘剩余占比得到 V。"""
    rewards, values = batch["rewards"], batch["values"]
    if len(rewards) != V2_DECISIONS or SCORE_DAYS % HOLD_DAYS:
        raise ValueError("V2 requires a complete 120-day rollout with aligned 60-day scoring")
    rewards[:-SCORE_DAYS // HOLD_DAYS].zero_()
    rewards.div_(SCORE_DAYS)
    remaining = torch.arange(len(rewards), 0, -1, device=rewards.device) * HOLD_DAYS
    scale = (remaining / SCORE_DAYS).clamp(max=1)[:, None].expand_as(rewards)
    batch["value_scale"] = scale
    values[:-1].mul_(scale)
    values[-1].zero_()  # 第 120 天就是目标终点


def make_actor(residual: bool, env, *, v3=False) -> Actor:
    if v3:
        return Fixed16Actor()
    return ResidualActor(TABLE_B, env.group_ids, env.rules) if residual else Actor()


def collect(env, actor, critic, h, decisions: int):
    """从状态 h 接着跑，返回 (一批数据 {名字: [T, N, ...]}, 最后的 h)。values 多一行（见 compute_advantage）。"""

    rows = {name: [] for name in ("h", "gate", "weights", "log_prob", "rewards")}
    for _ in range(decisions):
        gate, weights, log_prob = actor.act(h)
        env_action = actor.env_action(gate, weights)
        reward, start = 0, h
        for _ in range(HOLD_DAYS):
            h, r, _, _ = env.step(*env_action)
            reward = reward + r
        for name, value in zip(rows, (start, gate, weights, log_prob, reward)):
            rows[name].append(value)
    batch = {name: torch.stack(values) for name, values in rows.items()}
    with torch.no_grad():
        batch["values"] = torch.stack([critic(x) for x in (*batch["h"], h)])
    return batch, h


def collect_iteration(env, actor, critic, seed, decisions, *, paired=False):
    """配对时两次 reset 复用起点和模拟器随机种子，策略的随机流继续向前。"""
    def rollout():
        return collect(env, actor, critic, env.reset(seed=seed), decisions)[0]

    batch = rollout()
    if paired:
        other = rollout()
        batch = {k: torch.cat((v, other[k]), dim=1) for k, v in batch.items()}
    return batch


def paired_advantage(advantage):
    """同一时刻减去另一条轨迹的 GAE。只用于 actor，critic 仍拟合原始目标。"""
    left, right = advantage.chunk(2, dim=1)
    delta = left - right
    return torch.cat((delta, -delta), dim=1)


def train_step(ppo: PPO, batch, *, paired=False) -> dict[str, float]:
    """用一批数据更新，返回监控指标。"""

    advantage, target = compute_advantage(batch["rewards"], batch["values"], ppo.config.gamma, ppo.config.lam)
    # critic 能解释多少回报差异：1 = 完全准确，0 或负 = 没学到东西
    explained = 1 - float((target - batch["values"][:-1]).var() / target.var().clamp(min=1e-12))
    diagnostics = {}
    if paired:
        raw_std = advantage.std()
        advantage = paired_advantage(advantage)
        diagnostics["paired_std_ratio"] = float(advantage.std() / raw_std.clamp(min=1e-12))
    flat = lambda x: x.flatten(0, 1)
    kwargs = {}
    if "value_scale" in batch:
        kwargs["value_scale"] = flat(batch["value_scale"])
        diagnostics["train_wip"] = WIP_REF * (1 - float(batch["rewards"].sum(0).mean()))
        diagnostics["early_adv_std"] = float(advantage[:V2_DECISIONS // 2].std())
    stats = ppo.update(*(flat(batch[k]) for k in ("h", "gate", "weights", "log_prob")), flat(advantage), flat(target), **kwargs)
    gates = batch["gate"]
    if isinstance(ppo.actor, Fixed16Actor):
        gates = ppo.actor.weights_count(gates)
        if not (gates.sum(-1) == 16).all():
            raise RuntimeError("V3 must select 16 distinct groups at every decision")
    return {"reward_per_day": float(batch["rewards"].mean()) / HOLD_DAYS, "explained_variance": explained,
            "groups_switched": float(gates.sum(-1).mean()), **diagnostics, **stats}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--iterations", type=int, default=65)
    parser.add_argument("--v2", action="store_true", help="120 天，后 60 天平均奖励，不折扣，不接续末端价值")
    parser.add_argument("--envs", type=int, default=256)
    parser.add_argument("--paired", action="store_true", help="分两批从相同起点采样，用配对优势更新 actor，总模拟天数不变")
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--v3", action="store_true", help="沿用 V2，每次无放回选 16 组")
    start.add_argument("--start-from-b", action="store_true", help="106 组全可控，初始策略设在表 B 附近")
    start.add_argument("--residual", action="store_true", help="只控制 14 个关键组，学什么时候偏离表 B（residual.py）")
    args = parser.parse_args()
    if args.v3:
        args.v2 = True
    if args.envs < 1 or (args.paired and args.envs % 2):
        parser.error("--envs 必须为正整数，--paired 时必须为偶数")
    args.output.mkdir(parents=True, exist_ok=False)  # 不覆盖以前的结果

    torch.manual_seed(args.seed)
    model = load_model()
    decisions = V2_DECISIONS if args.v2 else DECISIONS
    env = FabotronEnv(model, num_envs=args.envs // 2 if args.paired else args.envs, episode_days=decisions * HOLD_DAYS)
    actor = make_actor(args.residual, env, v3=args.v3).to(env.device)
    critic = Critic().to(env.device)
    if args.start_from_b:
        actor.start_from(TABLE_B, env.group_ids, env.rules)
    config = PPOConfig(gamma=1., lam=1.) if args.v2 else PPOConfig()
    ppo = PPO(actor, critic, config)
    began = time.time()

    def write(name, row):
        row = {**row, "seconds": round(time.time() - began)}
        with open(args.output / name, "a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(name, row, flush=True)

    def save(name, iteration):
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "config": asdict(config),
                    "iteration": iteration, "args": {**vars(args), "output": str(args.output)}}, args.output / name)

    def evaluate(iteration):
        # 固定策略抽样种子，评估频率也不应改变后续训练的随机流。
        with torch.random.fork_rng():
            torch.manual_seed(1000)
            sampled = evaluator.compare(actor.sampled)
            deterministic = evaluator.compare(actor.best)
        write("eval.jsonl", {"iteration": iteration, "sampled": sampled, "deterministic": deterministic})

    save("start.pt", 0)
    evaluator = Evaluator(model)
    write("eval.jsonl", {"iteration": 0, "B_minus_A": evaluator.difference(
        evaluator.baseline["B"].sum(1), evaluator.baseline["A"].sum(1))})
    evaluate(0)  # 训练前的策略：之后的进步都要和它比

    for iteration in range(1, args.iterations + 1):
        batch = collect_iteration(env, actor, critic, args.seed * 1_000_000 + iteration, decisions, paired=args.paired)
        if args.v2:
            apply_v2_objective(batch)
        stats = train_step(ppo, batch, paired=args.paired)
        write("log.jsonl", {"iteration": iteration, **{k: round(v, 5) for k, v in stats.items()}})
        if iteration % args.eval_every == 0 or iteration == args.iterations:
            save("last.pt", iteration)
            evaluate(iteration)


if __name__ == "__main__":
    main()
