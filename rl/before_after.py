"""训练前后对照：同样的验证集起点、3 个抽样种子，比较 A / B / 训练前 / 训练后。判断训练有没有用看这里。

用法：python -m rl.before_after <训练输出目录>      -> <目录>/before_after.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gym.fabotron_env import load_model
from rl.evaluate import TABLE_B, Evaluator, fixed_table
from rl.train import make_actor

PAIRS = (("B", "A"), ("before", "B"), ("after", "B"), ("after", "before"),
         ("before_best", "B"), ("after_best", "B"), ("after_best", "before_best"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--days", type=int, default=120)
    parser.add_argument("--skip-days", type=int, default=60)
    args = parser.parse_args()
    evaluator = Evaluator(load_model(), days=args.days, skip_days=args.skip_days)
    env = evaluator.env
    policies = {"A": fixed_table(env, {}), "B": fixed_table(env, TABLE_B)}
    for name, file in (("before", "start.pt"), ("after", "last.pt")):
        saved = torch.load(args.run / file, map_location="cpu", weights_only=True)
        if saved["args"].get("residual"):  # 参数形状与 Actor 相同，不拦就会悄悄按错误的策略评估
            raise ValueError("residual 模型的代码已归档，不能在这里评估")
        actor = make_actor(v3=saved["args"].get("v3", False)).to(env.device)
        actor.load_state_dict(saved["actor"])
        policies[name] = actor.sampled         # 抽样版
        policies[f"{name}_best"] = actor.best  # 确定版
    wip = {name: [] for name in policies}
    for seed in range(args.seeds):
        for name, policy in policies.items():
            torch.manual_seed(1000 + seed)
            wip[name].append(evaluator.baseline[name] if seed == 0 and name in evaluator.baseline
                             else evaluator.run(policy, seed)[0])
    wip = {name: np.stack(values) for name, values in wip.items()}  # [种子, 起点, 产品]
    report = {}
    for x, y in PAIRS:
        a, b = wip[x], wip[y]
        report[f"{x} - {y}"] = {
            "total": evaluator.difference(a.sum(-1).mean(0), b.sum(-1).mean(0)),
            **{p: evaluator.difference(a[..., i].mean(0), b[..., i].mean(0)) for i, p in enumerate(env.products)},
            "each_seed": [evaluator.difference(p, q)[0] for p, q in zip(a.sum(-1), b.sum(-1))]}
        print(f"{x} - {y}", report[f"{x} - {y}"], flush=True)
    (args.run / "before_after.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
