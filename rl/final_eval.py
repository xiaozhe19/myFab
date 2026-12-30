"""Frozen V3 ablations and repeated-training evaluation on matched DES starts."""
import argparse
import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from gym.fabotron_env import encode, load_model
from rl.des_eval import run
from rl.policy import Fixed16Actor

RUNS = Path("data/rl/runs")
S0 = RUNS / "ppo_v3_2m/last.pt"
SPLIT = Path("data/rl/states")  # python -m gym.warmup 的输出


def calibrate(src):
    samples = defaultdict(list)
    files = sorted(src.glob("V3_fifo_*.json"))
    assert len(files) == 4
    for f in files:
        trace = json.loads(f.read_text())
        assert len(trace["days"]) == 725 and trace["checkpoint"].startswith("fifo_20260617")
        for action in trace["actions"]:
            assert len(action) == 16
            for group, rules in action.items():
                samples[group].append(rules)
    def mean(items):
        return {r: float(np.mean([v[r] for v in items])) for r in items[0]}
    rank = sorted(samples, key=lambda g: (-len(samples[g]), g))
    return dict(groups=rank[:16], counts={g:len(samples[g]) for g in rank},
                weights={g:mean(samples[g]) for g in rank},
                fallback=mean([v for items in samples.values() for v in items]))


def load_actor(mode):
    path = S0
    if mode in ("S1","S2","S3","S4"):
        path = RUNS / f"ppo_v3_final_s{mode[1]}/last.pt"
    if mode == "FT":
        path = Path("tune/last.pt")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if mode != "FT":
        assert state["iteration"] == 65 and state["args"]["v3"]
        assert state["args"]["seed"] == (int(mode[1]) if mode.startswith("S") and len(mode)==2 else 0)
    else:
        assert state["iteration"] == 16
    actor = Fixed16Actor().eval()
    actor.load_state_dict(state["actor"])
    return actor


def make_policy(mode, model, actor, cal):
    names = model.schema["group_ids"]
    rules = model.schema["dispatch_rules"][1:]
    @torch.inference_mode()
    def policy(history):
        if mode != "Static":
            c, g = (torch.tensor(np.stack(x), dtype=torch.float32)[None] for x in zip(*history))
            gate, weights = actor.best(encode(model, c, g))
        chosen = cal["groups"] if mode in ("Static", "Weight") else [
            names[i] for i in gate[0].nonzero().flatten().tolist()]
        assert len(set(chosen)) == 16
        if mode in ("Static", "Group"):
            return {g:cal["weights"].get(g, cal["fallback"]) for g in chosen}
        return {g:dict(zip(rules, weights[0,names.index(g)].tolist())) for g in chosen}
    return policy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["Static","Group","Weight","S1","S2","S3","S4","S0","B","FT"])
    p.add_argument("pypy")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--days", type=int, default=725)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.fresh:
        files = [SPLIT / f"fifo_{s}_d365.pkl" for s in range(2026122536,2026122556)]
    else:
        files = sorted(Path("../des20_77b4c5e").glob(
            "part*/experiments/rule_comparison_d365_20261204/states/fifo_*_d365.pkl"))  # 当时代码快照里的旧路径
        assert [f.name for f in files] == [f"fifo_{s}_d365.pkl" for s in range(2026122400,2026122420)]
    assert all(f.exists() for f in files)
    args.out = Path("fresh" if args.fresh else "matched") / args.mode
    args.out.mkdir(parents=True, exist_ok=False)
    model = load_model(device="cpu")
    actor = load_actor(args.mode)
    cal = json.loads(Path("calibration.json").read_text())
    policy = None if args.mode == "B" else make_policy(args.mode,model,actor,cal)
    lock = threading.Lock()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run,args,f,args.mode,model,actor,lock,policy) for f in files]
        for job in futures:
            job.result()
    print("DES_DONE",args.mode,flush=True)


if __name__ == "__main__":
    main()
